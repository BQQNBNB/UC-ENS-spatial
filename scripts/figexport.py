"""图件导出助手：主图 JPG + 子图单独导出（PDF/PNG/JPG）+ 可编辑 PPTX。

关键点：**子图与主图共用同一份绘图函数**。出图脚本把每个面板写成 `func(axes)`，
主图调用它，导出时也调用它，所以不会出现"主图改了、panels/ 还是旧的"。

面板在主图里的位置由 `ax.get_tightbbox()` 现场量出（含标题/轴标签/图例），
PPTX 就按这个位置摆放，所以拼出来的版式与原图一致，且相邻面板不会互相切边。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANEL_DPI = 300          # 子图位图 dpi（PPTX 用，600 会太大）
JPG_QUALITY = 92
DEFAULT_MARGINS = dict(left=.20, right=.96, top=.92, bottom=.18)


def to_jpg(png: Path, dpi: int = PANEL_DPI, quality: int = JPG_QUALITY) -> Path:
    """PNG → JPG（白底，避免透明区变黑）。"""
    from PIL import Image
    jpg = png.with_suffix(".jpg")
    im = Image.open(png)
    if im.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", im.size, "white")
        im = im.convert("RGBA")
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    im.save(jpg, quality=quality, dpi=(dpi, dpi))
    return jpg


class Sheet:
    """一张主图的面板登记表。"""

    def __init__(self, key: str, figsize):
        self.key = key
        self.figsize = figsize
        self.panels: list[dict] = []

    def add(self, pid, axes, func, layout=(1, 1), margins=None, wratios=None):
        """登记一个面板。

        pid      面板号（"1A"、"2E"…），也是文件名
        axes     主图里该面板占用的 axes（列表；跨 2 格的面板传 2 个）
        func     绘图函数，签名 func(axes: list)
        layout   单独导出时的排布 (行, 列)
        margins  单独导出时的边距（默认按"有轴标签的图"给）
        wratios  单独导出时的列宽比
        """
        if not isinstance(axes, (list, tuple)):
            axes = [axes]
        self.panels.append(dict(pid=pid, axes=list(axes), func=func, layout=layout,
                                margins=dict(margins or DEFAULT_MARGINS),
                                wratios=wratios))
        return self

    # ------------------------------------------------------------------ 内部
    @staticmethod
    def _tight_bbox(fig, axes):
        """面板的紧致包围盒（图幅归一化坐标，原点左下）。"""
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        bs = [a.get_tightbbox(r) for a in axes]
        W, H = fig.bbox.width, fig.bbox.height
        # 裁到画布内：旋转的长刻度标签会把 tightbbox 撑到图外（实测超出 17mm），
        # 那部分本来也看不见，不裁的话 PPTX 里面板会跑出幻灯片。
        x0 = max(0.0, min(b.x0 for b in bs) / W)
        x1 = min(1.0, max(b.x1 for b in bs) / W)
        y0 = max(0.0, min(b.y0 for b in bs) / H)
        y1 = min(1.0, max(b.y1 for b in bs) / H)
        return (x0, y0, x1 - x0, y1 - y0)

    def _render_panel(self, rec, box, Wmm, Hmm, out: Path):
        _, _, fw, fh = box
        cw = max(Wmm * fw, 22.0) / 25.4          # 面板在主图里的物理尺寸（英寸）
        ch = max(Hmm * fh, 16.0) / 25.4
        nr, nc = rec["layout"]
        m = rec["margins"]
        fig = plt.figure(figsize=(cw, ch))
        gs = fig.add_gridspec(nr, nc, left=m["left"], right=m["right"],
                              top=m["top"], bottom=m["bottom"],
                              wspace=.22, hspace=.30, width_ratios=rec["wratios"])
        axs = [fig.add_subplot(gs[i // nc, i % nc]) for i in range(nr * nc)]
        rec["func"](axs[:len(rec["axes"])])
        # bbox_inches="tight"：按内容裁切，标题/轴标签永远不会被画布边缘切掉
        fig.savefig(out / f"{rec['pid']}.pdf", bbox_inches="tight", pad_inches=.02)
        fig.savefig(out / f"{rec['pid']}.png", dpi=PANEL_DPI,
                    bbox_inches="tight", pad_inches=.02)
        plt.close(fig)
        to_jpg(out / f"{rec['pid']}.png", dpi=PANEL_DPI)

    def _pptx(self, boxes, Wmm, Hmm, fig_dir: Path):
        try:
            from pptx import Presentation
            from pptx.util import Mm as PMm
        except ImportError:
            print("  ⚠ 未安装 python-pptx，跳过 PPTX")
            return
        from PIL import Image
        prs = Presentation()
        prs.slide_width = PMm(Wmm)
        prs.slide_height = PMm(Hmm)
        slide = prs.slides.add_slide(prs.slide_layouts[6])       # 空白版式
        for pid, (x, y, w, h) in boxes.items():
            png = fig_dir / "panels" / f"{pid}.png"
            if not png.exists():
                print(f"  ⚠ 缺 {png.name}，跳过")
                continue
            iw, ih = Image.open(png).size
            bw, bh = Wmm * w, Hmm * h                            # 面板在主图里的框
            if iw / ih > bw / bh:                                # 等比缩放后居中，不拉伸
                pw, ph = bw, bw * ih / iw
            else:
                ph, pw = bh, bh * iw / ih
            px = Wmm * x + (bw - pw) / 2
            py = Hmm * (1 - y - h) + (bh - ph) / 2               # PPTX 的 y 轴朝下
            slide.shapes.add_picture(str(png), PMm(px), PMm(py), PMm(pw), PMm(ph))
        prs.save(str(fig_dir / f"Fig{self.key}.pptx"))

    # ------------------------------------------------------------------ 对外
    def export(self, fig, fig_dir: Path) -> None:
        """在 tight_layout + 主图 savefig 之后调用。"""
        Wmm, Hmm = self.figsize[0] * 25.4, self.figsize[1] * 25.4
        main_png = fig_dir / f"Fig{self.key}.png"
        if main_png.exists():
            # 主图是 600 dpi 导出的；JPG 也标 600，否则 4254 px 会被读成 360 mm 宽
            to_jpg(main_png, dpi=600)
        out = fig_dir / "panels"
        out.mkdir(parents=True, exist_ok=True)
        boxes = {rec["pid"]: self._tight_bbox(fig, rec["axes"]) for rec in self.panels}
        for rec in self.panels:
            self._render_panel(rec, boxes[rec["pid"]], Wmm, Hmm, out)
        self._pptx(boxes, Wmm, Hmm, fig_dir)
        print(f"  → Fig{self.key}：JPG + {len(self.panels)} 个子图 + PPTX")
