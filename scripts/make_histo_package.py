# -*- coding: utf-8 -*-
"""生成 Loupe 盲法标注包：1 张待标切片的总览图 + 1 张示例图（用别的切片）。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__import__("os").environ.get("UC_ENS_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "DATA"
OUT = ROOT / "V4" / "histo_validation"
OUT.mkdir(parents=True, exist_ok=True)
EX = OUT / "examples"
EX.mkdir(exist_ok=True)

SPOT = 0.5046929        # µm / full-res px
BIN_UM = 16.0


def font(sz):
    for p in [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\Arial.ttf"]:
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    return ImageFont.load_default()


OBS = pd.read_parquet(ROOT / "work" / "obs_bins.parquet")


def array_to_image(sec):
    """array 网格坐标 → H&E hires 像素（用 bin 位置做线性拟合）。"""
    d = OBS[OBS.batch == sec]
    sp = DATA / sec / "binned_outputs" / "square_016um" / "spatial"
    sc = json.loads((sp / "scalefactors_json.json").read_text())["tissue_hires_scalef"]
    X = d.y.values * sc
    Y = d.x.values * sc
    pc = np.polyfit(d.array_col.values.astype(float), X, 1)
    pr = np.polyfit(d.array_row.values.astype(float), Y, 1)
    return pc, pr


def load_section(sec):
    sp = DATA / sec / "binned_outputs" / "square_016um" / "spatial"
    sc = json.loads((sp / "scalefactors_json.json").read_text())["tissue_hires_scalef"]
    im = Image.open(sp / "tissue_hires_image.png").convert("RGB")
    return im, sc


def overview(sec):
    im, sc = load_section(sec)
    # 组织范围（用 hires 全图，留 2% 边）
    W, H = im.size
    pad_x, pad_y = int(W * .02), int(H * .02)
    box = (pad_x, pad_y, W - pad_x, H - pad_y)
    sub = im.crop(box)
    # 缩到宽 1800 px 便于查看
    scale = 1800 / sub.size[0]
    sub = sub.resize((1800, int(sub.size[1] * scale)), Image.LANCZOS)
    # 1 mm 比例尺：1 mm = 1000 µm / SPOT hires px，再乘缩放
    bar_px = int((1000 / SPOT) * scale)
    d = ImageDraw.Draw(sub)
    f = font(26)
    x1, y1 = sub.size[0] - 40, sub.size[1] - 50
    d.line([(x1 - bar_px, y1), (x1, y1)], fill="black", width=5)
    d.text((x1 - bar_px, y1 - 34), "1 mm", font=f, fill="black")
    d.text((30, 22), f"{sec}  (UC, section 3) — H&E only, no algorithm overlay",
           font=f, fill="black")
    sub.save(OUT / f"{sec}_HE_overview.png")
    print("overview:", (OUT / f"{sec}_HE_overview.png").name, sub.size)


def examples(sec, n_examples=3):
    """从**非验证切片**截取算法判定的神经节，作为判读示例。"""
    g = pd.read_csv(ROOT / "tables" / "ganglia.csv")
    g = g[g.section == sec]
    sel = []
    for zone in ["submucosa", "muscularis_propria"]:
        sub = g[g.zone == zone].sort_values("n_bins", ascending=False)
        sel.append(sub.head(2))
    g = pd.concat(sel)
    im, sc = load_section(sec)
    pc, pr = array_to_image(sec)
    W, H = im.size
    tiles = []
    for _, r in g.iterrows():
        cx = float(np.polyval(pc, r.col_centroid))   # x = col
        cy = float(np.polyval(pr, r.row_centroid))   # y = row
        half = 190
        box = (int(max(0, cx - half)), int(max(0, cy - half)),
               int(min(W, cx + half)), int(min(H, cy + half)))
        t = im.crop(box).resize((380, 380), Image.LANCZOS)
        d = ImageDraw.Draw(t)
        # 圆心（相对裁剪）
        ox, oy = 190, 190
        rad = 70
        d.ellipse([ox - rad, oy - rad, ox + rad, oy + rad], outline=(255, 0, 0), width=5)
        d.text((8, 8), f"{r.zone}  {int(r.n_bins)} bins", font=font(18), fill=(255, 255, 255))
        tiles.append(t)
    gap = 14
    canvas = Image.new("RGB", (380 * len(tiles) + gap * (len(tiles) - 1), 380 + 34), "white")
    for i, t in enumerate(tiles):
        canvas.paste(t, (i * (380 + gap), 34))
    d = ImageDraw.Draw(canvas)
    d.text((6, 6), f"Example ganglia — {sec} (NOT the section you will annotate)",
           font=font(20), fill="black")
    out = EX / f"example_ganglia_{sec}.png"
    canvas.save(out)
    print("examples:", out.name, canvas.size, "zones:", list(g.zone))


if __name__ == "__main__":
    # 待标注两张：1 UC X02406462-12（30）+ 4 ctrl X02425304-L2（39）
    # 示例取自 5 ctrl X02425307-L1（不在验证集里）
    for sec in ["X2213512-10", "X02425304-L2"]:
        overview(sec)
    examples("X02425307-L1")
