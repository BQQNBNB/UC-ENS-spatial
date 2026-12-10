# -*- coding: utf-8 -*-
"""重画 Fig 3：8 个面板在同一张图里绘制，字号/线宽统一。

布局：行1 = A 热图 + B 组间差；行2 = C z-半径 + D 逐切片 z + E 淋巴密度；
      行3 = F 神经节距离 + G 浆细胞距离 + H Ig vs 髓系。
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__import__("os").environ.get("UC_ENS_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "scripts"))
sys.argv = ["fig3_v2", "9"]
import importlib.util

spec = importlib.util.spec_from_file_location("figs", ROOT / "scripts" / "11_figures.py")
figs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figs)

OUT = ROOT / "V4" / "figures_new"
TAB = ROOT / "V4"
C_UC, C_NC, C_ENS, C_LYM, C_MYE, C_GREY = figs.C_UC, figs.C_NC, figs.C_ENS, figs.C_LYM, figs.C_MYE, figs.C_GREY
C_CYAN = "#00A6D6"

plt.rcParams.update({"font.size": 7.5, "font.family": "Arial", "axes.linewidth": 1.0,
                     "xtick.major.width": 1.0, "ytick.major.width": 1.0,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "lines.linewidth": 1.3, "pdf.fonttype": 42, "ps.fonttype": 42})

W, H = 7.09, 9.25
fig = plt.figure(figsize=(W, H))
outer = fig.add_gridspec(3, 1, height_ratios=[2.05, 1.0, 1.0], hspace=.46,
                         left=.085, right=.985, top=.965, bottom=.075)
g1 = outer[0].subgridspec(1, 2, wspace=.28)
g2 = outer[1].subgridspec(1, 3, wspace=.34)
g3 = outer[2].subgridspec(1, 3, wspace=.34)

axA = fig.add_subplot(g1[0, 0])
axB = fig.add_subplot(g1[0, 1])
axC, axD, axE = [fig.add_subplot(g2[0, i]) for i in range(3)]
axF, axG, axH = [fig.add_subplot(g3[0, i]) for i in range(3)]

# 两段行间距相等（坐标框之间约 24 mm，视觉留白约 10 mm）
_pA, _pF = axA.get_position(), axF.get_position()
_h2 = axC.get_position().height
_avail = _pA.y0 - _pF.y1
_g = (_avail - _h2) / 2
_y2 = _pF.y1 + _g
for _ax in (axC, axD, axE):
    _p = _ax.get_position()
    _ax.set_position([_p.x0, _y2, _p.width, _h2])
print(f"equal row gap = {_g * H * 25.4:.1f} mm")


figs.p3a([axA])
figs.p3b([axB])
figs.p2b([axC])
figs.p2c([axD])
figs.p2d([axE])
figs.p2e([axF])


def plasma_distance(ax):
    d = pd.read_csv(TAB / "表格_S19_浆细胞到ENS距离.csv", encoding="utf-8-sig")
    d = d.sort_values(["condition", "section"]).reset_index(drop=True)
    x = np.arange(len(d))
    cols = [C_UC if c == "UC" else C_NC for c in d.condition]
    ax.bar(x, d.ig_med, color=cols, width=.62, edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i + 1) for i in range(len(d))])
    ax.set_xlabel("section (1–3 UC, 4–6 ctrl)")
    ax.set_ylabel("distance to ENS (µm)")
    for i, v in enumerate(d.ig_med):
        ax.text(i, v + d.ig_med.max() * .03, f"{v:.0f}", ha="center", fontsize=6.5)
    ax.set_ylim(0, d.ig_med.max() * 1.22)
    ax.set_title("plasma cell → ENS distance", fontsize=8, loc="left", pad=4)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


def ig_fold(ax):
    G = pd.read_csv(TAB / "表格_S13_全转录组ENS差异.csv", encoding="utf-8-sig").set_index("gene")
    genes = ["IGHG1", "MZB1", "CD79A", "DERL3", "CD68", "CD163", "CSF1R"]
    vals = [float(G.loc[g, "fold"]) for g in genes]
    ax.barh(range(len(genes)), vals, color=[C_UC if v > 1 else C_GREY for v in vals],
            height=.7, edgecolor="none")
    ax.set_yticks(range(len(genes)))
    ax.set_yticklabels([f"$\\it{{{g}}}$" for g in genes], fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlim(.3, 45)
    ax.axvline(1, color="k", lw=.8, ls=":")
    ax.set_xlabel("fold change (UC/control)")
    for i, v in enumerate(vals):
        ax.text(40, i, f"{v:.2f}", va="center", ha="right", fontsize=6)
    ax.set_title("Ig versus myeloid transcripts", fontsize=8, loc="left", pad=4)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)


lg = axC.get_legend()
if lg is not None:
    hs = getattr(lg, "legend_handles", getattr(lg, "legendHandles", []))
    labels = [t.get_text() for t in lg.get_texts()]
    lg.remove()
    axC.legend(hs, labels, fontsize=6.2, frameon=False, loc="upper center",
               ncols=2, bbox_to_anchor=(.5, -.26), handlelength=1.2,
               columnspacing=.8, labelspacing=.30)

plasma_distance(axG)
ig_fold(axH)

for ax, L in [(axG, "G"), (axH, "H")]:
    ax.text(-.24, 1.06, L, transform=ax.transAxes, fontsize=12, weight="bold", va="bottom")

fig.savefig(OUT / "Fig3_v2.pdf", bbox_inches="tight", pad_inches=.02)
fig.savefig(OUT / "Fig3_v2.png", dpi=600, bbox_inches="tight", pad_inches=.02)
plt.close(fig)

# 统一到 180 mm 宽
import fitz
from PIL import Image
png = Image.open(OUT / "Fig3_v2.png").convert("RGB")
w_px, h_px = png.size
page_w = 510.0
page_h = page_w * h_px / w_px
doc = fitz.open()
page = doc.new_page(width=page_w, height=page_h)
page.insert_image(fitz.Rect(0, 0, page_w, page_h), filename=str(OUT / "Fig3_v2.png"))
doc.save(OUT / "Fig3_new.pdf")
pix = page.get_pixmap(dpi=600)
pix.save(OUT / "Fig3_new.png")
Image.open(OUT / "Fig3_new.png").convert("RGB").save(OUT / "Fig3_new.jpg", quality=92, dpi=(600, 600))
doc.close()
print(f"Fig3: 180 x {page_h/72*25.4:.0f} mm, {pix.width}x{pix.height}")