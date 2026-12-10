"""13 · Fig 6：跨数据集验证（小鼠 DSS 结肠 + 与人空间结果的对照）。
输出 figures/Fig6.pdf/.png/.jpg/.pptx + figures/panels/6A|6B.{pdf,png,jpg}。
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figexport as fx

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"; FIG = ROOT / "figures"
plt.rcParams.update({"font.size": 8, "font.family": "Arial", "pdf.fonttype": 42,
                     "axes.linewidth": 1.2, "xtick.major.width": 1.2, "ytick.major.width": 1.2,
                     "lines.linewidth": 1.6})

GROUPS = {"glial": ["Gfap", "Mpz", "Plp1", "S100b", "Sox10"],
          "neuronal": ["Vip", "Nos1", "Elavl4", "Uchl1", "Prph"],
          "ECM/axis": ["Col1a1", "Cd44"],
          "PD genes": ["Snca", "Lrrk2", "Gba", "Sat1", "Ctsb", "Pink1", "Lrp10", "Tmem175"],
          "reference": ["Actb", "Epcam", "Jchain"]}
COLS = {"glial": "#009E73", "neuronal": "#0072B2", "ECM/axis": "#D55E00",
        "PD genes": "#CC79A7", "reference": "#999999"}


def p6a(axes):
    ax = axes[0]
    d = pd.read_csv(TAB / "mouse_dss_target_genes.csv", index_col=0).iloc[:, 0]
    d2 = d.reindex([g for v in GROUPS.values() for g in v]).dropna()
    d2 = d2.sort_values()
    ax.barh(range(len(d2)), d2.values,
            color=[COLS[[k for k, v in GROUPS.items() if g in v][0]] for g in d2.index], height=.7)
    ax.set_yticks(range(len(d2))); ax.set_yticklabels(d2.index, fontsize=8)
    ax.axvline(0, c="k", lw=1.2)
    ax.set_xlabel("log2FC (DSS D6 vs D0, quantile-normalised)")
    ax.set_title("mouse DSS colitis (GSE22307, bulk colon)", fontsize=9)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(handles=[plt.Line2D([], [], marker="s", ls="", color=c, label=k, ms=4) for k, c in COLS.items()],
              fontsize=8, frameon=False, loc="lower right")
    ax.text(-.26, 1.07, "A", transform=ax.transAxes, fontsize=12, weight="bold")


def p6b(axes):
    """胶原类配体→ENS：基质来源 vs 免疫来源的组间差异（R1-5）。"""
    ax = axes[0]
    lr = pd.read_csv(TAB / "lr_stromal_to_ens.csv")
    lr["pair"] = lr.ligand + "→" + lr.receptor
    piv = (lr.pivot_table(index="pair", columns="source_class", values="delta", aggfunc="max")
             .dropna() / 1e6)
    top = piv["stromal"].sort_values(ascending=False).head(8).iloc[::-1]
    y = np.arange(len(top))
    ax.barh(y - .2, top.values, height=.38, color="#8C6D31", label="stromal source")
    ax.barh(y + .2, piv.loc[top.index, "immune"].values, height=.38, color="#D55E00", label="immune source")
    ax.set_yticks(y); ax.set_yticklabels(top.index, fontsize=8)
    ax.axvline(0, c="k", lw=1.2)
    ax.set_xlabel("Δ LR score (UC − control, ×10⁶)")
    ax.set_title("ECM → ENS: stromal vs immune source", fontsize=8.5)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.text(-.30, 1.07, "B", transform=ax.transAxes, fontsize=12, weight="bold")


fig, axes = plt.subplots(1, 2, figsize=(7.09, 4.4))
p6a([axes[0]]); p6b([axes[1]])
# 不用 tight_layout：面板字母画在坐标区左侧，显式边距保证它们落在画布内
fig.subplots_adjust(left=.145, right=.985, top=.87, bottom=.15, wspace=.62)
plt.savefig(FIG / "Fig6.pdf"); plt.savefig(FIG / "Fig6.png", dpi=600)

sh = fx.Sheet("6", (7.09, 4.4))
sh.add("6A", axes[0], p6a, margins=fx.DEFAULT_MARGINS | dict(left=.17, top=.88))
sh.add("6B", axes[1], p6b, margins=fx.DEFAULT_MARGINS | dict(left=.32, top=.88))
sh.export(fig, FIG); plt.close(fig)
print("Fig6 done")
