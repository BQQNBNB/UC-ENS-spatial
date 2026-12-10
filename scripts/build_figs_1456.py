# -*- coding: utf-8 -*-
"""统一风格重画 Fig 1、4、5、6：每张图在一个 matplotlib figure 里绘制，字号/线宽一致。"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__import__("os").environ.get("UC_ENS_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "scripts"))
sys.argv = ["figs1456", "9"]
import importlib.util

spec = importlib.util.spec_from_file_location("figs", ROOT / "scripts" / "11_figures.py")
figs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figs)

OUT = ROOT / "V4" / "figures_new"
V4 = ROOT / "V4"
C_UC, C_NC, C_ENS = figs.C_UC, figs.C_NC, figs.C_ENS
C_LYM = "#00A6D6"

plt.rcParams.update({"font.size": 7.5, "font.family": "Arial", "axes.linewidth": 1.0,
                     "xtick.major.width": 1.0, "ytick.major.width": 1.0,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "lines.linewidth": 1.3, "pdf.fonttype": 42, "ps.fonttype": 42})


def clean(ax):
    """去掉面板函数自带的单字母标注，统一由外层绘制。"""
    for t in list(ax.texts):
        if t.get_text().strip() in list("ABCDEFGH") and len(t.get_text().strip()) == 1:
            t.remove()


def letter(ax, L, dx=-.22, dy=1.04):
    ax.text(dx, dy, L, transform=ax.transAxes, fontsize=12, weight="bold", va="bottom")


def save(fig, name, page_w=510.0):
    png = OUT / f"{name}_raw.png"
    fig.savefig(png, dpi=600, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)
    import fitz
    from PIL import Image
    im = Image.open(png).convert("RGB")
    w, h = im.size
    ph = page_w * h / w
    doc = fitz.open()
    page = doc.new_page(width=page_w, height=ph)
    page.insert_image(fitz.Rect(0, 0, page_w, ph), filename=str(png))
    doc.save(OUT / f"{name}.pdf")
    pix = page.get_pixmap(dpi=600)
    pix.save(OUT / f"{name}.png")
    Image.open(OUT / f"{name}.png").convert("RGB").save(OUT / f"{name}.jpg", quality=92, dpi=(600, 600))
    doc.close()
    print(f"{name}: 180 x {ph/72*25.4:.0f} mm")


# ============================ Fig 2 (ganglia) ============================
def fig1():
    """A 六张 H&E + 神经节；B 每切片神经节数；C 阈值敏感性。"""
    from PIL import Image
    secs = figs.SEC_ORDER

    # 先按真实长宽比算每排需要的高度
    ratios = {}
    for sec in secs:
        d = figs.obs[figs.obs.batch == sec]
        sp = ROOT / "DATA" / sec / "binned_outputs" / "square_016um" / "spatial"
        sc = json.loads((sp / "scalefactors_json.json").read_text())["tissue_hires_scalef"]
        X = d.y.values * sc
        Y = d.x.values * sc
        x0, x1 = np.percentile(X, [0.3, 99.7])
        y0, y1 = np.percentile(Y, [0.3, 99.7])
        ratios[sec] = (y1 - y0) / (x1 - x0)
    r1 = max(ratios[x] for x in secs[:3])
    r2 = max(ratios[x] for x in secs[3:])

    fig_w = 7.09
    left, right = .05, .985
    wc = (right - left) * fig_w / 3 - .02          # 每列宽（英寸）
    hA = wc * (r1 + r2) + .28                      # A 块高 + 标签
    hBC = 1.30                                     # B/C 块高
    H = hA + hBC + .55
    fig = plt.figure(figsize=(fig_w, H))
    outer = fig.add_gridspec(2, 1, height_ratios=[hA, hBC], hspace=.22,
                             left=left, right=right, top=1 - .10 / H, bottom=.34 / H)
    gA = outer[0].subgridspec(2, 3, height_ratios=[r1, r2], wspace=.03, hspace=.03)
    axA = [fig.add_subplot(gA[r, c]) for r in range(2) for c in range(3)]
    gBC = outer[1].subgridspec(1, 2, width_ratios=[1, 1.05], wspace=.30)
    axB = fig.add_subplot(gBC[0, 0])
    axC = fig.add_subplot(gBC[0, 1])

    G = pd.read_csv(ROOT / "tables" / "ganglia.csv")
    for ax, sec in zip(axA, secs):
        d = figs.obs[figs.obs.batch == sec]
        sp = ROOT / "DATA" / sec / "binned_outputs" / "square_016um" / "spatial"
        sc = json.loads((sp / "scalefactors_json.json").read_text())["tissue_hires_scalef"]
        X = d.y.values * sc
        Y = d.x.values * sc
        x0, x1 = np.percentile(X, [0.3, 99.7])
        y0, y1 = np.percentile(Y, [0.3, 99.7])
        im = Image.open(sp / "tissue_hires_image.png").convert("RGB")
        box = (int(x0), int(y0), int(x1) + 1, int(y1) + 1)
        sub = np.asarray(im.crop(box))
        sub = np.clip((sub.astype(float) - 128) * 1.10 + 128, 0, 255).astype(np.uint8)
        ax.imshow(sub, extent=(box[0], box[2], box[3], box[1]),
                  interpolation="antialiased", zorder=0)
        pc = np.polyfit(d.array_col.values.astype(float), X, 1)
        pr = np.polyfit(d.array_row.values.astype(float), Y, 1)
        g = G[G.section == sec]
        for gg, filled in [(g[g.zone == "submucosa"], True), (g[g.zone != "submucosa"], False)]:
            gx = np.polyval(pc, gg.col_centroid.values)
            gy = np.polyval(pr, gg.row_centroid.values)
            ax.scatter(gx, gy, s=np.sqrt(gg.n_bins) * 3.4,
                       facecolor="#1A1A1A" if filled else "white",
                       edgecolor="none" if filled else "#1A1A1A",
                       linewidth=0 if filled else .55, zorder=5)
        ax.set_xlim(box[0], box[2]); ax.set_ylim(box[3], box[1])
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        num = secs.index(sec) + 1
        cond = figs.COND_SHORT[figs.section_condition(sec)]
        ax.text(.012, .988, f"{num} {cond}  {sec}\n{len(g)} ganglia", transform=ax.transAxes,
                fontsize=5.2, va="top", ha="left", zorder=6,
                bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="black", lw=.35))

    figs.p1c([axB]); clean(axB)
    axB.set_xticklabels(["1 UC", "2 UC", "3 UC", "4 ctrl", "5 ctrl", "6 ctrl"],
                        rotation=45, ha="right", fontsize=6.2)
    axB.set_title("318 ganglia (>=3 bins)", fontsize=8, loc="left", pad=4)

    th = pd.read_csv(ROOT / "tables" / "ganglia_threshold_sensitivity.csv")
    agg = th.groupby("threshold").n_ganglia.sum().sort_index()
    xs = np.arange(len(agg))
    axC.bar(xs, agg.values, color=[C_UC if t == 3 else "#BBBBBB" for t in agg.index],
            width=.76, edgecolor="none")
    for x, v in zip(xs, agg.values):
        axC.text(x, v + agg.max() * .02, f"{v}", ha="center", fontsize=6)
    axC.set_xticks(xs); axC.set_xticklabels(agg.index, fontsize=6.5)
    axC.set_xlabel("minimum bins per ganglion")
    axC.set_ylabel("ganglia (six sections)")
    ctrl = th[th.condition == "normal_colon"].groupby("threshold").median_dist_sub_um.median()
    axC.set_title("threshold sensitivity", fontsize=8, loc="left", pad=4)
    axC.text(.42, .86, f"control median distance\n{ctrl.min():.0f}–{ctrl.max():.0f} µm across thresholds",
             transform=axC.transAxes, fontsize=5.6, va="top",
             bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none", alpha=.85))
    for sp_ in ["top", "right"]:
        axC.spines[sp_].set_visible(False)

    # B/C 收窄：按“含 Y 轴文字”的紧致范围与 A 的 H&E 图左右边界对齐
    fig.canvas.draw()
    _rend = fig.canvas.get_renderer()
    _xL = axA[0].get_position().x0
    _xR = axA[2].get_position().x1
    _gap = .11
    _bbB = axB.get_tightbbox(_rend).transformed(fig.transFigure.inverted())
    _bbC = axC.get_tightbbox(_rend).transformed(fig.transFigure.inverted())
    _pB, _pC = axB.get_position(), axC.get_position()
    _ovB = _bbB.x0 - _pB.x0          # B 左侧外伸（负值）
    _ovC = _bbC.x1 - _pC.x1          # C 右侧外伸（正值）
    _total = _xR - _xL
    _wB = _total * .50
    _wC = _total * .33
    _leftB = _xL - _ovB
    _leftC = _xR - _ovC - _wC
    axB.set_position([_leftB, _pB.y0, _wB, _pB.height])
    axC.set_position([_leftC, _pC.y0, _wC, _pC.height])
    _xl = axA[0].get_position().x0 - .032
    fig.text(_xl, axA[0].get_position().y1 + .018, "A", fontsize=12, weight="bold", va="bottom")
    fig.text(_xl, axB.get_position().y1 + .018, "B", fontsize=12, weight="bold", va="bottom")
    fig.text(axC.get_position().x0 - .032, axC.get_position().y1 + .018, "C",
             fontsize=12, weight="bold", va="bottom")
    _yl = axA[5].get_position().y0 - .010
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc="#1A1A1A", mec="#1A1A1A", ms=4,
                                   label="submucosal ganglion"),
                        plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#1A1A1A", ms=4,
                                   label="myenteric ganglion")],
               fontsize=6.2, frameon=False, loc="upper left", ncol=2,
               bbox_to_anchor=(.055, _yl), handletextpad=.3, columnspacing=1.6)
    save(fig, "Fig2_ganglia")


# ============================ Fig 4 ============================
PD = ["SNCA", "LRRK2", "GBA", "PINK1", "PRKN", "TMEM175", "GCH1", "RAB29", "BST1", "CTSB",
      "IDUA", "ASAH1", "ATP13A2", "LRP10", "DGKQ", "MCCC1", "SAT1", "SREBF1", "TMEM230",
      "DNAJC13", "CHCHD2", "FBXO7"]


def fig4():
    fig = plt.figure(figsize=(7.09, 6.8))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.62, 1.0], hspace=.32,
                             left=.09, right=.985, top=.96, bottom=.09)
    g1 = outer[0].subgridspec(1, 2, width_ratios=[1.15, 1.95], wspace=.60)
    g2 = outer[1].subgridspec(1, 3, wspace=.72)
    axA = fig.add_subplot(g1[0, 0]); axB = fig.add_subplot(g1[0, 1])
    axC, axD, axE = [fig.add_subplot(g2[0, i]) for i in range(3)]

    # A 排序
    R = pd.read_csv(V4 / "表格_C1_面板ENS富集.csv", encoding="utf-8-sig").set_index("gene")
    d = R.reindex([g for g in PD if g in R.index]).sort_values("fold_median")
    axA.barh(range(len(d)), d.fold_median, color=[C_UC if g == "SNCA" else "#BBBBBB" for g in d.index],
             height=.72, edgecolor="none")
    axA.set_yticks(range(len(d)))
    axA.set_yticklabels([f"$\\it{{{g}}}$" for g in d.index], fontsize=6)
    axA.set_xlabel("ENS enrichment (fold)")
    axA.set_xlim(0, d.fold_median.max() * 1.12)
    axA.axvline(1, color="k", lw=.8, ls=":")
    for g in ["SNCA", "ATP13A2"]:
        x = d.loc[g, "fold_median"]
        axA.text(x + .25, list(d.index).index(g), f"{x:.1f}×", va="center", fontsize=6, weight="bold")
    axA.set_title("only SNCA is ENS-enriched", fontsize=8, loc="left", pad=4)
    for s in ["top", "right"]:
        axA.spines[s].set_visible(False)

    figs.p4a([axB]); clean(axB)
    SHORT = {"Activated Macrophages": "Activated macro", "Goblet Cells": "Goblet",
             "Lymphoid Follicles / TLS": "TLS", "Plasma Cells": "Plasma cell",
             "Mature Enterocytes": "Enterocyte", "Enteric Neurons": "ENS",
             "Crypt-associated Fibroblasts": "Crypt fibroblast",
             "Homeostatic Submucosal Stroma": "Submucosal stroma",
             "Smooth Muscle / Muscularis Propria 1": "SM 1",
             "Smooth Muscle / Muscularis Propria 2": "SM 2",
             "Smooth Muscle / Muscularis Propria 3": "SM 3",
             "Smooth Muscle / Muscularis Propria 4": "SM 4",
             "Acute Neutrophil Niche": "Neutrophil",
             "Perilymphatic Macrophages": "Peri-lymph macro",
             "Vascular Endothelium / Hyperemia Niche": "Vascular endo",
             "Lymphatic Endothelium": "Lymphatic endo",
             "Ulcer Bed Stroma": "Ulcer bed", "Adipose Tissue": "Adipose"}
    labs = [SHORT.get(t.get_text(), t.get_text()) for t in axB.get_yticklabels()]
    axB.set_yticklabels(labs, fontsize=6.2)
    letter(axB, "B", dx=-.06)

    # C 逐切片
    S = pd.read_csv(V4 / "表格_C1_面板ENS富集_逐切片.csv", encoding="utf-8-sig")
    S = S[S.gene == "SNCA"].copy()
    sc = {"X02406462-12", "X2213512-10", "X2328898-18"}
    S["condition"] = np.where(S.section.isin(sc), "UC", "normal_colon")
    S = S.sort_values(["condition", "section"])
    x = np.arange(len(S))
    axC.bar(x, S.det_ens, color=[C_UC if c == "UC" else C_NC for c in S.condition], width=.6)
    axC.set_xticks(x); axC.set_xticklabels([str(i + 1) for i in range(len(S))])
    axC.set_xlabel("section (1–3 UC, 4–6 ctrl)")
    axC.set_ylabel("SNCA+ ENS bins (%)")
    axC.set_ylim(0, S.det_ens.max() * 1.22)
    axC.set_title("SNCA in ENS bins", fontsize=8, loc="left", pad=4)
    for s in ["top", "right"]:
        axC.spines[s].set_visible(False)

    figs.p4c([axD]); clean(axD)
    axD.tick_params(axis="y", labelsize=6.2)
    axD.tick_params(axis="x", labelsize=6.2)
    axD.set_title("single-cell validation", fontsize=8, loc="left", pad=4)
    letter(axD, "D", dx=-.30)

    B = pd.read_csv(V4 / "表格_S17_人肌间丛bulk.csv", encoding="utf-8-sig").set_index("gene")
    genes = ["PRPH", "VIP", "PLP1", "SNCA", "CD74", "HLA-DRA", "LRRK2"]
    vals = [float(B.loc[g, "mean_cpm"]) for g in genes]
    axE.barh(range(len(genes)), vals,
             color=[C_ENS if g in ("SNCA", "CD74") else (C_UC if g == "LRRK2" else "#BBBBBB") for g in genes],
             height=.7, edgecolor="none")
    axE.set_yticks(range(len(genes)))
    axE.set_yticklabels([f"$\\it{{{g}}}$" for g in genes], fontsize=6)
    axE.set_xscale("log"); axE.set_xlim(5, 6000)
    axE.set_xticks([10, 30, 100, 300, 1000, 3000])
    axE.set_xticklabels(["10", "30", "100", "300", "1000", "3000"], fontsize=6)
    axE.minorticks_off()
    axE.set_xlabel("CPM (log)")
    for i, v in enumerate(vals):
        axE.text(v * 1.15, i, f"{v:.0f}", va="center", fontsize=5.8)
    axE.set_title("bulk myenteric plexus", fontsize=8, loc="left", pad=4)
    for s in ["top", "right"]:
        axE.spines[s].set_visible(False)

    letter(axA, "A", dx=-.28)
    letter(axC, "C", dx=-.22)
    letter(axE, "E", dx=-.20)
    save(fig, "Fig4_new")


# ============================ Fig 5 ============================
PD22 = ["SNCA", "LRRK2", "GBA", "PINK1", "PRKN", "TMEM175", "GCH1", "RAB29", "BST1",
        "CTSB", "SREBF1", "DNAJC13", "LRP10", "SAT1", "MCCC1", "TMEM230",
        "ASAH1", "CHCHD2", "FBXO7", "IDUA", "DGKQ", "ATP13A2"]


def _pd_delta():
    """每个 PD 基因：ENS 基线富集倍数 + UC−对照 检出差（百分点）。"""
    enr = pd.read_csv(V4 / "表格_C1_面板ENS富集.csv", encoding="utf-8-sig").set_index("gene")
    per = pd.read_csv(V4 / "表格_C1_面板ENS富集_逐切片.csv", encoding="utf-8-sig")
    uc = {"X02406462-12", "X2213512-10", "X2328898-18"}
    rows = []
    for g in PD22:
        d = per[per.gene == g]
        if d.empty or g not in enr.index:
            continue
        rows.append(dict(gene=g, fold=float(enr.loc[g, "fold_median"]),
                         delta=d[d.section.isin(uc)].det_ens.mean() - d[~d.section.isin(uc)].det_ens.mean()))
    return pd.DataFrame(rows)


def fig5():
    fig = plt.figure(figsize=(7.09, 7.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0], wspace=.40, hspace=.42,
                          left=.10, right=.985, top=.95, bottom=.10)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])

    figs.p5a([axA]); clean(axA)
    axA.set_title("PD genes in UC versus control", fontsize=8, loc="left", pad=4)

    figs.p5b([axC]); clean(axC)
    axC.set_title("gene-set-level test", fontsize=8, loc="left", pad=4)

    S = pd.read_csv(V4 / "表格_C1_面板ENS富集_逐切片.csv", encoding="utf-8-sig")
    S = S[S.gene == "SNCA"].copy()
    sc = {"X02406462-12", "X2213512-10", "X2328898-18"}
    cols = [C_UC if x in sc else C_NC for x in S.section]
    axB.scatter(S.det_rest, S.det_ens, c=cols, s=22, edgecolor="k", linewidth=.4, zorder=3)
    axB.set_xlim(0, 2.3); axB.set_ylim(0, S.det_ens.max() * 1.2)
    for f in (5, 10, 15):
        axB.plot([0, 2.3], [0, 2.3 * f], ls="--", lw=.7, color="#BBBBBB")
        if 2.2 * f <= axB.get_ylim()[1] * .95:
            axB.text(2.2, 2.2 * f, f"{f}×", fontsize=5.8, color="#777777", ha="right", va="bottom")
    axB.set_xlabel("SNCA+ other bins (%)")
    axB.set_ylabel("SNCA+ ENS bins (%)")
    axB.set_title("same enrichment in both groups", fontsize=8, loc="left", pad=4)
    axB.legend(handles=[plt.Line2D([], [], marker="o", ls="", mfc=C_UC, mec="k", ms=5, label="UC"),
                        plt.Line2D([], [], marker="o", ls="", mfc=C_NC, mec="k", ms=5, label="control")],
               fontsize=6, frameon=False, loc="lower right", handletextpad=.2)
    for sp in ["top", "right"]:
        axB.spines[sp].set_visible(False)

    D = _pd_delta()
    r, p = stats.spearmanr(D.fold, D.delta)
    axD.axhline(0, color="#999999", lw=.7, ls=":")
    axD.scatter(D.fold, D.delta, s=20, c="#BBBBBB", edgecolor="none", zorder=3)
    snca = D[D.gene == "SNCA"]
    axD.scatter(snca.fold, snca.delta, s=42, c=C_UC, edgecolor="none", zorder=4)
    axD.text(snca.fold.iloc[0] * .78, snca.delta.iloc[0] + .28, "SNCA", fontsize=6.2, color=C_UC, ha="right")
    for g in ["CHCHD2", "TMEM175"]:
        q = D[D.gene == g]
        if len(q):
            if q.delta.iloc[0] > 0:
                axD.text(q.fold.iloc[0] * 1.18, q.delta.iloc[0] - .12, g, fontsize=5.2, color="#666666", ha="left")
            else:
                axD.text(q.fold.iloc[0], q.delta.iloc[0] + .28, g, fontsize=5.2, color="#666666", ha="center")
    axD.set_xscale("log")
    axD.set_xlim(.55, 16)
    axD.set_xlabel("baseline ENS enrichment (fold)")
    axD.set_ylabel("$\\Delta$ detection (UC − control, pp)")
    axD.set_title("no link to baseline enrichment", fontsize=8, loc="left", pad=4)
    axD.text(.04, .95, f"Spearman r = {r:.2f}\nP = {p:.2f} (n = {len(D)})",
             transform=axD.transAxes, fontsize=6, va="top")
    for sp in ["top", "right"]:
        axD.spines[sp].set_visible(False)

    for _ax, _L in [(axA, "A"), (axB, "B"), (axC, "C"), (axD, "D")]:
        _p = _ax.get_position()
        fig.text(_p.x0 - .055, _p.y1 + .012, _L, fontsize=12, weight="bold", va="bottom")
    save(fig, "Fig5_new")


# ============================ Fig 6 ============================
def fig6():
    GROUPS = {"glial": ["Gfap", "Mpz", "Plp1", "S100b", "Sox10"],
              "neuronal": ["Vip", "Nos1", "Elavl4", "Uchl1", "Prph"],
              "ECM/axis": ["Col1a1", "Cd44"],
              "PD genes": ["Snca", "Lrrk2", "Gba", "Sat1", "Ctsb", "Pink1", "Lrp10", "Tmem175"],
              "reference": ["Actb", "Epcam", "Jchain"]}
    COLS = {"glial": C_ENS, "neuronal": C_NC, "ECM/axis": C_UC, "PD genes": "#CC79A7", "reference": "#999999"}
    fig = plt.figure(figsize=(7.09, 4.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.05], wspace=.62,
                          left=.10, right=.985, top=.90, bottom=.16)
    axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1])

    d = pd.read_csv(ROOT / "tables" / "mouse_dss_target_genes.csv", index_col=0).iloc[:, 0]
    order = [g for k in GROUPS for g in GROUPS[k] if g in d.index and not pd.isna(d[g])]
    d2 = d.reindex(order)
    axA.barh(range(len(d2)), d2.values,
             color=[COLS[[k for k, v in GROUPS.items() if g in v][0]] for g in d2.index], height=.7)
    axA.set_yticks(range(len(d2))); axA.set_yticklabels(d2.index, fontsize=6.5)
    axA.axvline(0, c="k", lw=1.0)
    axA.set_xlabel("log2FC (DSS D6 vs D0)")
    axA.set_title("mouse DSS colitis (GSE22307)", fontsize=8, loc="left", pad=4)
    axA.legend(handles=[plt.Line2D([], [], marker="s", ls="", color=c, label=k, ms=4) for k, c in COLS.items()],
               fontsize=6, frameon=False, loc="upper right", handletextpad=.3)
    for s in ["top", "right"]:
        axA.spines[s].set_visible(False)
    letter(axA, "A", dx=-.26)

    lr = pd.read_csv(ROOT / "tables" / "lr_stromal_to_ens.csv")
    lr["pair"] = lr.ligand + "→" + lr.receptor
    piv = (lr.pivot_table(index="pair", columns="source_class", values="delta", aggfunc="max").dropna() / 1e6)
    top = piv["stromal"].sort_values(ascending=False).head(8).iloc[::-1]
    y = np.arange(len(top))
    axB.barh(y - .2, top.values, height=.38, color="#8C6D31", label="stromal source")
    axB.barh(y + .2, piv.loc[top.index, "immune"].values, height=.38, color=C_UC, label="immune source")
    axB.set_yticks(y); axB.set_yticklabels(top.index, fontsize=6.5)
    axB.axvline(0, c="k", lw=1.0)
    axB.set_xlabel("Δ LR score (UC − control, ×10⁶)")
    axB.set_title("ECM → ENS: stromal versus immune", fontsize=8, loc="left", pad=4)
    axB.legend(fontsize=6, frameon=False, loc="lower right", handletextpad=.3)
    for s in ["top", "right"]:
        axB.spines[s].set_visible(False)
    save(fig, "Fig6_new")


fig1()
fig4()
fig5()
fig6()
