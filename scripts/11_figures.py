"""11 · 主图（Fig 1–5）。输出 figures/FigN.pdf + FigN.png + FigN.jpg + FigN.pptx
+ figures/panels/NX.{pdf,png,jpg}。

每个面板写成 `pNx(axes)` 函数，主图与子图导出共用同一份代码（见 figexport.py）。
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figexport as fx

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"; TAB = ROOT / "tables"; FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "Arial", "axes.linewidth": 1.2,
                     "axes.titlelocation": "left", "axes.titlesize": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 1.2, "ytick.major.width": 1.2,
                     "xtick.major.size": 3, "ytick.major.size": 3,
                     "lines.linewidth": 1.6, "pdf.fonttype": 42, "ps.fonttype": 42})
UM_PER_UNIT = 0.5047          # obsm/spatial 的坐标单位（µm/单位）
C_UC, C_NC, C_ENS, C_LYM, C_MYE, C_GREY = "#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00", "#BBBBBB"

obs = pd.read_parquet(WORK / "obs_bins.parquet")
obs["is_ens"] = obs["fine"] == "Enteric Neurons"
LYM = ["Lymphoid Follicles / TLS", "Plasma Cells"]
MYE = ["Activated Macrophages", "Acute Neutrophil Niche", "Perilymphatic Macrophages"]

IMG_M = dict(left=.02, right=.98, top=.90, bottom=.02)   # 无轴标签的空间图
MAP_M = dict(left=.01, right=.99, top=.90, bottom=.01)   # 多张空间图的成排/成组面板


# ================================================================ 面板：Fig 1
# 6 张切片全部展示（原来每排只放 1 张代表切片，会被质疑"挑好看的"）
CTRL = ["X02425304-L2", "X02425307-L1", "X02425322-L3"]
UC = ["X02406462-12", "X2213512-10", "X2328898-18"]

# 全图统一的切片编号 1–6：1–3 = UC，4–6 = 对照。
# 之前 Fig2C/D 用"UC 先、对照后"，Fig2E/4B/5B 用字母序，同一个"3"指不同切片，
# 读者无法跨面板对应；现在所有面板都用这一份顺序。
SEC_ORDER = UC + CTRL
COND_SHORT = {"UC": "UC", "normal_colon": "ctrl"}


def section_condition(section):
    return obs.loc[obs.batch == section, "condition"].iloc[0]


def _p1_scatter(ax, section, letter=None, legend=False):
    d = obs[obs.batch == section]
    ax.scatter(d.x / 1000, d.y / 1000, s=.08, c=C_GREY, lw=0, rasterized=True)
    for zone, lab, col, mk in [("submucosa", "submucosa", "#009E73", "o"),
                               ("muscularis_propria", "muscularis propria", "#0072B2", "s")]:
        m = d.is_ens & (d.zone == zone)
        if m.sum():
            ax.scatter(d.x[m] / 1000, d.y[m] / 1000, s=1.2, c=col, marker=mk, lw=0, label=lab)
    ax.set_title(section, fontsize=8.5, x=0.06)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    if legend:
        ax.legend(fontsize=8, markerscale=4, frameon=False, loc="lower right")
    for sp in ax.spines.values():
        sp.set_visible(False)
    if letter:
        ax.text(-.04, 1.05, letter, transform=ax.transAxes, fontsize=13, weight="bold", va="bottom")


def p1a(axes):
    for i, s in enumerate(CTRL):
        _p1_scatter(axes[i], s, letter="A" if i == 0 else None, legend=(i == 0))


def p1b(axes):
    for i, s in enumerate(UC):
        _p1_scatter(axes[i], s, letter="B" if i == 0 else None)


def p1c(axes):
    ax = axes[0]
    g = pd.read_csv(TAB / "ganglia.csv")
    per = g.groupby(["condition", "section"]).agg(n=("ganglion", "size"), med=("n_bins", "median")).reset_index()
    x = np.arange(len(per))
    cols = [C_UC if c == "UC" else C_NC for c in per.condition]
    ax.bar(x, per.n, color=cols, width=.6)
    for xi, r in enumerate(per.itertuples()):
        ax.text(xi, r.n + 1.5, f"{r.n}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(list(per.section), rotation=60, fontsize=8, ha="right")
    ax.set_ylabel("ganglia per section"); ax.set_ylim(0, per.n.max() * 1.2)
    ax.text(-.25, 1.06, "C", transform=ax.transAxes, fontsize=13, weight="bold")
    ax.set_title("318 ganglia (≥3 bins)", fontsize=9)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)


# ================================================================ 面板：Fig 2
def _p2_extents(pct=(0.2, 99.8), min_frac=.02):
    """每张切片的组织外接框：先丢掉游离小碎片（<最大连通块的 2%），再百分位裁剪 + 2% 边距。"""
    from scipy import ndimage
    secs = SEC_ORDER
    ext = {}
    for s_ in secs:
        d = obs[obs.batch == s_]
        r = d.array_row.values.astype(int)
        c = d.array_col.values.astype(int)
        grid = np.zeros((r.max() + 1, c.max() + 1), bool)
        grid[r, c] = True
        lab, n = ndimage.label(grid, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
        sizes = np.bincount(lab.ravel())[1:]
        keep_lab = np.flatnonzero(sizes >= sizes.max() * min_frac) + 1
        keep = np.isin(lab[r, c], keep_lab)
        x = d.x.values[keep] * UM_PER_UNIT / 1000
        y = d.y.values[keep] * UM_PER_UNIT / 1000
        x0, x1 = np.percentile(x, pct)
        y0, y1 = np.percentile(y, pct)
        px, py = (x1 - x0) * .02, (y1 - y0) * .02
        ext[s_] = (x0 - px, x1 + px, y0 - py, y1 + py)
    ratios = [(ext[s_][1] - ext[s_][0]) / (ext[s_][3] - ext[s_][2]) for s_ in secs]
    return secs, ext, ratios


def _p2_scatter(ax, section, ext, letter=None, legend=False):
    d = obs[obs.batch == section]
    x = d.x.values * UM_PER_UNIT / 1000
    y = d.y.values * UM_PER_UNIT / 1000
    # 按 16 µm bin 的屏幕尺寸放大方块，填满 bin 之间的缝（否则出现白色网格线）
    x0, x1, y0, y1 = ext
    try:
        _w_in = ax.get_position().width * ax.figure.get_figwidth()
        _pitch_pt = .016 / (x1 - x0) * _w_in * 72
    except Exception:
        _pitch_pt = 1.0
    s_bin = max(_pitch_pt ** 2 * 1.35, .06)
    ax.scatter(x, y, s=s_bin, c=C_GREY, lw=0, edgecolors="none", antialiased=False, rasterized=True)
    m = d.is_ens.to_numpy()
    ax.scatter(x[m], y[m], s=s_bin * 1.15, c=C_ENS, lw=0, edgecolors="none", antialiased=False)
    m = d.fine.isin(LYM).to_numpy()
    ax.scatter(x[m], y[m], s=s_bin * 1.15, c=C_LYM, lw=0, edgecolors="none", antialiased=False)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_box_aspect((y1 - y0) / (x1 - x0))
    _num = SEC_ORDER.index(section) + 1
    _lab = f"{_num} {COND_SHORT[section_condition(section)]}  {section}"
    ax.text(.02, .985, _lab, transform=ax.transAxes, fontsize=5.2, va="top", ha="left",
            zorder=6,
            bbox=dict(boxstyle="square,pad=0.18", fc="white", ec="black", lw=.35))
    for sp in ax.spines.values():
        sp.set_visible(False)
    if letter:
        ax.text(-.03, 1.02, letter, transform=ax.transAxes, fontsize=12, weight="bold",
                va="bottom", ha="right")
    if legend:
        ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=C_ENS, ms=4, label="ENS"),
                           plt.Line2D([], [], marker="o", ls="", color=C_LYM, ms=4, label="lymphoid")],
                  fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(.0, -.04),
                  ncol=2, handletextpad=.2, columnspacing=1.4)


def p2a(axes):
    """6 张切片：按组织外接框裁切，列宽按各图长宽比分配，等间距、无白块。"""
    secs, ext, _ = _p2_extents()
    for i, s_ in enumerate(secs):
        _p2_scatter(axes[i], s_, ext[s_], letter="A" if i == 0 else None, legend=(i == 0))


def p2b(axes):
    """淋巴–ENS 邻近 z：整片零模型（实心/实线）vs 分区匹配零模型（空心/虚线）。"""
    ax = axes[0]
    seg = pd.read_csv(TAB / "segregation_masked.csv")
    sub = seg[(seg.immune_class == "lymphoid") & seg.radius_um.notna()
              & seg.null_model.isin(["torus_whole", "torus_zone"])]

    series = [("torus_whole", "normal_colon", C_NC, "o", "-"),
              ("torus_whole", "UC", C_UC, "s", "-"),
              ("torus_zone", "normal_colon", C_NC, "o", "--"),
              ("torus_zone", "UC", C_UC, "s", "--")]
    for k, (model, cond, col, mk, ls) in enumerate(series):
        d2 = sub[(sub.null_model == model) & (sub.condition == cond)]
        g = d2.groupby("radius_um").z
        med, lo, hi = g.median(), g.min(), g.max()
        x = np.asarray(med.index, float) + (k - 1.5) * 5.0
        ax.errorbar(x, med.values,
                    yerr=[med.values - lo.values, hi.values - med.values],
                    fmt=mk, ms=5.5, color=col,
                    mfc=col if model == "torus_whole" else "white",
                    mec="k" if model == "torus_whole" else col, mew=1.0,
                    elinewidth=1.1, capsize=2.5, ls=ls, lw=1.2, zorder=3)
    ax.axhline(0, c="k", lw=1.0, ls=":")
    ax.set_xlabel("radius (µm)", fontsize=8)
    ax.set_ylabel("z (lymphoid–ENS)", fontsize=8)
    ax.set_title("lymphoid–ENS separation", fontsize=8.5, loc="left", pad=5)
    ax.set_xticks([40, 80, 160]); ax.set_xlim(18, 182); ax.set_ylim(-5.0, 2.6)
    ax.set_yticks([-4, -2, 0, 2])
    ax.tick_params(labelsize=7.5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(handles=[
        plt.Line2D([], [], marker="o", ls="-", color=C_NC, mfc=C_NC, mec="k", ms=4.5, lw=1.0,
                   label="control, whole section"),
        plt.Line2D([], [], marker="s", ls="-", color=C_UC, mfc=C_UC, mec="k", ms=4.5, lw=1.0,
                   label="UC, whole section"),
        plt.Line2D([], [], marker="o", ls="--", color=C_NC, mfc="white", mec=C_NC, ms=4.5, lw=1.0,
                   label="control, zone-matched"),
        plt.Line2D([], [], marker="s", ls="--", color=C_UC, mfc="white", mec=C_UC, ms=4.5, lw=1.0,
                   label="UC, zone-matched"),
    ], fontsize=6.2, frameon=False, loc="upper center", ncol=2,
        bbox_to_anchor=(.5, -.24), handlelength=1.5, labelspacing=.25,
        columnspacing=.9, borderaxespad=0)
    ax.text(-.22, 1.02, "C", transform=ax.transAxes, fontsize=12, weight="bold", va="bottom")


def p2c(axes):
    ax = axes[0]
    seg = pd.read_csv(TAB / "segregation_masked.csv")
    piv = seg[(seg.null_model == "torus_whole") & (seg.radius_um == 80)].pivot_table(
        index="section", columns="immune_class", values="z")
    cond_of = obs.drop_duplicates("batch").set_index("batch")["condition"]
    piv = piv.loc[SEC_ORDER]
    x = np.arange(len(piv))
    w = .26
    for k, (cls, col, lab) in enumerate([("myeloid", C_MYE, "myeloid"), ("lymphoid", C_LYM, "lymphoid"),
                                         ("all_immune", C_GREY, "all immune")]):
        ax.bar(x + (k - 1) * w, piv[cls], w, color=col, label=lab, edgecolor="k", lw=.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i+1} {COND_SHORT[cond_of[s]]}" for i, s in enumerate(piv.index)], fontsize=7.5)
    ax.axhline(0, c="k", lw=1.0)
    ax.set_ylabel("z vs masked null (80 µm)", fontsize=8)
    ax.set_ylim(-4.6, 3.4)
    ax.tick_params(labelsize=7.5)
    ax.set_title("per-section z scores", fontsize=8.5, loc="left", pad=5)
    ax.legend(fontsize=7, frameon=False, ncol=1, loc="lower left", handletextpad=.3, handlelength=1.2)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.text(-.22, 1.02, "D", transform=ax.transAxes, fontsize=12, weight="bold", va="bottom")


def p2d(axes):
    ax = axes[0]
    zr = []
    for s_ in SEC_ORDER:
        dz = obs[(obs.batch == s_) & (obs.zone == "submucosa")]
        zr.append(dict(section=s_, condition=section_condition(s_),
                       lym=float(dz.fine.isin(LYM).mean() * 100)))
    zr = pd.DataFrame(zr)
    x = np.arange(len(zr))
    ax.bar(x, zr.lym, .6, color=[C_UC if c == "UC" else C_NC for c in zr.condition])
    for xi, v in enumerate(zr.lym):
        ax.text(xi, v + .25, f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i+1}\n{COND_SHORT[c]}" for i, c in enumerate(zr.condition)], fontsize=7.5)
    ax.set_ylabel("lymphoid bins (%)", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.set_ylim(0, zr.lym.max() * 1.18)
    ax.set_title("lymphoid density in submucosa", fontsize=8.5, loc="left", pad=5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.text(-.22, 1.02, "E", transform=ax.transAxes, fontsize=12, weight="bold", va="bottom")


def p2e(axes):
    ax = axes[0]
    gd = pd.read_csv(TAB / "ganglia_to_lymphoid_distance_um.csv")
    sub = gd[gd.zone == "submucosa"]
    for i, s_ in enumerate(SEC_ORDER):
        d = sub[sub.section == s_]
        col = C_UC if d.condition.iloc[0] == "UC" else C_NC
        ax.scatter(np.full(len(d), i) + np.random.default_rng(i).uniform(-.12, .12, len(d)),
                   d.dist_um, s=6, c=col, alpha=.55, lw=0)
        ax.hlines(d.dist_um.median(), i - .3, i + .3, color="k", lw=1.2)
    ax.set_xticks(range(len(SEC_ORDER)))
    labs = [f"{i+1} " + COND_SHORT[section_condition(s_)] for i, s_ in enumerate(SEC_ORDER)]
    ax.set_xticklabels(labs, fontsize=7.5)
    ax.set_ylabel("distance (µm)", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.set_ylim(0, sub.dist_um.max() * 1.06)
    ax.set_title("ganglion → lymphoid distance", fontsize=8.5, loc="left", pad=5)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.text(-.20, 1.02, "F", transform=ax.transAxes, fontsize=12, weight="bold", va="bottom")


# ================================================================ 面板：Fig 3
def p3a(axes):
    ax = axes[0]
    st = pd.read_csv(TAB / "ens_state_depth_std.csv")
    piv = st.pivot_table(index="gene", columns=["condition", "section"], values="depth_std_det")
    cols = [(section_condition(s), s) for s in SEC_ORDER]
    piv = piv.reindex(columns=pd.MultiIndex.from_tuples(cols))
    genes = sorted(piv.index, key=lambda g: -piv.loc[g, cols].mean())
    M = piv.loc[genes]
    im = ax.imshow(M.values * 100, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(genes))); ax.set_yticklabels(genes, fontsize=8)
    # 原来用截断 ID（"462-12"）且只有 5 pt：既不可读，也和 Fig1/2 的切片编号对不上。
    # 改成统一编号 1–6（1–3 UC，4–6 对照），并按组上色。
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([str(i + 1) for i in range(len(cols))], fontsize=8)
    for tick, (cond, _) in zip(ax.get_xticklabels(), cols):
        tick.set_color(C_UC if cond == "UC" else C_NC)
    ax.set_xlabel("section (1–3 UC, 4–6 control)", fontsize=8)
    ax.set_title("detection in ENS bins (%, depth-standardised)", fontsize=9)
    ax.text(-.06, 1.07, "A", transform=ax.transAxes, fontsize=13, weight="bold", va="bottom")
    plt.colorbar(im, ax=ax, shrink=.8, label="%")


def p3b(axes):
    ax = axes[0]
    st = pd.read_csv(TAB / "ens_state_depth_std.csv")
    piv = st.pivot_table(index="gene", columns=["condition", "section"], values="depth_std_det")
    genes = sorted(piv.index, key=lambda g: -(piv.loc[g, ("normal_colon",)].mean() if ("normal_colon",) in piv.columns.get_level_values(0) else 0))
    M = piv.loc[genes]
    uc_cols = [c for c in piv.columns if c[0] == "UC"]; nc_cols = [c for c in piv.columns if c[0] == "normal_colon"]
    res = []
    for g in genes:
        uc = M.loc[g, uc_cols].values.astype(float); nc = M.loc[g, nc_cols].values.astype(float)
        res.append((g, uc.mean() - nc.mean()))
    res.sort(key=lambda t: t[1])
    ax.barh([t[0] for t in res], [t[1] * 100 for t in res],
            color=[C_UC if t[1] > 0 else C_NC for t in res], height=.7)
    ax.axvline(0, c="k", lw=1.2)
    ax.set_xlabel("Δ detection (UC − control, pp)"); ax.tick_params(labelsize=8)
    ax.set_title("ENS state mostly preserved", fontsize=9, x=0.06)
    ax.text(-.06, 1.07, "B", transform=ax.transAxes, fontsize=13, weight="bold", va="bottom")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)


# ================================================================ 面板：Fig 4
# 全部 22 个 PD 风险基因（旧版只画了 10 个，图注和正文却写"22 个"）
PDG = ["SNCA", "LRRK2", "CTSB", "SAT1", "GBA", "LRP10", "PINK1", "CHCHD2", "DNAJC13", "MCCC1",
       "TMEM175", "ASAH1", "TMEM230", "IDUA", "PRKN", "ATP13A2", "GCH1", "RAB29", "BST1",
       "DGKQ", "SREBF1", "FBXO7"]


def p4a(axes):
    ax = axes[0]
    niche_tab = pd.read_csv(TAB / "pd_panel_by_niche.csv")
    P = niche_tab[niche_tab.gene.isin(PDG)].pivot(index="niche", columns="gene", values="detection")
    P = P[sorted(PDG, key=lambda g: -P[g].max())]          # 检出最高的基因放左边
    P = P.loc[P.mean(1).sort_values(ascending=False).index]
    im = ax.imshow(P.values, aspect="auto", cmap="magma_r",
                   norm=LogNorm(vmin=.4, vmax=90))         # 0.2%–80% 跨两个数量级，用对数色标
    ax.set_xticks(range(P.shape[1]))
    ax.set_xticklabels(P.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(P))); ax.set_yticklabels(P.index, fontsize=8)
    cb = plt.colorbar(im, ax=ax, shrink=.85, label="detection (%, log scale)")
    cb.set_ticks([1, 2, 5, 10, 20, 40, 80])
    cb.ax.set_yticklabels(["1", "2", "5", "10", "20", "40", "80"])
    cb.minorticks_off()
    ax.set_title("PD risk genes across 18 niches (n = 615,274 bins)", fontsize=9)
    ax.text(-.06, 1.06, "A", transform=ax.transAxes, fontsize=13, weight="bold")


def p4b(axes):
    ax = axes[0]
    sn = pd.read_csv(TAB / "snca_ens_details.csv").set_index("section").loc[SEC_ORDER].reset_index()
    x = np.arange(len(sn))
    ax.bar(x - .2, sn.ens_snca, .4, color=C_ENS, label="ENS bins")
    ax.bar(x + .2, sn.nonens_snca, .4, color=C_GREY, label="all other bins")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i+1}\n{COND_SHORT[c]}" for i, c in enumerate(sn.condition)], fontsize=8)
    ax.set_ylabel("SNCA detection (%)"); ax.legend(fontsize=8, frameon=False)
    ax.set_title("SNCA is an ENS gene (6.4–15.8×)", fontsize=9)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.text(-.2, 1.06, "B", transform=ax.transAxes, fontsize=13, weight="bold")


def p4c(axes):
    ax = axes[0]
    sc = pd.read_csv(TAB / "scrna_pd_gene_by_celltype.csv")
    sel = sc[sc.gene.isin(["SNCA", "LRRK2", "CTSB", "SAT1"])]
    piv = sel.pivot(index="cell_group", columns="gene", values="pct_expressing")
    piv = piv.loc[piv.mean(1).sort_values(ascending=False).index]
    im = ax.imshow(piv.values, aspect="auto", cmap="magma_r", vmax=60)
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if v >= 5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white")
    ax.set_title("validation in single cells (GSE214695)", fontsize=9)
    ax.text(-.35, 1.06, "C", transform=ax.transAxes, fontsize=13, weight="bold")


# ================================================================ 面板：Fig 5
# 旧版 Fig5 的两个面板与图注/正文完全对不上（图注写的是"逐基因检出 + 基因集检验"，
# 实际画的是配受体条形图 + 总量对照；而且配受体面板与 Fig6B 重复）。这里按正文
# §3.5 的口径重画：A = 22 个 PD 基因逐切片深度标准化检出，B = 基因集置换零分布。
def p5a(axes):
    ax = axes[0]
    d = pd.read_csv(TAB / "pd_panel_depth_std.csv")
    piv = d.pivot(index="gene", columns="section",
                  values="depth_std_detection").reindex(columns=SEC_ORDER)
    uc = [s for s in SEC_ORDER if section_condition(s) == "UC"]
    nc = [s for s in SEC_ORDER if section_condition(s) != "UC"]
    delta = piv[uc].median(axis=1) - piv[nc].median(axis=1)
    genes = list(delta.sort_values().index)       # 下降最多的排在上面
    P = piv.loc[genes] * 100
    n = len(genes)
    for i, g in enumerate(genes):
        yy = n - 1 - i
        ax.hlines(yy, P.loc[g].min(), P.loc[g].max(), color="#BBBBBB", lw=.8, zorder=1)
        ax.scatter(P.loc[g, uc], np.full(len(uc), yy + .17), s=14, c=C_UC, lw=0, zorder=3)
        ax.scatter(P.loc[g, nc], np.full(len(nc), yy - .17), s=14, c=C_NC, lw=0, zorder=3)
    ax.set_yticks(range(n)); ax.set_yticklabels(genes[::-1], fontsize=8)
    ax.set_ylim(-.8, n - .2)
    ax.set_xlim(0, float(P.values.max()) * 1.06)
    ax.set_xlabel("depth-standardised detection (%)")
    ax.set_title("PD genes in UC versus control, per section", fontsize=9, x=0.06)
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=C_UC, ms=4, label="UC"),
                       plt.Line2D([], [], marker="o", ls="", color=C_NC, ms=4, label="control")],
              fontsize=8, frameon=False, loc="upper right",
              handletextpad=.3, borderaxespad=.2)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.text(-.20, 1.05, "A", transform=ax.transAxes, fontsize=13, weight="bold")


def p5b(axes):
    ax = axes[0]
    perm = np.load(TAB / "geneset_null_all_tissue.npy") * 100
    s = pd.read_csv(TAB / "geneset_null_all_tissue_summary.csv").iloc[0]
    obs = s.pd_mean_delta * 100
    ax.hist(perm, bins=40, color=C_GREY, edgecolor="white", lw=.4)
    ax.axvline(obs, color=C_UC, lw=2)
    ymax = ax.get_ylim()[1]
    ax.annotate("PD gene set", xy=(obs, ymax * .55), xytext=(obs + .35, ymax * .80),
                fontsize=8, color=C_UC, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=C_UC, lw=.8))
    ax.text(.02, .97, f"P = {s.p_perm:.2f}  (2,000 permutations)", transform=ax.transAxes,
            fontsize=8, va="top", ha="left")
    ax.set_xlabel("mean Δ detection of random 22-gene sets (pp)")
    ax.set_ylabel("permutations")
    ax.set_title("gene-set-level test", fontsize=9, x=0.06)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.text(-.24, 1.05, "B", transform=ax.transAxes, fontsize=13, weight="bold")


# ================================================================ 拼图
def fig1():
    # 两排各 3 张：上排对照、下排 UC；第三排神经节计数。
    # 不用 tight_layout：它和 aspect="equal" 的方格图配合不好，会留下大片空隙
    # （实测浪费 52mm），显式给边距能把空间全用上。
    fig = plt.figure(figsize=(7.09, 6.9))
    # left / bottom 加大：原来面板 C 的 y 轴标题被左边界切、45° 刻度标签被底边切
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, .78],
                          left=.088, right=.985, top=.95, bottom=.155,
                          wspace=.18, hspace=.22)
    axA = [fig.add_subplot(gs[0, i]) for i in range(3)]
    axB = [fig.add_subplot(gs[1, i]) for i in range(3)]
    axC = fig.add_subplot(gs[2, :])
    p1a(axA); p1b(axB); p1c([axC])
    plt.savefig(FIG / "Fig1.pdf"); plt.savefig(FIG / "Fig1.png", dpi=600)
    sh = fx.Sheet("1", (7.09, 6.9))
    sh.add("1A", axA, p1a, layout=(1, 3), margins=MAP_M)
    sh.add("1B", axB, p1b, layout=(1, 3), margins=MAP_M)
    sh.add("1C", axC, p1c, margins=fx.DEFAULT_MARGINS | dict(left=.24, bottom=.30))
    sh.export(fig, FIG); plt.close(fig)
    print("Fig1 done")


def fig2():
    """A = 6 张切片（2×3）；B/C 一行、D/E 一行。两层 gridspec：外层控 A 与下块间距，内层控 B/C↔D/E 间距。"""
    H = 9.42           # 239 mm，Frontiers 单页上限 240 mm 之内
    fig = plt.figure(figsize=(7.09, H))
    _secs2, _ext2, _ratios2 = _p2_extents()
    # A 行高度按“可用宽度 / Σ长宽比”精确算出，避免上下留白
    _w_avail = (0.985 - .09) * 7.09
    _h_avail = (0.975 - .062) * H
    _hA = _w_avail / sum(_ratios2) + .34          # +.34 in 给图例
    outer = fig.add_gridspec(2, 1, height_ratios=[_hA, max(_h_avail - _hA - .18, 1.0)],
                             left=.09, right=.985, top=.975, bottom=.062,
                             hspace=.10)                    # ← A ↔ B/C（缩小留白）
    ga = outer[0].subgridspec(1, 6, wspace=.004, width_ratios=_ratios2)
    axA = [fig.add_subplot(ga[0, i]) for i in range(6)]

    gb = outer[1].subgridspec(2, 3, height_ratios=[1.16, 0.84], hspace=.72, wspace=.26,
                              width_ratios=[1.25, 0.875, 0.875])
    axB = fig.add_subplot(gb[0, 0])
    axC = fig.add_subplot(gb[0, 1:])
    axD = fig.add_subplot(gb[1, 0])
    axE = fig.add_subplot(gb[1, 1:])

    p2a(axA); p2b([axB]); p2c([axC]); p2d([axD]); p2e([axE])
    plt.savefig(FIG / "Fig2.pdf"); plt.savefig(FIG / "Fig2.png", dpi=600)
    sh = fx.Sheet("2", (7.09, H))
    sh.add("2A", axA, p2a, layout=(1, 6), wratios=_ratios2,
           margins=dict(left=.002, right=.998, top=.995, bottom=.02))
    sh.add("2B", axB, p2b)
    sh.add("2C", axC, p2c, margins=fx.DEFAULT_MARGINS | dict(left=.15))
    sh.add("2D", axD, p2d, margins=fx.DEFAULT_MARGINS | dict(left=.26))
    sh.add("2E", axE, p2e, margins=fx.DEFAULT_MARGINS | dict(bottom=.22))
    sh.export(fig, FIG); plt.close(fig)
    print("Fig2 done")


def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 4.4))
    p3a([axes[0]]); p3b([axes[1]])
    plt.tight_layout(); plt.savefig(FIG / "Fig3.pdf"); plt.savefig(FIG / "Fig3.png", dpi=600)
    sh = fx.Sheet("3", (7.09, 4.4))
    sh.add("3A", axes[0], p3a, margins=fx.DEFAULT_MARGINS | dict(left=.26, right=.78, top=.90))
    sh.add("3B", axes[1], p3b, margins=fx.DEFAULT_MARGINS | dict(left=.30, top=.90))
    sh.export(fig, FIG); plt.close(fig)
    print("Fig3 done")


def fig4():
    fig = plt.figure(figsize=(7.09, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1])
    axA = fig.add_subplot(gs[0, :])
    axB = fig.add_subplot(gs[1, 0])
    axC = fig.add_subplot(gs[1, 1])
    p4a([axA]); p4b([axB]); p4c([axC])
    plt.tight_layout(); plt.savefig(FIG / "Fig4.pdf"); plt.savefig(FIG / "Fig4.png", dpi=600)
    sh = fx.Sheet("4", (7.09, 7.2))
    sh.add("4A", axA, p4a, margins=fx.DEFAULT_MARGINS | dict(left=.34, right=.86, top=.90, bottom=.12))
    sh.add("4B", axB, p4b, margins=fx.DEFAULT_MARGINS | dict(left=.24, bottom=.24))
    sh.add("4C", axC, p4c, margins=fx.DEFAULT_MARGINS | dict(left=.34, bottom=.24))
    sh.export(fig, FIG); plt.close(fig)
    print("Fig4 done")


def fig5():
    # A 是 22 行 × 6 切片的点图（需要纵向空间），B 是零分布直方图
    fig = plt.figure(figsize=(7.09, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1],
                          left=.115, right=.975, top=.885, bottom=.13, wspace=.30)
    axA = fig.add_subplot(gs[0, 0]); axB = fig.add_subplot(gs[0, 1])
    p5a([axA]); p5b([axB])
    plt.savefig(FIG / "Fig5.pdf"); plt.savefig(FIG / "Fig5.png", dpi=600)
    sh = fx.Sheet("5", (7.09, 4.9))
    sh.add("5A", axA, p5a, margins=fx.DEFAULT_MARGINS | dict(left=.26, right=.95, top=.90, bottom=.12))
    sh.add("5B", axB, p5b, margins=fx.DEFAULT_MARGINS | dict(left=.16, top=.90, bottom=.18))
    sh.export(fig, FIG); plt.close(fig)
    print("Fig5 done")


import sys as _sys
_only = set(_sys.argv[1:])
for k, fn in [("1", fig1), ("2", fig2), ("3", fig3), ("4", fig4), ("5", fig5)]:
    if _only and k not in _only:
        continue
    fn()
print("全部图完成")