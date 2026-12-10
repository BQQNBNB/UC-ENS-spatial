# -*- coding: utf-8 -*-
"""27 · 生成补充表（R1-m3）：一个 xlsx，4 张表 + 列说明。

表 1 标志物富集（逐切片，ENS vs 其余 bin）
表 2 niche 比例（逐切片；含黏膜下专项）
表 3 空间统计（逐切片 × 免疫类别 × 半径 × 三种零模型）
表 4 配体受体（基质 vs 免疫来源，逐切片得分）

输出：v3/Supplementary_Tables.xlsx
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
TAB, WORK, OUT = ROOT / "tables", ROOT / "work", ROOT / "v3"
OUT.mkdir(exist_ok=True)

obs = pd.read_parquet(WORK / "obs_bins.parquet",
                      columns=["batch", "condition", "fine", "zone", "tg_Stromal"])
sec = obs.batch.to_numpy(); cond = obs.condition.to_numpy()
is_ens = (obs.fine == "Enteric Neurons").to_numpy()

# ---------------- 表 1：标志物富集（逐切片） ----------------
genes = (WORK / "panel_genes.txt").read_text(encoding="utf-8").split("\n")
EX = np.load(WORK / "panel_expr.npy", mmap_mode="r")
det = (np.asarray(EX) > 0)
rows = []
for j, g in enumerate(genes):
    col = det[:, j]
    for s in np.unique(sec):
        m = sec == s
        ens, non = m & is_ens, m & ~is_ens
        if ens.sum() < 10:
            continue
        r_ens = col[ens].mean() * 100
        r_non = col[non].mean() * 100
        rows.append(dict(gene=g, section=s, condition=cond[ens][0],
                         n_ENS=int(ens.sum()), pct_ENS=round(float(r_ens), 3),
                         n_nonENS=int(non.sum()), pct_nonENS=round(float(r_non), 4),
                         fold=round(float(r_ens / r_non), 2) if r_non > 0 else np.nan))
T1 = pd.DataFrame(rows)
# 追加"全切片合并"行，与正文报告的口径一致（正文的倍数是用合并值算的）
pool = []
for j, g in enumerate(genes):
    col = det[:, j]
    r_ens = col[is_ens].mean() * 100
    r_non = col[~is_ens].mean() * 100
    pool.append(dict(gene=g, section="all_pooled", condition="all",
                     n_ENS=int(is_ens.sum()), pct_ENS=round(float(r_ens), 3),
                     n_nonENS=int((~is_ens).sum()), pct_nonENS=round(float(r_non), 4),
                     fold=round(float(r_ens / r_non), 2) if r_non > 0 else np.nan))
T1 = pd.concat([T1, pd.DataFrame(pool)], ignore_index=True)

# ---------------- 表 2：niche 比例 ----------------
r2 = []
tot = obs.groupby("batch").size()
for (s, niche), n in obs.groupby(["batch", "fine"]).size().items():
    r2.append(dict(section=s, condition=cond[sec == s][0], niche=niche,
                   bins_in_section=int(n), pct_of_section=round(n / tot[s] * 100, 3)))
sub = obs[obs.zone == "submucosa"]
sub_tot = sub.groupby("batch").size()
for (s, niche), n in sub.groupby(["batch", "fine"]).size().items():
    r2 = [x for x in r2 if not (x["section"] == s and x["niche"] == niche)] if False else r2
    r2.append(dict(section=s, condition=cond[sec == s][0], niche=niche,
                   bins_in_section=int(n), pct_of_section=np.nan))
T2 = pd.DataFrame(r2)
# 拆成两张子表更清楚
T2a = T2[T2.pct_of_section.notna()].copy()
T2b = pd.DataFrame([dict(section=s, condition=cond[sec == s][0], niche=niche,
                         bins_in_submucosa=int(n),
                         pct_of_submucosa=round(n / sub_tot[s] * 100, 3))
                    for (s, niche), n in sub.groupby(["batch", "fine"]).size().items()])

# ---------------- 表 3：空间统计 ----------------
T3 = pd.read_csv(TAB / "segregation_masked.csv")
T3 = T3[["section", "condition", "immune_class", "null_model", "radius_um",
         "n_immune", "obs_frac", "null_mean", "null_sd", "z", "p_closer", "snap_frac"]].copy()
T3.columns = ["section", "condition", "immune_class", "null_model", "radius_um",
              "n_immune_bins", "observed_fraction", "null_mean", "null_sd", "z", "p_one_sided",
              "fraction_reassigned"]

# ---------------- 表 4：配体受体（逐切片） ----------------
d = np.load(TAB / "pseudobulk_niche_section.npz", allow_pickle=True)
PB, sections, niches, pgenes = (d["PB"].astype(np.float64), list(d["sections"]),
                                list(d["niches"]), list(d["genes"]))
g2i = {g: i for i, g in enumerate(pgenes)}
lib = PB.sum(1, keepdims=True); lib[lib == 0] = 1
cpm = PB / lib * 1e6
S_idx = {s: i for i, s in enumerate(sections)}
N_idx = {n: i for i, n in enumerate(niches)}
ENS = "Enteric Neurons"
STROMAL = ["Homeostatic Submucosal Stroma", "Crypt-associated Fibroblasts", "Ulcer Bed Stroma"]
IMMUNE = ["Activated Macrophages", "Acute Neutrophil Niche", "Lymphoid Follicles / TLS",
          "Perilymphatic Macrophages", "Plasma Cells"]
S_MINUS = ["X02406462-12", "X2213512-10", "X2328898-18"]

top = (pd.read_csv(TAB / "lr_stromal_to_ens.csv")
         .query("source_class == 'stromal'")
         .sort_values("mean_score", ascending=False).head(40)[["ligand", "receptor"]])
ens_rows = np.array([S_idx[s] * len(niches) + N_idx[ENS] for s in sections])
Rmat = cpm[ens_rows]
r4 = []
for src_label, srcs in [("stromal", STROMAL), ("immune", IMMUNE)]:
    counts = np.vstack([PB[[S_idx[s] * len(niches) + N_idx[x] for x in srcs if x in N_idx]].sum(0)
                        for s in sections])
    scpm = counts / np.maximum(counts.sum(1, keepdims=True), 1) * 1e6
    for _, pr in top.iterrows():
        li, ri = g2i[pr.ligand], g2i[pr.receptor]
        v = scpm[:, li] * Rmat[:, ri]
        for s, val in zip(sections, v):
            r4.append(dict(ligand=pr.ligand, receptor=pr.receptor, source=src_label,
                           section=s, condition=cond[sec == s][0], lr_score=float(val)))
T4 = pd.DataFrame(r4)

# ---------------- 写 5 个独立表格文件（无 README） ----------------
outdir = OUT / "supplementary"
outdir.mkdir(exist_ok=True)
files = [
    ("Supplementary_Table_S1_marker_enrichment.xlsx", {"S1": T1}),
    ("Supplementary_Table_S2_niche_pct_section.xlsx", {"S2": T2a}),
    ("Supplementary_Table_S3_niche_pct_submucosa.xlsx", {"S3": T2b}),
    ("Supplementary_Table_S4_spatial_statistics.xlsx", {"S4": T3}),
    ("Supplementary_Table_S5_ligand_receptor.xlsx", {"S5": T4}),
]
for name, sheets in files:
    with pd.ExcelWriter(outdir / name, engine="openpyxl") as xw:
        for sh, df in sheets.items():
            df.to_excel(xw, sheet_name=sh, index=False)

print(f"写出到 {outdir}")
for f in sorted(outdir.glob("*.xlsx")):
    print("  ", f.name, f"{f.stat().st_size/1024:.0f} KB")
print(f"  S1 {T1.shape}  S2 {T2a.shape}  S3 {T2b.shape}  S4 {T3.shape}  S5 {T4.shape}")
