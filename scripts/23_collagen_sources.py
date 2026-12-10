# -*- coding: utf-8 -*-
"""23 · 胶原配体的细胞来源（R1-5）。

审稿人质疑：COL1A1/COL1A2/COL3A1 主要来自黏膜下成纤维细胞，把它们算作"免疫 niche 发出的信号"
可能是转录本溢出或混合 bin。

两部分
  A. 单细胞（GSE214695）：把"基质/内皮"拆开，分别算 COL1A1/COL1A2/COL3A1（及 DCN、PECAM1、EPCAM 对照）
     在各细胞类型的检出率与 pseudobulk CPM。
  B. 空间（Visium HD）：在四个"免疫 niche"里看 Tangram 基质比例（tg_Stromal）与 COL1A1 检出的关系，
     判断胶原信号是否可由混合 bin 解释。

输出：tables/collagen_cell_source_scrna.csv, tables/collagen_niche_stroma.csv
"""
from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import sparse
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
TAB, WORK = ROOT / "tables", ROOT / "work"
SC = ROOT / "reference_data" / "GSE214695" / "integrated.h5ad"

GENES = ["COL1A1", "COL1A2", "COL3A1", "COL5A1", "DCN", "PECAM1", "EPCAM",
         "COL4A1", "VWF", "ACTA2", "PDGFRB"]
GROUPS = {
    "Fibroblast": ["Fibroblasts Ribhi", "Myofibroblasts", "S1", "S2a", "S2b", "S3"],
    "Pericyte": ["Pericytes"],
    "Endothelium": ["Endothelium", "Lymphatic endothelium"],
    "Macrophage/Mono": ["M0", "M0_Ribhi", "M1 ACOD1", "M1 CXCL5", "M2", "M2.2",
                        "IDA macrophage", "Inflammatory monocytes", "Cycling myeloid"],
    "Neutrophil": ["Neutrophil 1", "Neutrophil 2", "Neutrophil 3"],
    "B/Plasma": ["B cell", "Memory B cell", "Naïve B cell", "GC B cell",
                 "PC IgA 1", "PC IgA 2", "PC IgG 1", "Plasmablast IgG"],
    "T/NK": ["CD4 ANXA1", "CD4 naïve", "CD8 CTL", "CD8 CTL TRM", "CD8 FGFBP2", "Tregs", "NK",
             "MAIT", "gd IEL", "ThF", "DN EOMES", "DN TNF"],
    "Epithelium": ["Colonocyte 1", "Colonocyte 2", "Goblet", "Mature goblet", "BEST4 OTOP2",
                   "Tuft cells", "Paneth-like", "Secretory progenitor"],
    "Glia": ["Glia"],
    "Mast": ["Mast 1", "Mast 2", "Mast Ribhi"],
}

# ---------------- A. 单细胞 ----------------
f = h5py.File(SC, "r")
genes = np.array([g.decode() if isinstance(g, bytes) else str(g) for g in f["var/_index"][:]])
g2i = {g: i for i, g in enumerate(genes)}
ct = np.array([c.decode() for c in f["obs"]["cell_type_author"]["categories"][:]])[
    f["obs"]["cell_type_author"]["codes"][:]]
C = f["layers/counts"]
M = sparse.csr_matrix((C["data"][:], C["indices"][:], C["indptr"][:]), shape=(len(ct), len(genes)))
lib = np.asarray(M.sum(1)).ravel()
lib[lib <= 0] = 1

rows = []
for gname, members in GROUPS.items():
    m = np.isin(ct, members)
    if m.sum() == 0:
        continue
    sub = M[m]
    cpm = np.asarray(sub.sum(0)).ravel() / max(lib[m].sum(), 1) * 1e6
    for g in GENES:
        if g not in g2i:
            continue
        col = np.asarray(sub[:, g2i[g]].todense()).ravel()
        rows.append(dict(cell_group=gname, gene=g, n_cells=int(m.sum()),
                         pct_expressing=float((col > 0).mean() * 100),
                         cpm=float(cpm[g2i[g]])))
A = pd.DataFrame(rows)
A.to_csv(TAB / "collagen_cell_source_scrna.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 200)
print("=== A. 单细胞：检出率 (%) ===")
print(A.pivot(index="cell_group", columns="gene", values="pct_expressing")
      [["COL1A1", "COL1A2", "COL3A1", "DCN", "PECAM1", "EPCAM"]].round(1).to_string())
print("\n=== A. 单细胞：CPM ===")
print(A.pivot(index="cell_group", columns="gene", values="cpm")
      [["COL1A1", "COL1A2", "COL3A1", "DCN", "PECAM1", "EPCAM"]].round(0).to_string())

# ---------------- B. 空间：免疫 niche 的基质混杂 ----------------
obs = pd.read_parquet(WORK / "obs_bins.parquet",
                      columns=["batch", "condition", "fine", "tg_Stromal", "tg_Myeloid", "tg_B_Plasma"])
pg = (WORK / "panel_genes.txt").read_text(encoding="utf-8").split("\n")
EX = np.load(WORK / "panel_expr.npy", mmap_mode="r")
gi = {g: i for i, g in enumerate(pg)}

IMMUNE = ["Perilymphatic Macrophages", "Plasma Cells", "Acute Neutrophil Niche", "Activated Macrophages"]
REF = ["Homeostatic Submucosal Stroma", "Crypt-associated Fibroblasts"]

rows = []
for niche in IMMUNE + REF:
    m = (obs.fine == niche).to_numpy()
    if m.sum() < 200:
        continue
    ts = obs.tg_Stromal.to_numpy()[m]
    col = np.asarray(EX[m, gi["COL1A1"]]) if "COL1A1" in gi else np.zeros(m.sum())
    col3 = np.asarray(EX[m, gi["COL3A1"]]) if "COL3A1" in gi else np.zeros(m.sum())
    pos = col > 0
    rows.append(dict(niche=niche, kind="immune" if niche in IMMUNE else "stromal",
                     n_bins=int(m.sum()),
                     tg_Stromal_mean=float(ts.mean()),
                     pct_COL1A1=float(pos.mean() * 100),
                     tg_Stromal_in_COL1A1pos=float(ts[pos].mean()) if pos.sum() else np.nan,
                     tg_Stromal_in_COL1A1neg=float(ts[~pos].mean()) if (~pos).sum() else np.nan,
                     rho_stromal_vs_COL1A1=float(spearmanr(ts, col)[0]) if col.std() > 0 else np.nan,
                     pct_COL3A1=float((col3 > 0).mean() * 100)))
B = pd.DataFrame(rows)
B.to_csv(TAB / "collagen_niche_stroma.csv", index=False, encoding="utf-8-sig")
print("\n=== B. 空间：各 niche 的基质比例与胶原检出 ===")
print(B.round(3).to_string(index=False))
print("\n解读：若免疫 niche 的 tg_Stromal 明显 > 0、且 COL1A1 与 tg_Stromal 正相关，"
      "则免疫 niche 的胶原信号可由混合 bin / 基质溢出解释。")
