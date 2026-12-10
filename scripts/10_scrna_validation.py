"""10 · 公共单细胞验证（Phase 5）：PD 基因的细胞归属是否与空间数据一致。

数据：reference_data/GSE214695/integrated.h5ad（GSE214695，37,229 细胞 × 24,241 基因，
      含 Glia / Enteroendocrine / 免疫亚型注释）。2026-10-28 从 PD_IBD 复制进本项目，
      路径改为项目内相对路径，删掉 PD_IBD 后仍可复现。
做法：按 cell_type_author 做 pseudobulk（CPM），比较 SNCA / LRRK2 / CTSB / SAT1 / GBA / LRP10
      在 Glia、Enteroendocrine、巨噬/单核、T/B/浆细胞、上皮中的表达。
输出 tables/scrna_pd_gene_by_celltype.csv
"""
from __future__ import annotations
import h5py, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"
SC = ROOT / "reference_data" / "GSE214695" / "integrated.h5ad"

GENES = ["SNCA", "LRRK2", "CTSB", "SAT1", "GBA", "LRP10", "PINK1", "CHCHD2",
         "PLP1", "S100B", "SOX10", "UCHL1", "ELAVL4", "VIP", "PECAM1", "EPCAM",
         "CD68", "LYZ", "MS4A1", "JCHAIN", "COL1A1"]
GROUPS = {
    "Glia": ["Glia"],
    "Enteroendocrine": ["Enteroendocrine"],
    "Macrophage/Mono": [c for c in ["M0", "M0_Ribhi", "M1 ACOD1", "M1 CXCL5", "M2", "M2.2",
                                    "IDA macrophage", "Inflammatory monocytes", "Cycling myeloid"]],
    "T/NK": [c for c in ["CD4 ANXA1", "CD4 naïve", "CD8 CTL", "CD8 CTL TRM", "CD8 FGFBP2",
                         "Tregs", "NK", "MAIT", "gd IEL", "ThF", "DN EOMES", "DN TNF"]],
    "B/Plasma": [c for c in ["B cell", "Memory B cell", "Naïve B cell", "GC B cell",
                             "PC IgA 1", "PC IgA 2", "PC IgG 1", "Plasmablast IgG"]],
    "Epithelium": [c for c in ["Colonocyte 1", "Colonocyte 2", "Goblet", "Mature goblet",
                               "BEST4 OTOP2", "Tuft cells", "Paneth-like", "Secretory progenitor"]],
    "Stroma/Endo": [c for c in ["Fibroblasts Ribhi", "Myofibroblasts", "Pericytes",
                                "Endothelium", "Lymphatic endothelium", "S1", "S2a", "S2b", "S3"]],
    "Neutrophil": [c for c in ["Neutrophil 1", "Neutrophil 2", "Neutrophil 3"]],
    "Mast": [c for c in ["Mast 1", "Mast 2", "Mast Ribhi"]],
}

f = h5py.File(SC, "r")
genes = np.array([g.decode() if isinstance(g, bytes) else str(g) for g in f["var/_index"][:]])
g2i = {g: i for i, g in enumerate(genes)}
ct = np.array([c.decode() for c in f["obs"]["cell_type_author"]["categories"][:]])[
    f["obs"]["cell_type_author"]["codes"][:]]
from scipy import sparse
# ★ X 是 scale 过的（有负值），必须用 layers/counts 的原始计数
C = f["layers/counts"]
M = sparse.csr_matrix((C["data"][:], C["indices"][:], C["indptr"][:]), shape=(len(ct), len(genes)))
print("counts 矩阵:", M.shape, "非零", M.nnz, "最大", M.max())
print("矩阵类型", type(M).__name__, getattr(M, "shape", None))
if sparse.issparse(M):
    lib = np.asarray(M.sum(1)).ravel()
else:
    lib = M.sum(1)
lib[lib <= 0] = 1

rows = []
for gname, members in GROUPS.items():
    m = np.isin(ct, members)
    if m.sum() == 0:
        continue
    sub = M[m]
    tot = sub.sum(0)
    tot = np.asarray(tot).ravel() if not sparse.issparse(sub) else np.asarray(sub.sum(0)).ravel()
    cpm = tot / max(lib[m].sum(), 1) * 1e6
    for g in GENES:
        if g not in g2i:
            continue
        col = M[m][:, g2i[g]]
        col = np.asarray(col.todense()).ravel() if sparse.issparse(col) else np.asarray(col).ravel()
        rows.append(dict(cell_group=gname, gene=g, n_cells=int(m.sum()),
                         cpm=cpm[g2i[g]],
                         pct_expressing=float((col > 0).mean() * 100),
                         mean_expr=float(col.mean())))
    print(f"{gname}: {int(m.sum())} cells", flush=True)
res = pd.DataFrame(rows)
res.to_csv(TAB / "scrna_pd_gene_by_celltype.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
piv = res.pivot(index="cell_group", columns="gene", values="pct_expressing")
print("\n=== 检出细胞比例 (%) ===")
print(piv[[g for g in ["SNCA", "LRRK2", "CTSB", "SAT1", "GBA", "LRP10", "PLP1", "S100B", "UCHL1", "ELAVL4"] if g in piv.columns]].round(1).to_string())
piv2 = res.pivot(index="cell_group", columns="gene", values="cpm")
print("\n=== CPM ===")
print(piv2[[g for g in ["SNCA", "LRRK2", "CTSB", "SAT1", "GBA", "LRP10"] if g in piv2.columns]].round(1).to_string())
print("完成")
