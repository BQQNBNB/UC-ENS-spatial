"""02 · ENS bins 亚群聚类与注释（Phase 1）。

输入 work/ens_raw.npz + work/obs_bins.parquet
输出 tables/ens_clusters.csv（bin → cluster + marker scores）
     tables/ens_cluster_markers.csv（cluster × gene 的均值/检出率）
     figures/ens_cluster_umap.png, ens_marker_dotplot.png
"""
from __future__ import annotations
import numpy as np, pandas as pd, scanpy as sc, anndata as ad
from pathlib import Path
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"; TAB = ROOT / "tables"; FIG = ROOT / "figures"
TAB.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

obs = pd.read_parquet(WORK / "obs_bins.parquet")
rows = np.load(WORK / "ens_rows.npy")
X = sparse.load_npz(WORK / "ens_raw.npz")
genes = (WORK / "panel_genes.txt").read_text(encoding="utf-8").split("\n")

sub = obs.iloc[rows].reset_index(drop=True)
# 全部基因名：从主对象 var 里取（ens_raw 的列就是全部 18,085 基因）
import h5py
with h5py.File(ROOT / "integrated_square_016um_harmony_leiden.with_spatial_zone.leiden_r1.2.annotated.with_tangram.h5ad", "r") as f:
    allg = np.array([g.decode() if isinstance(g, bytes) else str(g) for g in f["raw/var/_index"][:]])

A = ad.AnnData(X=X.tocsr().astype(np.float32),
               obs=sub.set_index("bin"), var=pd.DataFrame(index=allg))
print("ENS bins:", A.shape, "| median counts:", np.median(A.obs["total_counts"]))

# 轻质控：去掉极低深度 bin
keep = A.obs["total_counts"].values >= 30
print(f"深度 <30 的 bin: {int((~keep).sum())} → 保留 {int(keep.sum())}")
A = A[keep].copy()

sc.pp.normalize_total(A, target_sum=1e4)
sc.pp.log1p(A)
sc.pp.highly_variable_genes(A, n_top_genes=2000, batch_key="batch")
A.raw = A
sc.pp.scale(A, max_value=10)
sc.tl.pca(A, n_comps=30, svd_solver="arpack")
sc.pp.neighbors(A, n_neighbors=15, n_pcs=30)
for res in (0.3, 0.5, 0.8):
    sc.tl.leiden(A, resolution=res, key_added=f"leiden_{res}", flavor="igraph", n_iterations=2, directed=False)
sc.tl.umap(A)

# marker 打分（在 log 数据上）
PANELS = {
    "neuron": ["ELAVL4", "UCHL1", "SNAP25", "SYT1", "PRPH", "NEFL", "NEFM", "GAP43", "STMN2", "SCG3"],
    "neuron_VIP": ["VIP", "CALB2", "GAL", "NPY"],
    "neuron_NOS": ["NOS1", "SLC18A2", "TH", "DDC"],
    "neuron_TAC": ["TAC1", "PENK", "GRP", "SST"],
    "neuron_CHAT": ["CHAT", "SLC5A7" ],
    "glia": ["SOX10", "PLP1", "S100B", "ERBB3", "EDNRB", "CDH19", "S100A1"],
    "glia_GFAP": ["GFAP", "AQP4", "SLC1A3"],
    "muscle": ["ACTG2", "DES", "MYH11", "ACTA2"],
    "icc": ["KIT", "ANO1"],
    "immune": ["PTPRC", "CD68", "LYZ", "MS4A1", "JCHAIN"],
    "endothelial": ["PECAM1", "VWF", "PROX1"],
    "epithelial": ["EPCAM", "MUC2", "LGR5"],
}
PANELS = {k: [g for g in v if g in A.var_names] for k, v in PANELS.items()}
for k, v in PANELS.items():
    sc.tl.score_genes(A, v, score_name=f"score_{k}", use_raw=False)

# 记录结果
out = A.obs.copy()
out["umap1"], out["umap2"] = A.obsm["X_umap"][:, 0], A.obsm["X_umap"][:, 1]
out.to_csv(TAB / "ens_clusters.csv", encoding="utf-8-sig")
print("已写 tables/ens_clusters.csv")

# cluster × marker 的均值与检出率（用 raw counts）
Xr = A.raw.to_adata() if False else None
marker_genes = sorted({g for v in PANELS.values() for g in v} | {"SNCA", "LRRK2", "GBA", "CTSB", "SAT1", "LRP10"})
marker_genes = [g for g in marker_genes if g in A.var_names]
idx = [list(A.var_names).index(g) for g in marker_genes]
raw_counts = A.raw[:, marker_genes].X if A.raw is not None else None
if sparse.issparse(raw_counts):
    raw_counts = raw_counts.toarray()
logdat = A[:, marker_genes].X
if sparse.issparse(logdat):
    logdat = logdat.toarray()

rows_out = []
for cl in sorted(A.obs["leiden_0.5"].unique(), key=int):
    m = (A.obs["leiden_0.5"] == cl).values
    for j, g in enumerate(marker_genes):
        rows_out.append(dict(cluster=cl, gene=g, n_bins=int(m.sum()),
                             mean_log=float(logdat[m, j].mean()),
                             pct_detected=float((raw_counts[m, j] > 0).mean() * 100)))
pd.DataFrame(rows_out).to_csv(TAB / "ens_cluster_markers.csv", index=False, encoding="utf-8-sig")
print("已写 tables/ens_cluster_markers.csv")

# 缩略图
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (key, title) in zip(axes, [("leiden_0.5", "leiden 0.5"), ("condition", "condition"), ("batch", "section")]):
    for v in A.obs[key].astype(str).unique():
        m = (A.obs[key].astype(str) == v).values
        ax.scatter(A.obsm["X_umap"][m, 0], A.obsm["X_umap"][m, 1], s=3, label=v)
    ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
    if len(A.obs[key].unique()) <= 20:
        ax.legend(fontsize=6, markerscale=3, loc="best", frameon=False)
plt.tight_layout(); plt.savefig(FIG / "ens_cluster_umap.png", dpi=200); plt.close()

# cluster 组成表（cluster × condition / zone）
comp = pd.crosstab(A.obs["leiden_0.5"], A.obs["condition"])
comp.to_csv(TAB / "ens_cluster_composition.csv", encoding="utf-8-sig")
print(comp)
print("完成")
