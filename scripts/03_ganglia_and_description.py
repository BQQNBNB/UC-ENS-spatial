"""03 · 神经节重建 + 描述图谱（Phase 2）。

- 连通分量法重建神经节（array 网格 ±1 邻接，≥3 bins）
- 每神经节 pseudobulk（raw counts 求和）→ 标记打分 → 亚型构成
- 输出 tables/ganglia.csv, ganglia_pseudobulk_scores.csv, ganglia_per_section.csv
"""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import h5py

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"; TAB = ROOT / "tables"

obs = pd.read_parquet(WORK / "obs_bins.parquet")
rows = np.load(WORK / "ens_rows.npy")
X = csr_matrix  # placeholder
from scipy import sparse
Xr = sparse.load_npz(WORK / "ens_raw.npz")           # 7601 × 18085
with h5py.File(ROOT / "integrated_square_016um_harmony_leiden.with_spatial_zone.leiden_r1.2.annotated.with_tangram.h5ad", "r") as f:
    allg = np.array([g.decode() if isinstance(g, bytes) else str(g) for g in f["raw/var/_index"][:]])
g2i = {g: i for i, g in enumerate(allg)}

sub = obs.iloc[rows].reset_index(drop=True)

# ---- 连通分量 ----
rc = sub[["array_row", "array_col"]].to_numpy(dtype=np.int64)
sec = sub["batch"].astype(str).to_numpy()
# ★ 坐标键必须含切片：不同切片可以有相同 array 坐标，混键会跨切片并/丢边
pos = {(sec[i], int(r), int(c)): i for i, (r, c) in enumerate(rc)}
edges = []
for i, (r, c) in enumerate(rc):
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        j = pos.get((sec[i], int(r) + dr, int(c) + dc))
        if j is not None:
            edges.append((i, j))
n = len(rc)
A = csr_matrix((np.ones(len(edges)), ([e[0] for e in edges], [e[1] for e in edges])), shape=(n, n))
ncomp, lab = connected_components(A, directed=False)
sizes = pd.Series(lab).value_counts()
keep = sizes[sizes >= 3].index
print(f"连通分量 {ncomp} 个；≥3 bins 的神经节 {len(keep)} 个；"
      f"大小分布 {dict(sizes[sizes>=3].describe().round(1))}")

in_g = np.isin(lab, keep)
gid = np.full(n, -1);
for k, cid in enumerate(keep):
    gid[lab == cid] = k

# ---- 每神经节汇总 ----
MARKERS = {
    "neuron": ["ELAVL4", "UCHL1", "SNAP25", "SYT1", "PRPH", "NEFL", "NEFM", "GAP43", "STMN2", "SCG3"],
    "VIP": ["VIP"], "NOS1": ["NOS1"], "GAL": ["GAL"], "TAC1": ["TAC1"], "SST": ["SST"],
    "CALB2": ["CALB2"], "CHAT": ["CHAT"], "TH": ["TH"], "SLC18A2": ["SLC18A2"],
    "glia_S100B": ["S100B"], "glia_PLP1": ["PLP1"], "glia_SOX10": ["SOX10"],
    "glia_panel": ["SOX10", "PLP1", "S100B", "ERBB3", "EDNRB", "CDH19"],
    "muscle": ["DES", "MYH11", "ACTG2", "ACTA2"],
    "immune": ["PTPRC", "CD68", "LYZ", "MS4A1", "JCHAIN", "S100A8", "S100A9"],
    "epithelial": ["EPCAM", "MUC2", "LGR5"],
    "endothelial": ["PECAM1", "VWF"],
    "SNCA": ["SNCA"], "LRRK2": ["LRRK2"], "GBA": ["GBA"], "CTSB": ["CTSB"], "SAT1": ["SAT1"], "LRP10": ["LRP10"],
}
rows_out, score_rows = [], []
lib = np.asarray(Xr.sum(axis=1)).ravel()
for k in range(len(keep)):
    m = gid == k
    cnt = int(m.sum())
    # pseudobulk
    pb = np.asarray(Xr[m].sum(axis=0)).ravel()
    tot = pb.sum()
    cpm = pb / max(tot, 1) * 1e4
    rec = dict(ganglion=k, section=sub["batch"][m].iloc[0], condition=sub["condition"][m].iloc[0],
               zone=sub["zone"][m].mode().iloc[0], n_zones=sub["zone"][m].nunique(),
               n_bins=cnt, area_um2=float(cnt * 256),
               row_centroid=float(rc[m, 0].mean()), col_centroid=float(rc[m, 1].mean()),
               depth_median=float(np.median(sub["total_counts"][m])), pb_counts=float(tot))
    rows_out.append(rec)
    for name, gs in MARKERS.items():
        gs = [g for g in gs if g in g2i]
        if not gs:
            continue
        vals = [cpm[g2i[g]] for g in gs]
        det = [float((Xr[m, g2i[g]].toarray().ravel() > 0).mean()) for g in gs]
        score_rows.append(dict(ganglion=k, panel=name,
                               score=float(np.mean(vals)), detect=float(np.mean(det))))
gdf = pd.DataFrame(rows_out); sdf = pd.DataFrame(score_rows)
gdf.to_csv(TAB / "ganglia.csv", index=False, encoding="utf-8-sig")
sdf.to_csv(TAB / "ganglia_panel_scores.csv", index=False, encoding="utf-8-sig")

# ---- 每切片汇总 ----
per = []
for b, g in gdf.groupby("section"):
    tot_bins = int((sub["batch"] == b).sum())
    per.append(dict(section=b, condition=g["condition"].iloc[0], n_ganglia=len(g),
                    bins_in_ganglia=int(g["n_bins"].sum()),
                    ens_bins=int((sub["batch"] == b).sum()),
                    ganglionic_frac=float(g["n_bins"].sum() / max((sub["batch"] == b).sum(), 1) * 100),
                    median_bins=float(g["n_bins"].median()),
                    total_area_mm2=float(g["area_um2"].sum() / 1e6),
                    tissue_area_mm2=float(tot_bins * 256 / 1e6),
                    ganglia_per_mm2=float(len(g) / max(tot_bins * 256 / 1e6, 1e-9)),
                    depth_median=float(g["depth_median"].median())))
pdf = pd.DataFrame(per)
pdf.to_csv(TAB / "ganglia_per_section.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(pdf.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# 神经节 × 条件的分层
print()
print(gdf.groupby(["condition", "zone"]).agg(n=("ganglion", "size"), med_bins=("n_bins", "median"),
                                             med_area=("area_um2", "median")).to_string())
print("\n完成 tables/ganglia.csv, ganglia_panel_scores.csv, ganglia_per_section.csv")
