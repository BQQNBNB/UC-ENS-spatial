"""01 · 从 19 GB 主对象提取轻量工作集到 work/。

只读主对象，不改动它。产出：
  work/obs_bins.parquet     全 615,274 bin 的元数据 + 空间坐标 + tangram 比例
  work/panel_expr.npy       全 bin × 面板基因 的表达矩阵（raw counts, float32）
  work/panel_genes.txt      面板基因名（与列对应）
  work/ens_raw.npz          ENS bins 的 raw 稀疏矩阵（CSR 三元组）+ 行索引
  work/X_ens.npy            ENS bins 的 X（3000 HVG，float32）
  work/extract_log.txt
"""
from __future__ import annotations
import h5py, numpy as np, pandas as pd
from pathlib import Path
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
H5 = ROOT / "integrated_square_016um_harmony_leiden.with_spatial_zone.leiden_r1.2.annotated.with_tangram.h5ad"
WORK = ROOT / "work"; WORK.mkdir(exist_ok=True)
LOG = (WORK / "extract_log.txt").open("w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

PANEL = [
    # 神经元（泛）
    "ELAVL4", "UCHL1", "SNAP25", "SYT1", "NEFL", "NEFM", "PRPH", "MAP2",
    "RBFOX3", "SYN1", "GAP43", "STMN2", "DCX", "NRCAM", "SCG3", "SYT11",
    # 神经元亚型 / 递质
    "NOS1", "VIP", "TAC1", "CHAT", "CALB1", "CALB2", "TH", "SLC18A2",
    "SLC6A3", "GAL", "SST", "DDC", "NPY", "PENK", "GRP", "HTR3A", "HTR4",
    # 肠胶质
    "SOX10", "PLP1", "S100B", "GFAP", "EGR2", "MPZ", "S100A1", "ERBB3",
    "EDNRB", "SLC1A3", "AQP4", "CDH19", "NGFR", "GAPDH_",
    # ICC / 平滑肌
    "KIT", "ANO1", "ACTG2", "DES", "MYH11", "ACTA2",
    # PD 风险基因
    "SNCA", "LRRK2", "GBA", "PINK1", "PRKN", "TMEM175", "GCH1", "RAB29",
    "BST1", "CTSB", "IDUA", "ASAH1", "VPS35", "ATP13A2", "LRP10", "DGKQ",
    "MCCC1", "SAT1", "SREBF1", "TMEM230", "DNAJC13", "CHCHD2", "FBXO7",
    # PD-IBD 共享位点
    "NOD2", "CARD9", "IL23R", "ATG16L1", "PTPN22", "IL10", "SLC22A5",
    # 免疫/基质/上皮（隔室参照）
    "PTPRC", "CD68", "LYZ", "S100A8", "S100A9", "CXCL8", "IL6", "TNF",
    "FOXP3", "MS4A1", "JCHAIN", "MKI67", "COL1A1", "COL3A1", "DCN",
    "EPCAM", "MUC2", "LGR5", "PECAM1", "PROX1", "VWF", "TPSAB1", "CPA3",
]
PANEL = [g for g in PANEL if not g.endswith("_")]

f = h5py.File(H5, "r")
obs = f["obs"]

def cat(name: str) -> np.ndarray:
    c = obs[name]
    cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in c["categories"][:]])
    return cats[c["codes"][:]]

def num(name: str) -> np.ndarray:
    return obs[name][:]

log("读 obs …")
n = len(obs["_index"])
df = pd.DataFrame({
    "bin": np.array([x.decode() if isinstance(x, bytes) else str(x) for x in obs["_index"][:]]),
    "batch": cat("batch"), "condition": cat("condition"),
    "fine": cat("fine_annotation"), "major": cat("major_annotation"),
    "leiden": cat("leiden_r1.2"), "zone": cat("zone"),
    "tissue_category": cat("tissue_category"),
    "total_counts": num("total_counts"), "n_genes": num("n_genes_by_counts"),
    "pct_mt": num("pct_counts_mt"),
    "array_row": num("array_row"), "array_col": num("array_col"),
})
for t in ["Neural", "Myeloid", "Stromal", "Epithelial", "B_Plasma", "CD4_T", "CD8_T", "NK", "ILC", "Th17", "Treg"]:
    df["tg_" + t] = num(t)
spatial_xy = f["obsm/spatial"][:]
df["x"] = spatial_xy[:, 0]; df["y"] = spatial_xy[:, 1]
df.to_parquet(WORK / "obs_bins.parquet", index=False)
log(f"obs_bins.parquet 写好：{df.shape}；major 类别 {sorted(df['major'].unique())}")
log(f"fine 类别 {sorted(df['fine'].unique())}")
log(f"zone 类别 {sorted(pd.Series(df['zone']).unique())[:12]} … 共 {df['zone'].nunique()}")

# ---- 面板表达 ----
genes = np.array([g.decode() if isinstance(g, bytes) else str(g) for g in f["raw/var/_index"][:]])
gi = {g: i for i, g in enumerate(genes)}
panel = [g for g in PANEL if g in gi]
missing = [g for g in PANEL if g not in gi]
log(f"面板 {len(PANEL)} 基因；命中 {len(panel)}；缺失 {missing}")
gidx = np.array([gi[g] for g in panel])
lut = np.full(len(genes), -1, dtype=np.int32); lut[gidx] = np.arange(len(gidx))

indptr = f["raw/X/indptr"][:]; indices = f["raw/X/indices"]; data = f["raw/X/data"]
expr = np.zeros((n, len(panel)), dtype=np.float32)
CH = 50000
for s in range(0, n, CH):
    e = min(s + CH, n)
    lo, hi = indptr[s], indptr[e]
    ii = indices[lo:hi]; dd = data[lo:hi]
    rr = np.repeat(np.arange(s, e), np.diff(indptr[s:e + 1]))
    pp = lut[ii]
    m = pp >= 0
    if m.any():
        expr[rr[m], pp[m]] = dd[m]
    if s % 200000 == 0:
        log(f"  面板表达扫描 {s}/{n}")
np.save(WORK / "panel_expr.npy", expr)
(WORK / "panel_genes.txt").write_text("\n".join(panel), encoding="utf-8")
log(f"panel_expr.npy {expr.shape}，非零 {int((expr>0).sum())}")

# ---- ENS bins 子集 ----
ens_mask = (df["fine"].values == "Enteric Neurons")
rows = np.where(ens_mask)[0]
log(f"ENS bins: {len(rows)} (UC {int((df['condition'].values[rows]=='UC').sum())} / "
    f"normal {int((df['condition'].values[rows]=='normal_colon').sum())})")
sub = sparse.csr_matrix((data[:], indices[:], indptr[:]), shape=(n, len(genes)))[rows]
sparse.save_npz(WORK / "ens_raw.npz", sub)
np.save(WORK / "ens_rows.npy", rows)
X = f["X"]
Xens = np.stack([X[r] for r in rows]).astype(np.float32) if len(rows) < 20000 else None
if Xens is None:
    Xs = np.zeros((len(rows), X.shape[1]), dtype=np.float32)
    step = 5000
    for a in range(0, len(rows), step):
        Xs[a:a+step] = X[rows[a:a+step]]
    Xens = Xs
np.save(WORK / "X_ens.npy", Xens)
log(f"ens_raw.npz / X_ens.npy 写好：{sub.shape} / {Xens.shape}")
log("完成")
LOG.close()
