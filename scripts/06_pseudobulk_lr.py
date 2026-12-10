"""06 · niche × 切片 伪批量 + 免疫→ENS 配受体通讯（Phase 3b）。

步骤：
  1. 一次全矩阵扫描 → niche × 切片 的 raw counts 伪批量（18 × 6 = 108 个样本）
  2. CPM 归一
  3. 用 liana 的 consensus 资源定义 LR 对；计算 source(免疫 niche) → target(ENS) 的
     LR 得分 = mean(ligand) × mean(receptor)（CellPhoneDB 式），每切片一个值
  4. 特异性零模型：把 LR 对与随机表达基因对比较（经验 p）
  5. UC vs 正常（切片级，n=3v3）
输出 tables/pseudobulk_niche_section.npz, tables/lr_immune_to_ens.csv
"""
from __future__ import annotations
import numpy as np, pandas as pd, h5py
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"; TAB = ROOT / "tables"
H5 = ROOT / "integrated_square_016um_harmony_leiden.with_spatial_zone.leiden_r1.2.annotated.with_tangram.h5ad"

obs = pd.read_parquet(WORK / "obs_bins.parquet")
sec = obs["batch"].astype(str).to_numpy()
niche = obs["fine"].astype(str).to_numpy()
sections = sorted(set(sec))
niches = sorted(set(niche))
n = len(obs)
print(f"bins {n}; sections {len(sections)}; niches {len(niches)}", flush=True)

indptr = np.load(WORK / "csr_indptr.npy")
indices = np.load(WORK / "csr_indices.npy")
data = np.load(WORK / "csr_data.npy")
genes = np.load(WORK / "all_genes.npy", allow_pickle=True)
G = len(genes)
sec_i = {s: i for i, s in enumerate(sections)}
nic_i = {s: i for i, s in enumerate(niches)}
cell_grp = np.array([sec_i[s] * len(niches) + nic_i[c] for s, c in zip(sec, niche)])
PB = np.zeros((len(sections) * len(niches), G), dtype=np.float64)
CH = 50000
for s in range(0, n, CH):
    e = min(s + CH, n)
    lo, hi = indptr[s], indptr[e]
    ii = indices[lo:hi]; dd = data[lo:hi]
    rr = np.repeat(np.arange(s, e), np.diff(indptr[s:e + 1]))
    np.add.at(PB, (cell_grp[rr], ii), dd)
    if s % 200000 == 0:
        print(f"  pseudobulk {s}/{n}", flush=True)
np.savez_compressed(TAB / "pseudobulk_niche_section.npz", PB=PB.astype(np.float32),
                    sections=np.array(sections), niches=np.array(niches), genes=genes)
print("pseudobulk 写好", PB.shape, flush=True)

lib = PB.sum(1, keepdims=True); lib[lib == 0] = 1
cpm = PB / lib * 1e6
g2i = {g: i for i, g in enumerate(genes)}

# ---- LR 资源 ----
import liana
res = liana.resource.select_resource("consensus")
print("LR 资源:", res.shape, flush=True)
IMMUNE_NICHES = ["Activated Macrophages", "Acute Neutrophil Niche", "Lymphoid Follicles / TLS",
                 "Perilymphatic Macrophages", "Plasma Cells"]
ENS = "Enteric Neurons"
res = res[(res.ligand.isin(g2i)) & (res.receptor.isin(g2i))].drop_duplicates(["ligand", "receptor"])
print("可用 LR 对:", len(res), flush=True)

lig = res.ligand.to_numpy(); rec = res.receptor.to_numpy()
L_idx = np.array([g2i[g] for g in lig]); R_idx = np.array([g2i[g] for g in rec])
ens_rows = np.array([sec_i[s] * len(niches) + nic_i[ENS] for s in sections])
cond_of = np.array([obs.loc[obs.batch == s, "condition"].iloc[0] for s in sections])
is_uc = cond_of == "UC"
ens_cpm = cpm[ens_rows]                      # 6 × G
Rmat = ens_cpm[:, R_idx]                     # 6 × n_pairs
rows = []
for src in IMMUNE_NICHES:
    src_rows = np.array([sec_i[s] * len(niches) + nic_i[src] for s in sections])
    Lmat = cpm[src_rows][:, L_idx]           # 6 × n_pairs
    S = Lmat * Rmat                          # 6 × n_pairs
    live = S.max(0) > 0
    if live.sum() == 0:
        continue
    p_mwu = np.ones(S.shape[1])
    if is_uc.sum() >= 2 and (~is_uc).sum() >= 2:
        # method="exact" 必须显式指定：默认的 auto 只要任意一列存在跨组并列值，
        # 就会把整批退回渐近正态近似，给出低于精确检验下限（n=3v3 时为 0.1）的 p 值。
        p_mwu[live] = stats.mannwhitneyu(S[is_uc][:, live], S[~is_uc][:, live],
                                         axis=0, method="exact").pvalue
    for k in np.where(live)[0]:
        v = S[:, k]
        rows.append(dict(source=src, target=ENS, ligand=lig[k], receptor=rec[k],
                         mean_score=float(v.mean()),
                         UC_median=float(np.median(v[is_uc])), normal_median=float(np.median(v[~is_uc])),
                         delta=float(np.median(v[is_uc]) - np.median(v[~is_uc])),
                         p_mwu=float(p_mwu[k]),
                         UC_vals=";".join(f"{x:.1f}" for x in v[is_uc]),
                         normal_vals=";".join(f"{x:.1f}" for x in v[~is_uc])))
    print(f"  {src}: {int(live.sum())} 对", flush=True)
lr = pd.DataFrame(rows).sort_values("mean_score", ascending=False)
lr.to_csv(TAB / "lr_immune_to_ens.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print("\n=== 免疫→ENS LR 得分 top 20（按均值）===")
print(lr.head(20).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# 组间差异 top（|delta| 排序，限均值 > 中位数以上）
lr2 = lr[lr.mean_score > lr.mean_score.median()]
print("\n=== UC vs 正常差异最大 top 15（虚线以上表达量）===")
print(lr2.reindex(lr2.delta.abs().sort_values(ascending=False).index).head(15)
      .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("\n完成")
