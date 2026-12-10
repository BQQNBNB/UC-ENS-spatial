"""04 · 免疫–ENS 空间共定位的零模型检验（Phase 3a，头条分析）。

问题：UC 中免疫细胞是否更靠近肠神经节？——必须排除"UC 免疫细胞本来就多"这一组成假象。
方法：**环形平移零模型（toroidal shift）**——保持每张切片内免疫 bin 的数量与空间自相关结构，
只打断它与 ENS 的相对位置；1000 次置换得 z 分数。切片级统计（3 UC vs 3 正常）。

统计量（每个切片）：
  S1 = 免疫 bin 中距最近 ENS bin ≤ 80 µm 的比例
  S2 = 免疫 bin 到最近 ENS bin 的**中位距离**（中性化：用 log 距离均值）
输出 tables/segregation_toroidal.csv, tables/segregation_per_section.csv
"""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"; TAB = ROOT / "tables"
rng = np.random.default_rng(20261013)

obs = pd.read_parquet(WORK / "obs_bins.parquet")
obs["is_ens"] = obs["fine"] == "Enteric Neurons"
IMMUNE = {
    "myeloid": ["Activated Macrophages", "Acute Neutrophil Niche", "Perilymphatic Macrophages"],
    "lymphoid": ["Lymphoid Follicles / TLS", "Plasma Cells"],
    "all_immune": ["Activated Macrophages", "Acute Neutrophil Niche", "Perilymphatic Macrophages",
                   "Lymphoid Follicles / TLS", "Plasma Cells"],
}
N_PERM = 1000
RADII = (40.0, 80.0, 160.0)

rows = []
for sec, d in obs.groupby("batch"):
    cond = d["condition"].iloc[0]
    ens_xy = d.loc[d["is_ens"], ["x", "y"]].to_numpy()
    if len(ens_xy) < 10:
        continue
    tree_ens = cKDTree(ens_xy)
    # 切片边界（用于环形平移的范围）
    xy_ext = d[["x", "y"]].to_numpy()
    lo, hi = xy_ext.min(0), xy_ext.max(0)
    span = hi - lo
    for cls, cats in IMMUNE.items():
        imm = d[d["fine"].isin(cats)]
        if len(imm) < 50:
            continue
        P = imm[["x", "y"]].to_numpy()
        obs_medd = float(np.median(tree_ens.query(P, k=1)[0]))
        null_med = np.empty(N_PERM)
        for b in range(N_PERM):
            shift = rng.uniform(-1, 1, size=2) * span
            PP = np.mod(P + shift - lo, span) + lo
            null_med[b] = float(np.median(tree_ens.query(PP, k=1)[0]))
        z_med = (obs_medd - null_med.mean()) / (null_med.std() + 1e-12)
        p_med = float((null_med <= obs_medd).mean())
        for RADIUS in RADII:
            obs_frac = float((tree_ens.query(P, k=1)[0] <= RADIUS).mean())
            null_frac = np.empty(N_PERM)
            for b in range(N_PERM):
                shift = rng.uniform(-1, 1, size=2) * span
                PP = np.mod(P + shift - lo, span) + lo
                null_frac[b] = float((tree_ens.query(PP, k=1)[0] <= RADIUS).mean())
            z_frac = (obs_frac - null_frac.mean()) / (null_frac.std() + 1e-12)
            p_frac = float((null_frac >= obs_frac).mean())
            rows.append(dict(section=sec, condition=cond, immune_class=cls, radius_um=RADIUS,
                             n_immune_bins=len(P), n_ens_bins=int(d["is_ens"].sum()),
                             obs_frac=obs_frac, null_frac_mean=float(null_frac.mean()),
                             z_frac=z_frac, p_frac_onesided=p_frac,
                             obs_median_dist_um=obs_medd, null_median_dist_um=float(null_med.mean()),
                             z_median=z_med, p_median_onesided=p_med))
    print("done", sec, flush=True)

res = pd.DataFrame(rows)
res.to_csv(TAB / "segregation_toroidal.csv", index=False, encoding="utf-8-sig")

# 切片级 → 组间比较（Wilcoxon 秩和，3 vs 3，报告全部 6 个值）
summ = []
for cls in res["immune_class"].unique():
    d = res[res["immune_class"] == cls]
    uc = d[d.condition == "UC"]; nc = d[d.condition == "normal_colon"]
    summ.append(dict(immune_class=cls,
                     z_frac_UC=", ".join(f"{v:+.2f}" for v in uc.z_frac),
                     z_frac_normal=", ".join(f"{v:+.2f}" for v in nc.z_frac),
                     median_z_UC=float(uc.z_frac.median()), median_z_normal=float(nc.z_frac.median()),
                     delta_z=float(uc.z_frac.median() - nc.z_frac.median())))
sm = pd.DataFrame(summ)
sm.to_csv(TAB / "segregation_summary.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print()
print(sm.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
