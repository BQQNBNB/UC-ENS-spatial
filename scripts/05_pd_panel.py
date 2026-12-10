"""05 · PD 风险基因面板：两个隔室（Phase 4）。

神经元隔室（SNCA，ENS 富集） vs 免疫隔室（LRRK2/GBA/CTSB/SAT1/LRP10 等）
分析：
  A. 每个 PD 基因在 18 类 niche 中的检出率（谁表达）
  B. 与 tangram 髓系比例的关系（Spearman）
  C. UC vs 正常：**深度分层标准化**后的检出率（关键——深度直接驱动检出）
  D. SNCA 专属：ENS 内部、与神经元/胶质 marker 的共检出
输出 tables/pd_panel_by_niche.csv, pd_panel_depth_std.csv, snca_ens_details.csv
"""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"; TAB = ROOT / "tables"

obs = pd.read_parquet(WORK / "obs_bins.parquet")
expr = np.load(WORK / "panel_expr.npy")
genes = (WORK / "panel_genes.txt").read_text(encoding="utf-8").split("\n")
gi = {g: i for i, g in enumerate(genes)}
det = expr > 0
obs["is_ens"] = obs["fine"] == "Enteric Neurons"

STRATA = [(0, 50), (50, 100), (100, 150), (150, 250), (250, 400), (400, 1e9)]
def stratum_idx(tc):
    for k, (lo, hi) in enumerate(STRATA):
        m = (tc >= lo) & (tc < hi)
        yield k, m

PD_GENES = ["SNCA", "LRRK2", "GBA", "CTSN", "CTSB", "SAT1", "LRP10", "PINK1",
            "TMEM175", "ASAH1", "IDUA", "PRKN", "ATP13A2", "GCH1", "RAB29", "BST1",
            "MCCC1", "DGKQ", "SREBF1", "CHCHD2", "FBXO7", "DNAJC13", "TMEM230"]
PD_GENES = [g for g in PD_GENES if g in gi]

# ---- A. niche × gene ----
rows = []
for niche, d in obs.groupby("fine"):
    idx = d.index.to_numpy()
    for g in PD_GENES:
        rows.append(dict(niche=niche, gene=g, n_bins=len(idx),
                         detection=float(det[idx, gi[g]].mean() * 100)))
niche_tab = pd.DataFrame(rows)
niche_tab.to_csv(TAB / "pd_panel_by_niche.csv", index=False, encoding="utf-8-sig")

# ---- B. 与髓系比例的关系 ----
rows = []
for g in PD_GENES:
    rho, p = stats.spearmanr(obs["tg_Myeloid"], expr[:, gi[g]])
    rows.append(dict(gene=g, spearman_vs_tangram_myeloid=rho, p=p, n=len(obs)))
mye = pd.DataFrame(rows).sort_values("spearman_vs_tangram_myeloid", ascending=False)
mye.to_csv(TAB / "pd_panel_myeloid_corr.csv", index=False, encoding="utf-8-sig")

# ---- C. 深度分层标准化的 UC vs 正常 ----
rows = []
tc = obs["total_counts"].to_numpy()
cond = obs["condition"].to_numpy()
sec = obs["batch"].to_numpy()
for g in PD_GENES:
    dv = det[:, gi[g]]
    # 全局分层权重
    w = {}
    for k, m in stratum_idx(tc):
        w[k] = int(m.sum())
    # 每切片 × 分层 检出率 → 加权平均
    for s in np.unique(sec):
        ms = sec == s
        num = 0.0; den = 0.0
        for k, m in stratum_idx(tc):
            mm = ms & m
            if mm.sum() == 0:
                continue
            num += w[k] * dv[mm].mean(); den += w[k]
        rows.append(dict(gene=g, section=s, condition=cond[ms][0],
                         depth_std_detection=num / max(den, 1e-9)))
dstd = pd.DataFrame(rows)
dstd.to_csv(TAB / "pd_panel_depth_std.csv", index=False, encoding="utf-8-sig")

# 组间汇总（中位数差 + 秩和）
summ = []
for g in PD_GENES:
    d = dstd[dstd.gene == g]
    uc = d[d.condition == "UC"]["depth_std_detection"].values
    nc = d[d.condition == "normal_colon"]["depth_std_detection"].values
    u = stats.mannwhitneyu(uc, nc, alternative="two-sided")
    summ.append(dict(gene=g, UC_median=float(np.median(uc)), normal_median=float(np.median(nc)),
                     delta=float(np.median(uc) - np.median(nc)), p_mwu=float(u.pvalue),
                     UC_vals=", ".join(f"{v:.3f}" for v in uc),
                     normal_vals=", ".join(f"{v:.3f}" for v in nc)))
sm = pd.DataFrame(summ).sort_values("delta", ascending=False)
sm.to_csv(TAB / "pd_panel_group_summary.csv", index=False, encoding="utf-8-sig")

# ---- D. SNCA 在 ENS 内 ----
ens = obs["is_ens"].to_numpy()
rows = []
for s in np.unique(sec):
    ms = (sec == s) & ens
    mu = (sec == s) & ~ens
    rows.append(dict(section=s, condition=cond[ms][0],
                     ens_n=int(ms.sum()), ens_snca=float(det[ms, gi["SNCA"]].mean() * 100),
                     nonens_n=int(mu.sum()), nonens_snca=float(det[mu, gi["SNCA"]].mean() * 100)))
snca = pd.DataFrame(rows)
snca.to_csv(TAB / "snca_ens_details.csv", index=False, encoding="utf-8-sig")

# SNCA 与神经元 marker 的共检出（在 ENS bins 内）
co = []
for g in ["VIP", "UCHL1", "GAL", "ELAVL4", "PRPH", "SNAP25", "S100B", "PLP1", "SOX10", "SAT1"]:
    if g not in gi:
        continue
    a = det[ens, gi["SNCA"]]; b = det[ens, gi[g]]
    co.append(dict(marker=g, snca_pos=int(a.sum()), marker_pos=int(b.sum()),
                   both=int((a & b).sum()),
                   pct_marker_pos_also_SNCA=float((a & b).sum() / max(b.sum(), 1) * 100),
                   pct_SNCA_pos_also_marker=float((a & b).sum() / max(a.sum(), 1) * 100),
                   fisher_p=float(stats.fisher_exact([[int((a&b).sum()), int((a&~b).sum())],
                                                      [int((~a&b).sum()), int((~a&~b).sum())]])[1])))
pd.DataFrame(co).to_csv(TAB / "snca_ens_coexpression.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 250)
print("=== A. PD 基因在 niche 中的检出率（前 12 行/选中基因）===")
print(niche_tab[niche_tab.gene.isin(["SNCA", "LRRK2", "GBA", "CTSB", "SAT1"])]
      .pivot(index="niche", columns="gene", values="detection").round(2).to_string())
print("\n=== B. 与髓系比例 Spearman ===")
print(mye.head(12).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("\n=== C. 深度标准化后 UC vs 正常 ===")
print(sm.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\n=== D. SNCA in ENS ===")
print(snca.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print("\n=== SNCA 共检出 ===")
print(pd.DataFrame(co).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
