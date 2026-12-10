"""07 · 深度匹配的 ENS 转录状态 + 隔室内 PD 基因比较（Phase 3/4 的关键校正分析）。

A. ENS bins（7,601）内：神经元/胶质 marker 的深度分层标准化检出率，UC vs 正常（3v3）
B. 隔室内 PD 基因：只在同一 niche 内部比较 UC vs 正常（排除"细胞组成变化"这一混杂）
输出 tables/ens_state_depth_std.csv, tables/pd_within_niche.csv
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
ens = (obs["fine"] == "Enteric Neurons").to_numpy()
sec = obs["batch"].astype(str).to_numpy()
cond = obs["condition"].to_numpy()
tc = obs["total_counts"].to_numpy()

# ENS 内部深度分层（用 ENS bins 自身的分位数，保证每层都有人）
q = np.quantile(tc[ens], [0, .2, .4, .6, .8, 1.0])
q[-1] += 1
print("ENS 深度分层边界:", np.round(q, 0))


def strata(tc_arr, mask):
    """返回 [(层号, 层内 mask)]，层边界固定为 ENS 分位数。"""
    for k in range(len(q) - 1):
        yield k, mask & (tc_arr >= q[k]) & (tc_arr < q[k + 1])


def depth_std_rate(dv, mask):
    """在 mask 内的深度分层标准化检出率（权重 = ENS 全体该层的 bin 数）。"""
    w_all = {k: int((m).sum()) for k, m in strata(tc, ens)}
    num = den = 0.0
    for k, m in strata(tc, mask):
        if m.sum() == 0:
            continue
        num += w_all[k] * dv[m].mean(); den += w_all[k]
    return num / max(den, 1e-9)


MARKERS = ["ELAVL4", "UCHL1", "SNAP25", "SYT1", "PRPH", "NEFL", "NEFM", "GAP43",
           "VIP", "GAL", "NOS1", "TAC1", "SST", "CALB2", "CHAT",
           "S100B", "PLP1", "SOX10", "MPZ", "ERBB3", "EDNRB",
           "SNCA", "SAT1", "CTSB", "LRRK2"]
MARKERS = [g for g in MARKERS if g in gi]

rows = []
for g in MARKERS:
    dv = det[:, gi[g]]
    for s in np.unique(sec):
        m = (sec == s) & ens
        rows.append(dict(gene=g, section=s, condition=cond[m][0],
                         depth_std_det=depth_std_rate(dv, m)))
A = pd.DataFrame(rows)
A.to_csv(TAB / "ens_state_depth_std.csv", index=False, encoding="utf-8-sig")

print("\n=== A. ENS 内部：深度标准化检出率（每行 3 个 UC vs 3 个正常）===")
for g in MARKERS:
    d = A[A.gene == g]
    uc = d[d.condition == "UC"]["depth_std_det"].values
    nc = d[d.condition == "normal_colon"]["depth_std_det"].values
    p = stats.mannwhitneyu(uc, nc, alternative="two-sided").pvalue
    sep = "★完全分离" if (uc.min() > nc.max() or nc.min() > uc.max()) else ""
    print(f"{g:8} UC {np.median(uc)*100:5.2f}%  norm {np.median(nc)*100:5.2f}%  "
          f"Δ{np.median(uc)-np.median(nc):+.4f}  P={p:.3f} {sep}")

# ---- B. 隔室内 PD 基因 ----
PD = ["SNCA", "LRRK2", "GBA", "CTSB", "SAT1", "LRP10", "PINK1", "TMEM175",
      "CHCHD2", "DNAJC13", "MCCC1", "ASAH1", "TMEM230", "IDUA"]
PD = [g for g in PD if g in gi]
NICHES = ["Activated Macrophages", "Mature Enterocytes", "Goblet Cells",
          "Lymphoid Follicles / TLS", "Enteric Neurons"]
rows = []
for niche in NICHES:
    mn = (obs["fine"] == niche).to_numpy()
    if mn.sum() < 200:
        continue
    for g in PD:
        dv = det[:, gi[g]]
        for s in np.unique(sec):
            m = mn & (sec == s)
            rows.append(dict(niche=niche, gene=g, section=s, condition=cond[m][0],
                             n_bins=int(m.sum()),
                             depth_std_det=depth_std_rate(dv, m) if m.sum() else np.nan))
B = pd.DataFrame(rows).dropna()
B.to_csv(TAB / "pd_within_niche.csv", index=False, encoding="utf-8-sig")

print("\n=== B. 隔室内 UC vs 正常（深度标准化，P<0.15 或完全分离者）===")
out = []
for (niche, g), d in B.groupby(["niche", "gene"]):
    uc = d[d.condition == "UC"]["depth_std_det"].values
    nc = d[d.condition == "normal_colon"]["depth_std_det"].values
    if len(uc) < 3 or len(nc) < 3:
        continue
    p = stats.mannwhitneyu(uc, nc, alternative="two-sided").pvalue
    sep = (uc.min() > nc.max() or nc.min() > uc.max())
    if p < 0.15 or sep:
        out.append(dict(niche=niche, gene=g, UC=float(np.median(uc)), normal=float(np.median(nc)),
                        delta=float(np.median(uc) - np.median(nc)), p=p, separated=sep))
o = pd.DataFrame(out).sort_values(["niche", "p"])
print(o.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
o.to_csv(TAB / "pd_within_niche_hits.csv", index=False, encoding="utf-8-sig")
print("\n完成")
