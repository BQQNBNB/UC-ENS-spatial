"""09 · 基因集水平检验：PD 基因组是否整体偏向"UC 更低"？

逐基因 n=3v3 的功效极低（p 下限 0.1），改用基因集水平：
  delta_g = 深度标准化检出率(UC) − 深度标准化检出率(正常)   （每基因一个数）
  检验：PD 组的 delta 分布 vs 非 PD 组（Mann–Whitney）＋ 置换检验
再按隔室重复（每个 niche 内比较 PD 组 vs 该 niche 的其他面板基因）。
输出 tables/geneset_level_tests.csv
"""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"; TAB = ROOT / "tables"
rng = np.random.default_rng(7)

obs = pd.read_parquet(WORK / "obs_bins.parquet")
expr = np.load(WORK / "panel_expr.npy")
genes = (WORK / "panel_genes.txt").read_text(encoding="utf-8").split("\n")
gi = {g: i for i, g in enumerate(genes)}
det = expr > 0
sec = obs["batch"].astype(str).to_numpy()
cond = obs["condition"].astype(str).to_numpy()
tc = obs["total_counts"].to_numpy()
uc_sec = np.array([s for s in np.unique(sec) if obs.loc[obs.batch == s, "condition"].iloc[0] == "UC"])
nc_sec = np.array([s for s in np.unique(sec) if obs.loc[obs.batch == s, "condition"].iloc[0] != "UC"])

PD_SET = {"SNCA", "LRRK2", "GBA", "CTSB", "SAT1", "LRP10", "PINK1", "TMEM175", "CHCHD2",
          "DNAJC13", "MCCC1", "ASAH1", "TMEM230", "IDUA", "PRKN", "ATP13A2", "GCH1",
          "RAB29", "BST1", "DGKQ", "SREBF1", "FBXO7"}
PD_SET &= set(genes)

q = np.quantile(tc, [0, .1, .25, .5, .75, .9, 1.0]); q[-1] += 1
def strata(mask):
    for k in range(len(q) - 1):
        yield k, mask & (tc >= q[k]) & (tc < q[k + 1])
w_all = {k: int(m.sum()) for k, m in strata(np.ones(len(tc), bool))}

def dstd_gene(gi_, mask):
    num = den = 0.0
    for k, m in strata(mask):
        if m.sum() == 0:
            continue
        num += w_all[k] * det[m, gi_].mean(); den += w_all[k]
    return num / max(den, 1e-9)

def deltas(mask):
    """每个基因的 UC−正常（两侧都是切片深度标准化后取中位）"""
    out = {}
    for g in genes:
        u = np.median([dstd_gene(gi[g], mask & (sec == s)) for s in uc_sec])
        n = np.median([dstd_gene(gi[g], mask & (sec == s)) for s in nc_sec])
        out[g] = u - n
    return pd.Series(out)

def report(name, mask):
    d = deltas(mask)
    d = d[np.isfinite(d)]
    pdv = d[[g for g in d.index if g in PD_SET]]
    otv = d[[g for g in d.index if g not in PD_SET]]
    if len(pdv) < 5 or len(otv) < 5:
        return None
    u = stats.mannwhitneyu(pdv, otv, alternative="less")   # 单侧：PD 更负
    # 置换：从全部基因里随机抽同样大小的集，看 Δ 中位数
    allv = d.values; k = len(pdv)
    perm = np.array([rng.choice(allv, k, replace=False).mean() for _ in range(2000)])
    p_perm = float((perm <= pdv.mean()).mean())
    return dict(compartment=name, n_pd=len(pdv), n_other=len(otv),
                pd_mean_delta=float(pdv.mean()), other_mean_delta=float(otv.mean()),
                p_mwu_one_sided=float(u.pvalue), p_perm=p_perm,
                pd_genes_below=", ".join(sorted(pdv[pdv < 0].index)))

rows = [report("all_tissue", np.ones(len(tc), bool))]
for niche in sorted(obs["fine"].unique()):
    mask = (obs["fine"] == niche).to_numpy()
    if mask.sum() < 500:
        continue
    r = report(niche, mask)
    if r:
        rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(TAB / "geneset_level_tests.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 90)
print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\n注：p_mwu 单侧（PD 组 delta 更负）；p_perm 为 2000 次随机基因集置换。")
print("完成")
