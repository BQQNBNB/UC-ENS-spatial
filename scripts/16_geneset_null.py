# -*- coding: utf-8 -*-
"""16 · 复算 all-tissue 基因集置换零分布（供 Fig5B 作图）。

与 09_geneset_level_tests.py 的 all_tissue 口径完全一致：
  delta_g = median_sections(depth-stratified detection, UC) - median_sections(..., normal)
  置换：从 103 个面板基因里随机抽 22 个，2000 次，seed = 7（与 09 相同）
输出：
  tables/geneset_null_all_tissue.npy     2000 个随机集的 mean delta
  tables/geneset_null_all_tissue.csv     观测值/零分布摘要（自检用）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
TAB = ROOT / "tables"

rng = np.random.default_rng(7)

obs = pd.read_parquet(WORK / "obs_bins.parquet")
expr = np.load(WORK / "panel_expr.npy")
genes = (WORK / "panel_genes.txt").read_text(encoding="utf-8").split("\n")
print(f"bins={expr.shape[0]}  panel genes={len(genes)}  expr cols={expr.shape[1]}")

det = expr > 0
sec = obs["batch"].astype(str).to_numpy()
cond = obs["condition"].astype(str).to_numpy()
tc = obs["total_counts"].to_numpy()

q = np.quantile(tc, [0, .1, .25, .5, .75, .9, 1.0])
q[-1] += 1
strata = [((tc >= q[k]) & (tc < q[k + 1])) for k in range(len(q) - 1)]
w_all = [int(m.sum()) for m in strata]

sections = sorted(set(sec))
uc_sec = [s for s in sections if obs.loc[obs.batch == s, "condition"].iloc[0] == "UC"]
nc_sec = [s for s in sections if obs.loc[obs.batch == s, "condition"].iloc[0] != "UC"]

# rate[s, k, g]，与 09 的 dstd_gene 同口径（den 只累加有数据的层）
n_s, n_k, n_g = len(sections), len(strata), len(genes)
num = np.zeros((n_s, n_g), float)
den = np.zeros(n_s, float)
for si, s in enumerate(sections):
    smask = sec == s
    for k, m in enumerate(strata):
        mm = smask & m
        if not mm.any():
            continue
        num[si] += w_all[k] * det[mm].mean(axis=0)
        den[si] += w_all[k]
dstd = num / den[:, None]                     # (section, gene)

uc_i = [sections.index(s) for s in uc_sec]
nc_i = [sections.index(s) for s in nc_sec]
delta = np.median(dstd[uc_i], axis=0) - np.median(dstd[nc_i], axis=0)

PD_SET = {"SNCA", "LRRK2", "GBA", "CTSB", "SAT1", "LRP10", "PINK1", "TMEM175", "CHCHD2",
          "DNAJC13", "MCCC1", "ASAH1", "TMEM230", "IDUA", "PRKN", "ATP13A2", "GCH1",
          "RAB29", "BST1", "DGKQ", "SREBF1", "FBXO7"}
PD_SET &= set(genes)
is_pd = np.array([g in PD_SET for g in genes])
ok = np.isfinite(delta)
print(f"finite genes={ok.sum()}  PD={int((is_pd & ok).sum())}  other={int((~is_pd & ok).sum())}")

allv = delta[ok]
pdv = delta[ok & is_pd]
k = len(pdv)
perm = np.array([rng.choice(allv, k, replace=False).mean() for _ in range(2000)])
p_perm = float((perm <= pdv.mean()).mean())

pd.Series(perm).to_csv(TAB / "geneset_null_all_tissue.csv", index=False, header=["mean_delta_perm"])
np.save(TAB / "geneset_null_all_tissue.npy", perm)

summary = pd.DataFrame([dict(n_pd=k, n_other=int((~is_pd & ok).sum()),
                             pd_mean_delta=float(pdv.mean()),
                             other_mean_delta=float(delta[ok & ~is_pd].mean()),
                             p_perm=p_perm,
                             perm_sd=float(perm.std(ddof=1)),
                             perm_min=float(perm.min()), perm_max=float(perm.max()))])
summary.to_csv(TAB / "geneset_null_all_tissue_summary.csv", index=False, encoding="utf-8-sig")
print(summary.to_string(index=False))

# 与 09 的存档对比
ref = pd.read_csv(TAB / "geneset_level_tests.csv")
ref = ref[ref.compartment == "all_tissue"].iloc[0]
print("\n[09 存档] pd_mean=%.6f other_mean=%.6f p_perm=%.4f"
      % (ref.pd_mean_delta, ref.other_mean_delta, ref.p_perm))
print("[本次复算] pd_mean=%.6f other_mean=%.6f p_perm=%.4f"
      % (pdv.mean(), delta[ok & ~is_pd].mean(), p_perm))
print("Δ差异：pd=%.2e other=%.2e" % (abs(pdv.mean() - ref.pd_mean_delta),
                                    abs(delta[ok & ~is_pd].mean() - ref.other_mean_delta)))
