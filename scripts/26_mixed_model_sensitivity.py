# -*- coding: utf-8 -*-
"""26 · 神经节距离的分层模型敏感性分析（R2-2 补充）。

审稿人 2 的原则性建议：若在同一张切片内以神经节为单位比较多个观测，应把切片当作更高层级单元。
本脚本给出三种并列的估计，全部以 318 个神经节的"到最近淋巴组织距离"为因变量：

  1. 混合效应模型（随机截距 = 切片，MixedLM）
  2. 以切片为聚类单位的稳健标准误 OLS（cluster-robust）
  3. 切片级精确置换检验（6 张切片，C(6,3)=20 种分组 → 最小单侧 p = 0.05）

三者都只作敏感性分析；主分析仍是切片级 n=3 vs 3。

输出：tables/mixed_model_sensitivity.csv, tables/mixed_model_details.txt
"""
from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"

d = pd.read_csv(TAB / "ganglia_to_lymphoid_distance_um.csv")
d["is_UC"] = (d.condition == "UC").astype(int)
d["log_dist"] = np.log10(d.dist_um.clip(lower=1))

lines = []
def out(s=""):
    print(s)
    lines.append(str(s))

out(f"神经节 {len(d)} 个；切片 {d.section.nunique()} 张；"
    f"每切片 {d.groupby('section').size().to_dict()}")
out(f"距离中位数：UC {d[d.is_UC==1].dist_um.median():.1f} µm，"
    f"对照 {d[d.is_UC==0].dist_um.median():.1f} µm")

rows = []

# ---------- 1. MixedLM（随机截距 = 切片） ----------
try:
    m = smf.mixedlm("log_dist ~ is_UC", d, groups=d["section"]).fit(reml=True)
    coef = m.params["is_UC"]; se = m.bse["is_UC"]; p = m.pvalues["is_UC"]
    re_var = float(m.cov_re.iloc[0, 0]); resid_var = float(m.scale)
    out(f"\n[1] MixedLM  log10(距离) ~ UC + (1|切片)")
    out(f"    β(UC) = {coef:+.4f}  SE {se:.4f}  P {p:.3f}")
    out(f"    切片间方差 {re_var:.4f}；残差方差 {resid_var:.4f}；"
        f"组内相关 ICC = {re_var/(re_var+resid_var):.3f}")
    out(f"    等效倍数变化 = 10^β = {10**coef:.2f}×")
    rows.append(dict(method="MixedLM (random intercept = section)", estimate=f"{10**coef:.2f}x",
                     ci_low=f"{10**(coef-1.96*se):.2f}x", ci_high=f"{10**(coef+1.96*se):.2f}x",
                     p=round(float(p), 3), note="6 clusters; variance components unstable"))
except Exception as e:  # noqa: BLE001
    out(f"[1] MixedLM 失败：{e}")

# ---------- 2. 聚类稳健 OLS ----------
ols = smf.ols("log_dist ~ is_UC", d).fit(cov_type="cluster", cov_kwds={"groups": d["section"]})
coef = ols.params["is_UC"]; se = ols.bse["is_UC"]; p = ols.pvalues["is_UC"]
out(f"\n[2] OLS + 切片聚类稳健标准误")
out(f"    β(UC) = {coef:+.4f}  SE {se:.4f}  P {p:.3f}  （等效 {10**coef:.2f}×）")
rows.append(dict(method="OLS, cluster-robust by section", estimate=f"{10**coef:.2f}x",
                 ci_low=f"{10**(coef-1.96*se):.2f}x", ci_high=f"{10**(coef+1.96*se):.2f}x",
                 p=round(float(p), 3), note="6 clusters"))

# ---------- 3. 切片级精确置换 ----------
sec_med = d.groupby(["section", "is_UC"])["dist_um"].median().reset_index()
vals = sec_med.dist_um.to_numpy(); lab = sec_med.is_UC.to_numpy()
obs = np.median(vals[lab == 1]) - np.median(vals[lab == 0])
n1 = int(lab.sum()); idx = np.arange(len(vals))
diffs = []
for comb in itertools.combinations(idx, n1):
    m1 = np.zeros(len(vals), bool); m1[list(comb)] = True
    diffs.append(np.median(vals[m1]) - np.median(vals[~m1]))
diffs = np.array(diffs)
p_perm = float((np.abs(diffs) >= abs(obs)).mean())
out(f"\n[3] 切片级精确置换（C(6,3)=20 种分组）")
out(f"    观测差值（UC − 对照，中位距离）= {obs:+.1f} µm")
out(f"    全部 20 种分组的差值范围 {diffs.min():+.1f} ~ {diffs.max():+.1f} µm")
out(f"    双侧精确 P = {p_perm:.3f}（该设计的最小可能值 = 0.100）")
rows.append(dict(method="Section-level exact permutation (all 20 splits)", estimate=f"{obs:+.1f} µm",
                 ci_low="", ci_high="", p=round(p_perm, 3),
                 note="minimum attainable two-sided p = 0.100"))

pd.DataFrame(rows).to_csv(TAB / "mixed_model_sensitivity.csv", index=False, encoding="utf-8-sig")
(TAB / "mixed_model_details.txt").write_text("\n".join(lines), encoding="utf-8")
out("\n已保存 tables/mixed_model_sensitivity.csv / mixed_model_details.txt")
