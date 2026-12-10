"""08 · 全局检出率对照：UC 里 PD 基因"变低"是特异的还是全局技术效应？

做法：把面板基因分成三组——PD 组、对照高表达组（管家/高丰度）、其他组，
逐切片算深度分层标准化检出率，再看 PD/对照 的**比值**在 UC vs 正常间的差异。
如果 PD 组的下降只是全局下移的一部分，比值应无差异。
输出 tables/global_detection_control.csv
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
sec = obs["batch"].astype(str).to_numpy()
cond = obs["condition"].to_numpy()
tc = obs["total_counts"].to_numpy()

PD = [g for g in ["SNCA", "LRRK2", "GBA", "CTSB", "SAT1", "LRP10", "PINK1", "TMEM175",
                  "CHCHD2", "DNAJC13", "MCCC1", "ASAH1", "TMEM230", "IDUA", "PRKN",
                  "ATP13A2", "GCH1", "RAB29", "BST1", "DGKQ", "SREBF1", "FBXO7"] if g in gi]
CTRL = [g for g in ["EPCAM", "COL1A1", "COL3A1", "DCN", "PECAM1", "VWF", "ACTA2", "DES",
                    "LYZ", "MS4A1", "JCHAIN", "MUC2", "ACTG2", "MYH11", "PTPRC", "CD68"]
        if g in gi]
OTHER = [g for g in genes if g not in PD and g not in CTRL]
print(f"PD {len(PD)} | 对照 {len(CTRL)} | 其他 {len(OTHER)}")

# 深度分层（全组织分位数）
q = np.quantile(tc, [0, .1, .25, .5, .75, .9, 1.0]); q[-1] += 1

def strata(tc_arr, mask):
    for k in range(len(q) - 1):
        yield k, mask & (tc_arr >= q[k]) & (tc_arr < q[k + 1])

w_all = {k: int(m.sum()) for k, m in strata(tc, np.ones(len(tc), bool))}

def dstd(group_idx, mask):
    num = den = 0.0
    for k, m in strata(tc, mask):
        if m.sum() == 0:
            continue
        sub = det[np.ix_(np.where(m)[0], group_idx)]
        num += w_all[k] * sub.mean(); den += w_all[k]
    return num / max(den, 1e-9)

PD_idx = [gi[g] for g in PD]; C_idx = [gi[g] for g in CTRL]; O_idx = [gi[g] for g in OTHER]
allm = np.ones(len(tc), bool)
rows = []
for s in np.unique(sec):
    m = sec == s
    rows.append(dict(section=s, condition=cond[m][0],
                     pd=dstd(PD_idx, m), ctrl=dstd(C_idx, m), other=dstd(O_idx, m)))
df = pd.DataFrame(rows)
df["pd_ctrl_ratio"] = df["pd"] / df["ctrl"]
df["all_detection"] = None
# 全基因整体检出率（用全部 18085 基因的稀疏矩阵太贵，用面板 103 基因做代理）
df["panel_detection"] = [dstd(list(range(len(genes))), sec == s) for s in np.unique(sec)]
df.to_csv(TAB / "global_detection_control.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

for col in ["pd", "ctrl", "other", "pd_ctrl_ratio", "panel_detection"]:
    uc = df[df.condition == "UC"][col].values; nc = df[df.condition == "normal_colon"][col].values
    p = stats.mannwhitneyu(uc, nc, alternative="two-sided").pvalue
    sep = (uc.min() > nc.max() or nc.min() > uc.max())
    print(f"{col:16} UC {np.median(uc):.4f} vs norm {np.median(nc):.4f}  Δ{np.median(uc)-np.median(nc):+.4f}  P={p:.3f} {'★分离' if sep else ''}")
