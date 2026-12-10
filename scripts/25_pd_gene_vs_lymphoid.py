# -*- coding: utf-8 -*-
"""25 · PD 基因表达是否随"神经节–淋巴组织距离"变化（R1-4 桥接分析）。

审稿人问：UC 的 ENS 内部，PD 相关基因的表达是否随淋巴 bin 与神经节的邻近程度而变化？
做法：把 318 个神经节的 PD 基因检出率与"到最近淋巴组织的距离"（真实 µm）合并，
      逐切片算 Spearman 相关（切片内比较，避免跨切片批次混杂），并做距离三分位比较。
      每组只有 3 张切片，故只报告逐切片方向是否一致，不做组间检验。

输入：tables/ganglia_panel_scores.csv, tables/ganglia_to_lymphoid_distance_um.csv
输出：tables/pd_gene_vs_lymphoid_proximity.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"

g = pd.read_csv(TAB / "ganglia_panel_scores.csv")
w = g.pivot_table(index="ganglion", columns="panel", values="detect")
PD = ["SNCA", "LRRK2", "GBA", "CTSB", "SAT1", "LRP10"]
w["PD_mean"] = w[PD].mean(axis=1)

d = pd.read_csv(TAB / "ganglia_to_lymphoid_distance_um.csv")
df = d.merge(w.reset_index(), on="ganglion", how="inner")
df["PD_mean"] = df[PD].mean(axis=1)
print(f"神经节 {len(df)} 个（应有 318）")

rows = []
for sec, sub in df.groupby("section"):
    cond = sub.condition.iloc[0]
    for gene in ["SNCA", "LRRK2", "PD_mean"]:
        rho, p = spearmanr(sub.dist_um, sub[gene])
        rows.append(dict(section=sec, condition=cond, gene=gene, n=len(sub),
                         spearman_rho=float(rho), p=float(p)))
R = pd.DataFrame(rows)
R.to_csv(TAB / "pd_gene_vs_lymphoid_proximity.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 200)
print("\n=== 逐切片 Spearman（距离 vs PD 基因检出率；负值 = 越近越高）===")
print(R.pivot_table(index=["gene", "section"], columns="condition",
                    values="spearman_rho").round(3).to_string())

print("\n=== 按距离三分位（每组内）===")
out = []
for (sec, cond), sub in df.groupby(["section", "condition"]):
    q = pd.qcut(sub.dist_um, 3, labels=["near", "mid", "far"])
    for gene in ["SNCA", "LRRK2", "PD_mean"]:
        m = sub.groupby(q, observed=False)[gene].mean()
        out.append(dict(section=sec, condition=cond, gene=gene,
                        near=float(m["near"]), mid=float(m["mid"]), far=float(m["far"]),
                        far_minus_near=float(m["far"] - m["near"])))
T = pd.DataFrame(out)
print(T.round(3).to_string(index=False))

print("\n=== 组内一致性：far − near（正 = 远处更高，负 = 近处更高）===")
print(T.groupby(["condition", "gene"])["far_minus_near"]
      .agg(["min", "median", "max"]).round(3).to_string())

# 亚黏膜下神经节单独看一次（距离定义更贴题）
sub_zone = df[(df.zone == "submucosa") & (df.n_bins >= 5)]
rows = []
for sec, sub in sub_zone.groupby("section"):
    rho, p = spearmanr(sub.dist_um, sub.SNCA)
    rows.append(dict(section=sec, condition=sub.condition.iloc[0], n=len(sub),
                     rho_SNCA=float(rho), p=float(p)))
print("\n=== 仅黏膜下神经节（≥5 bin）：SNCA vs 距离 ===")
print(pd.DataFrame(rows).round(3).to_string(index=False))
