# -*- coding: utf-8 -*-
"""21 · 神经节→淋巴组织距离重算（真实 µm）。

背景：obsm/spatial 的坐标单位是 0.5047 µm（最近邻 31.71 单位 = 16 µm bin），
旧表 `tables/ganglia_to_lymphoid_distance.csv` 的 `dist_um` 实际是坐标单位，
被当成 µm 写进了正文（93 / 239 µm 等）。本脚本按真实 µm 重算，并核对与旧表的换算关系。

输出
  tables/ganglia_to_lymphoid_distance_um.csv   逐神经节（真实 µm）
  tables/ganglia_distance_um_summary.csv       逐切片汇总（中位数、≤100/200 µm 比例）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
WORK, TAB = ROOT / "work", ROOT / "tables"
LYM = ["Lymphoid Follicles / TLS", "Plasma Cells"]

obs = pd.read_parquet(WORK / "obs_bins.parquet",
                      columns=["batch", "condition", "fine", "array_row", "array_col", "x", "y"])
gg = pd.read_csv(TAB / "ganglia.csv")
old = pd.read_csv(TAB / "ganglia_to_lymphoid_distance.csv")

out = []
for sec, g in obs.groupby("batch"):
    ar = g["array_row"].to_numpy(float)
    ac = g["array_col"].to_numpy(float)
    A = np.c_[ar, ac, np.ones(len(g))]
    cx, *_ = np.linalg.lstsq(A, g["x"].to_numpy(), rcond=None)
    cy, *_ = np.linalg.lstsq(A, g["y"].to_numpy(), rcond=None)

    t = cKDTree(np.c_[g["x"], g["y"]])
    d, _ = t.query(np.c_[g["x"], g["y"]], k=2)
    upm = float(np.median(d[:, 1]) / 16.0)          # 坐标单位 / µm

    lym = g["fine"].isin(LYM).to_numpy()
    lym_um = np.c_[g["x"].to_numpy()[lym], g["y"].to_numpy()[lym]] / upm
    tree_lym = cKDTree(lym_um)

    gs = gg[gg.section == sec]
    gx = (cx[0] * gs.row_centroid.to_numpy() + cx[1] * gs.col_centroid.to_numpy() + cx[2]) / upm
    gy = (cy[0] * gs.row_centroid.to_numpy() + cy[1] * gs.col_centroid.to_numpy() + cy[2]) / upm
    dist_um = tree_lym.query(np.c_[gx, gy], k=1)[0]

    cond = g["condition"].iloc[0]
    for i, (_, row) in enumerate(gs.iterrows()):
        out.append(dict(ganglion=row.ganglion, section=sec, condition=cond, zone=row.zone,
                        n_bins=int(row.n_bins), area_um2=float(row.area_um2),
                        dist_um=float(dist_um[i]), upm=upm))

D = pd.DataFrame(out)
D.to_csv(TAB / "ganglia_to_lymphoid_distance_um.csv", index=False, encoding="utf-8-sig")

# 与旧表核对：旧表只有逐切片汇总，用"中位数比值"验证旧值是否为坐标单位
old_med = old.groupby("section")["dist_um"].median().rename("old_median")
new_med = D.groupby("section")["dist_um"].median().rename("new_median")
cmp = pd.concat([old_med, new_med], axis=1).dropna()
cmp["ratio"] = cmp.old_median / cmp.new_median
print(f"旧表/新表 中位距离比值：{cmp.ratio.min():.3f}–{cmp.ratio.max():.3f}（≈1.982 即确认旧表用的是坐标单位）")
print(cmp.round(3).to_string())

rows = []
for (sec, cond), d in D.groupby(["section", "condition"]):
    s = d[d.zone == "submucosa"]
    rows.append(dict(section=sec, condition=cond,
                     n_ganglia=len(d), n_submucosal=len(s),
                     median_all=float(d.dist_um.median()),
                     median_submucosal=float(s.dist_um.median()) if len(s) else np.nan,
                     frac_all_within100=float((d.dist_um <= 100).mean()),
                     frac_all_within200=float((d.dist_um <= 200).mean())))
S = pd.DataFrame(rows)
S.to_csv(TAB / "ganglia_distance_um_summary.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 220)
print("\n=== 逐切片（真实 µm）===")
print(S.round(1).to_string(index=False))
print("\n=== 亚黏膜下神经节中位距离（仅黏膜下）===")
print(S[["section", "condition", "median_submucosal"]].round(1).to_string(index=False))
print("\n=== 全部神经节：≤200 µm 比例 ===")
print(S[["section", "condition", "frac_all_within200"]].round(3).to_string(index=False))
