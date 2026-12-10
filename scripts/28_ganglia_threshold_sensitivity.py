# -*- coding: utf-8 -*-
"""28 · 神经节重建的阈值敏感性（R1-3 后半部分）。

正文用"≥3 个相邻 ENS bin"定义神经节。本脚本把阈值换成 2/3/4/5/8 重算，
看两件事是否改变：
  A. 神经节数量与大小；
  B. 下游结果——黏膜下神经节到最近淋巴组织的距离中位数，以及两组是否仍完全分离。

注：§3.3 的 z 统计量用的是**全部 ENS bin**、不经过神经节重建，因此对阈值不敏感；
    受阈值影响的只有神经节层面的指标（数量、距离、§3.5 的桥接分析）。

输出：tables/ganglia_threshold_sensitivity.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
WORK, TAB = ROOT / "work", ROOT / "tables"
LYM = ["Lymphoid Follicles / TLS", "Plasma Cells"]
FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
THRESH = [2, 3, 4, 5, 8]

obs = pd.read_parquet(WORK / "obs_bins.parquet",
                      columns=["batch", "condition", "fine", "zone", "array_row", "array_col", "x", "y"])

rows = []
for sec, g in obs.groupby("batch", sort=True):
    cond = g["condition"].iloc[0]
    t = cKDTree(np.c_[g["x"], g["y"]])
    d, _ = t.query(np.c_[g["x"], g["y"]], k=2)
    upm = float(np.median(d[:, 1]) / 16.0)          # 坐标单位/µm

    ar = g["array_row"].to_numpy(int); ac = g["array_col"].to_numpy(int)
    r0, c0 = ar.min(), ac.min()
    nr, nc = ar.max() - r0 + 1, ac.max() - c0 + 1
    is_ens = (g["fine"] == "Enteric Neurons").to_numpy()
    xyz = np.c_[g["x"], g["y"]] / upm

    grid = np.zeros((nr, nc), bool)
    grid[ar - r0, ac - c0] = is_ens
    comp, ncomp = ndimage.label(grid, structure=FOUR)
    sizes = ndimage.sum(grid, comp, range(1, ncomp + 1))

    lym = g["fine"].isin(LYM).to_numpy()
    tree_lym = cKDTree(xyz[lym])
    zone_arr = g["zone"].to_numpy()

    for th in THRESH:
        keep = [i + 1 for i, s in enumerate(sizes) if s >= th]
        n_sub, dists = 0, []
        for cid in keep:
            rr, cc = np.where(comp == cid)
            mask = np.zeros((nr, nc), bool); mask[rr, cc] = True
            m = mask[ar - r0, ac - c0] & is_ens
            if m.sum() < th:
                continue
            z_ = pd.Series(zone_arr[m]).mode().iloc[0]
            if z_ != "submucosa":
                continue
            n_sub += 1
            cent = xyz[m].mean(0)
            dists.append(float(tree_lym.query(cent, k=1)[0]))
        rows.append(dict(threshold=th, section=sec, condition=cond,
                         n_ganglia=len(keep), n_submucosal=n_sub,
                         median_size_bins=float(np.median([sizes[i - 1] for i in keep])),
                         median_area_um2=float(np.median([sizes[i - 1] for i in keep]) * 256),
                         median_dist_sub_um=float(np.median(dists)) if dists else np.nan))
    print(f"{sec} {cond}: 阈值 {THRESH} → {[r['n_ganglia'] for r in rows[-len(THRESH):]]}", flush=True)

D = pd.DataFrame(rows)
D.to_csv(TAB / "ganglia_threshold_sensitivity.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 220)
print("\n=== 神经节数量 ===")
print(D.pivot_table(index="threshold", columns="section", values="n_ganglia").to_string())
print("\n=== 黏膜下神经节到最近淋巴组织的中位距离（µm）===")
print(D.pivot_table(index="threshold", columns=["condition", "section"],
                    values="median_dist_sub_um").round(1).to_string())

print("\n=== 各组中位距离与是否完全分离 ===")
out = []
for th, sub in D.groupby("threshold"):
    uc = sub[sub.condition == "UC"].median_dist_sub_um.dropna()
    nc = sub[sub.condition == "normal_colon"].median_dist_sub_um.dropna()
    out.append(dict(threshold=th, n_ganglia=int(sub.n_ganglia.sum()),
                    UC_median_um=round(float(uc.median()), 1),
                    control_median_um=round(float(nc.median()), 1),
                    separated=bool(uc.max() < nc.min()),
                    UC_values=", ".join(f"{v:.0f}" for v in uc),
                    control_values=", ".join(f"{v:.0f}" for v in nc)))
print(pd.DataFrame(out).to_string(index=False))
