# -*- coding: utf-8 -*-
"""22 · 特异性对照（R1-2 第二部分）：淋巴组织是否比"同样聚簇、但不在真实位置的神经节"更靠近真实神经节？

为什么不用"随机黏膜下 bin 作参照"：ENS 是**聚簇**分布，随机均匀参照天然更靠近任何点，
会把比较变成"聚簇 vs 均匀"的几何对比（首版实测 Δ 恒为 +150~+456 µm，即此混杂）。
正确对照必须保留簇的大小、形状与分区归属，只改变位置。

设计（神经节位置平移零模型）
  1. 每张切片内，按 4-邻接把 ENS bin 连成神经节（≥3 bin，与正文定义一致）。
  2. 每次置换：把**每个神经节整体**平移一个随机偏移（U(±400 µm)），要求平移后 ≥90% 的 bin
     仍落在同一分区（黏膜下 + 固有肌层）；不满足则重抽该神经节的偏移。
  3. 统计量：淋巴 bin 到最近 ENS bin 的距离中位数。
  4. 200 次置换 → 零分布；观测值 = 真实神经节位置。
  判据：观测值显著小于零分布（z 明显为负）→ 淋巴组织特异性地贴近真实神经节；
        观测值落在零分布内（|z| 小）→ 无神经节特异性，只是"这一带组织本来就挨得近"。

输出：tables/specificity_ganglion_null.csv, specificity_ganglion_summary.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
WORK, TAB = ROOT / "work", ROOT / "tables"
LYM = ["Lymphoid Follicles / TLS", "Plasma Cells"]
ZONES = ("submucosa", "muscularis_propria")
N_DRAW = 200
MAX_TRY = 40
SEED = 20261115

obs = pd.read_parquet(WORK / "obs_bins.parquet",
                      columns=["batch", "condition", "fine", "zone", "array_row", "array_col", "x", "y"])
rng = np.random.default_rng(SEED)
FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])

rows = []
for sec, g in obs.groupby("batch", sort=True):
    cond = g["condition"].iloc[0]
    t = cKDTree(np.c_[g["x"], g["y"]])
    d, _ = t.query(np.c_[g["x"], g["y"]], k=2)
    upm = float(np.median(d[:, 1]) / 16.0)

    ar = g["array_row"].to_numpy().astype(int); ac = g["array_col"].to_numpy().astype(int)
    r0, c0 = ar.min(), ac.min()
    nr, nc = ar.max() - r0 + 1, ac.max() - c0 + 1
    xyz = np.c_[g["x"], g["y"]] / upm

    is_ens = (g["fine"] == "Enteric Neurons").to_numpy()
    is_lym = g["fine"].isin(LYM).to_numpy()
    izone = g["zone"].isin(ZONES).to_numpy()

    # 神经节标签（4-邻接连通分量，≥3 bin）
    lab = np.zeros((nr, nc), dtype=np.int32)
    lab[ar - r0, ac - c0] = 0
    ens_grid = np.zeros((nr, nc), dtype=bool)
    ens_grid[ar - r0, ac - c0] = is_ens
    comp, ncomp = ndimage.label(ens_grid, structure=FOUR)
    sizes = ndimage.sum(ens_grid, comp, range(1, ncomp + 1))
    keep_ids = [i + 1 for i, s in enumerate(sizes) if s >= 3]

    zone_pts = xyz[izone]
    zone_tree = cKDTree(zone_pts)
    lym_pts = xyz[is_lym]
    ens_pts = xyz[is_ens]

    # 分区栅格：保证平移后仍属于"与原神经节相同的分区"，避免改变分区构成
    zcat, zcode = np.unique(g["zone"].to_numpy(), return_inverse=True)
    zgrid = np.full((nr, nc), -1, dtype=np.int16)
    zgrid[ar - r0, ac - c0] = zcode.astype(np.int16)
    ztrees = {}
    for zi, zn in enumerate(zcat):
        m = g["zone"].to_numpy() == zn
        if m.sum() > 0:
            ztrees[zi] = cKDTree(xyz[m])

    # 每个神经节的坐标（并记录其所属分区）
    comps = []
    for cid in keep_ids:
        rr, cc = np.where(comp == cid)
        sel = np.zeros((nr, nc), dtype=bool)
        sel[rr, cc] = True
        m = sel[ar - r0, ac - c0] & is_ens
        if m.sum() >= 3:
            zid = int(pd.Series(zcode[m]).mode().iloc[0])
            comps.append((xyz[m], zid))
    if not comps or len(lym_pts) < 50:
        print(f"[{sec}] 跳过（神经节 {len(comps)}，淋巴 {len(lym_pts)}）")
        continue

    obs_med = float(np.median(cKDTree(ens_pts).query(lym_pts, k=1)[0]))
    null = np.empty(N_DRAW)
    for b in range(N_DRAW):
        pts = []
        for cp, zid in comps:
            tree_z = ztrees.get(zid, zone_tree)
            for _ in range(MAX_TRY):
                off = rng.uniform(-400, 400, size=2)
                cand = cp + off
                dd, _ = tree_z.query(cand, k=1)
                if (dd <= 20.0).mean() >= 0.9:
                    cand = cand[dd <= 20.0]
                    pts.append(cand)
                    break
        if not pts:
            null[b] = np.nan
            continue
        P = np.vstack(pts)
        null[b] = float(np.median(cKDTree(P).query(lym_pts, k=1)[0]))

    null = null[np.isfinite(null)]
    rows.append(dict(section=sec, condition=cond, n_ganglia=len(comps), n_ens=len(ens_pts), n_lym=len(lym_pts),
                     obs_med=obs_med, null_med=float(null.mean()), null_sd=float(null.std()),
                     delta_um=float(obs_med - null.mean()),
                     z=(obs_med - null.mean()) / (null.std() + 1e-12),
                     p_closer=float((null <= obs_med).mean()), n_draws=len(null)))
    print(f"[{sec}] {cond:13s} 神经节 {len(comps):3d}  obs={obs_med:6.1f}µm  null={null.mean():6.1f}µm  "
          f"Δ={rows[-1]['delta_um']:+6.1f}µm  z={rows[-1]['z']:+5.2f}", flush=True)

D = pd.DataFrame(rows)
D.to_csv(TAB / "specificity_ganglion_null.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 220)
print("\n=== 神经节位置平移零模型 ===")
print(D[["section", "condition", "n_ganglia", "obs_med", "null_med", "delta_um", "z"]].round(1).to_string(index=False))
print("\n按组汇总 Δ（负值 = 淋巴更贴近真实神经节）：")
print(D.groupby("condition")["delta_um"].agg(["median", "min", "max"]).round(1).to_string())
print("\n按组汇总 z：")
print(D.groupby("condition")["z"].agg(["median", "min", "max"]).round(2).to_string())
