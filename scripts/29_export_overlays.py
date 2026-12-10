# -*- coding: utf-8 -*-
"""29 · 导出 H&E + 神经节重建叠加图（供作者人工核对，R1-3 选项 A）。

产出：
  v3/figures/overlay/<section>_overlay.png   整张切片总览
  v3/figures/overlay/ganglia_crops.png       30 个随机神经节的放大拼图

坐标：obsm/spatial 为 full-res 像素（0.5047 µm/px）；hires = fullres × tissue_hires_scalef。
"""
from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
H5 = ROOT / "integrated_square_016um_harmony_leiden.with_spatial_zone.leiden_r1.2.annotated.with_tangram.h5ad"
OUT = ROOT / "v3" / "figures" / "overlay"
OUT.mkdir(parents=True, exist_ok=True)
FOUR = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])

obs = pd.read_parquet(WORK / "obs_bins.parquet",
                      columns=["batch", "condition", "fine", "array_row", "array_col", "x", "y"])
rng = np.random.default_rng(20261117)

f = h5py.File(H5, "r")
crops = []
for sec, g in obs.groupby("batch", sort=True):
    cond = g["condition"].iloc[0]
    img = f["uns/spatial"][sec]["images/hires"][:]
    sc = float(f["uns/spatial"][sec]["scalefactors/tissue_hires_scalef"][()])
    H, W = img.shape[:2]

    ar = g["array_row"].to_numpy(int); ac = g["array_col"].to_numpy(int)
    r0, c0 = ar.min(), ac.min()
    nr, nc = ar.max() - r0 + 1, ac.max() - c0 + 1
    is_ens = (g["fine"] == "Enteric Neurons").to_numpy()
    grid = np.zeros((nr, nc), bool); grid[ar - r0, ac - c0] = is_ens
    comp, ncomp = ndimage.label(grid, structure=FOUR)
    sizes = ndimage.sum(grid, comp, range(1, ncomp + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s >= 3]

    # hires 像素坐标：行 ↔ x，列 ↔ y（已用图像尺寸核对）
    row = g["x"].to_numpy() * sc
    col = g["y"].to_numpy() * sc

    fig, ax = plt.subplots(figsize=(8, 8 * H / W))
    ax.imshow(img, cmap=None)
    ax.scatter(col[is_ens], row[is_ens], s=1.2, c="lime", lw=0)
    for k, cid in enumerate(keep):
        rr, cc = np.where(comp == cid)
        sel = np.zeros((nr, nc), bool); sel[rr, cc] = True
        m = sel[ar - r0, ac - c0] & is_ens
        if m.sum() == 0:
            continue
        ax.text(col[m].mean(), row[m].mean(), str(k), fontsize=3, color="yellow", ha="center", va="center")
        # 采样用于放大拼图
        if len(crops) < 200 and rng.random() < 0.30:
            crops.append(dict(section=sec, condition=cond, gid=k, n=int(m.sum()),
                              row=row[m], col=col[m], img=img))
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{sec}  ({cond})  —  {len(keep)} ganglia", fontsize=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / f"{sec}_overlay.png", dpi=220)
    plt.close(fig)
    print(f"{sec}: {len(keep)} ganglia, image {H}x{W}", flush=True)

# ---- 30 个放大拼图 ----
pick = list(rng.choice(len(crops), size=min(30, len(crops)), replace=False))
fig, axes = plt.subplots(5, 6, figsize=(13, 11))
for ax, i in zip(axes.ravel(), pick):
    c = crops[i]
    rad = 120  # hires 像素半径 ≈ 120/0.1314*0.5047 ≈ 460 µm？实际按像素取
    r0_, r1_ = int(c["row"].mean() - rad), int(c["row"].mean() + rad)
    c0_, c1_ = int(c["col"].mean() - rad), int(c["col"].mean() + rad)
    r0_, c0_ = max(r0_, 0), max(c0_, 0)
    r1_ = min(r1_, c["img"].shape[0]); c1_ = min(c1_, c["img"].shape[1])
    ax.imshow(c["img"][r0_:r1_, c0_:c1_])
    ax.scatter(c["col"] - c0_, c["row"] - r0_, s=8, facecolors="none", edgecolors="lime", lw=.8)
    ax.set_title(f"{c['section'][:6]} g{c['gid']} ({c['n']} bins)", fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Reconstructed ganglia on registered H&E (green outline = ENS bins of that ganglion)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "ganglia_crops.png", dpi=200)
pd.DataFrame([dict(section=crops[i]["section"], condition=crops[i]["condition"],
                   ganglion=crops[i]["gid"], n_bins=crops[i]["n"],
                   identifiable="", note="") for i in pick]) \
    .to_csv(ROOT / "v3" / "ganglia_checklist.csv", index=False, encoding="utf-8-sig")
plt.close(fig)
f.close()
print("done →", OUT)
