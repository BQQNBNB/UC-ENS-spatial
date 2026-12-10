# -*- coding: utf-8 -*-
"""20 · 空间隔离检验重做（R2-3 / R2-4）：掩膜约束零模型 + 单位修正。

修正两处原有问题
  1) **单位**：obsm/spatial 是 0.5047 µm 单位的图像坐标（最近邻 31.71 单位 = 16 µm bin），
     旧脚本把 µm 半径直接套在这套坐标上，实际半径只有标称值的约 1/1.982。本脚本统一换算为真实 µm。
  2) **组织掩膜**：旧脚本在整张切片的矩形边界框上环形回绕，会把免疫 bin 搬到无组织区域或跨分区
     （填充率仅 47–70%）。本脚本用 bin 占据栅格作掩膜，落入掩膜外的点**重指派到最近的具组织 bin**。

三个零模型（每张切片 × 免疫类别）
  torus_whole —— 整片掩膜约束环形平移（主分析）：网格整数偏移 + 回绕，掩膜外点重指派。
  torus_zone  —— 分区匹配的掩膜环形平移：只取 黏膜下 + 固有肌层 的 bin（免疫与 ENS 同步限制），
                 在该子掩膜上平移。用于回答"分区特异性零模型是否考虑过"。
  rotate      —— 随机旋转（替代随机化策略）：绕质心随机角度旋转，掩膜外点重指派。

统计量：免疫 bin 中距最近 ENS bin ≤ R 的比例（R = 40/80/160 µm）与距离中位数（µm）。

输出
  tables/segregation_masked.csv, segregation_masked_summary.csv, segregation_observed_um.csv

用法：python scripts/20_segregation_masked.py [--perms 1000] [--rotate-perms 500]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
TAB = ROOT / "tables"

IMMUNE = {
    "lymphoid": ["Lymphoid Follicles / TLS", "Plasma Cells"],
    "myeloid": ["Activated Macrophages", "Acute Neutrophil Niche", "Perilymphatic Macrophages"],
}
IMMUNE["all_immune"] = IMMUNE["lymphoid"] + IMMUNE["myeloid"]
RADII = (40.0, 80.0, 160.0)
ZONE_SET = ("submucosa", "muscularis_propria")
SEED = 20261115


def unit_scale(xy: np.ndarray) -> float:
    t = cKDTree(xy)
    d, _ = t.query(xy, k=2)
    return float(np.median(d[:, 1]) / 16.0)


def build_grid(g: pd.DataFrame):
    ar = g["array_row"].to_numpy().astype(int)
    ac = g["array_col"].to_numpy().astype(int)
    r0, c0 = ar.min(), ac.min()
    nr, nc = ar.max() - r0 + 1, ac.max() - c0 + 1
    occ = np.zeros((nr, nc), dtype=bool)
    occ[ar - r0, ac - c0] = True
    A = np.c_[ar, ac, np.ones(len(g))]
    cx, *_ = np.linalg.lstsq(A, g["x"].to_numpy(), rcond=None)
    cy, *_ = np.linalg.lstsq(A, g["y"].to_numpy(), rcond=None)
    rr, cc = np.meshgrid(np.arange(nr) + r0, np.arange(nc) + c0, indexing="ij")
    X = cx[0] * rr + cx[1] * cc + cx[2]
    Y = cy[0] * rr + cy[1] * cc + cy[2]
    return occ, X, Y, (ar - r0), (ac - c0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=1000)
    ap.add_argument("--rotate-perms", type=int, default=500)
    a = ap.parse_args()

    obs = pd.read_parquet(WORK / "obs_bins.parquet",
                          columns=["batch", "condition", "fine", "zone", "array_row", "array_col", "x", "y"])
    obs["is_ens"] = obs["fine"] == "Enteric Neurons"
    rng = np.random.default_rng(SEED)

    rows, obs_rows = [], []
    t0 = time.time()

    for sec, g in obs.groupby("batch", sort=True):
        cond = g["condition"].iloc[0]
        upm = unit_scale(g[["x", "y"]].to_numpy())
        print(f"[{sec}] {cond}  units/µm={upm:.4f}", flush=True)

        occ, X, Y, R, C = build_grid(g)
        nr, nc = occ.shape
        tol = 0.55 * 16.0
        ens_all = g["is_ens"].to_numpy()
        zone_arr = g["zone"].to_numpy()

        variants = {"torus_whole": np.ones(len(g), dtype=bool),
                    "torus_zone": np.isin(zone_arr, ZONE_SET)}

        for model, keep in variants.items():
            occ_v = np.zeros_like(occ)
            occ_v[R[keep], C[keep]] = True
            occ_idx = np.argwhere(occ_v)
            occ_xy = np.c_[X[occ_idx[:, 0], occ_idx[:, 1]], Y[occ_idx[:, 0], occ_idx[:, 1]]] / upm
            tree_occ = cKDTree(occ_xy)

            ens_m = keep & ens_all
            ens_xy = np.c_[X[R[ens_m], C[ens_m]], Y[R[ens_m], C[ens_m]]] / upm
            if len(ens_xy) < 50:
                print(f"   {model}: ENS bins 太少 ({len(ens_xy)})，跳过", flush=True)
                continue
            tree_ens = cKDTree(ens_xy)

            def stats(pts_um):
                d = tree_ens.query(pts_um, k=1)[0]
                out = {"median_um": float(np.median(d))}
                for rad in RADII:
                    out[f"frac_{int(rad)}"] = float((d <= rad).mean())
                return out

            for cls, cats in IMMUNE.items():
                m = keep & g["fine"].isin(cats).to_numpy()
                n = int(m.sum())
                if n < 50:
                    continue
                obs_pts = np.c_[g["x"].to_numpy()[m], g["y"].to_numpy()[m]] / upm
                so = stats(obs_pts)
                if model == "torus_whole":
                    obs_rows.append(dict(section=sec, condition=cond, immune_class=cls,
                                         n_immune=n, n_ens=len(ens_xy), **so))

                ar, ac = g["array_row"].to_numpy().astype(int) - R.min(), g["array_col"].to_numpy().astype(int) - C.min()
                ar, ac = R[m], C[m]
                nulls, snap_fracs = [], []
                for _ in range(a.perms):
                    while True:
                        dr = rng.integers(-(nr - 1), nr)
                        dc = rng.integers(-(nc - 1), nc)
                        r2, c2 = (ar + dr) % nr, (ac + dc) % nc
                        ok = occ_v[r2, c2]
                        if ok.mean() >= 0.5:
                            break
                    pts = np.c_[X[r2, c2], Y[r2, c2]] / upm
                    d, i = tree_occ.query(pts, k=1)
                    far = d > tol
                    snap_fracs.append(float(far.mean()))
                    pts[far] = occ_xy[i[far]]
                    nulls.append(stats(pts))

                df = pd.DataFrame(nulls)
                for rad in RADII:
                    col = f"frac_{int(rad)}"
                    mu, sd = df[col].mean(), df[col].std()
                    rows.append(dict(section=sec, condition=cond, immune_class=cls, null_model=model,
                                     radius_um=rad, n_immune=n, obs_frac=so[col], null_mean=mu, null_sd=sd,
                                     z=(so[col] - mu) / (sd + 1e-12),
                                     p_closer=float((df[col] <= so[col]).mean()),
                                     snap_frac=float(np.mean(snap_fracs))))
                rows.append(dict(section=sec, condition=cond, immune_class=cls, null_model=model,
                                 radius_um=np.nan, n_immune=n, obs_frac=np.nan,
                                 null_mean=df["median_um"].mean(), null_sd=df["median_um"].std(),
                                 z=(so["median_um"] - df["median_um"].mean()) / (df["median_um"].std() + 1e-12),
                                 p_closer=float((df["median_um"] >= so["median_um"]).mean()),
                                 snap_frac=float(np.mean(snap_fracs))))
                print(f"   {model:12s} {cls:10s} med={so['median_um']:6.1f}µm "
                      f"z40={(rows[-4]['z']):+5.2f} z80={(rows[-3]['z']):+5.2f} "
                      f"snap={np.mean(snap_fracs):.2f}", flush=True)

        # 旋转（整片）
        occ_idx = np.argwhere(occ)
        occ_xy = np.c_[X[occ_idx[:, 0], occ_idx[:, 1]], Y[occ_idx[:, 0], occ_idx[:, 1]]] / upm
        tree_occ = cKDTree(occ_xy)
        ens_xy = np.c_[X[R[ens_all], C[ens_all]], Y[R[ens_all], C[ens_all]]] / upm
        tree_ens = cKDTree(ens_xy)

        def stats_all(pts_um):
            d = tree_ens.query(pts_um, k=1)[0]
            out = {"median_um": float(np.median(d))}
            for rad in RADII:
                out[f"frac_{int(rad)}"] = float((d <= rad).mean())
            return out

        for cls, cats in IMMUNE.items():
            m = g["fine"].isin(cats).to_numpy()
            if m.sum() < 50:
                continue
            obs_pts = np.c_[g["x"].to_numpy()[m], g["y"].to_numpy()[m]] / upm
            so = stats_all(obs_pts)
            cen = obs_pts.mean(0)
            nulls = []
            for _ in range(a.rotate_perms):
                th = rng.uniform(0, 2 * np.pi)
                rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                pts = (obs_pts - cen) @ rot.T + cen
                d, i = tree_occ.query(pts, k=1)
                far = d > tol
                pts[far] = occ_xy[i[far]]
                nulls.append(stats_all(pts))
            df = pd.DataFrame(nulls)
            for rad in RADII:
                col = f"frac_{int(rad)}"
                mu, sd = df[col].mean(), df[col].std()
                rows.append(dict(section=sec, condition=cond, immune_class=cls, null_model="rotate",
                                 radius_um=rad, n_immune=int(m.sum()), obs_frac=so[col], null_mean=mu,
                                 null_sd=sd, z=(so[col] - mu) / (sd + 1e-12),
                                 p_closer=float((df[col] <= so[col]).mean()), snap_frac=np.nan))
            rows.append(dict(section=sec, condition=cond, immune_class=cls, null_model="rotate",
                             radius_um=np.nan, n_immune=int(m.sum()), obs_frac=np.nan,
                             null_mean=df["median_um"].mean(), null_sd=df["median_um"].std(),
                             z=(so["median_um"] - df["median_um"].mean()) / (df["median_um"].std() + 1e-12),
                             p_closer=float((df["median_um"] >= so["median_um"]).mean()), snap_frac=np.nan))
            print(f"   {'rotate':12s} {cls:10s} med={so['median_um']:6.1f}µm z40={rows[-4]['z']:+5.2f}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(TAB / "segregation_masked.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(obs_rows).to_csv(TAB / "segregation_observed_um.csv", index=False, encoding="utf-8-sig")

    summ = []
    for (cls, model, rad), d in res.dropna(subset=["radius_um"]).groupby(["immune_class", "null_model", "radius_um"]):
        uc = d[d.condition == "UC"].sort_values("section")
        nc = d[d.condition == "normal_colon"].sort_values("section")
        sep = (uc.z.min() > nc.z.max()) or (nc.z.min() > uc.z.max())
        summ.append(dict(immune_class=cls, null_model=model, radius_um=rad,
                         z_UC=", ".join(f"{v:+.2f}" for v in uc.z),
                         z_control=", ".join(f"{v:+.2f}" for v in nc.z),
                         med_z_UC=float(uc.z.median()), med_z_control=float(nc.z.median()),
                         separated=bool(sep),
                         snap_frac=(float(np.nanmean(d.snap_frac.values))
                                    if np.isfinite(d.snap_frac.values).any() else np.nan)))
    sm = pd.DataFrame(summ)
    sm.to_csv(TAB / "segregation_masked_summary.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250)
    print("\n=== 观测中位距离（真实 µm）===")
    ob = pd.DataFrame(obs_rows)
    print(ob.pivot_table(index=["section", "condition"], columns="immune_class", values="median_um").round(1).to_string())
    print("\n=== 汇总 ===")
    print(sm.to_string(index=False))
    print(f"\n用时 {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
