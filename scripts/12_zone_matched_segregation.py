"""12 · 稳健性：把免疫点与 ENS 点都限制在 submucosa + muscularis_propria 内重算隔离检验。
排除"UC 中淋巴组织重新分布到更深层"这一替代解释。"""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"; TAB = ROOT / "tables"
rng = np.random.default_rng(4242)
obs = pd.read_parquet(WORK / "obs_bins.parquet")
obs["is_ens"] = obs["fine"] == "Enteric Neurons"
ZONES = ["submucosa", "muscularis_propria"]
LYM = ["Lymphoid Follicles / TLS", "Plasma Cells"]
MYE = ["Activated Macrophages", "Acute Neutrophil Niche", "Perilymphatic Macrophages"]
N_PERM = 1000
rows = []
for sec, d in obs.groupby("batch"):
    d = d[d.zone.isin(ZONES)]
    cond = d["condition"].iloc[0]
    ens_xy = d.loc[d.is_ens, ["x", "y"]].to_numpy()
    if len(ens_xy) < 50:
        continue
    tree = cKDTree(ens_xy)
    lo, hi = d[["x", "y"]].to_numpy().min(0), d[["x", "y"]].to_numpy().max(0)
    span = hi - lo
    for cls, cats in [("lymphoid", LYM), ("myeloid", MYE)]:
        P = d.loc[d.fine.isin(cats), ["x", "y"]].to_numpy()
        if len(P) < 50:
            continue
        for RAD in (80.0, 160.0):
            o = float((tree.query(P, k=1)[0] <= RAD).mean())
            null = np.empty(N_PERM)
            for b in range(N_PERM):
                sh = rng.uniform(-1, 1, size=2) * span
                PP = np.mod(P + sh - lo, span) + lo
                null[b] = float((tree.query(PP, k=1)[0] <= RAD).mean())
            z = (o - null.mean()) / (null.std() + 1e-12)
            rows.append(dict(section=sec, condition=cond, immune_class=cls, radius=RAD,
                             n_immune=len(P), n_ens=len(ens_xy), obs=o, null_mean=null.mean(),
                             z=z, p_onesided=float((null >= o).mean())))
    print("done", sec, flush=True)
r = pd.DataFrame(rows)
r.to_csv(TAB / "segregation_zone_matched.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
print(r.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print()
for (cls, rad), dd in r.groupby(["immune_class", "radius"]):
    uc = dd[dd.condition == "UC"].z.values; nc = dd[dd.condition == "normal_colon"].z.values
    sep = (uc.min() > nc.max()) or (nc.min() > uc.max())
    print(f"{cls:9} {rad:5.0f}µm  UC med {np.median(uc):+.2f} vs norm med {np.median(nc):+.2f}  "
          f"{'★完全分离' if sep else '有重叠'}")
