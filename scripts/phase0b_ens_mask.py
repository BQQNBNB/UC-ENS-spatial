"""Phase 0b：用正确的 ENS 掩码（fine_annotation == 'Enteric Neurons'）重算检出率。

同时输出各组的深度（total_counts 中位），因为检出率必须与深度一起看。
只读。
"""
from __future__ import annotations
import h5py, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H5 = ROOT / "integrated_square_016um_harmony_leiden.with_spatial_zone.leiden_r1.2.annotated.with_tangram.h5ad"
OUT = ROOT / "tables" / "phase0b_ens_detection.csv"

PANEL = {
    "ELAVL4": "neuron", "UCHL1": "neuron", "SNAP25": "neuron", "SYT1": "neuron",
    "NEFL": "neuron", "NEFM": "neuron", "PRPH": "neuron", "MAP2": "neuron",
    "RBFOX3": "neuron", "SYN1": "neuron", "GAP43": "neuron", "TUBB3": "neuron",
    "NOS1": "neuron_subtype", "VIP": "neuron_subtype", "TAC1": "neuron_subtype",
    "CHAT": "neuron_subtype", "CALB1": "neuron_subtype", "CALB2": "neuron_subtype",
    "TH": "neuron_subtype", "SLC18A2": "neuron_subtype", "SLC6A3": "neuron_subtype",
    "GAL": "neuron_subtype", "SST": "neuron_subtype", "DDC": "neuron_subtype",
    "SOX10": "glia", "PLP1": "glia", "S100B": "glia", "GFAP": "glia",
    "EGR2": "glia", "MPZ": "glia",
    "KIT": "icc", "ANO1": "icc",
    "SAT1": "PD", "CTSB": "PD", "LRP10": "PD", "PINK1": "PD", "TMEM175": "PD",
    "GBA": "PD", "ASAH1": "PD", "IDUA": "PD", "MCCC1": "PD", "DGKQ": "PD",
    "SNCA": "PD", "LRRK2": "PD", "PRKN": "PD", "GCH1": "PD", "RAB29": "PD",
    "BST1": "PD", "ATP13A2": "PD", "SREBF1": "PD",
    "NOD2": "PD_IBD_shared", "CARD9": "PD_IBD_shared", "IL23R": "PD_IBD_shared",
    "ATG16L1": "PD_IBD_shared",
}

f = h5py.File(H5, "r")
genes = np.array([g.decode() for g in f["raw/var/_index"][:]])
g2i = {g: i for i, g in enumerate(genes)}
present = {g: g2i[g] for g in PANEL if g in g2i}

obs = f["obs"]
fine_cats = np.array([c.decode() for c in obs["fine_annotation"]["categories"][:]])
fine = fine_cats[obs["fine_annotation"]["codes"][:]]
cond = np.array(["UC", "normal_colon"])[obs["condition"]["codes"][:]]
tc = obs["total_counts"][:]
print("18 类注释：", list(fine_cats))

ens = fine == "Enteric Neurons"
print(f"\nENS bins: {int(ens.sum())}  (UC {int((ens & (cond=='UC')).sum())} / "
      f"normal {int((ens & (cond=='normal_colon')).sum())})")
print(f"ENS 深度中位: {np.median(tc[ens]):.0f} | 非 ENS: {np.median(tc[~ens]):.0f}")
print(f"ENS 内 UC 深度中位: {np.median(tc[ens & (cond=='UC')]):.0f} | "
      f"正常: {np.median(tc[ens & (cond=='normal_colon')]):.0f}")

grp = {
    "ENS": ens,
    "nonENS": ~ens,
    "ENS_UC": ens & (cond == "UC"),
    "ENS_normal": ens & (cond == "normal_colon"),
    "UC_all": cond == "UC",
    "normal_all": cond == "normal_colon",
}

X = f["raw/X"]
indptr = X["indptr"][:]; data = X["data"]; indices = X["indices"]
n_cells = len(ens)
gidx = np.array(sorted(present.values()))
counts = {g: {k: 0 for k in grp} for g in present}
sums = {g: {k: 0.0 for k in grp} for g in present}
CH = 20000
for s in range(0, n_cells, CH):
    e = min(s + CH, n_cells)
    lo, hi = indptr[s], indptr[e]
    idx = indices[lo:hi]; dat = data[lo:hi]
    row_of = np.repeat(np.arange(s, e), np.diff(indptr[s:e + 1]))
    m = np.isin(idx, gidx)
    if not m.any():
        continue
    idx_m = idx[m]; dat_m = dat[m]; row_m = row_of[m]
    for gi in np.unique(idx_m):
        gname = genes[gi]
        sel = idx_m == gi
        rr = row_m[sel]; vv = dat_m[sel]
        for k, mask in grp.items():
            hit = mask[rr]
            counts[gname][k] += int(hit.sum())
            sums[gname][k] += float(vv[hit].sum())

rows = []
for g, cat in PANEL.items():
    if g not in present:
        continue
    for k, mask in grp.items():
        nb = int(mask.sum())
        rows.append(dict(gene=g, category=cat, group=k, n_bins=nb,
                         detected_bins=counts[g][k],
                         detection_rate=counts[g][k] / nb if nb else np.nan,
                         mean_expr=sums[g][k] / nb if nb else np.nan))
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False, encoding="utf-8-sig")
print("\n已写", OUT)

d = df[df.group.isin(["ENS", "nonENS", "ENS_UC", "ENS_normal"])]
piv = d.pivot_table(index=["category", "gene"], columns="group", values="detection_rate")
piv["ratio_ENS_nonENS"] = piv["ENS"] / piv["nonENS"].replace(0, np.nan)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
print("\n=== 检出率：ENS vs 非 ENS（按 ENS 检出率降序）===")
print(piv.sort_values("ENS", ascending=False).to_string(float_format=lambda x: f"{x:.5f}"))
