"""Phase 0 可行性探针：面板基因在 16 µm bin 的检出率。

从 raw/X（CSR，18,085 基因）扫描面板基因，按
  ① 全部 bin  ② 每张切片  ③ UC / normal  ④ Neural+ / Neural−（tangram Neural 比例）
统计检出率（count>0 的 bin 占比）与均值表达。

输出：tables/phase0_gene_detection.csv（长表）
只读，不改动任何原文件。
"""
from __future__ import annotations
import h5py, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
H5 = ROOT / "integrated_square_016um_harmony_leiden.with_spatial_zone.leiden_r1.2.annotated.with_tangram.h5ad"
OUT = ROOT / "tables" / "phase0_gene_detection.csv"

PANEL = {
    # 神经元（泛）
    "TUBB3": "neuron", "UCHL1": "neuron", "SNAP25": "neuron", "SYT1": "neuron",
    "ELAVL4": "neuron", "NEFL": "neuron", "NEFM": "neuron", "PRPH": "neuron",
    "MAP2": "neuron", "RBFOX3": "neuron", "SYN1": "neuron", "GAP43": "neuron",
    # 神经元亚型 / 神经递质
    "NOS1": "neuron_subtype", "VIP": "neuron_subtype", "TAC1": "neuron_subtype",
    "CHAT": "neuron_subtype", "CALB1": "neuron_subtype", "CALB2": "neuron_subtype",
    "TH": "neuron_subtype", "SLC18A2": "neuron_subtype", "SLC6A3": "neuron_subtype",
    "GAL": "neuron_subtype", "SST": "neuron_subtype", "DDC": "neuron_subtype",
    # 肠胶质
    "SOX10": "glia", "PLP1": "glia", "S100B": "glia", "GFAP": "glia",
    "EGR2": "glia", "MPZ": "glia",
    # ICC
    "KIT": "icc", "ANO1": "icc",
    # PD 风险基因
    "SNCA": "PD", "LRRK2": "PD", "GBA1": "PD", "GBA": "PD", "PINK1": "PD",
    "PRKN": "PD", "TMEM175": "PD", "GCH1": "PD", "RAB29": "PD", "BST1": "PD",
    "CTSB": "PD", "IDUA": "PD", "ASAH1": "PD", "VPS35": "PD", "ATP13A2": "PD",
    "LRP10": "PD", "DGKQ": "PD", "MCCC1": "PD", "SAT1": "PD", "SREBF1": "PD",
    # PD–IBD 共享位点
    "NOD2": "PD_IBD_shared", "CARD9": "PD_IBD_shared", "IL23R": "PD_IBD_shared",
    "ATG16L1": "PD_IBD_shared", "CARD15": "PD_IBD_shared",
}

f = h5py.File(H5, "r")
genes = np.array([g.decode() for g in f["raw/var/_index"][:]])
g2i = {g: i for i, g in enumerate(genes)}
present = {g: g2i[g] for g in PANEL if g in g2i}
missing = [g for g in PANEL if g not in g2i]
print(f"面板 {len(PANEL)} 个基因，命中 {len(present)}，缺失 {len(missing)}: {missing}")

# obs 分组
obs = f["obs"]
def cats(name):
    return np.array([c.decode() for c in obs[name]["categories"][:]])
batch = cats("batch"); batch_codes = obs["batch"]["codes"][:]
cond = np.array(["UC", "normal_colon"])  # 与 categories 顺序一致
cond_codes = obs["condition"]["codes"][:]
neural = obs["Neural"][:]  # tangram Neural 比例

n_cells = len(batch_codes)
grp = {}
grp["all"] = np.ones(n_cells, bool)
for i, b in enumerate(batch):
    grp[b] = batch_codes == i
grp["UC"] = cond_codes == 0
grp["normal"] = cond_codes == 1
grp["Neural+"] = neural > 0.5
grp["Neural-"] = neural <= 0.5

# 扫描 CSR：按 chunk 累积
X = f["raw/X"]
indptr = X["indptr"][:]
data = X["data"]; indices = X["indices"]
gidx = np.array(sorted(present.values()))
gpos = {gi: k for k, gi in enumerate(gidx)}

counts = {g: {k: 0 for k in grp} for g in present}     # 非零 bin 数
sums = {g: {k: 0.0 for k in grp} for g in present}      # 表达和
CH = 20000
for s in range(0, n_cells, CH):
    e = min(s + CH, n_cells)
    lo, hi = indptr[s], indptr[e]
    idx = indices[lo:hi]; dat = data[lo:hi]
    # 每个非零对应哪一行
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
        rows.append(dict(gene=g, category=cat, group="NA", n_bins=0,
                         detected_bins=0, detection_rate=np.nan, mean_expr=np.nan))
        continue
    for k, mask in grp.items():
        nb = int(mask.sum())
        rows.append(dict(gene=g, category=cat, group=k, n_bins=nb,
                         detected_bins=counts[g][k],
                         detection_rate=counts[g][k] / nb if nb else np.nan,
                         mean_expr=sums[g][k] / nb if nb else np.nan))

df = pd.DataFrame(rows)
OUT.parent.mkdir(exist_ok=True)
df.to_csv(OUT, index=False, encoding="utf-8-sig")
print("已写", OUT, f"({len(df)} 行)")

# 摘要：all 组检出率
piv = df[df.group == "all"].set_index("gene")[["category", "detection_rate", "mean_expr"]]
piv = piv.sort_values("detection_rate", ascending=False)
pd.set_option("display.width", 200)
print("\n=== 全部 bin 检出率（降序）===")
print(piv.to_string(float_format=lambda x: f"{x:.4f}"))
