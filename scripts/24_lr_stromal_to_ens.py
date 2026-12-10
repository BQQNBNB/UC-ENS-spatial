# -*- coding: utf-8 -*-
"""24 · 基质 → ENS 的配体受体打分（R1-5 彻底版）。

背景：原 §3.6 把 COL1A1/COL1A2/COL3A1 归给免疫 niche（结果证明是错的，胶原来自成纤维/周细胞）。
本脚本用同一套伪批量与 LIANA 资源，把**来源**换成基质类 niche，重算到 ENS 的 LR 得分，
并给出与免疫来源的对照。

输入：tables/pseudobulk_niche_section.npz（已有，无需重扫 19 GB 主对象）
输出：tables/lr_stromal_to_ens.csv, tables/lr_source_compare.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"

d = np.load(TAB / "pseudobulk_niche_section.npz", allow_pickle=True)
PB, sections, niches, genes = d["PB"].astype(np.float64), list(d["sections"]), list(d["niches"]), list(d["genes"])
g2i = {g: i for i, g in enumerate(genes)}
lib = PB.sum(1, keepdims=True); lib[lib == 0] = 1
cpm = PB / lib * 1e6

# 切片 → 条件（顺序与 pseudobulk 构造一致：sections 按字母序）
import pandas as pd  # noqa: E402
obs = pd.read_parquet(ROOT / "work" / "obs_bins.parquet", columns=["batch", "condition"])
cond_of = obs.drop_duplicates("batch").set_index("batch")["condition"].reindex(sections).to_numpy()
is_uc = cond_of == "UC"

ENS = "Enteric Neurons"
STROMAL = ["Homeostatic Submucosal Stroma", "Crypt-associated Fibroblasts", "Ulcer Bed Stroma"]
IMMUNE = ["Activated Macrophages", "Acute Neutrophil Niche", "Lymphoid Follicles / TLS",
          "Perilymphatic Macrophages", "Plasma Cells"]

# 用 liana 2.1.1 wheel 内自带的 omni_resource.csv（consensus 子集，4620 对），
# 过滤到本数据基因集后 3254 对；比上一版从结果表反推的 3017 对完整。
RES = Path("work/_liana/pkg/liana/resource/omni_resource.csv")
res = pd.read_csv(RES)
res = (res[res.resource == "consensus"][["source_genesymbol", "target_genesymbol"]]
       .drop_duplicates().rename(columns={"source_genesymbol": "ligand",
                                          "target_genesymbol": "receptor"}))
res = res[res.ligand.isin(g2i) & res.receptor.isin(g2i)].drop_duplicates(["ligand", "receptor"])
print(f"consensus LR 对（表达矩阵内）：{len(res)}")

lig = res.ligand.to_numpy(); rec = res.receptor.to_numpy()
L_idx = np.array([g2i[g] for g in lig]); R_idx = np.array([g2i[g] for g in rec])
S_idx = {s: i for i, s in enumerate(sections)}
N_idx = {n: i for i, n in enumerate(niches)}

ens_rows = np.array([S_idx[s] * len(niches) + N_idx[ENS] for s in sections])
Rmat = cpm[ens_rows][:, R_idx]

def score_rows(sources, label):
    """把若干 niche 的 counts 先合并，再算 LR 得分（每切片一个值）。"""
    rows_counts = []
    for s in sections:
        idx = [S_idx[s] * len(niches) + N_idx[src] for src in sources if src in N_idx]
        rows_counts.append(PB[idx].sum(0))
    src_cpm = np.vstack(rows_counts)
    src_cpm = src_cpm / np.maximum(src_cpm.sum(1, keepdims=True), 1) * 1e6
    S = src_cpm[:, L_idx] * Rmat
    live = S.max(0) > 0
    p = np.ones(S.shape[1])
    if is_uc.sum() >= 2 and (~is_uc).sum() >= 2:
        p[live] = stats.mannwhitneyu(S[is_uc][:, live], S[~is_uc][:, live],
                                     axis=0, method="exact").pvalue
    out = []
    for k in np.where(live)[0]:
        out.append(dict(source_class=label, ligand=lig[k], receptor=rec[k],
                        mean_score=float(S[:, k].mean()),
                        UC_median=float(np.median(S[is_uc, k])),
                        control_median=float(np.median(S[~is_uc, k])),
                        delta=float(np.median(S[is_uc, k]) - np.median(S[~is_uc, k])),
                        p_mwu=float(p[k])))
    return pd.DataFrame(out)

A = score_rows(STROMAL, "stromal")
B = score_rows(IMMUNE, "immune")
lr = pd.concat([A, B], ignore_index=True)
lr.sort_values("mean_score", ascending=False).to_csv(TAB / "lr_stromal_to_ens.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 240)
print("=== 基质 → ENS：表达量 top 15 ===")
print(A.sort_values("mean_score", ascending=False).head(15).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print("\n=== 基质 → ENS：组间差异 |delta| top 15 ===")
print(A.reindex(A.delta.abs().sort_values(ascending=False).index).head(15)
      .to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# 胶原相关对：基质 vs 免疫
col = lr[lr.ligand.isin(["COL1A1", "COL1A2", "COL3A1", "COL5A1", "COL6A1", "COL6A2", "COL18A1"])]
piv = col.pivot_table(index=["ligand", "receptor"], columns="source_class", values="mean_score")
piv["ratio_stromal_over_immune"] = piv["stromal"] / piv["immune"].replace(0, np.nan)
piv = piv.sort_values("stromal", ascending=False)
print("\n=== 胶原类配体：基质来源 vs 免疫来源（LR 得分均值）===")
print(piv.head(15).round(2).to_string())
piv.to_csv(TAB / "lr_source_compare.csv", encoding="utf-8-sig")
print("\n说明：得分 = mean(配体 CPM) × mean(受体 CPM)，与原文方法一致；v1 版把来源写成免疫 niche，")
print("      本表显示同一批 LR 对在'基质来源'下的得分，用于判断原归属是否成立。")
