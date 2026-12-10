# -*- coding: utf-8 -*-
"""18 · 小鼠 DSS 结肠验证（GSE22307）——从原始 series matrix 复现 Fig 6A 的 log2FC。

背景：`tables/mouse_dss_target_genes.csv` 是 2026-10-14 由一次性脚本产出的结果表，
当时没有留下脚本，原始数据也只在 PD_IBD 项目里。2026-10-28 把
`GSE22307_series_matrix.txt.gz` 与 `GPL1261.annot.gz` 复制进本项目后，用本脚本把
口径固定下来，任何人在本目录内即可复现。

口径（与存档表逐位复核过）：
  1. 读 series matrix（GPL1261，MAS5 线性强度，23 张芯片）
  2. log2(x + 1)
  3. 探针 → 基因：丢弃 `///` 多基因探针，同基因多探针取**均值**（log2 尺度）
  4. 只取 D0（5 张）与 D6（6 张），在 11 张芯片间做分位数归一化
     （limma::normalizeBetweenArrays 的等价位：各样本排序后映射到跨样本均值分布）
  5. log2FC = mean(D6) − mean(D0)

输出：
  tables/mouse_dss_target_genes_reproduced.csv   复现值（不改动存档表）
  并与 tables/mouse_dss_target_genes.csv 逐基因比较，打印 mean/max |Δ|
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "reference_data" / "GSE22307" / "GSE22307_series_matrix.txt.gz"
ANNOT = ROOT / "reference_data" / "GPL1261" / "GPL1261.annot.gz"
TAB = ROOT / "tables"
STORED = TAB / "mouse_dss_target_genes.csv"
OUT = TAB / "mouse_dss_target_genes_reproduced.csv"


def read_series_matrix(path: Path):
    titles: list[str] = []
    rows: list[str] = []
    in_table = False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!Sample_title"):
                titles = [v.strip().strip('"') for v in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
            elif line.startswith("!series_matrix_table_end"):
                break
            elif in_table:
                rows.append(line.rstrip("\n"))
    cols = [c.strip('"') for c in rows[0].split("\t")][1:]
    data = [r.split("\t") for r in rows[1:] if r.strip()]
    probes = [d[0].strip('"') for d in data]
    vals = np.array([[float(x) for x in d[1:]] for d in data], dtype=float)
    return titles, cols, probes, vals


def read_symbols(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    in_table = False
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("!platform_table_begin"):
                in_table = True
            elif line.startswith("!platform_table_end"):
                break
            elif in_table:
                p = line.rstrip("\n").split("\t")
                if len(p) > 2 and p[0] != "ID":
                    out[p[0]] = p[2].strip()
    return out


def quantile_normalise(X: np.ndarray) -> np.ndarray:
    """分位数归一化：每列排序后映射到各列排序值的均值分布。"""
    out = np.empty_like(X)
    order = np.argsort(X, axis=0, kind="stable")
    ref = np.sort(X, axis=0).mean(axis=1)
    for j in range(X.shape[1]):
        out[order[:, j], j] = ref
    return out


def main() -> int:
    titles, samples, probes, vals = read_series_matrix(SERIES)
    sym = read_symbols(ANNOT)
    print(f"series matrix: {vals.shape[0]:,} probes × {vals.shape[1]} arrays")

    d0 = [i for i, t in enumerate(titles) if "D0" in t]
    d6 = [i for i, t in enumerate(titles) if "D6" in t]
    print(f"D0 = {len(d0)} 张，D6 = {len(d6)} 张")

    # 1) log2(x+1)
    X = np.log2(vals[:, d0 + d6] + 1.0)
    n0 = len(d0)

    # 2) 芯片间分位数归一化（在**探针**矩阵上做，与 limma::normalizeBetweenArrays 一致）
    Q = quantile_normalise(X)

    # 3) 探针 → 基因（丢弃 ///，同基因多探针取均值）
    genes = np.array([g if (g and "///" not in g) else "" for g in (sym.get(p, "") for p in probes)])
    keep = genes != ""
    G = pd.DataFrame(Q[keep]).groupby(genes[keep]).mean()      # gene × array

    # 4) 组间均值差
    lfc = pd.Series(G.iloc[:, n0:].mean(axis=1) - G.iloc[:, :n0].mean(axis=1), index=G.index)

    stored = pd.read_csv(STORED, index_col=0).iloc[:, 0]
    common = stored.index.intersection(lfc.index)
    diff = (lfc[common] - stored[common])
    print(f"\n基因组中位 log2FC = {np.median(lfc):+.3f}（正文口径 −0.02）")
    print(f"复现 {len(common)}/{len(stored)} 个目标基因："
          f"mean|Δ| = {diff.abs().mean():.4f}   max|Δ| = {diff.abs().max():.4f}")
    tbl = pd.DataFrame({"stored": stored[common].round(3),
                        "reproduced": lfc[common].round(3),
                        "diff": diff.round(3)})
    print(tbl.to_string())

    lfc[common].to_csv(OUT, header=["log2FC"], encoding="utf-8-sig")
    print(f"\n写出 {OUT.relative_to(ROOT)}（存档表未改动）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
