# -*- coding: utf-8 -*-
"""由 v4 markdown 生成投稿用 Word，并分层标注修改：
    * 红色 = 上一轮（R1）相对初稿的修改（沿用 v3 的标红清单，未改动）
    * 蓝色 = 本轮（R2）新增的修改（当前仅 R2-5b：§3.6 标题、§2.5 来源说明、图 6 图注）

用法：python V4/build_v4_docx.py
输出：V4/Manuscript_ENS_v4.docx
"""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import RGBColor

V4 = Path(__file__).resolve().parent
ROOT = V4.parent
TEMPLATE = ROOT / "submission_20261014" / "Manuscript_ENS_v1.docx"
NEW_MD = V4 / "Manuscript_draft_v4.md"
OUT = V4 / "Manuscript_ENS_v4.docx"

RED = RGBColor(0xC0, 0x00, 0x00)      # R1 修改
BLUE = RGBColor(0x00, 0x00, 0xC0)     # R2 修改

# 需要斜体的基因符号（R1-m1）。只列真基因；ENS/UC/PD/TLS/IBD/DSS/ECM/LR 等缩写与登录号不在此列。
GENE_SYMBOLS = [
    "LRRK2", "SNCA", "UCHL1", "ELAVL4", "NOS1", "PLP1", "S100B", "SOX10", "VIP", "GAL",
    "SST", "PRPH", "GFAP", "DDC", "CHAT", "CALB2", "TAC1", "SNAP25", "SYT1", "NEFL", "MPZ",
    "GAP43", "CTSB", "SAT1", "GBA", "LRP10", "PINK1", "CHCHD2", "DNAJC13", "MCCC1", "ASAH1",
    "TMEM230", "COL1A1", "COL1A2", "COL3A1", "CD44", "DDR1", "DDR2", "CD14", "CXCR4", "TNF",
]
GENE_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, GENE_SYMBOLS), key=len, reverse=True)) + r")\b")


def italicise_genes(doc) -> int:
    """把基因符号改成斜体（在着色之后执行，保留颜色与粗体）。"""
    n_changed = 0
    for par in doc.paragraphs:
        for run in list(par.runs):
            txt = run.text
            if not txt or not GENE_RE.search(txt):
                continue
            parts, last = [], 0
            for m in GENE_RE.finditer(txt):
                if m.start() > last:
                    parts.append((txt[last:m.start()], False))
                parts.append((m.group(0), True))
                last = m.end()
            if last < len(txt):
                parts.append((txt[last:], False))
            el = run._element
            base = copy.deepcopy(el)
            for text, is_gene in parts:
                new = copy.deepcopy(base)
                for node in new.findall(qn("w:t")):
                    new.remove(node)
                tnode = OxmlElement("w:t")
                tnode.text = text
                tnode.set(qn("xml:space"), "preserve")
                new.append(tnode)
                if is_gene:
                    rpr = new.find(qn("w:rPr"))
                    if rpr is None:
                        rpr = OxmlElement("w:rPr")
                        new.insert(0, rpr)
                    inode = rpr.find(qn("w:i"))
                    if inode is None:
                        inode = OxmlElement("w:i")
                        rpr.append(inode)
                    inode.set(qn("w:val"), "1")
                    n_changed += 1
                el.addnext(new)
                el = new
            el.getparent().remove(run._element)
    return n_changed


TOKEN = re.compile(r"(\\\*|\*\*.+?\*\*|\*[^*\n]+?\*)")

# ---- R1（红色）：上一轮相对初稿的改写，清单来自 v3 构建脚本，保持不变 ----
R1_TARGETS = [
    # 摘要
    "In an exploratory analysis of full-thickness colon from three patients with medically refractory "
    "ulcerative colitis (UC) and three controls, we used Visium HD spatial transcriptomics (16-µm bins; "
    "615,274 bins) to annotate the ENS compartment and reconstruct 318 enteric ganglia; bins and ganglia "
    "were treated as spatial measurement points rather than independent biological replicates, and all "
    "between-group comparisons were made at the level of the six sections.",
    "(the value of every UC section exceeded that of every control section)",
    "no overlap between the six section-level values",
    "in every section (6.4- to 15.8-fold)",
    # 引言
    "The analysis is exploratory throughout: with three sections per group, and with bins and ganglia used "
    "as measurement points rather than replicates, the results are reported as consistency across sections "
    "rather than as population-level inference.",
    # 3.2
    "(section-level values; no formal test is possible at this sample size; ",
    # 3.5
    "(10.3-fold pooled across sections); within each section the ratio ranged from 6.4- to 15.8-fold and "
    "all six sections were enriched ",
    "and bins positive for the glial markers PLP1 (28.5%) or SOX10 (27.9%) were more often SNCA-positive "
    "than ENS bins overall (12.6%).",
    # Limitations
    "This is an exploratory analysis of six sections from six patients. Bins and reconstructed ganglia are "
    "spatial measurement points rather than independent biological replicates, and all between-group "
    "comparisons therefore use section-level values (n = 3 versus 3), for which the smallest attainable "
    "two-sided P value is 0.1. Our conclusions are consequently phrased as consistency across sections "
    "(for example, complete separation of the six values) rather than as significance tests, and no "
    "population-level inference is intended. No independent full-thickness cohort was available for "
    "validation; replication in an independent cohort, and at the level of individual patients, will be "
    "required before any generalisation to UC.",
    # 结论
    "In the six sections analysed here, the enteric nervous system of non-inflamed colon was spatially "
    "separated from lymphoid tissue by anatomy alone; in the UC sections, lymphoid tissue — principally "
    "plasma cells — expanded into the ENS's own compartment and ganglia lay at a median distance of 37–109 µm.",
    # 图注
    "medians; ganglia are plotted to show the distribution only, and the statistical unit throughout is the section",
    "Reduced lymphoid–ENS spatial separation in ulcerative colitis.",
    # 字数统计与一般性改写
    "and from three control patients whose colon was resected for non-IBD indications",
    "Demographic and disease-activity data for the six patients are given in Supplementary Table S1",
    "Treatment history before sampling, relevant comorbidities, and the specific surgical indications for the control",
    "The analysis code used in this study has been deposited in a public repository",
    "The reconstruction was also checked against the registered H&E images",
    "The threshold is not load-bearing",
    "This is a niche-level measurement and does not identify the cell of origin",
    "These are transcript-level observations only",
    "mapping the two arms of Parkinson's disease genetics onto distinct colonic compartments",
    # R1-2：拆除免疫豁免框架
    "Reduced spatial separation between enteric ganglia and lymphoid tissue in ulcerative colitis: full-thickness "
    "spatial transcriptomics and compartment-resolved expression of Parkinson's disease risk genes",
    "spatial transcriptomics, compartmentalisation, enteric glia",
    "Whether this reflects an active mechanism or simply the depth at which ganglia lie, and how the relationship "
    "changes in chronic inflammation, are unknown, because the spatial relationships between the ENS and immune "
    "tissue have not been mapped at cellular resolution.",
    "Whether this reflects an anatomical accident — the ganglia simply lie deep — or a separation maintained by tissue "
    "architecture that is no longer present when the submucosa is remodelled has been difficult to test",
    "Reduced spatial separation between the ENS and lymphoid tissue in UC",
    "These data show a spatial separation between the ENS and lymphoid tissue that is set by tissue architecture in "
    "non-inflamed colon and is no longer present in UC, and provide a compartment-resolved map of PD risk-gene "
    "expression in the human gut.",
    "The separation between the ENS and the mucosal immune system is therefore not maintained by active "
    "exclusion but by compartmentalisation, and it is that compartmentalisation that is no longer present in chronic "
    "inflammation.",
    "This describes compartment geometry and does not establish an active mechanism.",
    # R1-0：与前作的边界
    "as previously described for this dataset",
    "as described in the original atlas of this dataset (Bai et al., 2026)",
    "The atlas described the expansion of lymphoid follicles/TLS and plasma cells within the submucosa, and "
    "annotated enteric neurons as one of its 18 niches; it did not treat the ENS as a compartment in its own "
    "right, and it addressed no question about the nervous system.",
    "The expansion of TLS and plasma cells into the submucosa is not, in itself, a new observation: it was "
    "described in the atlas from which these data derive (Bai et al., 2026). What the present analysis adds is "
    "the position of the ENS relative to that expansion, and the observation that the ENS transcriptome is "
    "largely preserved despite it.",
    # R2-3：掩膜零模型 + 单位修正
    "A tissue-mask-constrained toroidal-shift null showed that lymphoid tissue lay farther from ganglia than "
    "expected in all three control sections (z = −1.96, −2.24 and −3.96 at 80 µm) but not in UC "
    "(z = −0.48, −1.46 and +0.82), and this difference disappeared when the comparison was restricted to "
    "the compartment that contains the ganglia, indicating that the separation is anatomical rather than a "
    "property of the ganglia; myeloid cells lay closer to ganglia than expected in every section.",
    "median 47 versus 121 µm",
    "and submucosal ganglia consequently lie at a median distance of 37–109 µm from lymphoid tissue, against "
    "120–138 µm in control colon",
    "and ganglia lay at a median distance of 37–109 µm",
    "versus a tissue-mask-constrained toroidal-shift null, 1,000 permutations",
    "filled symbols and solid lines, whole-section null; "
    "open symbols and dashed lines, the same null restricted to the submucosa and muscularis propria (zone-matched); symbols are group medians and bars span the range of the three sections",
    # 摘要：只标改动片段
    "Whether this reflects an active mechanism or simply the depth at which ganglia lie, and how the relationship changes",
    "In an exploratory analysis, ",
    "; all between-group comparisons used section-level values.",
    ", as previously described for this dataset,",
    "(every UC section above every control)",
    "median 47 versus 121 µm; no overlap between the six values",
    "A tissue-mask-constrained null showed that lymphoid tissue lay farther from ganglia than expected in all three control sections but not in UC, and the difference disappeared when restricted to the compartment that contains the ganglia, indicating that the separation is anatomical rather than a property of the ganglia.",
    "after depth-standardisation",
    "was enriched in the ENS in every section (6.4- to 15.8-fold)",
    "These data show a spatial separation between the ENS and lymphoid tissue that is set by tissue architecture in non-inflamed colon and is no longer present in UC, and they provide a compartment-resolved map of PD risk-gene expression in the human gut.",
]

# 整段标红（R1 新增段落）
R1_FULL_PARAS = [
    "**Statistical unit.**",
    "**Immune–ENS proximity.**",
    "Using niche pseudobulk and the LIANA consensus resource",
    "In control colon, lymphoid tissue lay farther",
    "Restricting the analysis to the submucosa",
    "Consistent with this, the distance from submucosal ganglia",
]

# ---- R2（蓝色）：本轮修改 ----
R2_TARGETS = [
    # 5b：§3.6 标题与图 6 图注不再称 “immune-to-ENS”
    "Stromal-to-ENS ECM signalling: a collagen–CD44 axis in UC",
    "Cross-dataset validation and stromal-to-ENS ECM signalling.",
    # 5b：§2.5 说明两种来源归属
    "LR scores for source niche → ENS were computed as the product of the ligand mean in the source niche "
    "and the receptor mean in the ENS niche, per section (CellPhoneDB-style); the source niche was the immune "
    "niche in the primary analysis and the stromal niche for the collagen re-scoring reported in Section 3.6.",
    # R2-3：判定标准写入 §2.4
    "Between-group classifications of individual markers ('increased', 'decreased' or 'unchanged') were made "
    "on these per-section values and required complete separation: a marker was called changed only if all "
    "three UC section values lay outside the range of all three control values (the smallest attainable exact "
    "two-sided P = 0.1 at this sample size); markers without complete separation were called unchanged "
    "irrespective of the size of the between-group difference.",
    # R2-3：标题与措辞不再称 “largely preserved”
    "No consistent change in the ENS transcriptional programme",
    "ENS signatures showed no consistent change after depth-standardisation (4 of 25 markers separated).",
    "and the observation that no consistent change in the ENS transcriptome was detectable despite it — an "
    "absence of evidence rather than evidence of absence, given that with three sections per group a shift "
    "smaller than the between-section variability would not have been detected.",
    # R2-3：图 3 图注补充分母与 S6
    "Difference between group means (UC − control), in percentage points; because each group contains three "
    "sections, section-level medians and ranges are also reported in Supplementary Table S6.",
    # R2-3：题头字数与附表数
    "4,706 · Abstract: 288 words",
    "**Supplementary tables**: 9",
    # R2-C1/C2：面板内特异性 + 剂量-反应（新增 S7）
    "Across the 101 panel genes that could be scored, this placed SNCA 25th overall and first among the 22 PD risk "
    "genes, 4.9-fold above the next PD gene (ATP13A2, 2.6-fold); the 24 genes above SNCA were all neuronal or glial "
    "markers, whereas immune and epithelial genes lay at or below panel background (CD68 0.61, PTPRC 0.41, EPCAM "
    "0.09; Supplementary Table S7). LRRK2 showed no ENS enrichment (1.13-fold), so its colonic signal lies outside "
    "this compartment. Instead, LRRK2 was enriched in lymphoid follicles/TLS (7.8% versus 1.3% tissue-wide).",
    "Detection rose monotonically with the number of glial markers detected in the same bin (10.6% at zero, 16.0% at "
    "one, 18.5% at two and 35.5% at three or more, depth-standardised), a gradient present in both groups and not "
    "matched by neuronal markers (12.6%, 12.4%, 14.7% and 17.3%). These are descriptive frequencies, and because "
    "bins are not independent no bin-level test is reported.",
    # R2-C5：把阴性桥接改写成分区模型的预测检验
    "Because the compartment map predicts that colonic expression of these genes is set by compartment identity rather "
    "than by local immune context, detection within ganglia should not scale with proximity to lymphoid tissue; we tested "
    "this prediction directly.",
    "The absence of such a gradient is therefore consistent with, rather than contrary to, the compartmental "
    "organisation described above.",
]

# 整段标蓝（R2 新增/整段重写的段落）
R2_FULL_PARAS = [
    "To ask whether the ENS itself is altered in UC, we compared marker detection within ENS bins after "
    "depth-stratified standardisation, applying the complete-separation criterion",
    # 新主线
    "SNCA is the only Parkinson's disease risk gene enriched in the enteric nervous system",
    "The enteric nervous system (ENS) is embedded in the gut wall, yet in health it is rarely the target of the "
    "mucosal immune response, and whether",
    "The lymphoid signal inside the ENS compartment was plasma-cell",
    "The only PD risk gene enriched in the ENS compartment was SNCA",
    "We asked whether the colonic expression of Parkinson's disease risk genes",
    "This has three implications. First, for the ENS: the compartment is colonised",
    "The compartment map is, to our knowledge, the first unbiased",
    "**Conclusion.** Among 22 Parkinson's disease risk genes",
]


def smart(s: str) -> str:
    return s.replace("'", "\u2019")


def blocks(md_text: str) -> list[list[str]]:
    out = []
    for raw in re.split(r"\n\s*\n", md_text.strip()):
        lines = [ln.rstrip() for ln in raw.splitlines() if ln.strip()]
        if lines:
            out.append(lines)
    return out


def block_text(lines: list[str]) -> tuple[str, int]:
    m = re.match(r"^(#{1,3})\s+(.*)$", lines[0])
    if m:
        return " ".join([m.group(2)] + lines[1:]), len(m.group(1))
    return " ".join(lines), 0


def md_spans(text: str):
    spans, pos = [], 0
    for m in TOKEN.finditer(text):
        if m.start() > pos:
            spans.append((pos, m.start(), False, False, None))
        tok = m.group(0)
        if tok == "\\*":
            spans.append((m.start(), m.end(), False, False, "*"))
        elif tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            spans.append((m.start() + 2, m.end() - 2, True, False, None))
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            spans.append((m.start() + 1, m.end() - 1, False, True, None))
        else:
            spans.append((m.start(), m.end(), False, False, None))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text), False, False, None))
    return spans


def add_runs(par, text: str, mask: list[int]) -> tuple[int, int]:
    n_red = n_blue = 0
    for a, b, bold, italic, literal in md_spans(text):
        if literal is not None:
            r = par.add_run(literal)
            r.bold, r.italic = bold, italic
            continue
        if a >= b:
            continue
        cuts = [a]
        for p in range(a + 1, b):
            if mask[p] != mask[p - 1]:
                cuts.append(p)
        cuts.append(b)
        for s, e in zip(cuts[:-1], cuts[1:]):
            if e <= s:
                continue
            r = par.add_run(smart(text[s:e]))
            r.bold, r.italic = bold, italic
            if mask[s] == 1:
                r.font.color.rgb = RED
                n_red += 1
            elif mask[s] == 2:
                r.font.color.rgb = BLUE
                n_blue += 1
    return n_red, n_blue


def main() -> int:
    new_blocks = [block_text(b) for b in blocks(NEW_MD.read_text(encoding="utf-8"))]
    texts = [t for t, _ in new_blocks]

    mask_all = [[0] * len(t) for t in texts]
    hits_r1 = {tg: 0 for tg in R1_TARGETS}
    hits_r2 = {tg: 0 for tg in R2_TARGETS}

    for i, t in enumerate(texts):
        if any(t.startswith(p) for p in R1_FULL_PARAS):
            mask_all[i] = [1] * len(t)
            continue
        if any(t.startswith(p) for p in R2_FULL_PARAS):
            mask_all[i] = [2] * len(t)
            continue
        for tg in R1_TARGETS:
            start = 0
            while True:
                k = t.find(tg, start)
                if k < 0:
                    break
                for p in range(k, k + len(tg)):
                    mask_all[i][p] = 1
                hits_r1[tg] += 1
                start = k + len(tg)
        for tg in R2_TARGETS:
            start = 0
            while True:
                k = t.find(tg, start)
                if k < 0:
                    break
                for p in range(k, k + len(tg)):
                    mask_all[i][p] = 2
                hits_r2[tg] += 1
                start = k + len(tg)

    for label, hits in (("R1", hits_r1), ("R2", hits_r2)):
        missing = [tg[:60] for tg, n in hits.items() if n == 0]
        if missing:
            print(f"(warning) {label} 目标串未命中（多为已被整段着色取代）：")
            for m in missing:
                print("   -", m)

    doc = Document(str(TEMPLATE))
    for p in list(doc.paragraphs):
        p._element.getparent().remove(p._element)

    prev_heading, red_par, blue_par, red_runs, blue_runs = True, 0, 0, 0, 0
    for (text, level), mask in zip(new_blocks, mask_all):
        style = f"Heading {level}" if level else ("First Paragraph" if prev_heading else "Body Text")
        par = doc.add_paragraph(style=style)
        nr, nb = add_runs(par, text, mask)
        red_runs += nr
        blue_runs += nb
        red_par += 1 if 1 in mask else 0
        blue_par += 1 if 2 in mask else 0
        prev_heading = bool(level)

    n_it = italicise_genes(doc)
    doc.save(str(OUT))
    print(f"built {OUT}")
    print(f"  斜体基因 {n_it} 处；段落 {len(new_blocks)}")
    print(f"  R1 红字段落 {red_par}、run {red_runs}；R2 蓝字段落 {blue_par}、run {blue_runs}")
    print("  R2 目标串命中：")
    for tg, n in hits_r2.items():
        print(f"    {n}  {tg[:70]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
