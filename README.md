# Compartment-resolved mapping of Parkinson's disease risk genes in the human colonic enteric nervous system

Analysis code for the manuscript *"SNCA is the only Parkinson's disease risk gene enriched in the enteric nervous system of the human colon, and this compartmentalisation is preserved in ulcerative colitis"* (He & Bai).

The pipeline starts from Visium HD 16-µm bins of six full-thickness colon sections (three UC, three controls), annotates ENS bins and colonic niches, reconstructs enteric ganglia, runs the spatial statistics and gene-set tests, and generates all figures and supplementary tables.

## Data

| Data | Repository | Accession |
|---|---|---|
| Raw FASTQ | NCBI BioProject | **PRJNA1528864** |

Put the downloaded sections under `data/` as described in [`data/README.md`](data/README.md). Intermediate tables are written to `work/`; no intermediate file needs to be downloaded.

## Requirements

```
pip install -r requirements.txt
```

Python 3.11 was used for the analyses; R is not required.

## Order of execution

| Step | Script | Main output |
|---|---|---|
| 0 | `scripts/phase0_gene_detection.py` | per-gene detection rates |
| 0b | `scripts/phase0b_ens_mask.py` | ENS mask (7,601 bins) |
| 1 | `scripts/01_extract_working_data.py` | `work/obs_bins.parquet`, `work/panel_expr.npy`, `work/panel_genes.txt` |
| 2 | `scripts/02_ens_clustering.py` | ENS transcriptional clusters |
| 3 | `scripts/03_ganglia_and_description.py` | `tables/ganglia.csv` (318 ganglia, ≥3 bins) |
| 4 | `scripts/04_segregation_null.py` | lymphoid-ENS separation, whole-section null |
| 5 | `scripts/12_zone_matched_segregation.py` | zone-matched null (submucosa / muscularis propria) |
| 6 | `scripts/20_segregation_masked.py` | tissue-mask-constrained toroidal null |
| 7 | `scripts/21_ganglia_distance_um.py` | ganglion → lymphoid distances (µm) |
| 8 | `scripts/28_ganglia_threshold_sensitivity.py` | threshold sweep (2-8 bins) |
| 9 | `scripts/05_pd_panel.py` | `tables/表格_C1_面板ENS富集*.csv` (22 PD genes) |
| 10 | `scripts/07_depth_matched_state.py` | depth-standardised marker detection |
| 11 | `scripts/08_global_detection_control.py` | global detection control |
| 12 | `scripts/09_geneset_level_tests.py`, `scripts/16_geneset_null.py` | gene-set tests and 2,000 permutations |
| 13 | `scripts/10_scrna_validation.py` | single-cell validation (GSE214695, GSE156905) |
| 14 | `scripts/18_mouse_dss_validation.py` | mouse DSS validation (GSE22307) |
| 15 | `scripts/06_pseudobulk_lr.py`, `scripts/24_lr_stromal_to_ens.py` | ligand-receptor scores, stromal vs immune source |
| 16 | `scripts/25_pd_gene_vs_lymphoid.py`, `scripts/26_mixed_model_sensitivity.py` | ganglion-level proximity models |
| 17 | `scripts/22_specificity_reference.py` | proximity specificity controls |
| 18 | `scripts/27_build_supplementary_tables.py` | supplementary tables S1-S9 |
| 19 | `scripts/11_figures.py`, `scripts/figexport.py` | individual figure panels |
| 20 | `scripts/build_figs_1456.py`, `scripts/build_fig3_v2.py` | Figures 1-6 (assembled) |
| 21 | `scripts/build_v4_docx.py` | manuscript DOCX from the Markdown source |

Histological validation: `scripts/make_histo_package.py`, `make_ganglion_crops.py`, `make_judge_sheets2.py` produce the blinded annotation sheets; the resulting annotations are reported in Supplementary Table S10.

## Key definitions

- **ENS bin**: 16-µm bin whose expression profile matches the neuronal/glial programme (7,601 bins across six sections).
- **Ganglion**: connected component of ≥3 ENS bins under four-neighbour adjacency on the array grid (`--min-bins 3`); the threshold sweep is provided in `tables/ganglia_threshold_sensitivity.csv`.
- **Sections 1-3**, UC; **sections 4-6**, control. Section IDs: X02406462-12, X2213512-10, X2328898-18 (UC); X02425304-L2, X02425307-L1, X02425322-L3 (control).

## Notes

- Scripts resolve their root as `UC_ENS_ROOT` (environment variable) or the repository folder, so no path editing is needed. Data are expected under `data/` and derived tables are written to `work/`.
- Figures are drawn at 600 dpi and 180 mm width; panel letters and fonts follow the journal style.
- The `work/` and `data/` directories are not tracked.

## License

MIT (see [`LICENSE`](LICENSE)).
