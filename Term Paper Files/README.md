# School Co-Application Networks in Chile (SAE 2024)

Reproducible code, aggregated outputs, and LaTeX report for **CNET 5051**: testing revealed school markets across 30 grade-level co-application networks in five Chilean urban areas using a three-rung null-model ladder.

## Report

- Compiled PDF: `papers/cnet5051/Kumar_5051_draft2.pdf`
- LaTeX source: `papers/cnet5051/Kumar_5051_draft2.tex` (uses `papers/preamble_draft2.tex`, `papers/refs_draft2.bib`, `papers/latexmkrc`, and `papers/cnet5051/figures/F2_ladder_body.tex`)
- Table 5 in Appendix C of the report maps every figure, table, and diagnostic to its generating script and output path.

## Layout

```text
src/shared/          shared library modules (nulls, backbones, spatial, home_null, figures, ...)
src/00_data_preparation/   public data download (SHA-256 verified), SAE profile, school attributes
src/10_networks/     bipartite projection, raw Leiden/Louvain markets, descriptives
src/20_popularity_null/    Rung 1 curveball ensembles, Z vs 2Z phi, BH backbones, CCDFs, s_i/p_i
src/30_spatial_null/ Rung 2 doubly constrained gravity model, household CV, border & far-pair checks
src/40_home_null/    Rung 3 conditional-Poisson home null, rescaling diagnostic, cross-rung KS & ladder
outputs/             privacy-safe school-, pair-, and network-level aggregates and PNG figures
docs/                concise technical references (methods, network statistics, visualization conventions)
papers/              CNET 5051 LaTeX source, bibliography, preamble, and compiled PDF
```

## Privacy and Public Data

All inputs are public Chilean administrative datasets (MINEDUC Datos Abiertos SAE 2024, Official School Directory 2024, SEP School Summary 2024, and JUNAEB IVE-SINAE 2025) downloaded directly by `src/00_data_preparation/01_download.py` and verified against recorded SHA-256 checksums.

Raw and intermediate files under `data/` are git-ignored and are not here.

## Requirements

- **Python 3.11+** with packages in `requirements.txt` (`pip install -r requirements.txt`).
- **`bsdtar`** for extracting MINEDUC `.rar` archives in `01_download.py` (preinstalled on macOS; on Debian/Ubuntu install `libarchive-tools`).
- **Internet access** for downloading MINEDUC/JUNAEB archives (`01_download.py`) and Esri basemap tiles used in map figures (`contextily`).

## Reproducing the Pipeline

All aggregated CSV/TXT tables and PNG figures cited in the report are already included under `outputs/`. To rerun the full pipeline from scratch:

```bash
# Stage 00: download & prepare national tables (once)
python src/00_data_preparation/01_download.py 2024 --directorio 2024 --ive 2025 --sep 2024
python src/00_data_preparation/02_profile_sae.py 2024
python src/00_data_preparation/04_school_attributes.py

# Stages 10–40: per-area runs
for CITY in antofagasta iquique_alto_hospicio la_serena_coquimbo gran_valparaiso gran_concepcion; do
  python src/10_networks/10_build_networks.py              --city "$CITY" --year 2024
  python src/10_networks/11_raw_markets.py                 --city "$CITY" --year 2024
  python src/20_popularity_null/20_edge_tests.py           --city "$CITY" --year 2024
  python src/20_popularity_null/21_backbones.py            --city "$CITY" --year 2024
  python src/20_popularity_null/22_statistics_vs_null.py   --city "$CITY" --year 2024
  python src/20_popularity_null/23_ccdf_null.py            --city "$CITY" --year 2024 --figures
  python src/20_popularity_null/24_test_variants.py        --city "$CITY" --year 2024
  python src/30_spatial_null/30_spatial_null.py            --city "$CITY" --year 2024
  python src/30_spatial_null/32_type_far_pairs.py          --city "$CITY" --year 2024
  python src/30_spatial_null/33_spatial_diagnostics.py     --city "$CITY" --year 2024
  python src/40_home_null/40_home_null.py                  --city "$CITY" --year 2024
  python src/40_home_null/41_fig_home_null.py              --city "$CITY" --year 2024
done
python src/30_spatial_null/31_type_market_comuna.py --city antofagasta --year 2024

# Cross-city summaries, tables, and paper figures
python src/10_networks/12_raw_comuna_ari.py
python src/10_networks/13_basic_descriptives.py
python src/10_networks/14_table_grade_networks.py
python src/20_popularity_null/25_phi_normalization_summary.py
python src/20_popularity_null/26_netstats_vs_null.py
python src/20_popularity_null/27_strength_per_listing.py
python src/20_popularity_null/28_table_phi_backbones.py
python src/20_popularity_null/29_fig_ttest_se_vs_shuffle.py
python src/20_popularity_null/30_table_copay_strength_per_listing.py
python src/20_popularity_null/31_table_topology_summary.py
python src/30_spatial_null/30a_cv_select_f.py
python src/30_spatial_null/30c_single_null_strength.py
python src/30_spatial_null/30d_sibling_share.py
python src/30_spatial_null/35_gravity_diagnostics.py
python src/30_spatial_null/36_table_balancing_distance_corr.py
python src/30_spatial_null/37_table_cv_decay_forms.py
python src/40_home_null/42_strength_rescale_diagnostic.py
python src/40_home_null/43_distributions_by_rung.py
python src/40_home_null/44_fig_far_copay_ladder.py
python src/40_home_null/45_table_ks_ladder.py
python src/40_home_null/46_table_lift_coverage.py
python src/40_home_null/47_table_ladder_checks.py
```

Scripts `11`, `21`, `22`, `24`, `30`, `32`, and `33` also accept `--plots-only` to regenerate figures from saved outputs and intermediates without rerunning optimization or Monte Carlo draws.
