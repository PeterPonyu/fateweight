# Public Data Record

All seven single-cell lineage-tracing cohorts analysed in the accompanying paper are publicly available from public repositories. Processed benchmark summary tables (`Supplementary_Source_Data.xlsx` and `scRL3-supporting-records.zip`) are deposited on Figshare (`doi:10.6084/m9.figshare.35203708`).

## Cohorts and Public Accessions

| Cohort | Biological System | Barcoding Method | Terminal States | Scored Cells | Scored Clones | Public Identifier |
|---|---|---|---:|---:|---:|---|
| In vivo (LARRY) | Mouse haematopoiesis, transplant | LARRY | 8 | 479 | 338 | GEO: `GSM4185643` |
| Cytokine (LARRY) | Mouse haematopoiesis, culture | LARRY | 8 | 933 | 622 | GEO: `GSM4185644` |
| CellTag-multi LSK | Mouse haematopoiesis, culture | CellTag-multi | 7 | 395 | 337 | scLTdb: `doi:10.5281/zenodo.12176634` |
| CellTag-multi iEP | Mouse fibroblast-to-iEP reprogramming | CellTag-multi | 2 | 668 | 240 | scLTdb: `doi:10.5281/zenodo.12176634` |
| CREST | Mouse ventral midbrain | CRISPR (CREST) | 11 | 900 | 390 | scLTdb: `doi:10.5281/zenodo.12176634` |
| Cord blood | Human cord-blood CD34+ cells | CLADES / clonal tracing | 3 | 81 | 66 | GEO: `GSE276896`; Figshare: `27908142` |
| Transplant (non-longitudinal) | Mouse haematopoiesis, LT-HSC transplant | LARRY (TCF15 study) | 6 | 5,998 | 144 | scLTdb: `doi:10.5281/zenodo.12176634` |

## Dataset Citations

The entries below follow the `[dataset]` citation format required by *Bioinformatics*:

- `[dataset]` Weinreb C, Rodriguez-Fraticelli A, Camargo FD, Klein AM. 2020. Lineage tracing on transcriptional landscapes links state to fate during differentiation (in vivo haematopoiesis, LARRY). Gene Expression Omnibus (GEO), `GSM4185643` (series `GSE140802`; primary article doi:`10.1126/science.aaw3381`).
- `[dataset]` Weinreb C, Rodriguez-Fraticelli A, Camargo FD, Klein AM. 2020. Lineage tracing on transcriptional landscapes links state to fate during differentiation (cytokine haematopoiesis culture, LARRY). Gene Expression Omnibus (GEO), `GSM4185644` (series `GSE140802`; primary article doi:`10.1126/science.aaw3381`).
- `[dataset]` Jindal K, Adil MT, Yamaguchi N, Yang X, Wang HC, Kamimoto K, *et al.* 2024. Single-cell lineage capture across genomic modalities with CellTag-multi (LSK haematopoiesis and fibroblast-to-iEP reprogramming cohorts). Accessed via scLTdb, Zenodo `doi:10.5281/zenodo.12176634` (primary article doi:`10.1038/s41587-023-01931-4`; scLTdb doi:`10.1093/nar/gkae913`).
- `[dataset]` Xie L, Liu H, You Z, Wang L, Li Y, Zhang X, *et al.* 2023. Comprehensive spatiotemporal mapping of single-cell lineages in developing mouse brain by CRISPR-based barcoding (CREST ventral midbrain cohort). Accessed via scLTdb, Zenodo `doi:10.5281/zenodo.12176634` (primary article doi:`10.1038/s41592-023-01947-3`; scLTdb doi:`10.1093/nar/gkae913`).
- `[dataset]` Gao M, Barile M, Chabra S, Haltalli M, Calderbank EF, Chao Y, *et al.* 2025. CLADES: human cord-blood CD34+ clonal lineage-tracing cohort. Gene Expression Omnibus (GEO) `GSE276896` and Figshare record `27908142` (primary article doi:`10.1038/s41467-025-63150-6`).
- `[dataset]` Rodriguez-Fraticelli AE, Weinreb C, Wang SW, Migueles RP, Jankovic M, Usart M, *et al.* 2020. Single-cell lineage tracing unveils a role for TCF15 in haematopoiesis (LT-HSC transplant cohort). Accessed via scLTdb, Zenodo `doi:10.5281/zenodo.12176634` (primary article doi:`10.1038/s41586-020-2503-6`; scLTdb doi:`10.1093/nar/gkae913`).
- `[dataset]` Fu Z. 2026. Source data and supporting records for inverse-probability weighted graph absorption (`Supplementary_Source_Data.xlsx` and `scRL3-supporting-records.zip`). Figshare, `doi:10.6084/m9.figshare.35203708`.

## Bundled Test Data

The `fateweight` package also ships a small synthetic bifurcating differentiation dataset (`src/fateweight/data/synthetic_bifurcation.h5ad`, generated deterministically by `fateweight.make_synthetic_bifurcation()`) so unit tests and the quick-start tutorial run offline without external downloads.
