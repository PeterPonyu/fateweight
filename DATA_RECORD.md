# Public Data Record

All public single-cell cohorts analysed in the accompanying paper (seven clonal lineage-tracing cohorts, fifteen physically sorted or enriched designs plus a near-native null control across six studies, two tuning cohorts, and sixteen public single-cell datasets used in the robustness atlas) are available from public repositories. Processed numerical records and summary tables are deposited on Figshare (`doi:10.6084/m9.figshare.35203708`).

## Primary and Sorted-Design Cohorts

| Cohort | Biological System | Design | Terminal States | Public Identifier |
|---|---|---|---:|---|
| In vivo (LARRY) | Mouse haematopoiesis, transplant | Controlled thinning (`f = 0.2`) | 8 | GEO `GSM4185643` (series `GSE140802`) |
| Cytokine (LARRY) | Mouse haematopoiesis, 4 media | Controlled thinning (`f = 0.2`) | 8 | GEO `GSM4185644` (series `GSE140802`) |
| CellTag-multi LSK | Mouse haematopoiesis, culture | Controlled thinning (`f = 0.2`) | 7 | scLTdb `doi:10.5281/zenodo.12176634` |
| CellTag-multi iEP | Mouse fibroblast to iEP | Controlled thinning (`f = 0.2`) | 2 | scLTdb `doi:10.5281/zenodo.12176634` |
| CREST | Mouse ventral midbrain | Controlled thinning (`f = 0.2`) | 11 | scLTdb `doi:10.5281/zenodo.12176634` |
| Cord blood | Human cord-blood CD34+ | Controlled thinning (`f = 0.2`) | 3 | GEO `GSE276896`; Figshare `27908142` |
| Transplant (TCF15) | Mouse LT-HSC transplant | Single-harvest thinning (`f = 0.2`) | 6 | scLTdb `doi:10.5281/zenodo.12176634` |
| Watermelon | Human PC9 persisters, 3 gates | Physical sort (`4.1x`) | 3 | scLTdb `doi:10.5281/zenodo.12176634` |
| Pellin B | Human adult BM `Lin-`, 4 gates | Physical sort (`14.1x`) | 5 | GEO `GSE117498` |
| Pellin A | Human adult BM `CD34+`, 7 gates | Physical sort (`262.9x`) | 5 | GEO `GSE117498` |
| Tusi P1–P5 | Mouse BM `Kit+CD55+`, 5 gates | Physical sort (`10.4x`) | 3 | GEO `GSE89754` |
| Popescu F3, F5, F7, F6 | Human fetal liver, `CD45+/-` | Physical sort (`1.9x–30.2x`) | 4–5 | ArrayExpress `E-MTAB-7407` |
| Jardine (7 libraries) | Human fetal BM, `CD45+/-` (`F38, F41 3'/5', F45, F21, F30` + `F29` null control) | Physical sort (`1.03x–11.2x`) | 7–8 | ArrayExpress `E-MTAB-9389` |
| Böttcher | Mouse small intestinal crypts | Enriched (`24.6x`, annotated lineage) | 5 | GEO `GSE152325` |

## Additional Public Datasets

- **Tuning cohorts:** LARRY *in vitro* (GEO `GSM4185642`, series `GSE140802`) and CellTag reprogramming (GEO `GSE99915`).
- **Multi-dataset robustness atlas:** Public single-cell datasets from scLTdb (`doi:10.5281/zenodo.12176634`), GEO (`GSE130148`, `GSE132188`, `GSE141259`, `GSE95753`, `GSE247719`), ENA (`PRJEB37166`), and the Human Cell Atlas bone-marrow dataset.

## Bundled Test Data

The `fateweight` package ships a small synthetic bifurcating differentiation dataset (`src/fateweight/data/synthetic_bifurcation.h5ad`, generated deterministically by `fateweight.make_synthetic_bifurcation()`) so unit tests and the quick-start tutorial run offline without external downloads.
