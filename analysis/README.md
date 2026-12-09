# Companion Paper Analysis and Figure Reproduction

This directory is kept separate from the installable `fateweight` Python package (`src/fateweight/`). It provides a self-contained command-line entry point to verify and reproduce the four main manuscript figures and numerical summary tables from the published Figshare supporting-records archive (`doi:10.6084/m9.figshare.35203708`).

## Quick Reproduction

### Option 1: From a locally downloaded Figshare archive

Download `scRL3-supporting-records.zip` from Figshare (`doi:10.6084/m9.figshare.35203708`), then run:

```bash
python analysis/reproduce_figures.py \
    --records-zip /path/to/scRL3-supporting-records.zip \
    --output-dir reproduced_figures
```

### Option 2: Automatic download from Figshare

When internet access is available, omitting `--records-zip` downloads `scRL3-supporting-records.zip` from Figshare article `35203708` into the output directory before rendering:

```bash
python analysis/reproduce_figures.py --output-dir reproduced_figures
```

### Verification-only mode (no plotting dependencies needed)

```bash
python analysis/reproduce_figures.py \
    --records-zip /path/to/scRL3-supporting-records.zip \
    --verify-only
```

## Outputs

Running `reproduce_figures.py` writes the following files into `--output-dir`:

| File | Description |
|---|---|
| `Fig1_method.{pdf,png}` | Method schematic & synthetic thinning recovery comparison (unweighted vs `fateweight` vs uniform baseline) |
| `Fig2_recovery.{pdf,png}` | Recovery on real data: per-dataset shifts, locked residual shift & noise cost (`1.8%` / `4.3%` UL; `13.6%` / `21.0%` UL), and full-size snapshots (24,885–226,614 cells) |
| `Fig3_mechanism_robustness.{pdf,png}` | Component ablation (`18.4%` walk-only, `0%` PCA/lists without transitions, `317%` output rescaling), CellRank 2 kernels, and robustness to weight error (`0.5–1.5x`) and impure sorts (`80–90%`) |
| `Fig4_clonal_effect.{pdf,png}` | Clonal calibration bias on iEP and cord blood, and per-dataset skill change with the prespecified margin (`0.020`) |
| `reproduced_summary.json` | Machine-readable extract of every headline figure value from `scRL3-supporting-records.zip` |

## Dependencies

Figure rendering requires `matplotlib>=3.7` (installed via `pip install "fateweight[analysis]"` or `pip install matplotlib`). Verification-only mode uses only the Python standard library.
