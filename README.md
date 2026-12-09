# fateweight

When fluorescence-activated cell sorting (FACS) or selective capture removes part of a terminal population with known inclusion fractions, graph-absorption cell-fate probabilities shift systematically.
**`fateweight`** applies Horvitz–Thompson inverse-probability weights (`1 / f`) across weighted PCA (without row duplication), weight-cut k-NN neighbour lists, and reversible random-walk transitions to recover unthinned fate predictions on `AnnData` objects.
It scales to hundreds of thousands of cells via smoothed-aggregation algebraic multigrid conjugate gradients (`pyamg`) and provides optional weighted connectivity and pseudotime kernels for CellRank 2.

## Installation

Install from GitHub (Python >= 3.10):

```bash
pip install "git+https://github.com/PeterPonyu/fateweight.git"
```

With optional extras:

```bash
# Scalable AMG conjugate-gradient solver for large snapshots (> 50,000 cells)
pip install "fateweight[amg] @ git+https://github.com/PeterPonyu/fateweight.git"

# CellRank 2 weighted kernel adapters
pip install "fateweight[cellrank] @ git+https://github.com/PeterPonyu/fateweight.git"

# Full development, AMG, CellRank 2, and figure-reproduction extras
pip install "fateweight[all] @ git+https://github.com/PeterPonyu/fateweight.git"
```

## Minimal Example

```python
import fateweight as fw

# Load the bundled synthetic bifurcating differentiation dataset (500 cells x 55 genes)
adata = fw.load_synthetic_bifurcation()

# Suppose FACS or selective sampling retained 20% of "fate_A" cells (f = 0.2 -> weight = 5.0)
fw.fate_probabilities(
    adata,
    group_key="state",
    inclusion_fractions={"fate_A": 0.2},
    terminal_states=["fate_A", "fate_B"],
)

# Normalized fate probabilities (n_obs x n_terminal_states) and column order
probs = adata.obsm["fateweight_probs"]
states = adata.uns["fateweight"]["terminal_states"]
print(states, probs[:3])
```

For large datasets (e.g., > 50,000 transient cells), `solver="auto"` automatically switches from direct sparse LU (`scipy.sparse.linalg.splu`) to smoothed-aggregation AMG-CG (`pyamg`), or you can request `solver="amg"` explicitly.

## Documentation

- **Tutorial (Markdown):** [`docs/tutorial.md`](docs/tutorial.md) — step-by-step walkthrough on the bundled synthetic bifurcation dataset and the public CellTag-multi iEP reprogramming cohort, including recovery metrics, mechanism ablations, CellRank 2 kernels, and measured runtimes.
- **Tutorial (Executed Notebook):** [`docs/tutorial.ipynb`](docs/tutorial.ipynb) — runnable Jupyter notebook with executed outputs on the bundled dataset and documented iEP workflow.
- **Complete Parameter Reference:** [`docs/parameters.md`](docs/parameters.md) — every public function, return container, optional parameter, type, default, valid range, and mathematical definition.
- **Public Data Record:** [`DATA_RECORD.md`](DATA_RECORD.md) — public repository accessions (GEO, Figshare, scLTdb) and `[dataset]` citations for all seven lineage-tracing cohorts analysed in the paper.

## Citation

If you use `fateweight` in your research, please cite the accompanying manuscript and archived software release:

> Fu, Z. (2026). *fateweight*: inverse-probability weights in the graph walk recover cell-fate predictions after thinning of terminal populations. Manuscript in preparation / *Bioinformatics* (submitted). Software archive: Zenodo (`doi:10.5281/zenodo.24774349`, release tag pending publication). Supporting result tables: Figshare (`doi:10.6084/m9.figshare.35203708`).

## Paper Analysis and Figure Reproduction

The [`analysis/`](analysis/) directory is kept separate from the installable `fateweight` library and documents how to reproduce the four main manuscript figures and numerical summaries directly from the published Figshare supporting records archive (`doi:10.6084/m9.figshare.35203708`):

```bash
python analysis/reproduce_figures.py --records-zip scRL3-supporting-records.zip --output-dir reproduced_figures
```

See [`analysis/README.md`](analysis/README.md) for details.

## License

MIT License. See [`LICENSE`](LICENSE).
