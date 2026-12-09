# fateweight

When fluorescence-activated cell sorting (FACS) or selective capture removes part of a terminal population with known inclusion fractions, graph-absorption cell-fate probabilities shift systematically.
**`fateweight`** applies Horvitz–Thompson inverse-probability weights (`1 / f`) across weighted PCA (without row duplication), weight-cut k-NN neighbour lists, and reversible random-walk transitions to recover unthinned fate predictions on `AnnData` objects.
It scales to hundreds of thousands of cells via smoothed-aggregation algebraic multigrid conjugate gradients (`pyamg`), supports both terminal depletion (`m > 1`) and physical FACS enrichment (`m < 1`, via automatic candidate-pool expansion and optional smooth `"soft_taper"` / `"gaussian"` affinities), provides a Three-Mode Selection Diagnostic (`diagnose_selection`) to detect within-gate maturation- or spatial-selection bias before trusting constant gate weights, and ships optional weighted connectivity and pseudotime kernels for CellRank 2.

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

# Full development, AMG, and CellRank 2 extras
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
# Optional: diagnose within-gate selection bias & weight anchoring before trusting constant gate weights
diag = fw.diagnose_selection(
    adata.obsp["fateweight_transitions"],  # pass store_graph=True above
    terminal_mask=adata.obs["state"].isin(["fate_A", "fate_B"]).to_numpy(),
    gate_mask=(adata.obs["state"] == "fate_A").to_numpy(),
    weights=adata.obs["fateweight_weight"].to_numpy(),
)
print(diag.status, diag.n_eff_boundary, diag.stage_mass_ratio)
```

For large datasets (e.g., > 50,000 transient cells), `solver="auto"` automatically switches from direct sparse LU (`scipy.sparse.linalg.splu`) to smoothed-aggregation AMG-CG (`pyamg`, `tol=1e-12`, `maxiter=5000`), or you can request `solver="amg"` explicitly. When using multi-gate FACS sorting with known native gate proportions $\pi_g$, compute anchored per-cell weights with `fw.weights_from_gate_proportions(gate_ids, native_proportions, anchor="max1")` (default `"max1"` sets $m_g = (\pi_g / \hat{\pi}_g) / \max_h(\pi_h / \hat{\pi}_h) \in (0, 1]$ to match the proportional-native local k-NN bandwidth; `"mean1"` conserves mean stage mass `1.0`; `"progenitor"` anchors `mean(m[progenitor_mask]) == 1.0`, while ungated `-1` / `None` cells receive weight `1.0`). Whenever any `m_j < 1`, `build_weighted_graph` automatically expands the k-NN candidate query so cumulative neighbour mass reaches `n_neighbors - 1`.

## Documentation

- **Tutorial (Markdown):** [`docs/tutorial.md`](docs/tutorial.md) — step-by-step walkthrough on the bundled synthetic bifurcation dataset and the public CellTag-multi iEP reprogramming cohort, including recovery metrics, mechanism ablations, CellRank 2 kernels, and measured runtimes.
- **Tutorial (Executed Notebook):** [`docs/tutorial.ipynb`](docs/tutorial.ipynb) — runnable Jupyter notebook with executed outputs on the bundled dataset and documented iEP workflow.
- **Complete Parameter Reference:** [`docs/parameters.md`](docs/parameters.md) — every public function, return container, optional parameter, type, default, valid range, and mathematical definition.
- **Public Data Record:** [`DATA_RECORD.md`](DATA_RECORD.md) — public repository accessions (GEO, ArrayExpress, Figshare, scLTdb) and `[dataset]` citations for all lineage-tracing and physical-FACS validation cohorts analysed in the paper.

## Citation

If you use `fateweight` in your research, please cite the accompanying manuscript and archived software release:

> Fu, Z. (2026). *fateweight*: inverse-probability weights in the graph walk recover cell-fate probabilities after terminal populations are thinned. Manuscript.
>
> Software: Zenodo, `doi:10.5281/zenodo.24774348` (all versions). Source data and supporting records: Figshare, `doi:10.6084/m9.figshare.35203708`.

## License

MIT License. See [`LICENSE`](LICENSE).
