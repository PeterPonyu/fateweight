# fateweight

[![CI](https://github.com/PeterPonyu/fateweight/actions/workflows/ci.yml/badge.svg)](https://github.com/PeterPonyu/fateweight/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24774348.svg)](https://doi.org/10.5281/zenodo.24774348)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`fateweight` corrects cell-fate probabilities when some cell populations were under-sampled.

Cell sorting and selective capture often sequence some terminal populations at a lower rate than others. Fate probabilities computed by a random walk on a cell–cell graph (as in CellRank) then shift away from the under-sampled populations, although no cell's fate has changed.

`fateweight` gives each sequenced cell a weight: one over its population's inclusion fraction, the fraction of that population that was sequenced. If 20% of the erythroid cells were sequenced, each erythroid cell gets weight 5. The weights enter all three steps of the computation: the principal components, the neighbour lists and the random-walk transitions (see [Code structure](#code-structure)). It works on `AnnData` objects and can also weight CellRank 2 kernels.

## Installation

Step by step, in a new environment (Python 3.10 or later; step 2 needs `git`). Installation takes one to two minutes.

```bash
# 1. Create and activate a new environment
python3 -m venv fateweight-env
source fateweight-env/bin/activate      # on Windows: fateweight-env\Scripts\activate

# 2. Install fateweight from GitHub
pip install "git+https://github.com/PeterPonyu/fateweight.git"

# 3. Check the installation (prints 2.2.0)
python -c "import fateweight; print(fateweight.__version__)"
```

With conda, replace step 1 by `conda create -n fateweight python=3.12 -y` and `conda activate fateweight`.

Optional extras, installed the same way:

| Extra | Adds | Install |
|---|---|---|
| `amg` | `pyamg`, a fast solver for large snapshots (used above 50,000 non-terminal cells) | `pip install "fateweight[amg] @ git+https://github.com/PeterPonyu/fateweight.git"` |
| `cellrank` | `cellrank`, for weighted CellRank 2 kernels | `pip install "fateweight[cellrank] @ git+https://github.com/PeterPonyu/fateweight.git"` |
| `all` | Both, plus plotting and test tools | `pip install "fateweight[all] @ git+https://github.com/PeterPonyu/fateweight.git"` |

Every release is archived on Zenodo ([doi:10.5281/zenodo.24774348](https://doi.org/10.5281/zenodo.24774348)). To install exactly release 2.2.0:

```bash
pip install "git+https://github.com/PeterPonyu/fateweight.git@v2.2.0"
```

## Quick start

This example runs offline in a few seconds. It uses the bundled dataset: 500 simulated cells that run from progenitors to two fates, `fate_A` and `fate_B`.

```python
import numpy as np
import fateweight as fw

adata = fw.load_synthetic_bifurcation()

# Sequence only 20% of the fate_A cells, as a sort would
fate_a = np.flatnonzero(adata.obs["state"].to_numpy() == "fate_A")
kept_a = np.random.default_rng(100).choice(fate_a, size=fate_a.size // 5, replace=False)
keep = adata.obs["state"].to_numpy() != "fate_A"
keep[kept_a] = True
thinned = adata[keep].copy()

ends = ["fate_A", "fate_B"]
full = fw.fate_probabilities(adata, terminal_key="state", terminal_states=ends, copy=True)
plain = fw.fate_probabilities(thinned, terminal_key="state", terminal_states=ends, copy=True)
weighted = fw.fate_probabilities(
    thinned,
    group_key="state",                    # obs column with each cell's population
    inclusion_fractions={"fate_A": 0.2},  # fraction of each population that was kept
    terminal_states=ends,
    copy=True,
)

# Mean probability of fate_A among the progenitors
for name, ad in [("full", full), ("thinned", plain), ("fateweight", weighted)]:
    prog = ad.obs["is_progenitor"].to_numpy()
    print(f"{name:<11}{ad.obsm['fateweight_probs'][prog, 0].mean():.3f}")
```

Output:

```
full       0.394
thinned    0.306
fateweight 0.415
```

Keeping 20% of the `fate_A` cells lowers the progenitors' mean probability of `fate_A` from 0.394 to 0.306. With the weights it returns to 0.415, close to the full-data value.

## Your own data

```python
fw.fate_probabilities(
    adata,                                        # log-normalised expression in adata.X
    group_key="population",                       # obs column: population or sorting gate of each cell
    inclusion_fractions={"Ery": 0.2, "Mk": 0.5},  # fraction of each population sequenced; others 1.0
    terminal_states=["Ery", "Mk", "Mono"],        # terminal populations, in output column order
)
```

| Output | Content |
|---|---|
| `adata.obsm["fateweight_probs"]` | Fate probabilities, cells × terminal states (rows sum to 1) |
| `adata.uns["fateweight"]["terminal_states"]` | Column order of the probabilities |
| `adata.obs["fateweight_weight"]` | Weight of each cell (1 / inclusion fraction) |
| `adata.obsm["X_fateweight_pca"]` | Weighted principal components |
| `adata.obsp["fateweight_transitions"]` (also `_adjacency`, `_distances`) | The weighted graph, with `store_graph=True` |

For a sorted sample:

- **Weight every sorted population**, progenitors included, not only the terminal ones. `inclusion_fractions` takes any population of `group_key`.
- **Use longer neighbour lists**: `n_neighbors=60`. With the default of 15 the weights lower the error too, but after a very uneven sort some cells may keep no path to a terminal population.
- **The recorded fractions need not be exact.** In the paper's tests the correction still worked when they were off by a factor of 1.25 in either direction.
- **What the weights restore:** the share of each population in the components, the neighbour lists and the walk. They work on whole populations, so check with `fw.diagnose_selection` that the sort kept the cell states within each gate evenly. Marker genes come from the cells that were kept: a population needs enough of them to show its markers.

Other settings:

- **Large snapshots.** With the `amg` extra, the default `solver="auto"` switches to the multigrid solver at 50,000 non-terminal cells (`amg_threshold`).
- **Precomputed weights.** Pass an `obs` column of per-cell weights with `weight_key=` instead of `inclusion_fractions`. For sorts with known native gate proportions, `fw.weights_from_gate_proportions(gate_ids, native_proportions, anchor="mean1")` computes them. The proportions can also come from an unsorted sample of the same tissue.
- **Expression input.** Use `layer=` for another expression layer or `use_rep=` for an embedding in `obsm`.
- **Selection check.** `fw.diagnose_selection` tests whether one weight per sorting gate is enough, before you rely on it (tutorial, section 1.5).
- **CellRank 2.** `fw.weighted_connectivity_kernel` and `fw.weighted_pseudotime_kernel` return weighted kernels (tutorial, section 1.4).

## Code structure

The contribution of `fateweight` is where the weights enter the computation. Those parts are in bold.

| File | What it does |
|---|---|
| `src/fateweight/weights.py` | Cell weights: one over the inclusion fraction (`inclusion_weights`), or from the native gate proportions of a sort (`weights_from_gate_proportions`) |
| `src/fateweight/embed.py` | **Weighted principal components** (`weighted_pca`): the components of a dataset in which each cell is repeated by its weight, computed without copying cells |
| `src/fateweight/graph.py` | **Weighted neighbour lists and walk transitions** (`build_weighted_graph`): each neighbour counts by its weight, and the walk moves to each neighbour in proportion to its weight. The transitions must be weighted: weighting only the components and neighbour lists does not remove the shift |
| `src/fateweight/diagnostic.py` | **Selection check** (`diagnose_selection`): whether one weight per sorting gate is enough, or the sort selected cells within a gate unevenly |
| `src/fateweight/absorb.py` | Fate probabilities as absorption probabilities of the walk: direct sparse LU, or multigrid conjugate gradient for large snapshots (`solve_absorption`) |
| `src/fateweight/api.py` | `fate_probabilities`: weights, components, graph and absorption in one call on an `AnnData` object |
| `src/fateweight/cellrank.py` | Weighted CellRank 2 kernels |
| `src/fateweight/datasets.py` | The bundled example dataset |
| `analysis/` | The scripts behind the paper's results |
| `tests/` | Tests, run on Python 3.10, 3.11 and 3.12 at every push. `tests/test_agreement.py` checks that integer weights give the same components and fate probabilities as repeating each cell |

## Documentation

- [`docs/tutorial.md`](docs/tutorial.md): worked examples on the bundled dataset (offline), CellRank 2, the selection check, and the public iEP lineage-tracing cohort with measured runtimes.
- [`docs/tutorial.ipynb`](docs/tutorial.ipynb): Part 1 of the tutorial as an executed notebook.
- [`docs/parameters.md`](docs/parameters.md): every function and parameter.
- [`analysis/`](analysis/): the scripts behind the paper's results, and the accessions of its public datasets.

## Tests

```bash
git clone https://github.com/PeterPonyu/fateweight.git
cd fateweight
pip install -e ".[amg,dev]"
pytest
```

Tests that need CellRank are skipped when the `cellrank` extra is not installed.

## Citation

Please cite the archived software: Fu Z. *fateweight* v2.2.0. Zenodo, [doi:10.5281/zenodo.24774348](https://doi.org/10.5281/zenodo.24774348). GitHub's "Cite this repository" button gives the same entry.

Source data and records of the paper are on Figshare: [doi:10.6084/m9.figshare.35203708](https://doi.org/10.6084/m9.figshare.35203708).

## License

MIT. See [`LICENSE`](LICENSE).
