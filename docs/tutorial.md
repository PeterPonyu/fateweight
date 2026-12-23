# `fateweight` Tutorial

This tutorial walks through two end-to-end workflows:

1. **Offline quick-start on the bundled synthetic bifurcation dataset** (`500 cells x 55 genes`, runs in ~1 second with no downloads).
2. **Real-data workflow on the public CellTag-multi iEP reprogramming cohort** (Jindal *et al.*, 2024; 12,000-cell snapshot and 226,614-cell full-size snapshot via AMG-CG), with expected outputs and measured runtimes.

Part 1 is also available as an executed notebook, [`tutorial.ipynb`](tutorial.ipynb).

---

## Part 1: Bundled Synthetic Bifurcation Dataset (Offline)

### 1.1 Load the test dataset and compute the unthinned reference

```python
import time
import numpy as np
import fateweight as fw

adata = fw.load_synthetic_bifurcation()
print(adata)
print(adata.obs["state"].value_counts())

t0 = time.perf_counter()
full = fw.fate_probabilities(
    adata,
    terminal_key="state",
    terminal_states=["fate_A", "fate_B"],
    copy=True,
)
print(f"Unthinned reference solved in {time.perf_counter() - t0:.2f} s")

prog = adata.obs["is_progenitor"].to_numpy()
P_full = full.obsm["fateweight_probs"][prog]
print(f"Mean progenitor P(fate_A) on full graph: {P_full[:, 0].mean():.3f}")
```

Expected output:

- `adata` has 500 cells x 55 genes (`160` progenitor, `140` transition, `100` `fate_A`, `100` `fate_B`).
- Runtime: ~0.1–0.2 s on a standard CPU.
- Mean progenitor `P(fate_A)` on the unthinned graph: **0.394**.

### 1.2 Simulate 20% retention of `fate_A` and recover predictions with `fateweight`

Suppose FACS or selective capture retains only **20%** of `fate_A` cells (`f = 0.2`, inverse-probability weight `m = 5.0`), while all other populations are retained at `f = 1.0`.

```python
fa_idx = np.flatnonzero(adata.obs["state"].to_numpy() == "fate_A")
rng = np.random.default_rng(100)
kept_fa = rng.choice(fa_idx, size=int(round(0.2 * fa_idx.size)), replace=False)

keep = np.ones(adata.n_obs, dtype=bool)
keep[fa_idx] = False
keep[kept_fa] = True
thinned = adata[keep].copy()
sub_prog = thinned.obs["is_progenitor"].to_numpy()

# 1. Standard unweighted graph absorption (biased by thinning)
unweighted = fw.fate_probabilities(
    thinned,
    terminal_key="state",
    terminal_states=["fate_A", "fate_B"],
    copy=True,
)

# 2. Design-weighted graph absorption with fateweight (single call)
weighted = fw.fate_probabilities(
    thinned,
    group_key="state",
    inclusion_fractions={"fate_A": 0.2},
    terminal_states=["fate_A", "fate_B"],
    copy=True,
)

P_unw = unweighted.obsm["fateweight_probs"][sub_prog]
P_fw = weighted.obsm["fateweight_probs"][sub_prog]

tv_unw = 0.5 * np.abs(P_unw - P_full).sum(axis=1).mean()
tv_fw = 0.5 * np.abs(P_fw - P_full).sum(axis=1).mean()

print(f"Mean progenitor P(fate_A): full={P_full[:, 0].mean():.3f}, "
      f"unweighted={P_unw[:, 0].mean():.3f}, fateweight={P_fw[:, 0].mean():.3f}")
print(f"Mean TV from full: unweighted={tv_unw:.4f}, fateweight={tv_fw:.4f} "
      f"({(1 - tv_fw / tv_unw) * 100:.1f}% reduction)")
```

Across 6 independent 20%-thinning draws on this bundled dataset (compared against same-size uniform subsampling):

| Estimator | Mean TV from Unthinned | Residual Shift $e_S$ | Behavior |
|---|---:|---:|---|
| Unweighted graph absorption | `0.1172` | `1.000` (reference) | Shifted away from the thinned fate |
| Uniform thinning baseline | `0.0247` | `0.000` (floor) | Same number of cells, no shift |
| **`fateweight` (PCA + lists + transitions)** | **`0.0342`** | **`-0.029`** | Removes the shift |
| Weighted transitions only | `0.0812` | `0.431` | Removes over half of the shift |
| Weighted PCA + lists only (unweighted walk) | `0.1886` | `2.599` | Does not remove the shift: the transitions need the weights |
| Naive output rescaling (`P[:, A] /= f`) | `0.2419` | `4.033` | Overshoots |

### 1.3 Extreme thinning and the `min_neighbors` guard

When an inclusion fraction is very small (e.g., `f = 0.02`, so `m = 50 > n_neighbors - 1 = 14`), a cell's pure weight-cut list can stop after a single high-weight neighbour. Setting `min_neighbors=5` enforces a floor of at least five distinct positive-distance neighbours per cell prior to symmetrization:

```python
fw.fate_probabilities(
    thinned,
    group_key="state",
    inclusion_fractions={"fate_A": 0.02},
    terminal_states=["fate_A", "fate_B"],
    min_neighbors=5,
    copy=True,
)
```

### 1.4 Optional CellRank 2 integration

If `cellrank>=2.0` is installed (`pip install "fateweight[cellrank] @ git+https://github.com/PeterPonyu/fateweight.git"`), inverse-probability weights can be applied directly inside CellRank 2's `ConnectivityKernel` or `PseudotimeKernel`:

```python
import cellrank as cr

w = fw.inclusion_weights(thinned.obs["state"], {"fate_A": 0.2})

# Weighted ConnectivityKernel (returns a CellRank PrecomputedKernel)
ck = fw.weighted_connectivity_kernel(thinned, w, n_comps=50, n_neighbors=15)

# Weighted PseudotimeKernel
pk = fw.weighted_pseudotime_kernel(
    thinned,
    w,
    start_mask=thinned.obs["is_progenitor"].to_numpy(),
    n_comps=50,
    n_neighbors=15,
)

# Pass it to CellRank 2's estimator
estimator = cr.estimators.GPCCA(ck)
names = thinned.obs_names.to_numpy()
estimator.set_terminal_states({
    "fate_A": list(names[thinned.obs["state"].to_numpy() == "fate_A"]),
    "fate_B": list(names[thinned.obs["state"].to_numpy() == "fate_B"]),
})
estimator.compute_fate_probabilities(solver="direct", use_petsc=False)
```

In the paper's tests on full-size datasets, weights in the transitions of this connectivity kernel removed most of the shift when one population was thinned and 15 neighbours were used (with unweighted components, `recompute_pca=False`), but not with 60 neighbours or after sorts of several populations. For sorted samples, `fw.fate_probabilities` is the tested choice.

### 1.5 Selection-regime diagnostic (`diagnose_selection`), smooth kernels, and enriched gates (`m < 1`)

Before trusting constant gate-level weights on a physically sorted dataset, check whether selection within a gate is uniform (identifiable) or biased along maturation/spatial gradients (non-identifiable) using `fw.diagnose_selection()`. Passing as few as 50 unsorted reference cells enables Mode 1 (combining standardized Energy Distance and boundary-conductance distortion $|1 - \hat{\rho}_{\text{bnd}}|$); passing a gate fluorescence/reporter covariate enables zero-aliquot Mode 2 (within-gate Moran's $I$ and boundary-vs-interior shift):

```python
w = fw.inclusion_weights(thinned.obs["state"], {"fate_A": 0.2})
pcs = weighted.obsm["X_fateweight_pca"]
tmask = thinned.obs["state"].isin(["fate_A", "fate_B"]).to_numpy()
gmask = thinned.obs["state"].to_numpy() == "fate_A"
graph = fw.build_weighted_graph(pcs, w, n_neighbors=15, affinity="soft_taper")

diag = fw.diagnose_selection(
    graph,
    terminal_mask=tmask,
    gate_mask=gmask,
    coords=pcs,
    reference_coords=pcs[gmask],  # replace with unsorted aliquot in the same PCA basis
)
print(f"Status: {diag.status}, Mode 1 score: {diag.mode1_score:.3f}, N_eff_bnd: {diag.n_eff_boundary:.1f}")
```

When a terminal gate is **enriched** rather than thinned (`m < 1.0`, e.g., FACS enrichment with stage-mass-conserved weights $m_g = p_{\text{unsorted}}(g) / p_{\text{seq}}(g)$), `fateweight` automatically expands the exact candidate neighbour pool up to `max_candidate_neighbors=256` so cumulative neighbour mass still reaches $k - 1 = 14$. Passing `affinity="soft_taper"` further halves single-cell near-tie jumps across the neighbour-list cut.

---

## Part 2: Public CellTag-multi iEP Reprogramming Cohort

The CellTag-multi fibroblast-to-induced endoderm progenitor (iEP) reprogramming dataset (Jindal *et al.*, 2024; public archive via scLTdb `doi:10.5281/zenodo.12176634`, listed in [`analysis/datasets.tsv`](../analysis/datasets.tsv)) has two terminal states (`"reprogramming"` and `"dead-end"`).

### 2.1 Workflow on log-normalized highly variable genes

Download the iEP files from the scLTdb archive above and install the `amg` extra (see the README). Build an `AnnData` object with log1p-normalized expression of the 2,000 most variable genes and the cell states in `obs["state"]` (`"reprogramming"`, `"dead-end"` and the non-terminal states), and save it as `ctm_iep_hvg2000.h5ad`:

```python
import anndata as ad
import numpy as np
import fateweight as fw

# Load prepared public iEP AnnData (2,000 HVGs, log1p-normalized)
adata_iep = ad.read_h5ad("ctm_iep_hvg2000.h5ad")

# Reference on all cells (solver="amg" needs the amg extra)
ref = fw.fate_probabilities(
    adata_iep,
    terminal_key="state",
    terminal_states=["reprogramming", "dead-end"],
    solver="amg",
    copy=True,
)

# Keep 20% of the terminal "reprogramming" cells (f = 0.2, weight 5.0)
rep = np.flatnonzero(adata_iep.obs["state"].to_numpy() == "reprogramming")
kept = np.random.default_rng(0).choice(rep, size=int(round(0.2 * rep.size)), replace=False)
keep = adata_iep.obs["state"].to_numpy() != "reprogramming"
keep[kept] = True
adata_iep_thinned = adata_iep[keep].copy()

# Weighted fate probabilities on the thinned snapshot
weighted = fw.fate_probabilities(
    adata_iep_thinned,
    group_key="state",
    inclusion_fractions={"reprogramming": 0.2},
    terminal_states=["reprogramming", "dead-end"],
    solver="amg",
    copy=True,
)
```

### 2.2 Expected outputs and measured runtimes on iEP

Measured on one CPU core (`n_jobs=1`, `n_comps=50`, `n_neighbors=15`, exact neighbours), on a 12,000-cell snapshot of the cohort and on the full cohort. Another random draw of the kept cells changes the means slightly.

| Snapshot | Cells (non-terminal) | Solver | Runtime | Peak memory | Check |
|---|---:|---|---:|---:|---|
| 12,000-cell snapshot | 12,000 (11,613) | Direct LU (`solver="direct"`) | `15.2 s` | `< 0.5 GiB` | Reference (exact) |
| 12,000-cell snapshot | 12,000 (11,613) | AMG-CG (`solver="amg"`, `tol=1e-12`) | `3.4 s` (10 CG iters/fate) | `< 0.5 GiB` | Largest difference from direct LU over six cohorts: `3.1e-12` |
| 12,000-cell thinned (`reprogramming` at `f=0.2`) | 11,844 | AMG-CG (`fateweight`) | `3.5 s` | `< 0.5 GiB` | Mean progenitor `P(reprogramming)`: `0.667` with all cells, `0.363` thinned without weights, `0.616` with `fateweight` |
| Full-size iEP snapshot | 226,614 (218,800) | AMG-CG (`solver="auto"`, `amg_threshold=50000`) | `184 s` total (`7.6 s` solve) | `1.8 GiB` | Direct LU fails at this size (32-bit index limit); AMG-CG completes |
