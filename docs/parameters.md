# `fateweight` Complete Parameter Reference

This reference documents every public function, return dataclass, and every positional and optional parameter in `fateweight` (`v2.1.0`), including types, default values, valid ranges, and exact mathematical behavior.

The defaults are the settings of the paper: **50 weighted principal components** (`n_comps=50`), **15 nearest neighbours** (`n_neighbors=15`, exact search), **weight-cut neighbour lists** accumulating neighbour weights to `k - 1 = 14`, **binary OR symmetrization** (`symmetrize="or"`), and **weighted transitions** $W_{ij} = A_{ij} m_j$.

---

## 1. High-Level AnnData API

### `fateweight.fate_probabilities`

```python
fate_probabilities(
    adata: AnnData,
    *,
    group_key: str | None = None,
    inclusion_fractions: Mapping[Any, float] | None = None,
    terminal_key: str | None = None,
    terminal_states: Sequence[Any] | None = None,
    weight_key: str | None = None,
    reference: float = 1.0,
    default_fraction: float = 1.0,
    allow_unknown_groups: bool = False,
    layer: str | None = None,
    use_rep: str | None = None,
    n_comps: int = 50,
    svd_solver: Literal["auto", "arpack", "full"] = "auto",
    n_neighbors: int = 15,
    metric: str = "euclidean",
    exact: bool = True,
    min_neighbors: int | None = None,
    affinity: Literal["binary", "soft_taper", "gaussian"] = "binary",
    symmetrize: Literal["or", "mutual", "none"] = "or",
    max_candidate_neighbors: int = 256,
    solver: Literal["auto", "direct", "amg"] = "auto",
    amg_threshold: int = 50000,
    tol: float = 1e-12,
    maxiter: int = 5000,
    random_state: int = 0,
    n_jobs: int = 1,
    key_added: str = "fateweight",
    store_graph: bool = False,
    copy: bool = False,
) -> AnnData | None
```

Runs the complete four-stage pipeline (`inclusion_weights` -> `weighted_pca` -> `build_weighted_graph` -> `solve_absorption`) on an `AnnData` object.

| Parameter | Type | Default | Valid Values / Range | Mathematical Behavior & Purpose |
|---|---|---|---|---|
| `adata` | `anndata.AnnData` | *required* | Non-empty `AnnData` (`n_obs >= 2`) | Input single-cell dataset (log-normalized expression in `adata.X` or `layer`, or precomputed embedding in `obsm[use_rep]`). |
| `group_key` | `str \| None` | `None` | Column name in `adata.obs` | Cell group labels identifying sampling/sorting strata. Required when `inclusion_fractions` is provided; also used as default for `terminal_key`. |
| `inclusion_fractions` | `Mapping[Any, float] \| None` | `None` | `{group: f}` with `0 < f <= 1` | Known retention/inclusion fractions per group. Converted to per-cell weights $m_i = \text{reference} / f_{g(i)}$. Mutually exclusive with `weight_key`. If both are `None`, all weights default to `1.0` (unweighted graph absorption). |
| `terminal_key` | `str \| None` | `None` | Column name in `adata.obs` | Column identifying terminal populations. Defaults to `group_key` when `None`. |
| `terminal_states` | `Sequence[Any] \| None` | `None` | Non-empty unique labels present in `obs[terminal_key]` | Ordered list of absorbing terminal fates determining output column order. May be omitted only if `obs[terminal_key]` marks transient cells as `NaN`/`None` and terminal cells with non-missing fate names. |
| `weight_key` | `str \| None` | `None` | Column name in `adata.obs` | Precomputed strictly positive finite per-cell weights (e.g., exact Horvitz–Thompson weights $n_g / k_g$ or cell-specific inverse probabilities). Mutually exclusive with `inclusion_fractions`. |
| `reference` | `float` | `1.0` | Finite float `> 0` | Numerator in $m_i = \text{reference} / f_i$. Under the standard `reference=1.0, default_fraction=1.0`, unthinned cells carry weight `1.0` and a 20%-retained population carries weight `5.0`. |
| `default_fraction` | `float` | `1.0` | Finite float `0 < default_fraction <= 1` | Inclusion fraction assigned to groups absent from `inclusion_fractions`. |
| `allow_unknown_groups` | `bool` | `False` | `True` or `False` | If `False`, raises `ValueError` when any key in `inclusion_fractions` is absent from `obs[group_key]`. Set `True` to ignore absent keys. |
| `layer` | `str \| None` | `None` | Key in `adata.layers` | Expression matrix layer used for weighted PCA instead of `adata.X`. Mutually exclusive with `use_rep`. |
| `use_rep` | `str \| None` | `None` | Key in `adata.obsm` | Precomputed 2D embedding (e.g. precomputed weighted PCs). Skips `weighted_pca` and builds the neighbour graph directly on `obsm[use_rep]`. Mutually exclusive with `layer`. |
| `n_comps` | `int` | `50` | `1 <= n_comps <= min(n_obs, n_vars)` | Number of weighted principal components (must be `< min(n_obs, n_vars)` for `svd_solver="arpack"`). |
| `svd_solver` | `str` | `"auto"` | `"auto"`, `"arpack"`, `"full"` | Backend for `weighted_pca`. `"auto"` uses exact dense SVD for small dense arrays (`<= 2.5e6` elements) or when `n_comps == min(n_obs, n_vars)`, and matrix-free ARPACK otherwise. |
| `n_neighbors` | `int` | `15` | `2 <= n_neighbors <= n_obs` | Neighbourhood size $k$ (Scanpy convention, including self). Candidate lists hold $k - 1$ positive-distance neighbours and are truncated where cumulative weight reaches $k - 1$. |
| `metric` | `str` | `"euclidean"` | Any metric supported by scikit-learn / Scanpy | Pairwise distance metric in embedding space. |
| `exact` | `bool` | `True` | `True` or `False` | `True` uses deterministic exact search (`sklearn.neighbors.NearestNeighbors`); `False` uses Scanpy's approximate neighbour search (`scanpy.pp.neighbors`). |
| `min_neighbors` | `int \| None` | `None` | `None` or `1 <= min_neighbors <= n_neighbors - 1` | Optional lower bound on the number of distinct positive-distance neighbours kept per cell before symmetrization (e.g., `5` guards against extreme weights $m_j > k - 1$ collapsing lists to a single cell). |
| `affinity` | `str` | `"binary"` | `"binary"`, `"soft_taper"`, `"gaussian"` | Edge kernel inside each weight-cut neighbourhood: `"binary"` (0/1, default), `"soft_taper"` (continuous fractional boundary cut reducing near-tie jumps 2.2×), or `"gaussian"` (continuous Gaussian affinity). |
| `symmetrize` | `str` | `"or"` | `"or"`, `"mutual"`, `"none"` | Adjacency symmetrization rule: `"or"` forms union (default); `"mutual"` keeps mutual edges only; `"none"` keeps directed lists. |
| `max_candidate_neighbors` | `int` | `256` | Integer `>= n_neighbors` | Upper bound on automatically expanded neighbour queries when `min(weights) < 1.0` (e.g., FACS enrichment or stage-mass-conserved weights) so cumulative weight reaches `n_neighbors - 1`. |
| `solver` | `str` | `"auto"` | `"auto"`, `"direct"`, `"amg"` | Linear solver for the grounded Laplacian. `"auto"` uses direct SuperLU below `amg_threshold` transient cells and smoothed-aggregation AMG-CG at or above `amg_threshold` (if `pyamg` is installed and the walk is reversible). |
| `amg_threshold` | `int` | `50000` | Integer `>= 0` | Transient-cell count at which `solver="auto"` switches to AMG-CG. |
| `tol` | `float` | `1e-12` | Finite float `> 0` | Relative residual convergence tolerance (`rtol`) for AMG-CG. |
| `maxiter` | `int` | `5000` | Integer `>= 1` | Maximum conjugate-gradient iterations per terminal fate under AMG. |
| `random_state` | `int` | `0` | Any integer | Seed for ARPACK's initial Lanczos vector `v0` and approximate neighbour search (`exact=False`). |
| `n_jobs` | `int` | `1` | Positive int or `-1` | Parallel threads for exact neighbour search (`1` guarantees thread-independent reproducibility). |
| `key_added` | `str` | `"fateweight"` | Non-empty string | Output prefix: writes `obsm[f"{key_added}_probs"]`, `obs[f"{key_added}_weight"]`, `obsm[f"X_{key_added}_pca"]` (when `use_rep is None`), and `uns[key_added]`. |
| `store_graph` | `bool` | `False` | `True` or `False` | When `True`, also saves sparse `obsp[f"{key_added}_distances"]`, `obsp[f"{key_added}_adjacency"]`, and `obsp[f"{key_added}_transitions"]`. |
| `copy` | `bool` | `False` | `True` or `False` | When `True`, operates on and returns a copy of `adata`; when `False`, modifies `adata` in place and returns `None`. |

---

## 2. Weight Computation (`fateweight.weights`)

### `fateweight.inclusion_weights`

```python
inclusion_weights(
    groups: Sequence[Any] | np.ndarray | pd.Series | pd.Categorical,
    fractions: Mapping[Any, float],
    *,
    reference: float = 1.0,
    default_fraction: float = 1.0,
    allow_unknown: bool = False,
) -> np.ndarray
```

Computes per-cell inverse-probability weights $m_i = \text{reference} / f_{g(i)}$.

| Parameter | Type | Default | Valid Values / Range | Description |
|---|---|---|---|---|
| `groups` | 1D array-like | *required* | Non-empty, 1D, no `NaN`/`None` | Group label for each cell. |
| `fractions` | `Mapping[Any, float]` | *required* | Values finite `0 < f <= 1`, non-bool | Inclusion fraction for each thinned/sampled group. |
| `reference` | `float` | `1.0` | Finite float `> 0`, non-bool | Reference inclusion scale (numerator of $m_i$). |
| `default_fraction` | `float` | `1.0` | Finite float `0 < f <= 1`, non-bool | Fraction for groups not listed in `fractions`. |
| `allow_unknown` | `bool` | `False` | `True` or `False` | Whether to allow keys in `fractions` that do not appear in `groups`. |

### `fateweight.weights_from_gate_proportions`

```python
weights_from_gate_proportions(
    gate_ids: Sequence[Any] | np.ndarray | pd.Series | pd.Categorical | pd.Index,
    native_proportions: Mapping[Any, float] | Sequence[float] | np.ndarray,
    *,
    anchor: Literal["max1", "mean1", "progenitor"] = "max1",
    progenitor_mask: Sequence[bool] | np.ndarray | pd.Series | None = None,
) -> np.ndarray
```

Computes anchored per-cell inverse-probability weights for multi-gate FACS datasets from observed gate assignments and known native (unsorted) gate proportions $\pi_g$ (normalized automatically from raw percentages or event counts). Letting $\hat{\pi}_g = n_g / N_{\text{gated}}$ and $r_g = \pi_g / \hat{\pi}_g$:

- `anchor="max1"` (default): $m_g = r_g / \max_h r_h \in (0, 1]$, matching the exact proportional-native inclusion fraction $N_{\text{prop}} \pi_g / n_g$ and local weight-cut k-NN bandwidth.
- `anchor="mean1"`: $m_g = r_g = \pi_g / \hat{\pi}_g$, conserving mean weight `1.0` across gated cells.
- `anchor="progenitor"`: scales gated weights so `mean(m[progenitor_mask]) == 1.0`.

**Use `anchor="mean1"` when several populations were sorted.** The scale of the weights sets the length of the neighbour lists. In the paper's tests on simulated sorts of whole tissues, weights with mean 1 left 9% of the shift with 15 neighbours and 16% with 60. With the default scale 60% and 126% were left.

The native proportions can also be counted in an unsorted sample of the same tissue.

Cells marked `-1` or `None` / `NaN` in `gate_ids` represent ungated stages (e.g., unsorted early timepoints) and receive weight `1.0`.

| Parameter | Type | Default | Valid Values / Range | Description |
|---|---|---|---|---|
| `gate_ids` | 1D array-like | *required* | Non-empty 1D; `-1` / `None` / `NaN` mark ungated cells | Per-cell FACS gate identifier. |
| `native_proportions` | `Mapping[Any, float]` or 1D numeric sequence | *required* | Strictly positive finite values (non-bool), auto-normalized to sum to 1 | Native unsorted gate proportions, percentages, or event counts. Sequences map indices `0 .. G-1`. |
| `anchor` | `str` | `"max1"` | `"max1"`, `"mean1"`, `"progenitor"` | Weight anchoring scale controlling the weight-cut k-NN bandwidth. |
| `progenitor_mask` | 1D bool array-like \| `None` | `None` | Boolean mask of length `len(gate_ids)` with `>= 1` `True` | Required when `anchor="progenitor"`; anchors `mean(m[progenitor_mask]) == 1.0`. |

### `fateweight.validate_weights`

```python
validate_weights(
    weights: Sequence[float] | np.ndarray,
    n_obs: int | None = None,
) -> np.ndarray
```

| Parameter | Type | Default | Valid Values / Range | Description |
|---|---|---|---|---|
| `weights` | 1D array-like | *required* | Non-empty 1D, all finite and `> 0` | Precomputed per-cell weights to validate and coerce to contiguous `float64`. |
| `n_obs` | `int \| None` | `None` | Positive int or `None` | Expected length; raises `ValueError` on mismatch. |

---

## 3. Weighted Embedding (`fateweight.embed`)

### `fateweight.weighted_pca`

```python
weighted_pca(
    X: np.ndarray | sp.spmatrix,
    weights: np.ndarray | list[float] | None = None,
    *,
    n_comps: int = 50,
    svd_solver: Literal["auto", "arpack", "full"] = "auto",
    random_state: int = 0,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]
```

Computes the weighted mean $\mu = (\sum_i m_i x_i) / (\sum_i m_i)$, the top `n_comps` right singular vectors $V_d$ of $\operatorname{diag}(\sqrt{m})(X - \mathbf{1}\mu^T)$ with deterministic sign canonicalization (largest-magnitude loading positive), and projected scores $Z = (X - \mathbf{1}\mu^T) V_d$. For integer weights $m_i$, this reproduces explicit row replication identically without copying rows.

| Parameter | Type | Default | Valid Values / Range | Description |
|---|---|---|---|---|
| `X` | 2D dense or SciPy sparse matrix | *required* | Shape `(n_obs, n_vars)`, `n_obs >= 2`, finite | Cell-by-feature expression matrix. |
| `weights` | 1D array-like \| `None` | `None` | Strictly positive finite length `n_obs` | Per-cell design weights (`None` uses all ones). |
| `n_comps` | `int` | `50` | `1 <= n_comps <= min(n_obs, n_vars)` | Number of components (`< min(n_obs, n_vars)` if `svd_solver="arpack"`). |
| `svd_solver` | `str` | `"auto"` | `"auto"`, `"arpack"`, `"full"` | `"arpack"` never densifies sparse matrices; `"full"` runs exact dense `numpy.linalg.svd`. |
| `random_state` | `int` | `0` | Any integer | Seed for ARPACK initial vector `v0`. |
| `return_info` | `bool` | `False` | `True` or `False` | When `True`, returns `(coords, info)` with `"mean"`, `"components"`, `"singular_values"`, `"variance"`, `"variance_ratio"`, and `"solver"`. |

---

## 4. Weighted Neighbour Graph (`fateweight.graph`)

### `fateweight.knn_distances`

```python
knn_distances(
    coords: np.ndarray,
    *,
    n_neighbors: int = 15,
    metric: str = "euclidean",
    exact: bool = True,
    random_state: int = 0,
    n_jobs: int = 1,
) -> sp.csr_matrix
```

| Parameter | Type | Default | Valid Values / Range | Description |
|---|---|---|---|---|
| `coords` | 2D array-like | *required* | Finite `(n_obs, n_dims)` | Cell coordinates (e.g. weighted PCA). |
| `n_neighbors` | `int` | `15` | `2 <= n_neighbors <= n_obs` | Total neighbours including self; each row stores `n_neighbors - 1` other cells. |
| `metric` | `str` | `"euclidean"` | Valid sklearn/Scanpy metric | Pairwise distance metric. |
| `exact` | `bool` | `True` | `True` or `False` | Exact `NearestNeighbors` vs approximate `scanpy.pp.neighbors`. |
| `random_state` | `int` | `0` | Any integer | Seed for approximate neighbour search (`exact=False`). |
| `n_jobs` | `int` | `1` | Positive int or `-1` | Threads for exact neighbour search. |

### `fateweight.weight_cut_graph`

```python
weight_cut_graph(
    distances: sp.spmatrix,
    weights: np.ndarray | list[float] | None = None,
    *,
    n_neighbors: int = 15,
    min_neighbors: int | None = None,
    symmetrize: Literal["or", "mutual", "none"] = "or",
    weight_transitions: bool = True,
) -> WeightedGraph
```

For each cell $i$, orders its positive-distance neighbours in `distances` by ascending distance (stable sort), retains the shortest prefix $j_1, \dots, j_r$ with $\sum_{t=1}^r m_{j_t} \ge k - 1$ (or at least `min_neighbors` when set), symmetrizes into binary adjacency $A$, forms $W_{ij} = A_{ij} m_j$ (when `weight_transitions=True`), and row-normalizes $P_{ij} = W_{ij} / \sum_\ell W_{i\ell}$.

| Parameter | Type | Default | Valid Values / Range | Description |
|---|---|---|---|---|
| `distances` | SciPy sparse matrix | *required* | Square `(n_obs, n_obs)`, `n_obs >= 2` | Directed k-NN distance matrix. |
| `weights` | 1D array-like \| `None` | `None` | Strictly positive finite length `n_obs` | Per-cell design weights (`None` uses all ones). |
| `n_neighbors` | `int` | `15` | Integer `>= 2` | Target cumulative neighbour weight threshold is `n_neighbors - 1`. |
| `min_neighbors` | `int \| None` | `None` | `None` or `1 <= min_neighbors <= n_neighbors - 1` | Floor on distinct positive-distance neighbours kept per cell before symmetrization. |
| `symmetrize` | `str` | `"or"` | `"or"`, `"mutual"`, `"none"` | Binary union, mutual intersection, or directed graph. |
| `weight_transitions` | `bool` | `True` | `True` or `False` | If `True`, `W = A @ diag(m)`; if `False`, `W = A` (ablation mode). |

### `fateweight.build_weighted_graph`

```python
build_weighted_graph(
    coords: np.ndarray,
    weights: np.ndarray | list[float] | None = None,
    *,
    n_neighbors: int = 15,
    metric: str = "euclidean",
    exact: bool = True,
    min_neighbors: int | None = None,
    symmetrize: Literal["or", "mutual", "none"] = "or",
    weight_transitions: bool = True,
    random_state: int = 0,
    n_jobs: int = 1,
) -> WeightedGraph
```

Convenience wrapper calling `knn_distances` followed by `weight_cut_graph`. Returns a `WeightedGraph` dataclass with attributes `.transition`, `.weights_matrix`, `.adjacency`, `.distances`, `.neighbor_counts`, and `.cell_weights`.

---

## 5. Absorption Solvers (`fateweight.absorb`)

### `fateweight.solve_absorption`

```python
solve_absorption(
    W: sp.spmatrix | np.ndarray | WeightedGraph,
    terminal_mask: np.ndarray | Sequence[bool],
    terminal_labels: np.ndarray | Sequence[Any],
    *,
    terminal_states: Sequence[Any] | None = None,
    solver: Literal["auto", "direct", "amg"] = "auto",
    amg_threshold: int = 50000,
    tol: float = 1e-10,
    maxiter: int = 500,
) -> AbsorptionResult
```

Solves $(D_T - W_{TT}) H_T = W_{TE} E$ over all transient cells that can reach at least one terminal state.

| Parameter | Type | Default | Valid Values / Range | Description |
|---|---|---|---|---|
| `W` | Sparse/dense matrix or `WeightedGraph` | *required* | Square `(n_obs, n_obs)`, finite, non-negative | Unnormalized edge-weight matrix $W$, row-normalized transition matrix $P$, or `WeightedGraph`. |
| `terminal_mask` | 1D boolean array-like | *required* | Length `n_obs`, at least one `True` | Mask identifying absorbing terminal cells. |
| `terminal_labels` | 1D sequence/array | *required* | Length `n_obs` or `terminal_mask.sum()`, no missing values on terminal cells | Terminal fate label for each terminal cell. |
| `terminal_states` | `Sequence[Any] \| None` | `None` | Non-empty unique sequence covering all terminal cell labels | Explicit column ordering of terminal fates (defaults to sorted unique labels). |
| `solver` | `str` | `"auto"` | `"auto"`, `"direct"`, `"amg"` | Linear solver backend (`direct` = SuperLU; `amg` = smoothed-aggregation AMG-CG on symmetrized SPD grounded Laplacian). |
| `amg_threshold` | `int` | `50000` | Integer `>= 0` | Transient cell count threshold for `"auto"` to select AMG-CG. |
| `tol` | `float` | `1e-12` | Finite float `> 0` | Relative CG stopping tolerance (`rtol`) under AMG. |
| `maxiter` | `int` | `5000` | Integer `>= 1` | Maximum CG iterations per terminal state under AMG. |

Returns an `AbsorptionResult` dataclass with attributes `.probabilities`, `.raw_probabilities`, `.absorbed_mass`, `.terminal_states`, `.transient_indices`, `.reachable_mask`, `.solver_used`, `.iterations`, and `.scaling_mode`.

### `fateweight.reach_any_end`

```python
reach_any_end(W: sp.spmatrix, terminal_mask: np.ndarray) -> np.ndarray
```

Reverse breadth-first search returning a 1D boolean mask of cells that have a directed path in `W` to at least one `True` entry of `terminal_mask`.

---

## 6. CellRank 2 Integration (`fateweight.cellrank`)

### `fateweight.reweight_transition_matrix`

```python
reweight_transition_matrix(
    transition_matrix: sp.spmatrix | np.ndarray,
    weights: np.ndarray | Sequence[float],
) -> sp.csr_matrix
```

Computes $T'_{ij} = T_{ij} m_j / \sum_\ell T_{i\ell} m_\ell$ (no `cellrank` dependency required).

### `fateweight.weighted_dpt`

```python
weighted_dpt(
    coords: np.ndarray,
    connectivities: sp.spmatrix,
    start_mask: np.ndarray | Sequence[bool],
    weights: np.ndarray | Sequence[float] | None = None,
    *,
    n_comps: int = 15,
    n_dcs: int = 10,
    random_state: int = 0,
) -> np.ndarray
```

Computes exact design-weighted diffusion pseudotime (matching cell replication of the density-normalized diffusion operator and weighted start-cell centroid root selection).

| Parameter | Type | Default | Valid Values / Range | Description |
|---|---|---|---|---|
| `coords` | 2D array-like | *required* | Shape `(n_obs, n_dims)` | Cell embedding used to choose the root cell nearest the weighted centroid of `start_mask`. |
| `connectivities` | SciPy sparse matrix | *required* | Symmetric non-negative `(n_obs, n_obs)` | Affinity/connectivity graph (e.g. `adata.obsp["connectivities"]`). |
| `start_mask` | 1D boolean array-like | *required* | Length `n_obs`, at least one `True` | Mask of candidate start/progenitor cells. |
| `weights` | 1D array-like \| `None` | `None` | Strictly positive finite length `n_obs` | Per-cell design weights (`None` uses all ones, matching Scanpy DPT). |
| `n_comps` | `int` | `15` | Integer `>= 2` | Number of diffusion map eigencomponents computed. |
| `n_dcs` | `int` | `10` | `1 <= n_dcs <= n_comps` | Number of leading diffusion components summed into the DPT metric. |
| `random_state` | `int` | `0` | Any integer | Seed for ARPACK `eigsh`. |

### `fateweight.weighted_connectivity_kernel`

```python
weighted_connectivity_kernel(
    adata: AnnData,
    weights: np.ndarray | Sequence[float],
    *,
    n_comps: int = 50,
    n_neighbors: int = 15,
    metric: str = "euclidean",
    exact: bool = True,
    density_normalize: bool = True,
    recompute_pca: bool = True,
    use_rep: str | None = None,
    layer: str | None = None,
    svd_solver: Literal["auto", "arpack", "full"] = "auto",
    random_state: int = 0,
) -> cellrank.kernels.PrecomputedKernel
```

Requires `cellrank>=2.0`. Computes weighted PCA + Scanpy neighbour graph + CellRank 2 `ConnectivityKernel` + column transition reweighting $T'_{ij} \propto T_{ij} m_j$. All parameters share the semantics of `fate_probabilities`, with `density_normalize` forwarded to `ConnectivityKernel.compute_transition_matrix` and `recompute_pca` controlling whether to compute weighted PCA (`True`) or reuse `adata.obsm["X_pca"]` (`False`).

### `fateweight.weighted_pseudotime_kernel`

```python
weighted_pseudotime_kernel(
    adata: AnnData,
    weights: np.ndarray | Sequence[float],
    *,
    time_key: str | None = None,
    start_mask: np.ndarray | Sequence[bool] | None = None,
    use_weighted_dpt: bool = False,
    n_comps: int = 50,
    n_neighbors: int = 15,
    n_diffmap_comps: int = 15,
    n_dcs: int = 10,
    metric: str = "euclidean",
    exact: bool = True,
    recompute_pca: bool = True,
    use_rep: str | None = None,
    layer: str | None = None,
    svd_solver: Literal["auto", "arpack", "full"] = "auto",
    threshold_scheme: Literal["hard", "soft"] = "hard",
    frac_to_keep: float = 0.3,
    b: float = 10.0,
    nu: float = 0.5,
    random_state: int = 0,
) -> cellrank.kernels.PrecomputedKernel
```

Requires `cellrank>=2.0`. Provide exactly one of `time_key` (existing pseudotime column in `adata.obs`) or `start_mask` (computes DPT via `weighted_dpt`, controlled by `use_weighted_dpt`, `n_diffmap_comps`, and `n_dcs`). `use_weighted_dpt` defaults to `False` (unweighted DPT on the weighted-PCA graph) because weighting the diffusion-map transition operator degraded shift removal (`e_S = 0.242` vs `0.098`); passing `True` emits a `UserWarning`. Parameters `threshold_scheme`, `frac_to_keep`, `b`, and `nu` are forwarded directly to CellRank 2's `PseudotimeKernel.compute_transition_matrix`.

---

## 8. Selection-Identifiability Diagnostics (`fateweight.diagnostic`)

### `fateweight.diagnose_selection`

```python
diagnose_selection(
    W: sp.spmatrix | WeightedGraph,
    terminal_mask: np.ndarray,
    gate_mask: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    coords: np.ndarray | None = None,
    reference_coords: np.ndarray | None = None,
    reference_boundary_frac: np.ndarray | None = None,
    gate_covariate: np.ndarray | None = None,
    n_neighbors: int = 15,
    max_subsample: int = 1000,
    random_state: int = 0,
) -> SelectionDiagnosticResult
```

Tests whether constant gate-level inverse-probability weighting is identifiable on a terminal gate:

- **Mode 1 (`reference_coords` provided; as few as 50 unsorted cells):** combines dimensionless within-gate Energy Distance (`energy_distance_std`) and Boundary-Conductance Distortion (`|1 - rho_bnd_hat|`) into `mode1_score = sqrt(ED) + 0.5 * |1 - rho_bnd_hat|` (validated at `ROC-AUC = 0.989` for predicting Rule S failure across 13 random, orthogonal-spatial, and maturation-aligned selection regimes).
- **Mode 2 (`gate_covariate` provided; zero unsorted aliquot required):** computes within-gate spatial autocorrelation (`morans_i` on `W_gg`) and boundary-vs-interior covariate shift (`abs_d_cov`) into `mode2_score = max(0, morans_i) + 0.5 * abs_d_cov` (`ROC-AUC = 0.821–0.849`).
- **Mode 3 (always computed; zero external data):** boundary effective sample size (`n_eff_boundary`) and terminal-to-transient mean weight ratio (`stage_mass_ratio`, flagging unanchored weight inflation).

### `fateweight.gate_boundary_depth`

```python
gate_boundary_depth(
    W: sp.spmatrix | WeightedGraph,
    terminal_mask: np.ndarray,
    gate_mask: np.ndarray,
) -> dict[str, np.ndarray]
```

Computes each gate cell's transient-boundary contact degree (`b_deg`), contact fraction (`b_frac`), expected random-walk hitting time to transient cells (`tau`), and standardized log hitting time (`z_tau`).

---

## 7. Bundled Test Data (`fateweight.datasets`)

### `fateweight.make_synthetic_bifurcation`

```python
make_synthetic_bifurcation(
    *,
    n_progenitor: int = 160,
    n_transition_per_branch: int = 70,
    n_terminal_per_fate: int = 100,
    n_vars: int = 55,
    noise_scale: float = 0.85,
    seed: int = 0,
) -> AnnData
```

| Parameter | Type | Default | Valid Values / Range | Description |
|---|---|---|---|---|
| `n_progenitor` | `int` | `160` | Integer `>= 10` | Progenitor cells near the stem/bifurcation (`state == "progenitor"`). |
| `n_transition_per_branch` | `int` | `70` | Integer `>= 10` | Intermediate cells per branch (`state == "transition"`). |
| `n_terminal_per_fate` | `int` | `100` | Integer `>= 10` | Terminal cells per fate (`state == "fate_A"` and `"fate_B"`). |
| `n_vars` | `int` | `55` | Integer `>= 4` | Simulated gene features. |
| `noise_scale` | `float` | `0.85` | Finite float `>= 0` | Standard deviation of additive Gaussian gene-expression noise. |
| `seed` | `int` | `0` | Any integer | Deterministic random seed. |

### `fateweight.load_synthetic_bifurcation`

```python
load_synthetic_bifurcation() -> AnnData
```

Loads the bundled 500-cell x 55-gene `synthetic_bifurcation.h5ad` dataset shipped inside the package (`src/fateweight/data/synthetic_bifurcation.h5ad`) with zero network access required.
