"""Optional CellRank 2 integration: design-weighted connectivity and pseudotime kernels."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Literal

import anndata as ad
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh

from .embed import weighted_pca
from .weights import validate_weights


def _import_cellrank() -> Any:
    try:
        import cellrank as cr
    except ImportError as exc:
        raise ImportError(
            "CellRank 2 integration requires cellrank>=2.0. "
            "Install it with: pip install 'fateweight[cellrank]'"
        ) from exc
    return cr


def reweight_transition_matrix(
    transition_matrix: sp.spmatrix | np.ndarray,
    weights: np.ndarray | Sequence[float],
) -> sp.csr_matrix:
    """Reweight transition matrix columns by cell weights ``m_j`` and row-normalize.

    Given a non-negative transition matrix :math:`T` and strictly positive cell weights
    :math:`m`, returns the row-stochastic matrix :math:`T'_{ij} = T_{ij} m_j / \\sum_\\ell T_{i\\ell} m_\\ell`.

    Parameters
    ----------
    transition_matrix
        Square ``(n_obs, n_obs)`` non-negative sparse or dense transition matrix.
    weights
        1D strictly positive per-cell weights of length ``n_obs``.

    Returns
    -------
    scipy.sparse.csr_matrix
        Row-normalized column-weighted transition matrix of shape ``(n_obs, n_obs)``.
    """
    T = sp.csr_matrix(transition_matrix, dtype=np.float64)
    if T.ndim != 2 or T.shape[0] != T.shape[1]:
        raise ValueError(f"transition_matrix must be square 2D, got shape {T.shape}.")
    if T.nnz > 0 and (not np.all(np.isfinite(T.data)) or np.any(T.data < 0.0)):
        raise ValueError("transition_matrix must contain finite non-negative entries.")
    m = validate_weights(weights, n_obs=T.shape[0])
    W = (T @ sp.diags(m)).tocsr()
    row_sums = np.asarray(W.sum(axis=1), dtype=np.float64).ravel()
    inv_d = np.where(row_sums > 0.0, 1.0 / row_sums, 0.0)
    return (sp.diags(inv_d) @ W).tocsr()


def weighted_dpt(
    coords: np.ndarray,
    connectivities: sp.spmatrix,
    start_mask: np.ndarray | Sequence[bool],
    weights: np.ndarray | Sequence[float] | None = None,
    *,
    n_comps: int = 15,
    n_dcs: int = 10,
    random_state: int = 0,
) -> np.ndarray:
    """Compute exact design-weighted diffusion pseudotime (DPT).

    Constructs the density-normalized symmetric diffusion operator corresponding to
    replicating each cell :math:`j` by weight :math:`m_j`, selects the root cell within
    ``start_mask`` nearest the weighted centroid of the start population in ``coords``,
    and computes multiscale diffusion distances from the root. At uniform weights
    ``m == 1``, this reproduces ``scanpy.tl.diffmap`` + ``scanpy.tl.dpt``.

    Parameters
    ----------
    coords
        2D cell embedding of shape ``(n_obs, n_dims)`` used to locate the weighted root
        cell within ``start_mask``.
    connectivities
        Symmetric non-negative ``(n_obs, n_obs)`` affinity/connectivity matrix.
    start_mask
        1D boolean array of length ``n_obs`` identifying candidate start/root cells.
    weights
        Optional 1D strictly positive per-cell weights of length ``n_obs`` (default all ones).
    n_comps
        Number of diffusion map eigencomponents computed (default ``15``).
    n_dcs
        Number of leading diffusion components used in the DPT distance sum (default ``10``).
    random_state
        Seed for ARPACK's initial vector ``v0`` (default ``0``).

    Returns
    -------
    numpy.ndarray
        1D ``float64`` pseudotime vector scaled to ``[0, 1]`` (disconnected cells receive
        the maximum finite pseudotime).
    """
    X = np.asarray(coords, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"coords must be 2-dimensional, got shape {X.shape}.")
    n_obs = X.shape[0]

    W = sp.csr_matrix(connectivities, dtype=np.float64)
    if W.shape != (n_obs, n_obs):
        raise ValueError(f"connectivities shape {W.shape} does not match coords ({n_obs}, ...).")

    st_mask = np.asarray(start_mask, dtype=bool)
    if st_mask.ndim != 1 or st_mask.shape[0] != n_obs:
        raise ValueError(f"start_mask must be 1D boolean of length {n_obs}, got shape {st_mask.shape}.")
    st = np.flatnonzero(st_mask)
    if st.size == 0:
        raise ValueError("start_mask must contain at least one True entry.")

    m = np.ones(n_obs, dtype=np.float64) if weights is None else validate_weights(weights, n_obs=n_obs)

    if n_comps < 2 or n_dcs < 1 or n_dcs > n_comps:
        raise ValueError(f"Require n_comps >= 2 and 1 <= n_dcs <= n_comps; got n_comps={n_comps}, n_dcs={n_dcs}.")

    q = np.asarray(W @ m, dtype=np.float64).ravel()
    q_inv = np.where(q > 0.0, 1.0 / q, 0.0)
    K = sp.diags(q_inv) @ W @ sp.diags(q_inv)

    d = np.asarray(K @ m, dtype=np.float64).ravel()
    z_inv = np.where(d > 0.0, 1.0 / np.sqrt(d), 0.0)
    sm = np.sqrt(m)
    s = sm * z_inv
    S_sym = (sp.diags(s) @ K @ sp.diags(s)).tocsr()

    nc = min(n_obs - 1, int(n_comps))
    v0 = np.random.RandomState(int(random_state)).standard_normal(n_obs)
    evals, evecs = eigsh(S_sym, k=nc, which="LM", v0=v0)
    order = np.argsort(-evals)
    k_use = min(int(n_dcs), evals.size)
    evals = evals[order].astype(np.float32)[:k_use]
    ebasis = (evecs[:, order] / sm[:, None]).astype(np.float32)[:, :k_use]

    w_st = m[st]
    mu_st = (X[st] * w_st[:, None]).sum(axis=0) / w_st.sum()
    iroot = int(st[int(np.argmin(((X[st] - mu_st) ** 2).sum(axis=1)))])

    n_cc, cc_labels = connected_components(W, directed=False)
    row = np.zeros(n_obs, dtype=np.float64)
    for j in range(evals.size):
        diff = ebasis[iroot, j] - ebasis[:, j]
        if evals[j] < 0.9994:
            row += ((evals[j] / (1.0 - evals[j])) * diff) ** 2
        else:
            row += diff ** 2
    dpt = np.sqrt(row)
    if n_cc > 1:
        dpt[cc_labels != cc_labels[iroot]] = np.inf
    fin = np.isfinite(dpt)
    if fin.any() and dpt[fin].max() > 0.0:
        dpt[fin] /= dpt[fin].max()
    dpt[~fin] = dpt[fin].max() if fin.any() else 0.0
    return dpt


def _prepare_weighted_neighbors_adata(
    adata: ad.AnnData,
    weights: np.ndarray,
    *,
    n_comps: int,
    n_neighbors: int,
    metric: str,
    exact: bool,
    recompute_pca: bool,
    use_rep: str | None,
    layer: str | None,
    svd_solver: Literal["auto", "arpack", "full"],
    random_state: int,
) -> tuple[ad.AnnData, np.ndarray]:
    import scanpy as sc

    if use_rep is not None:
        if use_rep not in adata.obsm:
            raise KeyError(f"Representation {use_rep!r} not found in adata.obsm.")
        coords = np.asarray(adata.obsm[use_rep], dtype=np.float64)
    elif recompute_pca:
        X = adata.layers[layer] if layer is not None else adata.X
        coords = weighted_pca(
            X,
            weights,
            n_comps=n_comps,
            svd_solver=svd_solver,
            random_state=random_state,
        )
    else:
        if "X_pca" not in adata.obsm:
            raise KeyError("recompute_pca=False requires 'X_pca' in adata.obsm (or pass use_rep).")
        coords = np.asarray(adata.obsm["X_pca"], dtype=np.float64)

    tmp = ad.AnnData(np.zeros((adata.n_obs, 1), dtype=np.float32))
    tmp.obs_names = adata.obs_names.copy()
    tmp.obsm["X_pca"] = np.asarray(coords, dtype=np.float32)
    nbr_kwargs: dict[str, Any] = dict(
        n_neighbors=n_neighbors,
        n_pcs=coords.shape[1],
        use_rep="X_pca",
        metric=metric,
        random_state=random_state,
    )
    if exact:
        nbr_kwargs["transformer"] = "sklearn"
    sc.pp.neighbors(tmp, **nbr_kwargs)
    return tmp, coords


def weighted_connectivity_kernel(
    adata: ad.AnnData,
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
) -> Any:
    """Build a CellRank 2 ``PrecomputedKernel`` from a design-weighted ``ConnectivityKernel``.

    Computes weighted PCA (unless ``use_rep`` is given or ``recompute_pca=False``), builds
    the Scanpy neighbour graph, computes CellRank 2's ``ConnectivityKernel`` transition
    matrix :math:`T`, and applies inverse-probability transition reweighting
    :math:`T'_{ij} \\propto T_{ij} m_j` (row-normalized).

    Parameters
    ----------
    adata
        Annotated single-cell dataset.
    weights
        1D strictly positive per-cell inverse-probability weights of length ``adata.n_obs``.
    n_comps
        Number of weighted principal components (default ``50``).
    n_neighbors
        Number of neighbours for ``scanpy.pp.neighbors`` (default ``15``).
    metric
        Distance metric for neighbour search (default ``"euclidean"``).
    exact
        Use exact scikit-learn neighbours (``True``, default) or approximate search (``False``).
    density_normalize
        Passed to ``ConnectivityKernel.compute_transition_matrix`` (default ``True``).
    recompute_pca
        Whether to compute weighted PCA from ``adata.X`` / ``adata.layers[layer]``
        (default ``True``).
    use_rep
        Optional precomputed embedding key in ``adata.obsm`` (overrides ``recompute_pca``).
    layer
        Optional layer in ``adata.layers`` used for weighted PCA.
    svd_solver
        SVD backend for :func:`weighted_pca` (default ``"auto"``).
    random_state
        Random seed (default ``0``).

    Returns
    -------
    cellrank.kernels.PrecomputedKernel
        CellRank 2 kernel whose ``transition_matrix`` is design-weighted and row-stochastic,
        ready for ``cellrank.estimators.GPCCA`` or kernel combination.
    """
    cr = _import_cellrank()
    m = validate_weights(weights, n_obs=adata.n_obs)

    tmp, _ = _prepare_weighted_neighbors_adata(
        adata,
        m,
        n_comps=n_comps,
        n_neighbors=n_neighbors,
        metric=metric,
        exact=exact,
        recompute_pca=recompute_pca,
        use_rep=use_rep,
        layer=layer,
        svd_solver=svd_solver,
        random_state=random_state,
    )
    ck = cr.kernels.ConnectivityKernel(tmp).compute_transition_matrix(
        density_normalize=density_normalize
    )
    T_weighted = reweight_transition_matrix(ck.transition_matrix, m)
    return cr.kernels.PrecomputedKernel(T_weighted, adata=adata)


def weighted_pseudotime_kernel(
    adata: ad.AnnData,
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
) -> Any:
    """Build a CellRank 2 ``PrecomputedKernel`` from a design-weighted ``PseudotimeKernel``.

    Computes weighted PCA and neighbour connectivities, obtains pseudotime either from
    ``adata.obs[time_key]`` or via :func:`weighted_dpt` (when ``start_mask`` is supplied),
    computes CellRank 2's ``PseudotimeKernel`` transition matrix :math:`T`, and applies
    inverse-probability transition reweighting :math:`T'_{ij} \\propto T_{ij} m_j`.

    Parameters
    ----------
    adata
        Annotated single-cell dataset.
    weights
        1D strictly positive per-cell inverse-probability weights of length ``adata.n_obs``.
    time_key
        Column in ``adata.obs`` holding precomputed pseudotime. Mutually exclusive with
        ``start_mask`` (provide one of ``time_key`` or ``start_mask``).
    start_mask
        1D boolean mask of start/progenitor cells used to compute diffusion pseudotime
        via :func:`weighted_dpt` when ``time_key`` is ``None``.
    use_weighted_dpt
        When computing DPT from ``start_mask``, whether to use the design-weighted
        diffusion operator (``True``) or unweighted DPT on the weighted-PCA graph
        (``False``, default). Defaults to ``False`` because weighting the diffusion-map
        operator empirically degraded shift recovery (mean ``e_S = 0.242`` vs
        ``0.098`` with ``use_weighted_dpt=False``).
    n_comps
        Number of weighted principal components (default ``50``).
    n_neighbors
        Number of neighbours for ``scanpy.pp.neighbors`` (default ``15``).
    n_diffmap_comps
        Number of diffusion map components for DPT (default ``15``).
    n_dcs
        Number of leading diffusion components summed in DPT (default ``10``).
    metric
        Distance metric for neighbour search (default ``"euclidean"``).
    exact
        Use exact scikit-learn neighbours (``True``, default) or approximate search (``False``).
    recompute_pca
        Whether to compute weighted PCA from ``adata.X`` / ``adata.layers[layer]``
        (default ``True``).
    use_rep
        Optional precomputed embedding key in ``adata.obsm``.
    layer
        Optional layer in ``adata.layers`` used for weighted PCA.
    svd_solver
        SVD backend for :func:`weighted_pca` (default ``"auto"``).
    threshold_scheme
        CellRank 2 ``PseudotimeKernel`` thresholding scheme: ``"hard"`` (default) or ``"soft"``.
    frac_to_keep
        Fraction of lower-pseudotime neighbours retained under ``threshold_scheme="hard"``
        (default ``0.3``).
    b
        Logistic steepness under ``threshold_scheme="soft"`` (default ``10.0``).
    nu
        Logistic symmetry parameter under ``threshold_scheme="soft"`` (default ``0.5``).
    random_state
        Random seed (default ``0``).

    Returns
    -------
    cellrank.kernels.PrecomputedKernel
        CellRank 2 kernel whose ``transition_matrix`` is design-weighted and row-stochastic.
    """
    cr = _import_cellrank()
    m = validate_weights(weights, n_obs=adata.n_obs)

    if (time_key is None) == (start_mask is None):
        raise ValueError("Provide exactly one of time_key (in adata.obs) or start_mask.")

    tmp, coords = _prepare_weighted_neighbors_adata(
        adata,
        m,
        n_comps=n_comps,
        n_neighbors=n_neighbors,
        metric=metric,
        exact=exact,
        recompute_pca=recompute_pca,
        use_rep=use_rep,
        layer=layer,
        svd_solver=svd_solver,
        random_state=random_state,
    )

    if time_key is not None:
        if time_key not in adata.obs:
            raise KeyError(f"time_key {time_key!r} not found in adata.obs.")
        pt = np.asarray(adata.obs[time_key], dtype=np.float64)
        if not np.all(np.isfinite(pt)):
            raise ValueError(f"adata.obs[{time_key!r}] contains non-finite values.")
    else:
        assert start_mask is not None
        if use_weighted_dpt:
            warnings.warn(
                "use_weighted_dpt=True weights the diffusion-map transition operator, which "
                "empirically increased residual shift (mean e_S=0.242 vs 0.098 "
                "for use_weighted_dpt=False). Prefer use_weighted_dpt=False.",
                UserWarning,
                stacklevel=2,
            )
        dpt_weights = m if use_weighted_dpt else np.ones(adata.n_obs, dtype=np.float64)
        pt = weighted_dpt(
            coords,
            tmp.obsp["connectivities"],
            start_mask,
            dpt_weights,
            n_comps=n_diffmap_comps,
            n_dcs=n_dcs,
            random_state=random_state,
        )

    tmp.obs["_fateweight_pt"] = pt
    pk = cr.kernels.PseudotimeKernel(tmp, time_key="_fateweight_pt").compute_transition_matrix(
        threshold_scheme=threshold_scheme,
        frac_to_keep=frac_to_keep,
        b=b,
        nu=nu,
        show_progress_bar=False,
    )
    T_weighted = reweight_transition_matrix(pk.transition_matrix, m)
    return cr.kernels.PrecomputedKernel(T_weighted, adata=adata)
