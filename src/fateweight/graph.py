"""Weight-cut neighbour graph and weighted random-walk transition matrix construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

from .weights import validate_weights


@dataclass
class WeightedGraph:
    """Container for a design-weighted k-NN graph and random-walk transition operators.

    Attributes
    ----------
    transition
        Row-normalized weighted transition matrix ``P`` (CSR, shape ``(n_obs, n_obs)``),
        where ``P_ij = W_ij / sum_l W_il`` for rows with positive degree.
    weights_matrix
        Unnormalized weighted edge matrix ``W = A @ diag(m)`` (CSR, shape ``(n_obs, n_obs)``),
        matching ``W_ij = A_ij * m_j`` before row normalization.
    adjacency
        Symmetrized binary 0/1 adjacency matrix ``A`` (CSR, shape ``(n_obs, n_obs)``).
    distances
        Directed k-NN distance matrix ``D`` (CSR, shape ``(n_obs, n_obs)``), containing
        the distances from each cell to its ``n_neighbors - 1`` nearest other cells.
    neighbor_counts
        1D ``int64`` array giving the number of distinct positive-distance neighbours
        retained in each cell's directed weight-cut list prior to symmetrization.
    cell_weights
        1D ``float64`` array of per-cell weights ``m`` used to build the graph.
    """

    transition: sp.csr_matrix
    weights_matrix: sp.csr_matrix
    adjacency: sp.csr_matrix
    distances: sp.csr_matrix
    neighbor_counts: np.ndarray
    cell_weights: np.ndarray


def knn_distances(
    coords: np.ndarray,
    *,
    n_neighbors: int = 15,
    metric: str = "euclidean",
    exact: bool = True,
    random_state: int = 0,
    n_jobs: int = 1,
) -> sp.csr_matrix:
    """Compute k-nearest-neighbour distances in Scanpy's convention (``n_neighbors`` includes self).

    Each row holds distances to the ``n_neighbors - 1`` nearest other cells.

    Parameters
    ----------
    coords
        2D numeric embedding array of shape ``(n_obs, n_dims)``.
    n_neighbors
        Total neighbourhood size including the cell itself (default ``15``). Must satisfy
        ``2 <= n_neighbors <= n_obs``.
    metric
        Distance metric passed to scikit-learn or Scanpy (default ``"euclidean"``).
    exact
        If ``True`` (default), compute exact neighbours with
        ``sklearn.neighbors.NearestNeighbors``. If ``False``, use Scanpy's approximate
        nearest-neighbour search (``sc.pp.neighbors``).
    random_state
        Random seed used when ``exact=False`` (default ``0``).
    n_jobs
        Number of parallel jobs for exact neighbour search (default ``1`` for
        thread-independent determinism).

    Returns
    -------
    scipy.sparse.csr_matrix
        Sparse ``(n_obs, n_obs)`` matrix of positive-distance neighbour entries.
    """
    X = np.asarray(coords, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"coords must be 2-dimensional, got shape {X.shape}.")
    if not np.all(np.isfinite(X)):
        raise ValueError("coords contains non-finite values (NaN or Inf).")
    n_obs = X.shape[0]

    if isinstance(n_neighbors, (bool, np.bool_)) or not isinstance(n_neighbors, (int, np.integer)):
        raise TypeError(f"n_neighbors must be an integer, got {type(n_neighbors).__name__}.")
    n_neighbors = int(n_neighbors)
    if n_neighbors < 2 or n_neighbors > n_obs:
        raise ValueError(f"n_neighbors must satisfy 2 <= n_neighbors <= n_obs ({n_obs}), got {n_neighbors}.")

    if exact:
        nn = NearestNeighbors(n_neighbors=n_neighbors, metric=metric, n_jobs=n_jobs)
        nn.fit(X)
        dist, idx = nn.kneighbors(X)
        own = idx == np.arange(n_obs)[:, None]
        keep = ~own
        keep[~own.any(axis=1), -1] = False
        cols = idx[keep].reshape(n_obs, n_neighbors - 1)
        vals = dist[keep].reshape(n_obs, n_neighbors - 1)
        rows = np.repeat(np.arange(n_obs, dtype=np.int64), n_neighbors - 1)
        return sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(n_obs, n_obs), dtype=np.float64)

    import anndata as ad
    import scanpy as sc

    tmp = ad.AnnData(np.zeros((n_obs, 1), dtype=np.float32))
    tmp.obsm["X_rep"] = np.asarray(X, dtype=np.float32)
    sc.pp.neighbors(
        tmp,
        n_neighbors=n_neighbors,
        use_rep="X_rep",
        metric=metric,
        random_state=random_state,
    )
    return tmp.obsp["distances"].tocsr().astype(np.float64, copy=False)


def weight_cut_graph(
    distances: sp.spmatrix,
    weights: np.ndarray | list[float] | None = None,
    *,
    n_neighbors: int = 15,
    min_neighbors: int | None = None,
    symmetrize: Literal["or", "mutual", "none"] = "or",
    weight_transitions: bool = True,
) -> WeightedGraph:
    """Build a weight-cut adjacency and weighted transition matrix from a k-NN distance matrix.

    For each cell :math:`i`, its positive-distance neighbours in ``distances`` are sorted
    by ascending distance (stable sort) and truncated at the first position :math:`r` where
    the cumulative neighbour weight satisfies :math:`\\sum_{t=1}^r m_{j_t} \\ge k - 1`
    (with :math:`k = \\text{n\\_neighbors}`). When ``min_neighbors`` is provided, at least
    ``min_neighbors`` distinct positive-distance neighbours are retained (when available).

    Parameters
    ----------
    distances
        Sparse ``(n_obs, n_obs)`` k-NN distance matrix.
    weights
        Optional 1D strictly positive per-cell weights of length ``n_obs``. Defaults to
        all ones.
    n_neighbors
        Target neighbourhood size :math:`k` (default ``15``); list cuts accumulate weight
        up to ``k - 1``.
    min_neighbors
        Optional lower bound on the number of distinct positive-distance neighbours kept
        per cell before symmetrization (e.g. ``5`` to guard against extreme weights
        ``m_j > k - 1``). Default ``None`` uses the pure weight-cut rule.
    symmetrize
        How to combine directed neighbour lists into adjacency ``A``:
        ``"or"`` (default; binary union ``(A_dir + A_dir.T) > 0``),
        ``"mutual"`` (intersection ``A_dir * A_dir.T``), or
        ``"none"`` (directed ``A_dir``).
    weight_transitions
        If ``True`` (default), form weighted transitions ``W_ij = A_ij * m_j`` before
        row normalization. Setting ``False`` keeps unweighted transitions ``W = A``
        (useful for ablation studies).

    Returns
    -------
    WeightedGraph
        Dataclass containing ``transition`` (row-normalized), ``weights_matrix``
        (``A @ diag(m)``), ``adjacency`` (binary ``A``), ``distances``,
        ``neighbor_counts``, and ``cell_weights``.
    """
    if not sp.issparse(distances):
        raise TypeError("distances must be a SciPy sparse matrix.")
    Dm = distances.tocsr().astype(np.float64, copy=False)
    if Dm.ndim != 2 or Dm.shape[0] != Dm.shape[1]:
        raise ValueError(f"distances must be a square 2D matrix, got shape {Dm.shape}.")
    n_obs = Dm.shape[0]
    if n_obs < 2:
        raise ValueError("distances must have at least 2 cells.")

    if isinstance(n_neighbors, (bool, np.bool_)) or not isinstance(n_neighbors, (int, np.integer)):
        raise TypeError(f"n_neighbors must be an integer, got {type(n_neighbors).__name__}.")
    n_neighbors = int(n_neighbors)
    if n_neighbors < 2:
        raise ValueError(f"n_neighbors must be >= 2, got {n_neighbors}.")

    if min_neighbors is not None:
        if isinstance(min_neighbors, (bool, np.bool_)) or not isinstance(min_neighbors, (int, np.integer)):
            raise TypeError(f"min_neighbors must be an integer or None, got {type(min_neighbors).__name__}.")
        min_neighbors = int(min_neighbors)
        if min_neighbors < 1 or min_neighbors > n_neighbors - 1:
            raise ValueError(
                f"min_neighbors must satisfy 1 <= min_neighbors <= n_neighbors - 1 "
                f"({n_neighbors - 1}), got {min_neighbors}."
            )

    if symmetrize not in ("or", "mutual", "none"):
        raise ValueError(f"symmetrize must be 'or', 'mutual', or 'none', got {symmetrize!r}.")

    if weights is None:
        m = np.ones(n_obs, dtype=np.float64)
    else:
        m = validate_weights(weights, n_obs=n_obs)

    target = float(n_neighbors - 1)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    counts = np.zeros(n_obs, dtype=np.int64)

    indptr = Dm.indptr
    indices = Dm.indices
    data = Dm.data

    for i in range(n_obs):
        st, en = indptr[i], indptr[i + 1]
        js = indices[st:en]
        ds = data[st:en]
        if js.size == 0:
            continue
        order = np.argsort(ds, kind="stable")
        ds_ord = ds[order]
        js_ord = js[order]
        pos_mask = ds_ord > 0.0
        js_pos = js_ord[pos_mask]
        if js_pos.size == 0:
            continue
        cum = np.cumsum(m[js_pos])
        r = int(np.searchsorted(cum, target)) + 1
        if min_neighbors is not None and r < min_neighbors:
            r = min_neighbors
        selected = js_pos[:r]
        counts[i] = selected.size
        rows.append(np.full(selected.size, i, dtype=np.int64))
        cols.append(selected.astype(np.int64, copy=False))

    if rows:
        r_arr = np.concatenate(rows)
        c_arr = np.concatenate(cols)
        A_dir = sp.csr_matrix(
            (np.ones(r_arr.size, dtype=np.float64), (r_arr, c_arr)),
            shape=(n_obs, n_obs),
            dtype=np.float64,
        )
        A_dir.sum_duplicates()
        A_dir.data[:] = 1.0
    else:
        A_dir = sp.csr_matrix((n_obs, n_obs), dtype=np.float64)

    if symmetrize == "or":
        A = ((A_dir + A_dir.T) > 0).astype(np.float64).tocsr()
    elif symmetrize == "mutual":
        A = A_dir.multiply(A_dir.T).astype(np.float64).tocsr()
    else:
        A = A_dir.tocsr()

    if weight_transitions:
        W = (A @ sp.diags(m)).tocsr()
    else:
        W = A.copy()

    row_sums = np.asarray(W.sum(axis=1), dtype=np.float64).ravel()
    inv_d = np.where(row_sums > 0.0, 1.0 / row_sums, 0.0)
    P = (sp.diags(inv_d) @ W).tocsr()

    return WeightedGraph(
        transition=P,
        weights_matrix=W,
        adjacency=A,
        distances=Dm,
        neighbor_counts=counts,
        cell_weights=m,
    )


def build_weighted_graph(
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
) -> WeightedGraph:
    """Compute k-NN distances, weight-cut neighbour lists, binary adjacency, and transition matrix.

    Combines :func:`knn_distances` and :func:`weight_cut_graph` in a single call.

    Parameters
    ----------
    coords
        2D cell embedding of shape ``(n_obs, n_dims)`` (typically from :func:`weighted_pca`).
    weights
        Optional 1D strictly positive per-cell weights of length ``n_obs``. Defaults to
        all ones.
    n_neighbors
        Neighbourhood size including the cell itself (default ``15``). Neighbour lists are
        cut where cumulative neighbour weight reaches ``n_neighbors - 1``.
    metric
        Distance metric for neighbour search (default ``"euclidean"``).
    exact
        Use exact scikit-learn neighbour search (``True``, default) or Scanpy approximate
        search (``False``).
    min_neighbors
        Optional minimum number of distinct positive-distance neighbours retained per cell
        before symmetrization (default ``None``).
    symmetrize
        Adjacency symmetrization rule: ``"or"`` (default), ``"mutual"``, or ``"none"``.
    weight_transitions
        Whether to weight outgoing transitions by target cell weight ``m_j`` (default ``True``).
    random_state
        Random seed used when ``exact=False`` (default ``0``).
    n_jobs
        Parallel workers for exact neighbour search (default ``1``).

    Returns
    -------
    WeightedGraph
        Dataclass with ``transition`` (row-normalized), ``weights_matrix``
        (``A @ diag(m)``), ``adjacency`` (binary ``A``), ``distances``,
        ``neighbor_counts``, and ``cell_weights``.
    """
    Dm = knn_distances(
        coords,
        n_neighbors=n_neighbors,
        metric=metric,
        exact=exact,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return weight_cut_graph(
        Dm,
        weights=weights,
        n_neighbors=n_neighbors,
        min_neighbors=min_neighbors,
        symmetrize=symmetrize,
        weight_transitions=weight_transitions,
    )
