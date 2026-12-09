"""Weighted principal component analysis with exact cell-replication equivalence."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, svds

from .weights import validate_weights


def _canonicalize_svd_signs(Vt: np.ndarray) -> np.ndarray:
    """Fix deterministic signs on right singular vectors using the largest-magnitude loading."""
    Vt = np.array(Vt, dtype=np.float64, copy=True)
    for k in range(Vt.shape[0]):
        j = int(np.argmax(np.abs(Vt[k])))
        if Vt[k, j] < 0.0:
            Vt[k] = -Vt[k]
    return Vt


def weighted_pca(
    X: np.ndarray | sp.spmatrix,
    weights: np.ndarray | list[float] | None = None,
    *,
    n_comps: int = 50,
    svd_solver: Literal["auto", "arpack", "full"] = "auto",
    random_state: int = 0,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Compute weighted PCA matching explicit cell replication without duplicating rows.

    Given a cell-by-feature matrix :math:`X \\in \\mathbb{R}^{n \\times g}` and strictly
    positive cell weights :math:`m \\in \\mathbb{R}_{>0}^n`, computes the weighted mean
    :math:`\\mu = (\\sum_i m_i x_i) / (\\sum_i m_i)` and the leading ``n_comps`` right
    singular vectors :math:`V_d` of :math:`\\operatorname{diag}(\\sqrt{m})(X - \\mathbf{1}\\mu^T)`,
    then projects each unique cell as :math:`Z = (X - \\mathbf{1}\\mu^T) V_d`.

    For integer weights :math:`m_i \\in \\mathbb{Z}_{>0}`, this yields the exact same
    principal axes and cell coordinates as repeating row :math:`i` of :math:`X`
    :math:`m_i` times and running unweighted PCA, without copying data or inflating memory.

    Parameters
    ----------
    X
        2D dense array or SciPy sparse matrix of shape ``(n_obs, n_vars)``.
    weights
        Optional 1D strictly positive per-cell weights of length ``n_obs``. Defaults to
        all ones (standard unweighted PCA).
    n_comps
        Number of principal components to compute (default ``50``). Must satisfy
        ``1 <= n_comps <= min(n_obs, n_vars)`` (and ``n_comps < min(n_obs, n_vars)`` when
        ``svd_solver="arpack"``).
    svd_solver
        SVD backend: ``"auto"`` (default; uses dense full SVD for small dense matrices or
        when ``n_comps == min(n_obs, n_vars)``, and ARPACK ``LinearOperator`` otherwise),
        ``"arpack"`` (matrix-free sparse-safe Lanczos SVD), or ``"full"`` (dense
        ``numpy.linalg.svd``).
    random_state
        Seed for ARPACK's initial vector ``v0`` (default ``0``).
    return_info
        If ``True``, return ``(coords, info)`` where ``info`` contains ``"mean"``,
        ``"components"``, ``"singular_values"``, ``"variance"``, and ``"variance_ratio"``.

    Returns
    -------
    numpy.ndarray or tuple
        Weighted principal component coordinates of shape ``(n_obs, n_comps)`` as
        ``float64`` (or ``(coords, info)`` when ``return_info=True``).
    """
    is_sparse = sp.issparse(X)
    if is_sparse:
        X_mat = X.tocsr().astype(np.float64, copy=False)
        if not np.all(np.isfinite(X_mat.data)):
            raise ValueError("X contains non-finite values (NaN or Inf).")
    else:
        X_mat = np.asarray(X, dtype=np.float64)
        if not np.all(np.isfinite(X_mat)):
            raise ValueError("X contains non-finite values (NaN or Inf).")

    if X_mat.ndim != 2:
        raise ValueError(f"X must be 2-dimensional, got shape {X_mat.shape}.")
    n_obs, n_vars = X_mat.shape
    if n_obs < 2 or n_vars < 1:
        raise ValueError(f"X must have at least 2 observations and 1 feature, got shape {X_mat.shape}.")

    if isinstance(n_comps, (bool, np.bool_)) or not isinstance(n_comps, (int, np.integer)):
        raise TypeError(f"n_comps must be an integer, got {type(n_comps).__name__}.")
    n_comps = int(n_comps)
    min_dim = min(n_obs, n_vars)
    if n_comps < 1 or n_comps > min_dim:
        raise ValueError(f"n_comps must satisfy 1 <= n_comps <= min(n_obs, n_vars)={min_dim}, got {n_comps}.")

    if svd_solver not in ("auto", "arpack", "full"):
        raise ValueError(f"svd_solver must be 'auto', 'arpack', or 'full', got {svd_solver!r}.")

    if weights is None:
        w = np.ones(n_obs, dtype=np.float64)
    else:
        w = validate_weights(weights, n_obs=n_obs)

    w_sum = float(w.sum())
    sw = np.sqrt(w)

    if is_sparse:
        mu = np.asarray(w @ X_mat, dtype=np.float64).ravel() / w_sum
    else:
        mu = (w @ X_mat) / w_sum

    chosen_solver = svd_solver
    if chosen_solver == "auto":
        if n_comps >= min_dim:
            chosen_solver = "full"
        elif (not is_sparse) and max(n_obs, n_vars) <= 5000 and (n_obs * n_vars) <= 2_500_000:
            chosen_solver = "full"
        else:
            chosen_solver = "arpack"

    if chosen_solver == "arpack":
        if n_comps >= min_dim:
            raise ValueError(
                f"svd_solver='arpack' requires n_comps < min(n_obs, n_vars)={min_dim} "
                f"(got n_comps={n_comps}). Use svd_solver='full' or reduce n_comps."
            )

        def mv(v: np.ndarray) -> np.ndarray:
            v = np.asarray(v, dtype=np.float64)
            if v.ndim == 1:
                return sw * (np.asarray(X_mat @ v, dtype=np.float64).ravel() - float(mu @ v))
            return sw[:, None] * (np.asarray(X_mat @ v, dtype=np.float64) - (mu @ v)[None, :])

        def rmv(u: np.ndarray) -> np.ndarray:
            u = np.asarray(u, dtype=np.float64)
            if u.ndim == 1:
                y = sw * u
                return np.asarray(X_mat.T @ y, dtype=np.float64).ravel() - mu * float(y.sum())
            y = sw[:, None] * u
            return np.asarray(X_mat.T @ y, dtype=np.float64) - np.outer(mu, y.sum(axis=0))

        op = LinearOperator(
            shape=(n_obs, n_vars),
            matvec=mv,
            rmatvec=rmv,
            matmat=mv,
            rmatmat=rmv,
            dtype=np.float64,
        )
        v0 = np.random.default_rng(random_state).uniform(-1.0, 1.0, size=min_dim)
        _, s_vals, Vt = svds(op, k=n_comps, solver="arpack", v0=v0)
        order = np.argsort(-s_vals)
        s_vals = np.asarray(s_vals[order], dtype=np.float64)
        Vt = _canonicalize_svd_signs(Vt[order])
    else:
        X_dense = X_mat.toarray() if is_sparse else X_mat
        M = sw[:, None] * (X_dense - mu[None, :])
        _, s_full, Vt_full = np.linalg.svd(M, full_matrices=False)
        s_vals = np.asarray(s_full[:n_comps], dtype=np.float64)
        Vt = _canonicalize_svd_signs(Vt_full[:n_comps])

    coords = np.asarray(X_mat @ Vt.T, dtype=np.float64) - (mu @ Vt.T)[None, :]

    if not return_info:
        return coords

    if is_sparse:
        row_sq = np.asarray(X_mat.multiply(X_mat).sum(axis=1), dtype=np.float64).ravel()
        total_ss = max(float(np.dot(w, row_sq) - w_sum * float(np.dot(mu, mu))), 0.0)
    else:
        centered = X_mat - mu[None, :]
        total_ss = float(np.sum(w[:, None] * (centered * centered)))

    variance = (s_vals ** 2) / w_sum
    variance_ratio = (s_vals ** 2) / total_ss if total_ss > 0.0 else np.zeros_like(s_vals)
    info = {
        "mean": mu,
        "components": Vt,
        "singular_values": s_vals,
        "variance": variance,
        "variance_ratio": variance_ratio,
        "solver": chosen_solver,
    }
    return coords, info
