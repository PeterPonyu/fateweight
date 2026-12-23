"""Weighted principal components, exact neighbours, the symmetric matrix and the reversible solver used by the studies."""
from __future__ import annotations

import inspect
import os

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, splu, svds
from sklearn.neighbors import NearestNeighbors

try:
    import pyamg

    HAS_PYAMG = True
except ImportError:
    pyamg = None
    HAS_PYAMG = False


def _cg_tol_kwargs(tol: float) -> dict:
    params = inspect.signature(cg).parameters
    kw = {}
    if "rtol" in params:
        kw["rtol"] = tol
    elif "tol" in params:
        kw["tol"] = tol
    if "atol" in params:
        kw["atol"] = 0.0
    return kw


def weighted_pca(X_csr: sparse.csr_matrix, w: np.ndarray, n_comps: int = 50) -> np.ndarray:
    """Matrix-free ARPACK weighted PCA with deterministic sign canonicalization (float32 output)."""
    X = X_csr.tocsr().astype(np.float64, copy=False)
    w = np.asarray(w, dtype=np.float64)
    w_sum = float(w.sum())
    sw = np.sqrt(w)
    mu = np.asarray(w @ X, dtype=np.float64).ravel() / w_sum
    n, g = X.shape
    k_eff = min(int(n_comps), n - 2, g - 2)

    def mv(v):
        v = np.asarray(v, dtype=np.float64)
        if v.ndim == 1:
            return sw * (np.asarray(X @ v, dtype=np.float64).ravel() - float(mu @ v))
        return sw[:, None] * (np.asarray(X @ v, dtype=np.float64) - (mu @ v)[None, :])

    def rmv(u):
        u = np.asarray(u, dtype=np.float64)
        if u.ndim == 1:
            y = sw * u
            return np.asarray(X.T @ y, dtype=np.float64).ravel() - mu * float(y.sum())
        y = sw[:, None] * u
        return np.asarray(X.T @ y, dtype=np.float64) - np.outer(mu, y.sum(axis=0))

    op = LinearOperator((n, g), matvec=mv, rmatvec=rmv, matmat=mv, rmatmat=rmv, dtype=np.float64)
    v0 = np.random.default_rng(0).uniform(-1.0, 1.0, size=min(n, g))
    _, s_vals, Vt = svds(op, k=k_eff, solver="arpack", v0=v0)
    Vt = np.array(Vt[np.argsort(-s_vals)], dtype=np.float64, copy=True)
    for j in range(Vt.shape[0]):
        idx = int(np.argmax(np.abs(Vt[j])))
        if Vt[j, idx] < 0.0:
            Vt[j] = -Vt[j]
    proj = np.asarray(X @ Vt.T, dtype=np.float64) - (mu @ Vt.T)[None, :]
    return proj.astype(np.float32)


def exact_knn(coords: np.ndarray, k_fetch: int):
    """Exact Euclidean k-NN via single-thread BLAS brute search in float32."""
    n = coords.shape[0]
    k_eff = min(n, int(k_fetch))
    c32 = np.asarray(coords, dtype=np.float32, order="C")
    nn = NearestNeighbors(n_neighbors=k_eff, algorithm="brute", metric="euclidean", n_jobs=1)
    nn.fit(c32)
    dists, idx = nn.kneighbors(c32)
    return dists.astype(np.float64, copy=False), idx.astype(np.int32, copy=False)


def _strip_self(dists: np.ndarray, idx: np.ndarray):
    """Drop self index from each row of k-NN output cleanly."""
    n, m = idx.shape
    rows = np.arange(n, dtype=np.int32)[:, None]
    own = idx == rows
    # Ensure exactly one column dropped per row (first self if present, else last)
    has_own = own.any(axis=1)
    first_own = np.argmax(own, axis=1)
    drop_col = np.where(has_own, first_own, m - 1)
    col_ids = np.arange(m, dtype=np.int32)[None, :]
    keep = col_ids != drop_col[:, None]
    d_ns = dists[keep].reshape(n, m - 1)
    j_ns = idx[keep].reshape(n, m - 1)
    return d_ns, j_ns


def build_symmetric_kernel(dists: np.ndarray, idx: np.ndarray, w: np.ndarray, variant: str, k: int = 15) -> sparse.csr_matrix:
    """Vectorized symmetric base affinity/adjacency matrix S_sym so transition weights are W = S_sym @ diag(w)."""
    n = dists.shape[0]
    d_ns, j_ns = _strip_self(dists, idx)
    k_nbr = min(k - 1, j_ns.shape[1])

    if variant in ("unweighted", "binary", "gauss_kernel", "gauss"):
        d_k = d_ns[:, :k_nbr]
        j_k = j_ns[:, :k_nbr]
        r_idx = np.repeat(np.arange(n, dtype=np.int32), k_nbr)
        c_idx = j_k.ravel()
        if variant in ("unweighted", "binary"):
            A = sparse.csr_matrix((np.ones(len(r_idx), dtype=np.float64), (r_idx, c_idx)), shape=(n, n))
            return ((A + A.T) > 0).astype(np.float64).tocsr()
        sigma = np.maximum(d_k[:, -1], 1e-8)
        aff = np.exp(-0.5 * (d_k / sigma[:, None]) ** 2).ravel()
        K = sparse.csr_matrix((aff, (r_idx, c_idx)), shape=(n, n))
        return (0.5 * (K + K.T)).tocsr()

    # hard_cut, min5, soft_taper (exact vectorized cumulative neighbor-weight cut)
    target = float(k - 1)
    w_nbr = w[j_ns]
    csum = np.cumsum(w_nbr, axis=1)
    prev = np.empty_like(csum)
    prev[:, 0] = 0.0
    prev[:, 1:] = csum[:, :-1]
    row_grid = np.broadcast_to(np.arange(n, dtype=np.int32)[:, None], j_ns.shape)

    if variant == "soft_taper":
        rem = target - prev
        mask = rem > 1e-12
        frac = np.minimum(1.0, rem[mask] / np.maximum(w_nbr[mask], 1e-30))
        A = sparse.csr_matrix((frac, (row_grid[mask], j_ns[mask])), shape=(n, n))
        return (A + A.T - A.multiply(A.T)).tocsr()

    min_deg = 5 if variant == "min5" else 1
    col_pos = np.arange(j_ns.shape[1], dtype=np.int32)[None, :]
    mask = (col_pos < min_deg) | (prev < (target - 1e-12))
    r_sel = row_grid[mask]
    c_sel = j_ns[mask]
    A = sparse.csr_matrix((np.ones(len(r_sel), dtype=np.float64), (r_sel, c_sel)), shape=(n, n))
    return ((A + A.T) > 0).astype(np.float64).tocsr()


def solve_absorbing_rev(
    S_sym: sparse.csr_matrix, w: np.ndarray, end_of: np.ndarray, n_ends: int, tol: float = 1e-11
) -> np.ndarray:
    """Solve absorbing probabilities for reversible walk W = S_sym @ diag(w) via SPD AMG-CG (fallback: splu)."""
    n = S_sym.shape[0]
    w = np.asarray(w, dtype=np.float64)
    W = (S_sym @ sparse.diags(w)).tocsr()
    d = np.asarray(W.sum(axis=1)).ravel()

    ab = end_of >= 0
    n_comp, labels = connected_components(S_sym, directed=False)
    has_end = np.zeros(n_comp, dtype=bool)
    has_end[labels[ab]] = True
    reach = has_end[labels]
    trans = np.flatnonzero((~ab) & reach & (d > 0.0))

    H = np.full((n, n_ends), np.nan, dtype=np.float64)
    for e in range(n_ends):
        H[end_of == e] = 0.0
        H[end_of == e, e] = 1.0
    if len(trans) == 0:
        return H

    onehot = sparse.csr_matrix((np.ones(int(ab.sum())), (np.flatnonzero(ab), end_of[ab])), shape=(n, n_ends))
    Wt_end = np.asarray((W[trans] @ onehot).todense(), dtype=np.float64)
    wt = w[trans]
    dt = d[trans]

    solved = False
    X_sol = np.zeros((len(trans), n_ends), dtype=np.float64)

    if HAS_PYAMG and len(trans) > 500:
        S_tt = S_sym[trans][:, trans].tocsr()
        wt_d = sparse.diags(wt)
        M_sym = (sparse.diags(wt * dt) - wt_d @ S_tt @ wt_d).tocsr()
        M_sym = (0.5 * (M_sym + M_sym.T)).tocsr()
        ml = pyamg.smoothed_aggregation_solver(M_sym, symmetry="hermitian")
        M_pre = ml.aspreconditioner(cycle="V")
        cg_kw = _cg_tol_kwargs(tol)
        all_ok = True
        for e in range(n_ends):
            rhs_e = wt * Wt_end[:, e]
            if not np.any(rhs_e):
                continue
            sol, info = cg(M_sym, rhs_e, M=M_pre, maxiter=3000, **cg_kw)
            if info != 0 or not np.all(np.isfinite(sol)):
                all_ok = False
                break
            X_sol[:, e] = sol
        if all_ok:
            solved = True

    if not solved:
        inv_dt = 1.0 / dt
        P_tt = (sparse.diags(inv_dt) @ W[trans][:, trans]).tocsc()
        lu = splu((sparse.eye(len(trans), format="csc") - P_tt).tocsc())
        rhs_all = inv_dt[:, None] * Wt_end
        for e in range(n_ends):
            X_sol[:, e] = lu.solve(rhs_all[:, e])

    H[trans] = X_sol
    mass = H.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        H = np.where(mass > 0.0, H / mass, np.nan)
    return H
