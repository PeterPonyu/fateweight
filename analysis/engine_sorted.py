"""The same steps in the version used for the physically sorted libraries, with a solver that reports its scaling."""
from __future__ import annotations

import inspect
from collections import deque

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, cg, splu, svds
from sklearn.neighbors import NearestNeighbors

try:
    import pyamg
    HAS_PYAMG = True
    PYAMG_VER = getattr(pyamg, "__version__", "unknown")
except ImportError:
    pyamg = None
    HAS_PYAMG = False
    PYAMG_VER = None
_CG_USES_RTOL = "rtol" in inspect.signature(cg).parameters
RTOL_DEFAULT = 1e-12
MAXITER_DEFAULT = 5000


def _canonicalize_svd_signs(Vt: np.ndarray) -> np.ndarray:
    Vt = np.array(Vt, dtype=np.float64, copy=True)
    for k in range(Vt.shape[0]):
        j = int(np.argmax(np.abs(Vt[k])))
        if Vt[k, j] < 0.0:
            Vt[k] = -Vt[k]
    return Vt


def weighted_pca(X: sp.spmatrix | np.ndarray, weights: np.ndarray | None = None, *, n_comps: int = 50, random_state: int = 0) -> np.ndarray:
    """Exact weighted 50-PC ARPACK LinearOperator SVD matching reference implementation."""
    is_sp = sp.issparse(X)
    X_mat = X.tocsr().astype(np.float64, copy=False) if is_sp else np.asarray(X, dtype=np.float64)
    n_obs, n_vars = X_mat.shape
    w = np.ones(n_obs, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    sw = np.sqrt(w)
    if is_sp:
        mu = np.asarray(w @ X_mat, dtype=np.float64).ravel() / w_sum
    else:
        mu = (w @ X_mat) / w_sum

    min_dim = min(n_obs, n_vars)
    k = min(int(n_comps), min_dim - 1) if min_dim > 1 else 1

    def mv(v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64).ravel()
        return sw * (np.asarray(X_mat @ v, dtype=np.float64).ravel() - float(mu @ v))

    def rmv(u: np.ndarray) -> np.ndarray:
        y = sw * np.asarray(u, dtype=np.float64).ravel()
        return np.asarray(X_mat.T @ y, dtype=np.float64).ravel() - mu * float(y.sum())

    op = LinearOperator((n_obs, n_vars), matvec=mv, rmatvec=rmv, dtype=np.float64)
    v0 = np.random.default_rng(random_state).uniform(-1.0, 1.0, size=min_dim)
    _, s_vals, Vt = svds(op, k=k, solver="arpack", v0=v0)
    order = np.argsort(-s_vals)
    Vt = _canonicalize_svd_signs(Vt[order])
    return np.asarray(X_mat @ Vt.T, dtype=np.float64) - (mu @ Vt.T)[None, :]


def knn_distances_exact(coords: np.ndarray, *, n_neighbors: int = 15, cast_float32: bool = True) -> sp.csr_matrix:
    """Exact Euclidean k-NN distances (n_neighbors includes self; matches reference float32 search)."""
    X = np.asarray(coords, dtype=np.float32 if cast_float32 else np.float64)
    n_obs = X.shape[0]
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean", n_jobs=1)
    nn.fit(X)
    dist, idx = nn.kneighbors(X)
    own = idx == np.arange(n_obs)[:, None]
    keep = ~own
    keep[~own.any(axis=1), -1] = False
    cols = idx[keep].reshape(n_obs, n_neighbors - 1)
    vals = dist[keep].reshape(n_obs, n_neighbors - 1).astype(np.float64)
    rows = np.repeat(np.arange(n_obs, dtype=np.int64), n_neighbors - 1)
    return sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(n_obs, n_obs), dtype=np.float64)


def build_weighted_adjacency(
    Dm: sp.csr_matrix,
    weights: np.ndarray | None = None,
    *,
    n_neighbors: int = 15,
    min_neighbors: int | None = None,
    mode: str = "hard_cut",
    weight_transitions: bool = True,
) -> sp.csr_matrix:
    """Exact weight-cut / ablation graph builder returning unnormalized edge-weight matrix W."""
    Dm = Dm.tocsr().astype(np.float64, copy=False)
    n_obs = Dm.shape[0]
    m = np.ones(n_obs, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    target = float(n_neighbors - 1)

    if mode == "unweighted" or (weights is None and mode in ("hard_cut", "min5")):
        A = ((Dm + Dm.T) > 0).astype(np.float64).tocsr()
        return (A @ sp.diags(m)).tocsr() if (weight_transitions and weights is not None) else A

    if mode == "walk_only":
        A = ((Dm + Dm.T) > 0).astype(np.float64).tocsr()
        return (A @ sp.diags(m)).tocsr()

    if mode == "gauss":
        indptr, indices, data = Dm.indptr, Dm.indices, Dm.data
        rows, cols, vals = [], [], []
        for i in range(n_obs):
            st, en = indptr[i], indptr[i + 1]
            js, ds = indices[st:en], data[st:en]
            if js.size == 0:
                continue
            pos = ds > 0.0
            js, ds = js[pos], ds[pos]
            if js.size == 0:
                continue
            sig = max(float(ds.max()), 1e-8)
            rows.append(np.full(js.size, i, dtype=np.int64))
            cols.append(js.astype(np.int64, copy=False))
            vals.append(np.exp(-0.5 * (ds / sig) ** 2))
        A_dir = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n_obs, n_obs), dtype=np.float64)
        A = A_dir.maximum(A_dir.T).tocsr()
        return (A @ sp.diags(m)).tocsr() if weight_transitions else A

    indptr, indices, data = Dm.indptr, Dm.indices, Dm.data
    rows, cols, vals = [], [], []
    for i in range(n_obs):
        st, en = indptr[i], indptr[i + 1]
        js, ds = indices[st:en], data[st:en]
        if js.size == 0:
            continue
        o = np.argsort(ds, kind="stable")
        ds_o, js_o = ds[o], js[o]
        pos = ds_o > 0.0
        js_p = js_o[pos]
        if js_p.size == 0:
            continue
        wm = m[js_p]
        cum = np.cumsum(wm)
        if mode == "soft_taper":
            prev = np.concatenate([[0.0], cum[:-1]])
            frac = np.clip((target - prev) / np.maximum(wm, 1e-12), 0.0, 1.0)
            kp = frac > 1e-12
            sel_j = js_p[kp]
            sel_v = frac[kp]
            if sel_j.size > 0:
                rows.append(np.full(sel_j.size, i, dtype=np.int64))
                cols.append(sel_j.astype(np.int64, copy=False))
                vals.append(sel_v)
        else:
            r = int(np.searchsorted(cum, target)) + 1
            if min_neighbors is not None and r < min_neighbors:
                r = min_neighbors
            sel_j = js_p[:r]
            rows.append(np.full(sel_j.size, i, dtype=np.int64))
            cols.append(sel_j.astype(np.int64, copy=False))
            vals.append(np.ones(sel_j.size, dtype=np.float64))

    r_arr = np.concatenate(rows)
    c_arr = np.concatenate(cols)
    v_arr = np.concatenate(vals)
    A_dir = sp.csr_matrix((v_arr, (r_arr, c_arr)), shape=(n_obs, n_obs), dtype=np.float64)
    if mode == "soft_taper":
        A = A_dir.maximum(A_dir.T).tocsr()
    else:
        A = ((A_dir + A_dir.T) > 0).astype(np.float64).tocsr()

    if mode == "lists_only" or not weight_transitions:
        return A
    return (A @ sp.diags(m)).tocsr()


def reach_any_end(W: sp.csr_matrix, ab: np.ndarray) -> np.ndarray:
    ends = np.flatnonzero(ab)
    R = (W.T.tocsr() != 0).astype(np.int8)
    seen = np.zeros(W.shape[0], dtype=bool)
    seen[ends] = True
    frontier = ends
    while frontier.size > 0:
        nxt = np.unique(R[frontier].indices)
        nxt = nxt[~seen[nxt]]
        seen[nxt] = True
        frontier = nxt
    return seen


def _reversible_scaling(W: sp.csr_matrix, rtol: float = 1e-10) -> tuple[np.ndarray, str]:
    n = W.shape[0]
    asym = abs(W - W.T)
    scale_ref = max(float(abs(W).max()) if W.nnz else 1.0, 1.0)
    if asym.nnz == 0 or float(asym.max()) <= rtol * scale_ref:
        return np.ones(n, dtype=np.float64), "symmetric"
    s_col = np.asarray(W.max(axis=0).todense(), dtype=np.float64).ravel()
    if np.all(s_col > 0.0):
        S = sp.diags(s_col) @ W
        s_ref = max(float(abs(S).max()) if S.nnz else 1.0, 1.0)
        if float(abs(S - S.T).max()) <= rtol * s_ref:
            return s_col, "reversible_colmax"
    # General BFS detailed-balance scaling for soft_taper / gauss * diag(m)
    Wt_csr = W.tocsc().T.tocsr()
    W_s = W.copy(); W_s.sort_indices()
    Wt_s = Wt_csr.copy(); Wt_s.sort_indices()
    indptr, indices, data, data_t = W_s.indptr, W_s.indices, W_s.data, Wt_s.data
    log_s = np.full(n, np.nan, dtype=np.float64)
    for start in range(n):
        if not np.isnan(log_s[start]):
            continue
        log_s[start] = 0.0
        comp = [start]
        q = deque([start])
        while q:
            i = q.popleft()
            ls_i = log_s[i]
            for ptr in range(indptr[i], indptr[i + 1]):
                j = int(indices[ptr])
                if j == i:
                    continue
                cand = ls_i + np.log(data[ptr]) - np.log(data_t[ptr])
                if np.isnan(log_s[j]):
                    log_s[j] = cand
                    comp.append(j)
                    q.append(j)
        comp_a = np.asarray(comp, dtype=np.int64)
        log_s[comp_a] -= float(np.median(log_s[comp_a]))
    s = np.exp(log_s)
    S = sp.diags(s) @ W_s
    s_ref = max(float(abs(S).max()) if S.nnz else 1.0, 1.0)
    if float(abs(S - S.T).max()) > 1e-7 * s_ref:
        raise ValueError("Non-reversible matrix")
    return s, "reversible_bfs"


def solve_absorption(
    W: sp.csr_matrix,
    end_of: np.ndarray,
    K: int,
    *,
    solver: str = "amg",
    rtol: float = RTOL_DEFAULT,
    maxiter: int = MAXITER_DEFAULT,
) -> tuple[np.ndarray, dict]:
    """Exact parity solver: tol=1e-12, maxiter=5000, info==0 enforced,
    NaN on unreachable nodes, no premature clip-and-renormalize before raw."""
    W_csr = sp.csr_matrix(W, dtype=np.float64)
    end_of = np.asarray(end_of, dtype=np.int64)
    n = W_csr.shape[0]
    d = np.asarray(W_csr.sum(axis=1), dtype=np.float64).ravel()
    ab = end_of >= 0
    reach = reach_any_end(W_csr, ab)
    idx = np.flatnonzero(~ab & reach & (d > 0.0)).astype(np.int64)

    H = np.full((n, K), np.nan, dtype=np.float64)
    iters = []
    used = solver
    if idx.size > 0:
        Wt = W_csr[idx]
        onehot = sp.csr_matrix((np.ones(int(ab.sum()), dtype=np.float64), (np.flatnonzero(ab), end_of[ab])), shape=(n, K), dtype=np.float64)
        rhs = np.asarray((Wt @ onehot).todense(), dtype=np.float64)
        if solver == "amg" and HAS_PYAMG:
            s_vec, sc_mode = _reversible_scaling(W_csr)
            st = s_vec[idx]
            L = (sp.diags(d[idx]) - Wt[:, idx]).tocsr()
            A_spd = (sp.diags(st) @ L).tocsr()
            A_spd = (0.5 * (A_spd + A_spd.T)).tocsr()
            rhs_s = st[:, None] * rhs
            ml = pyamg.smoothed_aggregation_solver(A_spd, symmetry="hermitian")
            M = ml.aspreconditioner(cycle="V")
            X_sol = np.zeros_like(rhs)
            for k in range(K):
                if not np.any(rhs_s[:, k]):
                    iters.append(0)
                    continue
                cnt = [0]
                def cb(_x, c=cnt):
                    c[0] += 1
                if _CG_USES_RTOL:
                    xk, info = cg(A_spd, rhs_s[:, k], rtol=rtol, atol=0.0, M=M, maxiter=maxiter, callback=cb)
                else:
                    xk, info = cg(A_spd, rhs_s[:, k], tol=rtol, atol=0.0, M=M, maxiter=maxiter, callback=cb)
                if info != 0:
                    raise RuntimeError(f"AMG-CG failed to converge: col={k} info={info} rtol={rtol} maxiter={maxiter}")
                X_sol[:, k] = xk
                iters.append(cnt[0])
            H[idx] = X_sol
        else:
            used = "direct"
            L_csc = (sp.diags(d[idx]) - Wt[:, idx]).tocsc()
            lu = splu(L_csc)
            H[idx] = lu.solve(rhs)
    H[ab] = np.eye(K, dtype=np.float64)[end_of[ab]]
    mass = H.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        H_norm = np.where(mass[:, None] > 0.0, H / mass[:, None], np.nan)
    return H_norm, {"solver": used, "iters": iters, "n_transient": int(idx.size)}
