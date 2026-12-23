"""Exact neighbours, the symmetric system and the conjugate-gradient solver on a GPU."""
from __future__ import annotations

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def _dev(device=None):
    return torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))


# ----------------------------------------------------------------------------- exact neighbours
def exact_knn_gpu(X, k, device=None, qblock=4096, rblock=262144, extra=16, return_stats=False):
    """Exact k nearest neighbours of every row of X (n x d), self included at distance 0, in FP64.
    Candidates: the k + extra smallest FP32 distances, blockwise over queries and references; re-ranked in FP64.
    A row is accepted when its FP64 k-th distance plus twice the FP32 error bound is below the first excluded FP32
    distance; other rows are recomputed in FP64 against all points. Ties go to the smaller index.
    Returns (dist, idx): float64 and int64 arrays of shape (n, k)."""
    dev = _dev(device)
    X64 = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float64), device=dev)
    X32 = X64.to(torch.float32)
    n, d = X64.shape
    kc = min(n, k + extra)
    take = min(n, kc + 1)
    sq64 = (X64 * X64).sum(1)
    sq32 = sq64.to(torch.float32)
    eps32 = 16.0 * d * float(sq64.max().item()) * float(np.finfo(np.float32).eps)
    out_d = np.empty((n, k), dtype=np.float64)
    out_i = np.empty((n, k), dtype=np.int64)
    n_fallback = 0
    for s in range(0, n, qblock):
        e = min(n, s + qblock)
        q32 = X32[s:e]
        best_v = torch.full((e - s, take), float('inf'), dtype=torch.float32, device=dev)
        best_i = torch.zeros((e - s, take), dtype=torch.int64, device=dev)
        for r0 in range(0, n, rblock):
            r1 = min(n, r0 + rblock)
            # ||r||^2 - 2 q.r ranks the references as the squared distance does (||q||^2 is constant per row)
            D32 = torch.addmm(sq32[None, r0:r1], q32, X32[r0:r1].T, beta=1.0, alpha=-2.0)
            t = min(take, r1 - r0)
            v, i = torch.topk(D32, t, dim=1, largest=False)
            cv = torch.cat([best_v, v], 1)
            ci = torch.cat([best_i, i + r0], 1)
            v2, j2 = torch.topk(cv, take, dim=1, largest=False)
            best_v, best_i = v2, torch.gather(ci, 1, j2)
            del D32
        cand = best_i[:, :kc]
        diff = X64[s:e, None, :] - X64[cand]
        D64 = (diff * diff).sum(-1)
        o1 = torch.argsort(cand, dim=1)
        D64 = torch.gather(D64, 1, o1)
        cand = torch.gather(cand, 1, o1)
        o2 = torch.argsort(D64, dim=1, stable=True)
        D64 = torch.gather(D64, 1, o2)[:, :k]
        cand = torch.gather(cand, 1, o2)[:, :k]
        if take > kc:
            proven = (D64[:, -1] - sq64[s:e] + 2.0 * eps32) < best_v[:, kc].to(torch.float64)
        else:
            proven = torch.ones(e - s, dtype=torch.bool, device=dev)
        for b in torch.nonzero(~proven).flatten().tolist():
            n_fallback += 1
            dd = ((X64 - X64[s + b]) ** 2).sum(1)
            o = torch.argsort(dd, stable=True)[:k]
            D64[b] = dd[o]
            cand[b] = o
        out_d[s:e] = torch.sqrt(torch.clamp(D64, min=0.0)).cpu().numpy()
        out_i[s:e] = cand.cpu().numpy()
    if return_stats:
        return out_d, out_i, dict(fallback_rows=n_fallback, eps32=eps32)
    return out_d, out_i


# ----------------------------------------------------------------------------- weighted PCA
def weighted_pca_gpu(X_csr, w, n_comps=50, device=None, chunk=65536):
    """Weighted PCA in FP64: top eigenvectors of the weighted covariance; signs: largest |loading| positive."""
    dev = _dev(device)
    X = sparse.csr_matrix(X_csr, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n, g = X.shape
    wt = torch.as_tensor(w, device=dev)
    mu = torch.zeros(g, dtype=torch.float64, device=dev)
    G = torch.zeros((g, g), dtype=torch.float64, device=dev)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        Xd = torch.as_tensor(X[s:e].toarray(), device=dev)
        ws = wt[s:e]
        mu += (ws[:, None] * Xd).sum(0)
        G += (Xd * ws[:, None]).T @ Xd
    W = float(w.sum())
    mu /= W
    C = G / W - torch.outer(mu, mu)
    evals, evecs = torch.linalg.eigh(C)
    V = evecs[:, torch.argsort(evals, descending=True)[:n_comps]]
    idx = torch.argmax(torch.abs(V), dim=0)
    sgn = torch.sign(V[idx, torch.arange(V.shape[1], device=dev)])
    sgn[sgn == 0] = 1.0
    V = V * sgn[None, :]
    out = np.empty((n, V.shape[1]), dtype=np.float64)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        Xd = torch.as_tensor(X[s:e].toarray(), device=dev)
        out[s:e] = ((Xd - mu[None, :]) @ V).cpu().numpy()
    return out


# ----------------------------------------------------------------------------- PCG
def _to_torch_csr(M, dev):
    M = M.tocsr()
    return torch.sparse_csr_tensor(torch.as_tensor(M.indptr, dtype=torch.int64, device=dev),
                                   torch.as_tensor(M.indices, dtype=torch.int64, device=dev),
                                   torch.as_tensor(M.data, dtype=torch.float64, device=dev), size=M.shape)


def pcg_gpu(M, B, tol=1e-12, maxiter=100000, device=None):
    """Solve M X = B (M sparse SPD, B n x m) by Jacobi-preconditioned CG in FP64, all columns together.
    Stops when every column's residual norm is at most tol times its right-hand side's norm (as SciPy's rtol)."""
    dev = _dev(device)
    Mt = _to_torch_csr(M, dev)
    Bt = torch.as_tensor(np.asarray(B, dtype=np.float64).reshape(M.shape[0], -1), device=dev)
    dinv = torch.as_tensor(1.0 / M.diagonal(), dtype=torch.float64, device=dev)[:, None]
    Xt = torch.zeros_like(Bt)
    R = Bt.clone()
    Z = dinv * R
    P = Z.clone()
    rz = (R * Z).sum(0)
    bn = torch.linalg.norm(Bt, dim=0)
    bn[bn == 0] = 1.0
    one = torch.ones_like(rz)
    zero = torch.zeros_like(rz)
    active = torch.linalg.norm(R, dim=0) > tol * bn
    it = 0
    while it < maxiter and bool(active.any()):
        it += 1
        AP = Mt @ P
        pap = (P * AP).sum(0)
        alpha = torch.where(active, rz / torch.where(active, pap, one), zero)
        Xt += alpha[None, :] * P
        R -= alpha[None, :] * AP
        active = active & (torch.linalg.norm(R, dim=0) > tol * bn)
        Z = dinv * R
        rz_new = (R * Z).sum(0)
        beta = torch.where(active, rz_new / torch.where(active, rz, one), zero)
        P = torch.where(active[None, :], Z + beta[None, :] * P, torch.zeros_like(P))
        rz = torch.where(active, rz_new, one)
    res = (torch.linalg.norm(Bt - Mt @ Xt, dim=0) / bn).max().item()
    return Xt.cpu().numpy(), dict(iterations=it, rel_residual=res)


def absorb_system(S_sym, w, end_of, n_ends):
    """The SPD system of `engine.solve_absorbing_rev`: M = diag(w_t d_t) - diag(w_t) S_tt diag(w_t),
    right-hand sides w_t * (W[t] @ onehot). Returns (M, B, trans, d)."""
    n = S_sym.shape[0]
    w = np.asarray(w, dtype=np.float64)
    W = (S_sym @ sparse.diags(w)).tocsr()
    d = np.asarray(W.sum(axis=1)).ravel()
    ab = end_of >= 0
    n_comp, labels = connected_components(S_sym, directed=False)
    has_end = np.zeros(n_comp, dtype=bool)
    has_end[labels[ab]] = True
    trans = np.flatnonzero((~ab) & has_end[labels] & (d > 0.0))
    onehot = sparse.csr_matrix((np.ones(int(ab.sum())), (np.flatnonzero(ab), end_of[ab])), shape=(n, n_ends))
    Wt_end = np.asarray((W[trans] @ onehot).todense(), dtype=np.float64)
    wt, dt = w[trans], d[trans]
    S_tt = S_sym[trans][:, trans].tocsr()
    wd = sparse.diags(wt)
    M = (sparse.diags(wt * dt) - wd @ S_tt @ wd).tocsr()
    M = (0.5 * (M + M.T)).tocsr()
    return M, wt[:, None] * Wt_end, trans


def absorb_from_solution(Xsol, trans, end_of, n_ends):
    n = len(end_of)
    H = np.full((n, n_ends), np.nan, dtype=np.float64)
    for e in range(n_ends):
        H[end_of == e] = 0.0
        H[end_of == e, e] = 1.0
    H[trans] = Xsol
    mass = H.sum(axis=1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(mass > 0.0, H / mass, np.nan)


# ----------------------------------------------------------------------------- synthetic branching cloud
def synthetic(n, d=50, K=3, frac_terminal=0.3, seed=0):
    """A branching cloud: a stem from the origin splits into K branches, each ending in a terminal blob.
    Returns (X float64 n x d, end_of int: -1 transient, else the branch's terminal population)."""
    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((K, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    stem = rng.standard_normal(d)
    stem /= np.linalg.norm(stem)
    n_term = int(frac_terminal * n)
    n_tr = n - n_term
    t = rng.random(n_tr)
    br = rng.integers(0, K, n_tr)
    on_stem = t < 0.3
    pos = np.where(on_stem[:, None], (t / 0.3)[:, None] * 3.0 * stem[None, :],
                   3.0 * stem[None, :] + ((t - 0.3) / 0.7)[:, None] * 4.0 * dirs[br])
    Xt = pos + 0.35 * rng.standard_normal((n_tr, d))
    sizes = rng.dirichlet(np.full(K, 4.0)) * n_term
    sizes = np.maximum(1, np.round(sizes).astype(int))
    sizes[-1] = max(1, n_term - int(sizes[:-1].sum()))
    blobs, lab = [], []
    for c in range(K):
        centre = 3.0 * stem + 5.0 * dirs[c]
        blobs.append(centre + 0.5 * rng.standard_normal((sizes[c], d)))
        lab.append(np.full(sizes[c], c))
    X = np.vstack([Xt] + blobs)
    end_of = np.concatenate([np.full(n_tr, -1), np.concatenate(lab)])
    return X, end_of.astype(np.int64)
