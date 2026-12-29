"""Functions shared by the studies of planned sorts and of other readings: one graph, its walk, and the readings from it."""
import inspect
from pathlib import Path

import engine
import numpy as np
import pyamg
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, eigsh, splu

N_COMPS, TOL, LISTS = 50, 1e-12, (15, 60)


def load(data, gates, name):
    """Expression, terminal population, gate and scored cells of one dataset.

    Terminal populations too small for a gate of the simulated sorts have gate -1."""
    z = np.load(Path(data) / (name + ".npz"), allow_pickle=False)
    X = sparse.csr_matrix(
        (z["X_data"], z["X_indices"], z["X_indptr"]), shape=tuple(int(v) for v in z["X_shape"]), dtype=np.float32
    )
    gate = np.load(Path(gates) / (name + ".npz"), allow_pickle=False)["gate"].astype(int)
    is_scored = np.zeros(len(gate), bool)
    is_scored[np.asarray(z["scored"])] = True
    return dict(
        X=X,
        end_of=np.asarray(z["end_of"], dtype=np.int16),
        scored=np.asarray(z["scored"], dtype=np.int64),
        n_ends=int(z["n_ends"][0]),
        gate=gate,
        is_scored=is_scored,
    )


def neighbor_lists(dist, near, w, k, weighted):
    """Links between cells: k - 1 neighbours, or neighbours until their weights sum to k - 1."""
    return engine.build_symmetric_kernel(dist, near, w, "hard_cut" if weighted else "binary", k=k)


def walk(S, w, end_of, n_ends):
    """Fate probabilities and mean number of steps to a terminal state, from one symmetric system.

    The system is that of the main study, with one more right-hand side for the number of steps."""
    W = (S @ sparse.diags(w)).tocsr()
    d = np.asarray(W.sum(axis=1)).ravel()
    ab = end_of >= 0
    _, lab = connected_components(S, directed=False)
    has = np.zeros(lab.max() + 1, bool)
    has[lab[ab]] = True
    tr = np.flatnonzero(~ab & has[lab] & (d > 0))
    H, t = np.full((len(w), n_ends), np.nan), np.full(len(w), np.nan)
    H[ab] = 0
    H[np.flatnonzero(ab), end_of[ab]] = 1
    t[ab] = 0
    if not len(tr):
        return H, t
    ends = np.asarray(
        (
            W[tr] @ sparse.csr_matrix((np.ones(ab.sum()), (np.flatnonzero(ab), end_of[ab])), shape=(len(w), n_ends))
        ).todense()
    )
    wt, dt = w[tr], d[tr]
    o = sparse.diags(wt)
    M = (sparse.diags(wt * dt) - o @ S[tr][:, tr] @ o).tocsr()
    M = (0.5 * (M + M.T)).tocsr()
    tol = {"rtol" if "rtol" in inspect.signature(cg).parameters else "tol": TOL, "atol": 0.0}
    pre = (
        pyamg.smoothed_aggregation_solver(M, symmetry="hermitian").aspreconditioner(cycle="V")
        if len(tr) > 500
        else None
    )
    direct = []

    def solve(rhs):
        if not rhs.any():
            return np.zeros(len(rhs))
        x, info = cg(M, rhs, M=pre, maxiter=3000, **tol)
        if info == 0 and np.isfinite(x).all():
            return x
        if np.isfinite(x).all() and np.linalg.norm(M @ x - rhs) <= 1e-9 * np.linalg.norm(rhs):
            return x  # stalled just above the strict limit
        if not direct:
            direct.append(splu(M.tocsc()))
        return direct[0].solve(rhs)

    H[tr] = np.stack([solve(wt * ends[:, e]) for e in range(n_ends)], 1)
    H[tr] /= H[tr].sum(1, keepdims=True)
    t[tr] = solve(wt * dt)
    return H, t


def pseudotime(S, w, root, n=15):
    """Diffusion pseudotime from one cell on the weighted reversible walk; cells without a path to the root have none."""
    _, lab = connected_components(S, directed=False)
    at = np.flatnonzero(lab == lab[root])
    A, v = S[at][:, at], w[at]
    d = np.asarray(A @ v).ravel()
    r = sparse.diags(np.sqrt(v / d))
    M = (r @ A @ r).tocsr()
    val, vec = eigsh(
        M,
        k=min(n + 1, len(at) - 2),
        which="LA",
        tol=1e-6,
        v0=np.random.default_rng(0).uniform(0.5, 1, len(at)),
        ncv=min(80, len(at) - 1),
        maxiter=20000,
    )
    o = np.argsort(-val)[1:]
    val, vec = np.minimum(val[o], 1 - 1e-12), vec[:, o]
    mass = v * d / (v * d).sum()
    psi = vec / np.sqrt(mass)[:, None]
    here = int(np.flatnonzero(at == root)[0])
    out = np.full(len(w), np.nan)
    out[at] = np.sqrt((((val / (1 - val)) * (psi - psi[here])) ** 2).sum(1))
    return out
