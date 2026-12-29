"""Planned sorts: the same number of sequenced cells taken without a sort, or from a sort with chosen numbers per gate.

python planned_sorts.py --data DIR --gates DIR --name DATASET --cells 2000 --seed 0 --out DIR
With --cells 0, the reference answer on all cells is computed."""
import argparse
import time
from pathlib import Path

import engine
import numpy as np
from graph_readings import LISTS, N_COMPS, load, neighbor_lists, walk
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

DRAWS = 12


def cells_per_gate(n, total, power):
    """Numbers proportional to size ** power, never more than a gate holds; what a small gate cannot give, the others share."""
    s = n.astype(float) ** power
    m = np.zeros(len(n), int)
    o = np.argsort(n / s, kind="stable")
    left = total
    for r, i in enumerate(o):
        m[i] = min(n[i], int(left * s[i] / s[o[r:]].sum()))
        left -= m[i]
    for i in o[::-1]:
        a = min(left, n[i] - m[i])
        m[i] += a
        left -= a
    assert m.sum() == total and (m <= n).all()
    return m


def answer(X, X_test, end_of, n_ends, w, in_components, coordinates=None):
    """Fate probabilities of the scored cells for both list lengths.

    The scored cells are placed among the sequenced cells and take the weighted mean of their neighbors. `in_components`:
    the weights also enter the components. The coordinates are returned so that they can be used again."""
    n = X.shape[0]
    if coordinates is None:
        fit = np.concatenate([w if in_components else np.ones(n), np.zeros(X_test.shape[0])])
        z = engine.weighted_pca(sparse.vstack([X, X_test]).tocsr(), fit, n_comps=N_COMPS)
        coordinates = z[:n], z[n:]
    z, z_test = coordinates
    weighted = bool((w != 1).any())
    longest = max(LISTS)
    depth = int(min(n, np.ceil((longest - 1) / w.min()) + 5 if weighted else longest + 5))
    dist, near = engine.exact_knn(z, depth)
    _, near_test = NearestNeighbors(n_neighbors=depth, algorithm="brute").fit(z).kneighbors(z_test)
    out = {}
    for k in LISTS:
        H, _ = walk(neighbor_lists(dist, near, w, k, weighted), w, end_of, n_ends)
        v = w[near_test]
        before = np.cumsum(v, 1) - v
        v = v * ((before < k - 1 - 1e-12) & np.isfinite(H).all(1)[near_test])
        with np.errstate(invalid="ignore"):
            out[k] = (np.einsum("ij,ijk->ik", v, np.nan_to_num(H)[near_test]) / v.sum(1, keepdims=True)).astype(np.float32)
    return out, coordinates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="prepared datasets, one .npz each")
    ap.add_argument("--gates", type=Path, required=True, help="gate of every cell, one .npz per dataset")
    ap.add_argument("--name", required=True)
    ap.add_argument("--cells", type=int, required=True, help="sequenced cells; 0 for the reference on all cells")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    start = time.time()
    D = load(a.data, a.gates, a.name)
    gate = D["gate"].copy()
    small = (gate < 0) & ~D["is_scored"]
    gate[small] = D["end_of"][small]
    pool = np.flatnonzero(~D["is_scored"])                       # cells that can be sequenced
    ids, at, n = np.unique(gate[pool], return_inverse=True, return_counts=True)
    X_test = D["X"][D["scored"]]
    out = {}
    if a.cells == 0:
        full, _ = answer(D["X"][pool], X_test, D["end_of"][pool], D["n_ends"], np.ones(len(pool)), False)
        out = {f"full_{k}": v for k, v in full.items()}
    for draw in range(DRAWS if a.cells else 0):
        rng = np.random.default_rng([a.seed, a.cells, draw])
        plans, taken = dict(unsorted=np.sort(rng.permutation(len(pool))[: a.cells])), {}
        for plan, power in (("even", 0), ("root", 0.5)):         # equal numbers, or numbers proportional to the square root
            taken[plan] = cells_per_gate(n, a.cells, power)
            cells = [rng.permutation(np.flatnonzero(at == q))[: taken[plan][q]] for q in range(len(ids))]
            plans[plan] = np.sort(np.concatenate(cells))

        def run(plan, use, coordinates=None):
            s, w = plans[plan], np.ones(a.cells)
            if use != "none":
                w = (n / np.maximum(taken[plan], 1))[at[s]]
                w = w / w.mean()
            i = pool[s]
            return answer(D["X"][i], X_test, D["end_of"][i], D["n_ends"], w, use == "all", coordinates)

        answers = dict(unsorted=run("unsorted", "none")[0])
        answers["even_none"], coordinates = run("even", "none")
        answers["even_graph"] = run("even", "graph", coordinates)[0]    # weights in the lists and transitions only
        answers["even_all"] = run("even", "all")[0]
        answers["root_all"] = run("root", "all")[0]
        for method, v in answers.items():
            out.update({f"{method}_{k}_{draw}": p for k, p in v.items()})
    if a.cells:
        out.update({"cells_" + k: v for k, v in taken.items()})
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / f"{a.name}_{a.cells}.npz", ids=ids, n=n, n_ends=D["n_ends"], seconds=time.time() - start, **out)


if __name__ == "__main__":
    main()
