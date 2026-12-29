"""Other readings of the same graphs after whole sorts, on the samples of the study of whole sorts.

python other_readings.py --data DIR --gates DIR --tasks FILE --name DATASET --design -1 --out DIR      (the full data, first)
python other_readings.py --data DIR --gates DIR --tasks FILE --name DATASET --design 0  --out DIR      (one simulated sort)"""
import argparse
import itertools
import json
from pathlib import Path

import engine
import numpy as np
import whole_sorts
from graph_readings import LISTS, N_COMPS, load, neighbor_lists, pseudotime, walk
from scipy import sparse

STEPS, GENES, DRAWS = 3, 100, 12


def read(D, keep, w_all, what):
    """All readings of the scored cells for both list lengths, from the graph of the kept cells."""
    kept = np.flatnonzero(keep)
    place = np.full(len(keep), -1)
    place[kept] = np.arange(len(kept))
    s, w = place[D["scored"]], w_all[kept]
    weighted = bool((w != 1).any())
    z = engine.weighted_pca(D["X"][kept], w, n_comps=N_COMPS)
    dist, near = engine.exact_knn(z, min(len(kept), max(LISTS) + 5))
    gates = (D["gate"][kept][:, None] == np.unique(D["gate"])[None]).astype(float)
    genes = np.asarray(D["X"][kept][:, what["genes"]].todense(), float) / what["sd"]
    out = {}
    for k in LISTS:
        S = neighbor_lists(dist, near, w, k, weighted)
        H, steps = walk(S, w, D["end_of"][kept], D["n_ends"])
        q = H[s]
        W = S @ sparse.diags(w)
        P = sparse.diags(1 / np.asarray(W.sum(1)).ravel()) @ W
        around, smooth = gates, genes
        for _ in range(STEPS):
            around, smooth = P @ around, P @ smooth
        with np.errstate(divide="ignore", invalid="ignore"):
            entropy = -np.where(q > 0, q * np.log(q), 0).sum(1)
            entropy[~np.isfinite(q).all(1)] = np.nan
        out[k] = dict(fate=q, entropy=entropy[:, None], steps=np.log1p(steps[s])[:, None], composition=around[s], expression=smooth[s])
        root = what.get(f"root_{k}")                                # the scored cell farthest from the terminal states
        root = int(np.nanargmax(steps[s])) if root is None else int(root)
        t = pseudotime(S, w, s[root])[s]
        out[k].update(pseudotime=(t / np.nanmean(t))[:, None], root=root)
    return out


def terms(A, full, ok):
    """Squared mean change and variance over the samples, without bias, and both again with each sample left out."""
    R = len(A)
    dev = A[:, ok] - full[None, ok]
    pc, pn = {}, {}
    for a, b in itertools.combinations(range(R), 2):
        pc[a, b] = float((dev[a] * dev[b]).sum(1).mean())
        pn[a, b] = float(0.5 * ((A[a, ok] - A[b, ok]) ** 2).sum(1).mean())
    mean = lambda v, r=None: float(np.mean([x for k, x in v.items() if r not in k]))
    return dict(c=mean(pc), n=mean(pn), Cj=[mean(pc, r) for r in range(R)], Nj=[mean(pn, r) for r in range(R)])


def full_data(D, path):
    """Readings on all cells, with the most variable genes and the root cell that the samples use."""
    X = D["X"]
    mean = np.asarray(X.mean(0)).ravel()
    var = np.asarray(X.multiply(X).mean(0)).ravel() - mean**2
    genes = np.sort(np.argsort(-var, kind="stable")[:GENES])
    what = dict(genes=genes, sd=np.sqrt(var[genes]))
    everything = np.ones(X.shape[0])
    got = read(D, everything.astype(bool), everything, what)
    np.savez_compressed(path, **what, **{f"{name}_{k}": v for k, q in got.items() for name, v in q.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="prepared datasets, one .npz each")
    ap.add_argument("--gates", type=Path, required=True, help="gate of every cell, one .npz per dataset")
    ap.add_argument("--tasks", type=Path, required=True, help="list of samples written by whole_sorts.py")
    ap.add_argument("--name", required=True)
    ap.add_argument("--design", type=int, required=True, help="simulated sort; -1 for the full data")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    D = load(a.data, a.gates, a.name)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.design < 0:
        full_data(D, a.out / f"{a.name}_full.npz")
        return
    full = dict(np.load(a.out / f"{a.name}_full.npz"))
    what = {k: full[k] for k in ("genes", "sd", "root_15", "root_60")}
    samples = [r for r in whole_sorts.read_tasks(a.tasks) if r["cohort"] == a.name and r["design"] == a.design]
    one, got = np.ones(len(D["gate"])), {}
    for r in samples[:DRAWS]:
        keep, w, keep_uniform, _ = whole_sorts.masks(np, D, D["gate"], r)
        for method, (cells, weights) in dict(none=(keep, one), weights=(keep, np.where(keep, w, 1.0)), uniform=(keep_uniform, one)).items():
            for k, q in read(D, cells, weights, what).items():
                for name, v in q.items():
                    if name != "root":
                        got.setdefault((name, k), {}).setdefault(method, []).append(v)
    rows = []
    for (name, k), methods in got.items():
        A, F = {m: np.stack(v) for m, v in methods.items()}, full[f"{name}_{k}"]
        ok = np.isfinite(F).all(1)
        for v in A.values():
            ok &= np.isfinite(v).all(axis=(0, 2))
        rows.append(
            dict(name=a.name, design=a.design, reading=name, k=k, cells=int(ok.sum()), size=float((F[ok] ** 2).sum(1).mean()),
                 methods={m: terms(v, F, ok) for m, v in A.items()})
        )
    (a.out / f"{a.name}_{a.design}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
