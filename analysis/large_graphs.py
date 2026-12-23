"""Generates connected graphs of up to ten million points and times the search and the walk on GPU and CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
F = 0.2
K = 15
H_BW = 1.0
TIGHT_MAXITER = 100000


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()[:8], 'big')


def wide_points(coords, end_of, kth, n, seed):
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, coords.shape[0], size=n)
    sd = (H_BW * kth[pick] / np.sqrt(coords.shape[1]))[:, None]
    X = coords[pick].astype(np.float64) + sd * rng.standard_normal((n, coords.shape[1]))
    return X, end_of[pick].astype(np.int64)


def source_neighbours(coords, G, device=None):
    """Each source cell's K nearest other cells, from the same proven-exact search (self removed; where a duplicate
    point hides self, the last column is dropped)."""
    _, idx = G.exact_knn_gpu(np.ascontiguousarray(coords, dtype=np.float64), K + 1, device=device)
    own = idx == np.arange(len(idx))[:, None]
    drop = np.where(own.any(axis=1), own.argmax(axis=1), K)
    keep = np.ones(idx.shape, dtype=bool)
    keep[np.arange(len(idx)), drop] = False
    return idx[keep].reshape(len(idx), K)


def edge_points(coords, end_of, nbr, n, seed):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, coords.shape[0], size=n)
    j = nbr[i, rng.integers(0, nbr.shape[1], size=n)]
    u = rng.random(n)
    X = coords[i].astype(np.float64)
    X += u[:, None] * (coords[j].astype(np.float64) - X)
    eo = np.where(u < 0.5, end_of[i], end_of[j]).astype(np.int64)
    return X, eo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--generator', choices=('wide', 'edge'), required=True)
    ap.add_argument('--source', type=Path, required=True, help='npz with coords (n x 50), end_of, kth15')
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--master', default=None)
    ap.add_argument('--master-from', type=Path, default=None,
                    help='JSON file with the random seed')
    ap.add_argument('--engine', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cpu', action='store_true', help='also solve with the CPU AMG reference')
    ap.add_argument('--cpu-knn', action='store_true', help='also check the lists against an FP64 CPU search')
    ap.add_argument('--device', default=None)
    a = ap.parse_args()
    if (a.master is None) == (a.master_from is None):
        raise SystemExit('give exactly one of --master and --master-from')
    if a.master_from is not None:
        a.master = json.loads(a.master_from.read_text())['seed']
    import gpu_solver as G
    import main_study as MAIN
    import torch
    bad = MAIN.contract_problems()
    if bad:
        raise SystemExit('reproducibility contract not set: %s' % ', '.join(bad))
    E = MAIN.load_engine(a.engine)          # hash-checked; refuses to run without pyamg
    src = np.load(a.source, allow_pickle=False)
    coords, end_of, kth = src['coords'], src['end_of'], src['kth15']
    name = a.source.stem
    rec = dict(source=name, generator=a.generator, h=H_BW if a.generator == 'wide' else None, n_target=a.n, master=a.master,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               torch=torch.__version__, numpy=np.__version__, has_pyamg=bool(getattr(E, 'HAS_PYAMG', False)))
    t0 = time.time()
    pseed = seed_of('large_graphs', a.generator, name, a.n, 'points', a.master)
    if a.generator == 'wide':
        X, eo = wide_points(coords, end_of, kth, a.n, pseed)
    else:
        nbr = source_neighbours(coords, G, device=a.device)
        X, eo = edge_points(coords, end_of, nbr, a.n, pseed)
        del nbr
    n_ends = int(end_of.max()) + 1
    sizes = np.bincount(eo[eo >= 0], minlength=n_ends)
    pop = int(np.argmax(sizes))                        # the largest terminal population is thinned
    rng = np.random.default_rng(seed_of('large_graphs', a.generator, name, a.n, 'thin', a.master))
    idx = np.flatnonzero(eo == pop)
    n_keep = max(2, int(round(F * len(idx))))
    keep = np.ones(len(eo), dtype=bool)
    keep[idx] = False
    keep[rng.choice(idx, size=n_keep, replace=False)] = True
    X, eo = X[keep], eo[keep]
    w = np.ones(len(eo))
    w[eo == pop] = len(idx) / float(n_keep)
    rec.update(n=int(len(eo)), n_ends=n_ends, thinned_pop=pop, n_orig=int(len(idx)), n_keep=n_keep,
               terminal_share=float((eo >= 0).mean()), seconds_data=round(time.time() - t0, 2))
    t = time.time()
    wr = np.random.default_rng(0)
    Xw = wr.standard_normal((4096, coords.shape[1]))
    dw, iw = G.exact_knn_gpu(Xw, 20, device=a.device)
    Sw = E.build_symmetric_kernel(dw, iw.astype(np.int32), np.ones(len(Xw)), 'hard_cut', k=K)
    eow = np.full(len(Xw), -1, dtype=np.int64)
    eow[:64], eow[64:128] = 0, 1
    Mw, Bw, _ = G.absorb_system(Sw, np.ones(len(Xw)), eow, 2)
    G.pcg_gpu(Mw, Bw, tol=1e-12, device=a.device)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    rec['seconds_warmup'] = round(time.time() - t, 2)
    del Xw, dw, iw, Sw, Mw, Bw
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t = time.time()
    d, i, st = G.exact_knn_gpu(X, 20, device=a.device, return_stats=True)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    rec.update(seconds_knn_gpu=round(time.time() - t, 2), knn_fallback_rows=st['fallback_rows'])
    if a.cpu_knn:
        # check: scikit-learn's brute-force search in FP64 on the same points (one thread)
        from sklearn.neighbors import NearestNeighbors
        t = time.time()
        d2, i2 = NearestNeighbors(n_neighbors=20, algorithm='brute').fit(X).kneighbors(X)
        rec.update(seconds_knn_cpu64=round(time.time() - t, 2), knn_rows_identical=int((i == i2).all(1).sum()),
                   knn_max_dist_diff=float(np.abs(d - d2).max()))
        del d2, i2
    del X
    t = time.time()
    S = E.build_symmetric_kernel(d, i.astype(np.int32), w, 'hard_cut', k=K)
    del d, i
    M, B, trans = G.absorb_system(S, w, eo, n_ends)
    rec.update(seconds_system=round(time.time() - t, 2), n_transient=int(len(trans)), nnz_M=int(M.nnz))
    # connectivity, outside the timed steps: components, and the share of non-terminal points that reach a fate
    from scipy.sparse.csgraph import connected_components
    n_comp, lab = connected_components(S, directed=False)
    rec.update(n_components=int(n_comp), largest_component_share=float(np.bincount(lab).max() / len(lab)),
               transient_total=int((eo < 0).sum()), transient_reached_share=float(len(trans) / max(1, int((eo < 0).sum()))))
    del lab
    t = time.time()
    Xg, info = G.pcg_gpu(M, B, tol=1e-12, device=a.device)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    rec.update(seconds_pcg_gpu=round(time.time() - t, 3), pcg_iterations=info['iterations'],
               pcg_rel_residual=info['rel_residual'],
               gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None)
    Hg = G.absorb_from_solution(Xg, trans, eo, n_ends)
    rec['nan_gpu'] = int(np.isnan(Hg).any(axis=1).sum())
    # a tighter GPU solve as the reference that attributes any disagreement to one solver or the other
    t = time.time()
    Xt, info_t = G.pcg_gpu(M, B, tol=1e-14, maxiter=TIGHT_MAXITER, device=a.device)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    Ht = G.absorb_from_solution(Xt, trans, eo, n_ends)
    rec.update(seconds_pcg_tight=round(time.time() - t, 3), pcg_tight_iterations=info_t['iterations'],
               pcg_tight_rel_residual=info_t['rel_residual'],
               max_abs_diff_gpu_vs_tight=float(np.nanmax(np.abs(Hg - Ht))))
    if a.cpu:
        t = time.time()
        Hc = E.solve_absorbing_rev(S, w, eo, n_ends, tol=1e-12)
        rec.update(seconds_amg_cpu=round(time.time() - t, 2), nan_cpu=int(np.isnan(Hc).any(axis=1).sum()),
                   max_abs_diff=float(np.nanmax(np.abs(Hg - Hc))),
                   max_abs_diff_cpu_vs_tight=float(np.nanmax(np.abs(Hc - Ht))))
    rec['max_rss_gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)
    rec['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    tmp = a.out.with_name(a.out.name + '.tmp')
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, a.out)
    print(json.dumps(rec))


if __name__ == '__main__':
    main()
