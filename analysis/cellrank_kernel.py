"""Weights in CellRank 2's connectivity kernel: in the transitions, in the density as well, or on a graph of weighted components."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study as MAIN  # noqa: E402
import whole_sorts as SORTS  # noqa: E402

FETCH = {15: 20, 60: 64}


def connectivities(np, E, dists, idx, k):
    """umap.umap_.fuzzy_simplicial_set for precomputed neighbours (local_connectivity 1, bandwidth 1, union), as scanpy calls it."""
    from scipy import sparse
    d, j = E._strip_self(dists, idx)
    d, j = d[:, :k - 1], j[:, :k - 1]
    n = d.shape[0]
    pos = np.where(d > 0, d, np.inf)
    rho = pos.min(axis=1)
    rho = np.where(np.isfinite(rho), rho, 0.0)
    x = d - rho[:, None]
    lo, hi, mid = np.zeros(n), np.full(n, np.inf), np.ones(n)
    todo, target = np.arange(n), np.log2(k)
    for _ in range(64):
        t = x[todo]
        psum = np.where(t > 0, np.exp(-np.maximum(t, 0.0) / mid[todo][:, None]), 1.0).sum(axis=1)
        go = np.abs(psum - target) >= 1e-5
        todo, psum = todo[go], psum[go]
        if len(todo) == 0:
            break
        up = psum > target
        a, b = todo[up], todo[~up]
        hi[a] = mid[a]
        mid[a] = 0.5 * (lo[a] + hi[a])
        lo[b] = mid[b]
        mid[b] = np.where(np.isinf(hi[b]), mid[b] * 2.0, 0.5 * (lo[b] + hi[b]))
    mean_i = d.sum(axis=1) / k                                      # the package averages over the k distances, the cell's own 0 included
    sigma = np.where(rho > 0, np.maximum(mid, 1e-3 * mean_i), np.maximum(mid, 1e-3 * d.sum() / (n * k)))
    v = np.where(x <= 0, 1.0, np.exp(-np.maximum(x, 0.0) / sigma[:, None]))
    P = sparse.csr_matrix((v.ravel(), (np.repeat(np.arange(n), d.shape[1]), j.ravel())), shape=(n, n))
    P.eliminate_zeros()
    Pt = P.T.tocsr()
    return (P + Pt - P.multiply(Pt)).tocsr()


def cellrank(np, C, w=None):
    """K = C / (q q'), q the density (weighted if w is given): symmetric, so the walk on K_ij w_j is reversible."""
    from scipy import sparse
    q = np.asarray(C.sum(axis=1)).ravel() if w is None else np.asarray(C @ w).ravel()
    Q = sparse.diags(1.0 / q)
    K = (Q @ C @ Q).tocsr()
    return (0.5 * (K + K.T)).tocsr()


def search(E, np, X, w, k):
    return E.exact_knn(E.weighted_pca(X, w, n_comps=MAIN.N_COMPS), min(X.shape[0], FETCH[k]))


def absorb(E, S, w, eo, n_ends):
    return E.solve_absorbing_rev(S, w, eo, n_ends, tol=MAIN.TOL)


def answers(E, np, D, keep, w_all, keep_u, k):
    X, end_of, n_ends = D['X'], D['end_of'], D['n_ends']

    def kept(m):
        pos = np.flatnonzero(m)
        inv = np.full(m.shape[0], -1, dtype=np.int64)
        inv[pos] = np.arange(len(pos))
        assert (inv[D['scored']] >= 0).all()
        return pos, inv[D['scored']]
    out = {}
    p, s = kept(keep_u)
    one = np.ones(len(p))
    out['H_twin'] = absorb(E, cellrank(np, connectivities(np, E, *search(E, np, X[p], one, k), k)), one, end_of[p], n_ends)[s]
    p, s = kept(keep)
    eo, w, one = end_of[p], w_all[p], np.ones(len(p))
    C = connectivities(np, E, *search(E, np, X[p], one, k), k)
    K = cellrank(np, C)
    out['H_none'] = absorb(E, K, one, eo, n_ends)[s]
    out['H_W'] = absorb(E, K, w, eo, n_ends)[s]
    out['H_DW'] = absorb(E, cellrank(np, C, w), w, eo, n_ends)[s]
    out['H_PW'] = absorb(E, cellrank(np, connectivities(np, E, *search(E, np, X[p], w, k), k)), w, eo, n_ends)[s]
    return out


def single_masks(np, D, r):
    """main_study.run_draw's design and twin, from the same generator."""
    n = D['X'].shape[0]
    sc = np.zeros(n, dtype=bool)
    sc[D['scored']] = True
    rng = np.random.default_rng(r['seed'])
    idx = np.flatnonzero((D['end_of'] == r['pop']) & ~sc)
    chosen = rng.choice(idx, size=max(2, int(round(float(r['f']) * len(idx)))), replace=False)
    keep = np.ones(n, dtype=bool)
    keep[idx] = False
    keep[chosen] = True
    w = np.ones(n)
    w[chosen] = len(idx) / float(len(chosen))
    drop = rng.choice(np.flatnonzero(~sc), size=int(n - keep.sum()), replace=False)
    keep_u = np.ones(n, dtype=bool)
    keep_u[drop] = False
    return keep, w, keep_u


def save(np, dest, arrays, meta):
    dest.parent.mkdir(parents=True, exist_ok=True)

    def _w(p):
        with open(p, 'wb') as fh:
            np.savez(fh, meta=json.dumps(meta), **arrays)
    MAIN.write_atomic(dest, _w)


def cmd_full(a):
    np, E, out, rec = MAIN.prepare_run(a)
    dest = out / ('k%d' % a.k) / 'full' / (a.cohort + '.npz')
    if dest.exists():
        return
    D = MAIN.load_mat(np, a.data_dir, a.cohort)
    one = np.ones(D['X'].shape[0])
    t = time.time()
    H = absorb(E, cellrank(np, connectivities(np, E, *search(E, np, D['X'], one, a.k), a.k)), one, D['end_of'], D['n_ends'])[D['scored']]
    save(np, dest, dict(H_full=H), dict(cohort=a.cohort, k=a.k, n_nan=int(np.isnan(H).any(axis=1).sum()), seconds=round(time.time() - t, 2)))
    print(a.cohort, 'full', round(time.time() - t, 1), flush=True)


def rows(a):
    if a.kind == 'sort':
        return SORTS.read_tasks(a.tasks)
    f = [float(x) for x in a.fractions.split(',')]
    return [r for r in MAIN.read_tasks(a.tasks) if r['f'] in f]


def cmd_run(a):
    """Part I of N: draws in the order of the task list, dealt in turn, so that every part sees every cohort's size."""
    np, E, out, rec = MAIN.prepare_run(a)
    todo = sorted(rows(a), key=lambda r: (r['n_cells'], r['cohort'], r['task']))[a.part - 1::a.parts]
    have = {}
    for r in todo:
        c = r['cohort']
        dest = out / ('k%d' % a.k) / a.kind / c / (r['task'] + '.npz')
        if dest.exists():
            continue
        if os.path.exists(os.environ.get('FW_PAUSE', '/nonexistent')):
            print('PAUSE before', r['task'])
            return
        if c not in have:
            have.clear()
            have[c] = MAIN.load_mat(np, a.data_dir, c)
        D = have[c]
        t = time.time()
        if a.kind == 'sort':
            keep, w, keep_u, _ = SORTS.masks(np, D, np.load(Path(a.gates) / (c + '.npz'), allow_pickle=False)['gate'], r)
        else:
            keep, w, keep_u = single_masks(np, D, r)
        res = answers(E, np, D, keep, w, keep_u, a.k)
        save(np, dest, {h: v.astype(np.float32) for h, v in res.items()},
             dict(task=r['task'], cohort=c, k=a.k, kind=a.kind, n_kept=int(keep.sum()), n_nan={h: int(np.isnan(v).any(axis=1).sum()) for h, v in res.items()}, seconds=round(time.time() - t, 2)))
        print(r['task'], round(time.time() - t, 1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', type=Path, default=Path(os.environ.get('FW_ENGINE', HERE / 'engine.py')))
    sp = ap.add_subparsers(dest='cmd', required=True)
    for c in ('full', 'run'):
        p = sp.add_parser(c)
        p.add_argument('--k', type=int, choices=(15, 60), required=True)
        p.add_argument('--data-dir', type=Path, required=True)
        p.add_argument('--out', type=Path, required=True)
        if c == 'full':
            p.add_argument('--cohort', required=True)
        else:
            p.add_argument('--kind', choices=('one', 'sort'), required=True)
            p.add_argument('--tasks', type=Path, required=True)
            p.add_argument('--fractions', default='0.2')
            p.add_argument('--part', type=int, required=True)
            p.add_argument('--parts', type=int, required=True)
            p.add_argument('--gates')
    a = ap.parse_args()
    {'full': cmd_full, 'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
