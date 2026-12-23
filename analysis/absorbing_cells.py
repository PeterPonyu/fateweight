"""Only 30 cells, or a tenth, of a terminal population absorb the walk; one population thinned and whole sorts."""
import argparse
import importlib
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cellrank_kernel as KERNEL  # noqa: E402
import main_study as MAIN  # noqa: E402
import whole_sorts as SORTS  # noqa: E402

RULES = ('m30', 's10')


def absorbing(np, coords, end_of, n_ends, rule, w=None):
    eo = np.full(len(end_of), -1, dtype=np.int16)
    for e in range(n_ends):
        idx = np.flatnonzero(end_of == e)
        if not len(idx):
            continue
        m = 30 if rule == 'm30' else -(-len(idx) // 10)
        if w is not None:
            m = max(1, int(round(m * len(idx) / float(w[idx].sum()))))
        m = min(len(idx), m)
        P = np.asarray(coords[idx], dtype=np.float64)
        eo[idx[np.argsort(((P - P.mean(axis=0)) ** 2).sum(axis=1), kind='stable')[:m]]] = e
    return eo


def embed(E, POOL, X, w):
    c = E.weighted_pca(X, w, n_comps=MAIN.N_COMPS)
    return (c,) + tuple(E.exact_knn(c, min(X.shape[0], POOL.K_FETCH)))


def answers(E, np, POOL, D, keep, w_all, keep_u, check):
    X, end_of, ne = D['X'], D['end_of'], D['n_ends']

    def kept(m):
        pos = np.flatnonzero(m)
        inv = np.full(m.shape[0], -1, dtype=np.int64)
        inv[pos] = np.arange(len(pos))
        assert (inv[D['scored']] >= 0).all()
        return pos, inv[D['scored']]
    out = {}
    p, s = kept(keep_u)
    one = np.ones(len(p))
    c, d, i = embed(E, POOL, X[p], one)
    for r in RULES:
        out['H_%s_twin' % r] = POOL.solve(E, np, d, i, one, one, absorbing(np, c, end_of[p], ne, r), ne, False)[s]
    p, s = kept(keep)
    lab, w, one = end_of[p], w_all[p], np.ones(len(p))
    c, d, i = embed(E, POOL, X[p], one)
    for r in RULES:
        out['H_%s_none' % r] = POOL.solve(E, np, d, i, one, one, absorbing(np, c, lab, ne, r), ne, False)[s]
    if check:
        out['H_all_none'] = POOL.solve(E, np, d, i, one, one, lab, ne, False)[s]
    c, d, i = embed(E, POOL, X[p], w)
    for r in RULES:
        eo = absorbing(np, c, lab, ne, r)
        out['H_%s_w' % r] = POOL.solve(E, np, d, i, w, w, eo, ne, True)[s]
        if r == 'm30':
            out['H_m30_scaled'] = POOL.solve(E, np, d, i, w, w, absorbing(np, c, lab, ne, r, w), ne, True)[s]
    return out


def module(k):
    return importlib.import_module({15: 'progenitors_base', 60: 'progenitors_60'}[k])


def cmd_full(a):
    np, E, out, rec = MAIN.prepare_run(a)
    dest = out / ('k%d' % a.k) / 'full' / (a.cohort + '.npz')
    if dest.exists():
        return
    POOL, D, t = module(a.k), MAIN.load_mat(np, a.data_dir, a.cohort), time.time()
    one = np.ones(D['X'].shape[0])
    c, d, i = embed(E, POOL, D['X'], one)
    H = {'H_' + r: POOL.solve(E, np, d, i, one, one, absorbing(np, c, D['end_of'], D['n_ends'], r), D['n_ends'], False)[D['scored']] for r in RULES}
    KERNEL.save(np, dest, H, dict(cohort=a.cohort, k=a.k, n_nan={h: int(np.isnan(v).any(axis=1).sum()) for h, v in H.items()}, seconds=round(time.time() - t, 2)))
    print(a.cohort, 'full', round(time.time() - t, 1), flush=True)


def cmd_run(a):
    """Part I of N, dealt in turn over the draws sorted from the largest sample to the smallest."""
    np, E, out, rec = MAIN.prepare_run(a)
    POOL = module(a.k)
    codes = a.codes.split(',') if a.codes else None
    todo = sorted((r for r in KERNEL.rows(a) if not codes or r['cohort'] in codes), key=lambda r: (-r['n_cells'], r['cohort'], r['task']))[a.part - 1::a.parts]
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
        D, t = have[c], time.time()
        if a.kind == 'sort':
            keep, w, keep_u, _ = SORTS.masks(np, D, np.load(Path(a.gates) / (c + '.npz'), allow_pickle=False)['gate'], r)
        else:
            keep, w, keep_u = KERNEL.single_masks(np, D, r)
        res = answers(E, np, POOL, D, keep, w, keep_u, r['draw'] == 0)
        KERNEL.save(np, dest, {h: v.astype(np.float32) for h, v in res.items()},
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
            p.add_argument('--codes')
            p.add_argument('--part', type=int, required=True)
            p.add_argument('--parts', type=int, required=True)
            p.add_argument('--gates')
    a = ap.parse_args()
    {'full': cmd_full, 'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
