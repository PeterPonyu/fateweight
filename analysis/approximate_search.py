"""Neighbours from an approximate search with Scanpy's settings, in the full data and in every sample."""
import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cellrank_kernel as KERNEL  # noqa: E402
import main_study as MAIN  # noqa: E402
import whole_sorts as SORTS  # noqa: E402


class Search:
    """Called like the engine's exact_knn(coords, k): distances and indices, nearest first, the cell itself included."""

    def __init__(self, np, exact, master):
        self.np, self.exact, self.master = np, exact, master
        self.start('', False)

    def start(self, name, compare):
        self.name, self.compare, self.notes = name, compare, []

    def __call__(self, coords, k):
        from pynndescent import NNDescent
        np, n = self.np, coords.shape[0]
        k = min(n, int(k))
        c = np.asarray(coords, dtype=np.float32, order='C')
        state = SORTS.seed('approximate_search|%s|%d|%s' % (self.name, len(self.notes), self.master)) % 2 ** 32
        t = time.time()
        i = NNDescent(c, n_neighbors=k, metric='euclidean', n_trees=min(64, 5 + int(round(n ** 0.5 / 20.0))), n_iters=max(5, int(round(np.log2(n)))),
                      random_state=np.random.RandomState(state), n_jobs=1, low_memory=True).neighbor_graph[0].astype(np.int32)
        note = dict(seconds=round(time.time() - t, 2))
        gap = np.flatnonzero((i < 0).any(axis=1))
        if len(gap) or self.compare:
            _, x = self.exact(coords, k)
            i[gap] = x[gap]
            if self.compare:
                m = min(k, self.k_list)                         # the cell itself and the k_list - 1 cells that a list can use
                note['recall'] = round(float(np.mean([len(np.intersect1d(x[r, :m], i[r, :m], assume_unique=True)) - 1 for r in range(n)]) / (m - 1)), 5)
        note['gaps'] = int(len(gap))
        d = np.empty(i.shape, dtype=np.float64)
        for a in range(0, n, 4096):
            v = c[i[a:a + 4096]].astype(np.float64) - c[a:a + 4096, None, :]
            d[a:a + 4096] = np.sqrt((v * v).sum(axis=2))
        o = np.argsort(d, axis=1, kind='stable')
        self.notes.append(note)
        return np.take_along_axis(d, o, axis=1), np.take_along_axis(i, o, axis=1)


def answers(E, np, POOL, D, keep, w_all, keep_u, search, check):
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
    d, i = POOL.embed_search(E, np, X[p], one)
    out['H_twin'] = POOL.solve(E, np, d, i, one, one, end_of[p], ne, False)[s]
    p, s = kept(keep)
    eo, w, one = end_of[p], w_all[p], np.ones(len(p))
    d, i = POOL.embed_search(E, np, X[p], one)
    out['H_none'] = POOL.solve(E, np, d, i, one, one, eo, ne, False)[s]
    out['H_LW'] = POOL.solve(E, np, d, i, w, w, eo, ne, True)[s]
    d, i = POOL.embed_search(E, np, X[p], w)
    out['H_PLW'] = POOL.solve(E, np, d, i, w, w, eo, ne, True)[s]
    if check:
        E.exact_knn = search.exact
        d, i = POOL.embed_search(E, np, X[p], one)
        out['H_exact_none'] = POOL.solve(E, np, d, i, one, one, eo, ne, False)[s]
        d, i = POOL.embed_search(E, np, X[p], w)
        out['H_exact_PLW'] = POOL.solve(E, np, d, i, w, w, eo, ne, True)[s]
        E.exact_knn = search
    return out


def prepare(a):
    np, E, out, rec = MAIN.prepare_run(a)
    POOL = importlib.import_module({15: 'progenitors_base', 60: 'progenitors_60'}[a.k])
    search = Search(np, E.exact_knn, json.loads(a.master_file.read_text())['seed'])
    search.k_list = a.k
    E.exact_knn = search
    return np, E, POOL, search, out, rec


def cmd_full(a):
    np, E, POOL, search, out, rec = prepare(a)
    dest = out / ('k%d' % a.k) / 'full' / (a.cohort + '.npz')
    if dest.exists():
        return
    D, t = MAIN.load_mat(np, a.data_dir, a.cohort), time.time()
    one = np.ones(D['X'].shape[0])
    search.start('full|%s|k%d' % (a.cohort, a.k), True)
    d, i = POOL.embed_search(E, np, D['X'], one)
    H = POOL.solve(E, np, d, i, one, one, D['end_of'], D['n_ends'], False)[D['scored']]
    KERNEL.save(np, dest, dict(H_full=H), dict(cohort=a.cohort, k=a.k, n_nan=int(np.isnan(H).any(axis=1).sum()), search=search.notes, seconds=round(time.time() - t, 2)))
    print(a.cohort, 'full', round(time.time() - t, 1), search.notes, flush=True)


def cmd_run(a):
    """Part I of N, dealt in turn over the draws sorted from the largest sample to the smallest."""
    np, E, POOL, search, out, rec = prepare(a)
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
        search.start('%s|k%d' % (r['task'], a.k), r['draw'] == 0)
        res = answers(E, np, POOL, D, keep, w, keep_u, search, r['draw'] == 0)
        KERNEL.save(np, dest, {h: v.astype(np.float32) for h, v in res.items()},
                 dict(task=r['task'], cohort=c, k=a.k, kind=a.kind, n_kept=int(keep.sum()), search=search.notes,
                      n_nan={h: int(np.isnan(v).any(axis=1).sum()) for h, v in res.items()}, seconds=round(time.time() - t, 2)))
        print(r['task'], round(time.time() - t, 1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', type=Path, default=Path(os.environ.get('FW_ENGINE', HERE / 'engine.py')))
    sp = ap.add_subparsers(dest='cmd', required=True)
    for c in ('full', 'run'):
        p = sp.add_parser(c)
        p.add_argument('--k', type=int, choices=(15, 60), required=True)
        p.add_argument('--data-dir', type=Path, required=True)
        p.add_argument('--master-file', type=Path, required=True)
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
