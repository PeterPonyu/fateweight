"""Thinned populations and whole sorts on the organogenesis atlas at full size, with the approximate and the exact search."""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cellrank_kernel as KERNEL  # noqa: E402
import main_study as MAIN  # noqa: E402
import whole_sorts as SORTS  # noqa: E402

CODE, F, POPS, DRAWS, DESIGNS, DEPTH = 'organogenesis', 0.2, 12, 4, 8, {15: 20, 60: 64}
THREADS = int(os.environ.get('OMP_NUM_THREADS', '8'))


def tools(a):
    import gpu_solver as G
    import torch
    torch.set_num_threads(THREADS)
    return MAIN.load_engine(a.engine), G


def load(path):
    from scipy import sparse
    z = np.load(path, allow_pickle=False)
    X = sparse.csr_matrix((z['X_data'], z['X_indices'].astype(np.int32), z['X_indptr']), shape=tuple(int(v) for v in z['X_shape']))
    return dict(X=X, end_of=z['end_of'].astype(np.int64), scored=z['scored'].astype(np.int64), n_ends=int(z['n_ends'][0]))


def approximate(coords, k, name, notes):
    """pynndescent with Scanpy's settings; rows with a gap are completed exactly; distances again in double precision (as approximate_search.Search)."""
    from pynndescent import NNDescent
    n, t = coords.shape[0], time.time()
    c = np.asarray(coords, dtype=np.float32, order='C')
    i = NNDescent(c, n_neighbors=k, metric='euclidean', n_trees=min(64, 5 + int(round(n ** 0.5 / 20.0))), n_iters=max(5, int(round(np.log2(n)))),
                  random_state=np.random.RandomState(SORTS.seed('organogenesis|search|' + name) % 2 ** 32), n_jobs=THREADS, low_memory=True).neighbor_graph[0].astype(np.int32)
    notes.append(dict(step='search', k=k, seconds=round(time.time() - t, 1)))
    gap = np.flatnonzero((i < 0).any(axis=1))
    for r in gap:
        v = c.astype(np.float64) - c[r].astype(np.float64)
        i[r] = np.argsort((v * v).sum(axis=1), kind='stable')[:k]
    notes[-1]['gaps'] = int(len(gap))
    d = np.empty(i.shape, dtype=np.float64)
    for s in range(0, n, 8192):
        v = c[i[s:s + 8192]].astype(np.float64) - c[s:s + 8192, None, :]
        d[s:s + 8192] = np.sqrt((v * v).sum(axis=2))
    o = np.argsort(d, axis=1, kind='stable')
    return np.take_along_axis(d, o, axis=1), np.take_along_axis(i, o, axis=1)


def recall(x, i, k):
    """Share of the k - 1 exact neighbours a list can use that the approximate search found."""
    a, b = np.sort(x[:, :k], axis=1).astype(np.int64), np.sort(i[:, :k], axis=1).astype(np.int64)
    n = len(a)
    hit = np.isin(a + np.arange(n)[:, None] * n, b + np.arange(n)[:, None] * n, assume_unique=True).sum()
    return float((hit - n) / (n * (k - 1.0)))


def walk(E, G, d, i, k, w_lists, w_walk, eo, n_ends, cut, notes):
    t = time.time()
    S = E.build_symmetric_kernel(d, i, w_lists, 'hard_cut' if cut else 'binary', k=k)
    M, B, trans = G.absorb_system(S, w_walk, eo, n_ends)
    t1 = time.time()
    X, info = G.pcg_gpu(M, B, tol=1e-12, device='cpu')
    H = G.absorb_from_solution(X, trans, eo, n_ends)
    notes.append(dict(step='walk', k=k, seconds_system=round(t1 - t, 1), seconds_solve=round(time.time() - t1, 1), iterations=info['iterations'],
                      rel_residual=info['rel_residual'], nnz=int(M.nnz)))
    return H


def solve_part(a, D, rows, w, part, name, check):
    """The arms of one embedding: twin -> H_twin; kept -> H_none, H_LW; weighted -> H_PLW; at both list lengths; exact lists too if `check`."""
    E, G = tools(a)
    pos = np.flatnonzero(rows)
    inv = np.full(rows.shape[0], -1, dtype=np.int64)
    inv[pos] = np.arange(len(pos))
    s, eo, w = inv[D['scored']], D['end_of'][pos], w[pos]
    assert (s >= 0).all()
    one, out, notes, t = np.ones(len(pos)), {}, [], time.time()
    X = D.pop('X')
    X = X if len(pos) == X.shape[0] else X[pos]
    P = G.weighted_pca_gpu(X, w if part == 'weighted' else one, n_comps=MAIN.N_COMPS, device='cpu')
    del X
    notes.append(dict(step='components', seconds=round(time.time() - t, 1)))
    arms = dict(twin=[('H_twin', one, False)], kept=[('H_none', one, False), ('H_LW', w, True)], weighted=[('H_PLW', w, True)])[part]
    near = {}
    for k, depth in DEPTH.items():
        near[k] = approximate(P, depth, '%s|%s|k%d' % (name, part, k), notes)
        for h, v, cut in arms:
            out['%s_k%d' % (h, k)] = walk(E, G, *near[k], k, v, v, eo, D['n_ends'], cut, notes)[s]
        if not check:
            near.pop(k)
    if check:
        t = time.time()
        dx, ix, st = G.exact_knn_gpu(P, max(DEPTH.values()), device='cpu', qblock=2048, return_stats=True)
        notes.append(dict(step='exact search', seconds=round(time.time() - t, 1), rows_in_double_precision=st['fallback_rows']))
        for k, depth in DEPTH.items():
            notes.append(dict(step='recall', k=k, recall=round(recall(ix, near[k][1], k), 6)))
            h, v, cut = arms[0]
            out['%s_exact_k%d' % (h, k)] = walk(E, G, dx[:, :depth], ix[:, :depth].astype(np.int32), k, v, v, eo, D['n_ends'], cut, notes)[s]
    return out, notes


def save(dest, out, notes, **meta):
    KERNEL.save(np, dest, {k: v.astype(np.float32) for k, v in out.items()},
             dict(meta, notes=notes, threads=THREADS, peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1),
                  n_nan={k: int(np.isnan(v).any(axis=1).sum()) for k, v in out.items()}))


def cmd_prep(a):
    from sklearn.cluster import KMeans
    _, G = tools(a)
    D = load(a.data)
    n = D['X'].shape[0]
    sc = np.zeros(n, dtype=bool)
    sc[D['scored']] = True
    gate = np.full(n, -1, dtype=np.int16)
    for e in range(D['n_ends']):
        idx = np.flatnonzero((D['end_of'] == e) & ~sc)
        if len(idx) >= MAIN.MIN_CELLS:
            gate[idx] = e
    tr = np.flatnonzero((D['end_of'] < 0) & ~sc)
    P = G.weighted_pca_gpu(D['X'], np.ones(n), n_comps=MAIN.N_COMPS, device='cpu')
    lab = KMeans(SORTS.PROG, n_init=10, random_state=0).fit(P[tr]).labels_
    for g, k in enumerate(np.argsort(-np.bincount(lab, minlength=SORTS.PROG))):
        gate[tr[lab == k]] = 100 + g
    ids, cnt = np.unique(gate[gate >= 0], return_counts=True)
    np.savez(a.gates, gate=gate, ids=ids, counts=cnt, n_cells=n)
    print(n, dict(zip(ids.tolist(), cnt.tolist())))


def cmd_plan(a):
    m = json.loads(a.master_file.read_text())['seed']
    z = np.load(a.gates, allow_pickle=False)
    ids, cnt, n = z['ids'].tolist(), z['counts'].tolist(), int(z['n_cells'])
    a.out.mkdir(parents=True, exist_ok=True)
    big = sorted((i for i in ids if i < 100), key=lambda i: -cnt[ids.index(i)])[:POPS]
    with open(a.out / 'organogenesis_one.tsv', 'w') as fh:
        fh.write('task\tcohort\tpop\tf\tdraw\tn_cells\tn_pop\tseed\n')
        for p in big:
            for d in range(DRAWS):
                fh.write('%s_p%d_d%02d\t%s\t%d\t%g\t%d\t%d\t%d\t%d\n' % (CODE, p, d, CODE, p, F, d, n, cnt[ids.index(p)], SORTS.seed('organogenesis|one|%d|%d|%s' % (p, d, m))))
    with open(a.out / 'organogenesis_sort.tsv', 'w') as fh:
        fh.write('task\tcohort\tdesign\tdraw\tn_cells\tn_kept\tkeep\tseed\n')
        for g in range(DESIGNS):
            r = np.exp(np.random.default_rng(SORTS.seed('organogenesis|rates|%d|%s' % (g, m))).uniform(np.log(SORTS.LOW), 0.0, size=len(ids)))
            keep = [min(c, max(SORTS.MIN_KEEP, int(round(x * c)))) for x, c in zip(r / r.max(), cnt)]
            for d in range(DRAWS):
                fh.write('%s_g%d_d%02d\t%s\t%d\t%d\t%d\t%d\t%s\t%d\n' % (CODE, g, d, CODE, g, d, n, n - sum(cnt) + sum(keep), ','.join('%d:%d' % v for v in zip(ids, keep)),
                                                                        SORTS.seed('organogenesis|draw|%d|%d|%s' % (g, d, m))))
    print('one: %d draws of %d populations; sort: %d draws of %d designs' % (POPS * DRAWS, POPS, DESIGNS * DRAWS, DESIGNS))


def cmd_full(a):
    dest = a.out / 'full.npz'
    if dest.exists():
        return
    D, t = load(a.data), time.time()
    n = D['X'].shape[0]
    out, notes = solve_part(a, D, np.ones(n, dtype=bool), np.ones(n), 'twin', 'full', True)
    save(dest, {k.replace('H_twin', 'H_full'): v for k, v in out.items()}, notes, task='full', n_kept=n, seconds=round(time.time() - t, 1))


def cmd_run(a):
    dest = a.out / a.kind / a.part / (a.task + '.npz')
    if dest.exists():
        return
    r = [r for r in (SORTS if a.kind == 'sort' else MAIN).read_tasks(a.tasks) if r['task'] == a.task]
    assert len(r) == 1
    r, D, t = r[0], load(a.data), time.time()
    if a.kind == 'sort':
        keep, w, keep_u, _ = SORTS.masks(np, D, np.load(a.gates, allow_pickle=False)['gate'], r)
    else:
        keep, w, keep_u = KERNEL.single_masks(np, D, r)
    rows = keep_u if a.part == 'twin' else keep
    out, notes = solve_part(a, D, rows, np.ones(len(rows)) if a.part == 'twin' else w, a.part, a.task, int(r['draw']) == 0 and a.part != 'twin')
    save(dest, out, notes, task=a.task, part=a.part, kind=a.kind, n_kept=int(rows.sum()), seconds=round(time.time() - t, 1))
    print(a.task, a.part, round(time.time() - t, 1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', type=Path, default=Path(os.environ.get('FW_ENGINE', HERE / 'engine.py')))
    sp = ap.add_subparsers(dest='cmd', required=True)
    need = dict(prep=('data', 'gates'), plan=('gates', 'master-file', 'out'), full=('data', 'out'), run=('data', 'gates', 'tasks', 'out'))
    for c, xs in need.items():
        p = sp.add_parser(c)
        for x in xs:
            p.add_argument('--' + x, type=Path, required=True)
        if c == 'run':
            p.add_argument('--kind', choices=('one', 'sort'), required=True)
            p.add_argument('--part', choices=('twin', 'kept', 'weighted'), required=True)
            p.add_argument('--task', required=True)
    a = ap.parse_args()
    os.umask(0o077)
    dict(prep=cmd_prep, plan=cmd_plan, full=cmd_full, run=cmd_run)[a.cmd](a)


if __name__ == '__main__':
    main()
