"""Whole sorts with weights from the shares of an unsorted sample, and with weights from wrong labels."""
import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study as MAIN  # noqa: E402
import whole_sorts as SORTS  # noqa: E402

REF = (500, 2000, 10000)
LAB = (0.02, 0.05, 0.10)
CAP = 512


def share_weights(np, kept_counts, reference_counts):
    """Share in the unsorted sample over share in the sorted one, for each population."""
    return (reference_counts / reference_counts.sum()) / (kept_counts / kept_counts.sum())


def weighted_answer(E, np, X, w, eo, n_ends, k_list, k_fetch):
    n = X.shape[0]
    deep = int(min(n, max(k_fetch, min(CAP, int(np.ceil((k_list - 1) / w.min())) + 2))))
    d, i = E.exact_knn(E.weighted_pca(X, w, n_comps=MAIN.N_COMPS), deep)
    S = E.build_symmetric_kernel(d, i, w, 'hard_cut', k=k_list)
    reach = w[i].sum(1) - w                                     # weight of all neighbours that were looked up, without the cell itself
    H = E.solve_absorbing_rev(S, w, eo, n_ends, tol=MAIN.TOL)
    return H, dict(depth=deep, short=round(float((reach < k_list - 1 - 1e-9).mean()), 5), links=round(S.nnz / n, 1))


def nearest_other(np, co, g):
    """For every cell of a thinned population: the other thinned population with the nearest centroid."""
    ids = np.unique(g[g >= 0])
    cen = np.stack([co[g == k].mean(0) for k in ids])
    at = np.flatnonzero(g >= 0)
    d = ((co[at][:, None, :] - cen[None]) ** 2).sum(2)
    d[np.arange(len(at)), np.searchsorted(ids, g[at])] = np.inf
    return at, ids[d.argmin(1)]


def group(cohort):
    """F, lineage-tracing datasets; A, atlas datasets; new, all others."""
    from main_study_analysis import FAMILIES
    return next((g for g, names in FAMILIES.items() if cohort in names), 'new')


def answers(E, np, POOL, D, gate, keep, w_all, name, master, k, family, check):
    k_fetch = POOL.K_FETCH
    p = np.flatnonzero(keep)
    inv = np.full(len(keep), -1, dtype=np.int64)
    inv[p] = np.arange(len(p))
    s, X, eo, g, w = inv[D['scored']], D['X'][p], D['end_of'][p], gate[p], w_all[p]
    assert (s >= 0).all()
    ids = np.unique(gate)                                       # -1 stands for the cells that were never thinned
    pos = np.searchsorted(ids, g)
    full = np.bincount(np.searchsorted(ids, gate), minlength=len(ids)).astype(float)
    kept = np.bincount(pos, minlength=len(ids)).astype(float)
    rng = np.random.default_rng(SORTS.seed('shares_labels|reference|%s|%s' % (name, master)))
    W, note = {'share': share_weights(np, kept, full)[pos]}, {}
    for m in REF:
        c = rng.multinomial(m, full / full.sum()) + 0.5
        W['ref%d' % m] = share_weights(np, kept, c)[pos]
    e = W['share']
    assert abs(np.average(e) - 1.0) < 1e-9 and np.allclose(e / e.min(), w, rtol=1e-9)
    if family == 'new':
        W['most'] = e / e.max()
    out, sec = {}, {}
    if check:
        t = time.time()
        d, i = POOL.embed_search(E, np, X, w)
        out['H_PLW'] = POOL.solve(E, np, d, i, w, w, eo, D['n_ends'], True)[s]
        sec['PLW'] = round(time.time() - t, 2)
    co = E.weighted_pca(X, np.ones(len(p)), n_comps=MAIN.N_COMPS).astype(np.float64)
    at, other = nearest_other(np, co, g)
    by = {int(j): float(w[g == j][0]) for j in ids if j >= 0}
    order = np.random.default_rng(SORTS.seed('shares_labels|labels|%s|%s' % (name, master))).permutation(len(at))
    for x in LAB:
        v, hit = w.copy(), order[:int(round(x * len(at)))]
        v[at[hit]] = [by[int(j)] for j in other[hit]]
        W['lab%02d' % round(100 * x)] = v
    for a, v in W.items():
        t = time.time()
        H, note[a] = weighted_answer(E, np, X, v, eo, D['n_ends'], k, k_fetch)
        out['H_' + a] = H[s]
        sec[a] = round(time.time() - t, 2)
        if a.startswith('ref'):                                 # how far the estimated weights are off, after a common factor is removed
            r = np.log(v / e)
            note[a]['rms_log_error'] = round(float(np.sqrt(np.average((r - r.mean()) ** 2))), 4)
    return out, dict(seconds_by_arm=sec, arms=note, n_populations=int(len(ids)) - 1)


def cmd_run(a):
    np, E, out, rec = MAIN.prepare_run(a)
    POOL = importlib.import_module({15: 'progenitors_base', 60: 'progenitors_60'}[a.k])
    master = json.loads(a.master_file.read_text())['seed']
    tasks = {r['task']: r for r in SORTS.read_tasks(a.tasks)}
    line = next(x for x in open(a.shards).read().splitlines()[1:] if x.split('\t', 1)[0] == str(a.index))
    have = {}
    for name in line.split('\t')[2].split(','):
        r = tasks[name]
        c = r['cohort']
        dest = out / ('k%d' % a.k) / c / (name + '.npz')
        if dest.exists():
            continue
        if Path(a.pause).exists():
            print('PAUSE before', name)
            return
        if c not in have:
            have.clear()
            have[c] = (MAIN.load_mat(np, a.data_dir, c), np.load(Path(a.gates) / (c + '.npz'), allow_pickle=False)['gate'].astype(np.int64))
        D, gate = have[c]
        t = time.time()
        keep, w, _, _ = SORTS.masks(np, D, gate, r)
        res, more = answers(E, np, POOL, D, gate, keep, w, name, master, a.k, group(c), r['draw'] == 0)
        meta = dict(task=name, cohort=c, design=r['design'], draw=r['draw'], k=a.k, n_kept=int(keep.sum()), n_nan={h: int(np.isnan(v).any(axis=1).sum()) for h, v in res.items()}, seconds=round(time.time() - t, 2), **more)
        dest.parent.mkdir(parents=True, exist_ok=True)

        def _w(p, res=res, meta=meta):
            with open(p, 'wb') as fh:
                np.savez(fh, meta=json.dumps(meta), **{h: v.astype(np.float32) for h, v in res.items()})
        MAIN.write_atomic(dest, _w)
        print(name, meta['seconds'], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', type=Path, default=Path(os.environ.get('FW_ENGINE', HERE / 'engine.py')))
    ap.add_argument('--pause', type=Path, default=Path(os.environ.get('FW_PAUSE', HERE / 'PAUSE')))
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('run')
    r.add_argument('--k', type=int, choices=(15, 60), required=True)
    for x in ('tasks', 'shards', 'data-dir', 'gates', 'master-file', 'out'):
        r.add_argument('--' + x, type=Path, required=True)
    r.add_argument('--index', type=int, required=True)
    cmd_run(ap.parse_args())


if __name__ == '__main__':
    main()
