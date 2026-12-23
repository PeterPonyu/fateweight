"""Thins a progenitor pool, alone or with its terminal population. Shared functions and the development run."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study as MAIN

COHORTS = ('blood_transplanted', 'blood_cytokine_culture', 'blood_lsk_culture', 'reprogramming', 'ventral_midbrain', 'cord_blood')
REGIMES = ('I', 'IT')
FRACTIONS = (0.5, 0.2, 0.05)
DRAWS = 6
QUANTILE = 0.70
H_MIN = 0.5
DEFS = ('q70', 'h50')
K_FETCH = 20
MIN_CELLS, MIN_CELLS_F005 = MAIN.MIN_CELLS, MAIN.MIN_CELLS_F005


def task_id(cohort, end, defn, regime, f, draw):
    return '%s_e%d_%s_%s_f%s_d%02d' % (cohort, end, defn, regime, MAIN.ftag(f), draw)


def unit_seed(cohort, end, defn, regime, f, draw, master):
    msg = 'progenitors_dev|%s|%d|%s|%s|%s|%d|%s' % (cohort, end, defn, regime, MAIN.ftag(f), draw, master)
    return int.from_bytes(hashlib.sha256(msg.encode('ascii')).digest()[:8], 'big')


def sets_path(sets_dir, cohort):
    return Path(sets_dir) / ('%s.npz' % cohort)


def embed_search(E, np, X, w_emb):
    coords = E.weighted_pca(X, w_emb, n_comps=MAIN.N_COMPS)
    return E.exact_knn(coords, min(X.shape[0], K_FETCH))


def solve(E, np, d, i, w_lists, w_walk, eo, n_ends, lists_weighted):
    S = E.build_symmetric_kernel(d, i, w_lists, 'hard_cut' if lists_weighted else 'binary', k=MAIN.K)
    return E.solve_absorbing_rev(S, w_walk, eo, n_ends, tol=MAIN.TOL)


def cmd_prep(a):
    """I_e for every eligible end, from GA on the full snapshot (all rows)."""
    np, E, _, rec = MAIN.prepare_run(argparse.Namespace(engine=a.engine, out=a.sets))
    D = MAIN.load_mat(np, a.data_dir, a.cohort)
    X, end_of, scored, n_ends = D['X'], D['end_of'], D['scored'], D['n_ends']
    n = X.shape[0]
    one = np.ones(n, dtype=np.float64)
    t = time.time()
    d, i = embed_search(E, np, X, one)
    H = solve(E, np, d, i, one, one, end_of, n_ends, False)
    is_sc = np.zeros(n, dtype=bool)
    is_sc[scored] = True
    tr_unsc = np.flatnonzero((end_of < 0) & ~is_sc)
    counts, _ = MAIN.eligible(np, a.data_dir, a.cohort)
    out = dict(ends=np.array(sorted(counts), dtype=np.int32), tr_unsc=tr_unsc.astype(np.int32))
    meta = dict(cohort=a.cohort, n_cells=int(n), n_tr_unsc=int(len(tr_unsc)), quantile=QUANTILE, h_min=H_MIN,
                seconds=round(time.time() - t, 3),
                n_nan_tr_unsc=int(np.isnan(H[tr_unsc]).any(axis=1).sum()), ends={})
    for e in sorted(counts):
        h = H[tr_unsc, e]
        ok = np.isfinite(h)
        thr = float(np.quantile(h[ok], QUANTILE))
        Iq = tr_unsc[ok & (h >= thr)]
        Ih = tr_unsc[ok & (h >= H_MIN)]
        out['Iq70_%d' % e] = np.sort(Iq).astype(np.int32)
        out['Ih50_%d' % e] = np.sort(Ih).astype(np.int32)
        meta['ends'][str(e)] = dict(n_T=int(counts[e]), n_q70=int(len(Iq)), n_h50=int(len(Ih)), q70_threshold=thr)
    dest = sets_path(a.sets, a.cohort)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def _w(p):
        with open(p, 'wb') as fh:
            np.savez(fh, meta=json.dumps(meta), **out)
    MAIN.write_atomic(dest, _w)
    print(json.dumps(meta))


def load_sets(np, sets_dir, cohort):
    with np.load(sets_path(sets_dir, cohort), allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files if k != 'meta'}, json.loads(str(z['meta']))


def cmd_plan(a):
    import numpy as np
    rows = []
    for c in COHORTS:
        sets, meta = load_sets(np, a.sets, c)
        n = meta['n_cells']
        for e in sets['ends'].tolist():
            n_T = meta['ends'][str(e)]['n_T']
            for defn in DEFS:
                n_I = meta['ends'][str(e)]['n_' + defn]
                for regime in REGIMES:
                    for f in FRACTIONS:
                        need = MIN_CELLS_F005 if f == 0.05 else MIN_CELLS
                        if n_I < need or (regime == 'IT' and n_T < need):
                            continue
                        for d in range(DRAWS):
                            rows.append((task_id(c, e, defn, regime, f, d), c, e, defn, regime, MAIN.ftag(f), d, n,
                                         n_I, n_T if regime == 'IT' else 0,
                                         unit_seed(c, e, defn, regime, f, d, a.master)))
    with open(a.out, 'w') as fh:
        fh.write('task\tcohort\tend\tdefn\tregime\tf\tdraw\tn_cells\tn_I\tn_T\tseed\n')
        for r in rows:
            fh.write('\t'.join(str(v) for v in r) + '\n')
    print('planned %d draws in %d units' % (len(rows), len(rows) // DRAWS))


def read_tasks(path):
    rows = []
    with open(path) as fh:
        head = fh.readline().rstrip('\n').split('\t')
        for line in fh:
            v = dict(zip(head, line.rstrip('\n').split('\t')))
            for k in ('end', 'draw', 'n_cells', 'n_I', 'n_T', 'seed'):
                v[k] = int(v[k])
            v['f'] = float(v['f'])
            rows.append(v)
    return rows


def kept_cells(r):
    n_drop = r['n_I'] - max(2, int(round(r['f'] * r['n_I'])))
    if r['regime'] == 'IT':
        n_drop += r['n_T'] - max(2, int(round(r['f'] * r['n_T'])))
    return r['n_cells'] - n_drop


def cmd_pack(a):
    """First-fit decreasing on estimated seconds: (alpha n^beta) per search, times the regime's searches."""
    cost = json.load(open(a.cost))
    rows = read_tasks(a.tasks)

    def est(r):
        searches = 4 if r['regime'] == 'IT' else 3
        return cost['factor'] * searches * cost['alpha'] * float(kept_cells(r)) ** cost['beta']

    rows.sort(key=lambda r: (-est(r), r['task']))
    shards = []
    for r in rows:
        e = est(r)
        for s in shards:
            if s[0] + e <= a.budget_s:
                s[0] += e
                s[1].append(r['task'])
                break
        else:
            shards.append([e, [r['task']]])
    with open(a.out, 'w') as fh:
        fh.write('index\test_s\ttasks\n')
        for k, (e, ts) in enumerate(shards, 1):
            fh.write('%d\t%.0f\t%s\n' % (k, e, ','.join(sorted(ts))))
    print('packed %d draws into %d shards; estimated %.1f core-h; largest shard %.0f s'
          % (len(rows), len(shards), sum(s[0] for s in shards) / 3600.0, max(s[0] for s in shards)))


def cmd_full(a):
    np, E, out, rec = MAIN.prepare_run(a)
    dest = out / 'full' / ('%s.npz' % a.cohort)
    if dest.exists():
        print('exists', dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    D = MAIN.load_mat(np, a.data_dir, a.cohort)
    one = np.ones(D['X'].shape[0], dtype=np.float64)
    t = time.time()
    d, i = embed_search(E, np, D['X'], one)
    H = solve(E, np, d, i, one, one, D['end_of'], D['n_ends'], False)[D['scored']]
    meta = dict(cohort=a.cohort, n_cells=int(D['X'].shape[0]), n_ends=int(D['n_ends']),
                seconds=round(time.time() - t, 3), n_nan=int(np.isnan(H).any(axis=1).sum()))

    def _w(p):
        with open(p, 'wb') as fh:
            np.savez(fh, H_full=H, scored=D['scored'], meta=json.dumps(meta))
    MAIN.write_atomic(dest, _w)
    print(json.dumps(meta))


def draw_masks(np, D, sets, r):
    """The design's keep mask and weights, then the twin's keep mask, from the unit's generator."""
    n = D['X'].shape[0]
    rng = np.random.default_rng(r['seed'])
    keep = np.ones(n, dtype=bool)
    w = np.ones(n, dtype=np.float64)
    groups = [('I', sets['I%s_%d' % (r['defn'], r['end'])])]
    if r['regime'] == 'IT':
        is_sc0 = np.zeros(n, dtype=bool)
        is_sc0[D['scored']] = True
        groups.append(('T', np.flatnonzero((D['end_of'] == r['end']) & ~is_sc0)))
    info = {}
    for name, idx in groups:
        n_orig = int(len(idx))
        n_keep = max(2, int(round(r['f'] * n_orig)))
        chosen = rng.choice(idx, size=n_keep, replace=False)
        keep[idx] = False
        keep[chosen] = True
        w[chosen] = n_orig / float(n_keep)
        info[name] = dict(n_orig=n_orig, n_keep=n_keep, w=n_orig / float(n_keep))
    is_sc = np.zeros(n, dtype=bool)
    is_sc[D['scored']] = True
    n_drop = int(n - keep.sum())
    drop_u = rng.choice(np.flatnonzero(~is_sc), size=n_drop, replace=False)
    keep_u = np.ones(n, dtype=bool)
    keep_u[drop_u] = False
    is_T = np.zeros(n, dtype=bool)
    if r['regime'] == 'IT':
        is_T[groups[1][1]] = True
    return keep, w, keep_u, is_T, info, n_drop


def run_draw(E, np, D, sets, r):
    X, end_of, scored, n_ends = D['X'], D['end_of'], D['scored'], D['n_ends']
    keep, w_all, keep_u, is_T, info, n_drop = draw_masks(np, D, sets, r)
    out, sec = {}, {}

    def kept(mask):
        pos = np.flatnonzero(mask)
        inv = np.full(mask.shape[0], -1, dtype=np.int64)
        inv[pos] = np.arange(len(pos), dtype=np.int64)
        sc = inv[scored]
        if np.any(sc < 0):
            raise RuntimeError('a scored cell was dropped')
        return pos, sc

    pos_u, sc_u = kept(keep_u)
    one_u = np.ones(len(pos_u), dtype=np.float64)
    t = time.time()
    d, i = embed_search(E, np, X[pos_u], one_u)
    out['H_twin'] = solve(E, np, d, i, one_u, one_u, end_of[pos_u], n_ends, False)[sc_u]
    sec['twin'] = time.time() - t

    pos, sc = kept(keep)
    eo = end_of[pos]
    w = w_all[pos]
    one = np.ones(len(pos), dtype=np.float64)
    t = time.time()
    d, i = embed_search(E, np, X[pos], one)
    out['H_none'] = solve(E, np, d, i, one, one, eo, n_ends, False)[sc]
    out['H_W'] = solve(E, np, d, i, one, w, eo, n_ends, False)[sc]
    out['H_LW'] = solve(E, np, d, i, w, w, eo, n_ends, True)[sc]
    sec['unweighted'] = time.time() - t
    t = time.time()
    d, i = embed_search(E, np, X[pos], w)
    out['H_PLW'] = solve(E, np, d, i, w, w, eo, n_ends, True)[sc]
    sec['PLW'] = time.time() - t
    if r['regime'] == 'IT':
        wT = np.where(is_T[pos], w, 1.0)
        t = time.time()
        d, i = embed_search(E, np, X[pos], wT)
        out['H_T'] = solve(E, np, d, i, wT, wT, eo, n_ends, True)[sc]
        sec['T'] = time.time() - t
    meta = dict(task=r['task'], cohort=r['cohort'], end=r['end'], defn=r['defn'], regime=r['regime'], f=r['f'],
                draw=r['draw'],
                seed=str(r['seed']), sets=info, n_drop=n_drop, n_kept=int(len(pos)),
                n_nan={k: int(np.isnan(v).any(axis=1).sum()) for k, v in out.items()},
                seconds={k: round(v, 3) for k, v in sec.items()})
    return out, meta


def cmd_run(a):
    np, E, out, rec = MAIN.prepare_run(a)
    tasks = {r['task']: r for r in read_tasks(a.tasks)}
    if a.index is not None:
        with open(a.shard) as fh:
            fh.readline()
            line = next(ln for ln in fh if ln.split('\t', 1)[0] == str(a.index))
        names = line.rstrip('\n').split('\t')[2].split(',')
    else:
        names = [ln.strip() for ln in open(a.shard) if ln.strip()]
    cache = {}
    for name in names:
        r = tasks[name]
        dest = out / 'draws' / r['cohort'] / ('%s.npz' % name)
        if dest.exists():
            continue
        if os.path.exists(os.environ.get('FW_PAUSE', '/nonexistent')):
            print('PAUSE present; stopping')
            return
        if r['cohort'] not in cache:
            cache.clear()
            cache[r['cohort']] = (MAIN.load_mat(np, a.data_dir, r['cohort']), load_sets(np, a.sets, r['cohort'])[0])
        D, sets = cache[r['cohort']]
        t = time.time()
        res, meta = run_draw(E, np, D, sets, r)
        meta.update(seconds_total=round(time.time() - t, 3))
        dest.parent.mkdir(parents=True, exist_ok=True)

        def _w(p):
            with open(p, 'wb') as fh:
                np.savez(fh, meta=json.dumps(meta), **res)
        MAIN.write_atomic(dest, _w)
        print(json.dumps(dict(task=name, s=meta['seconds_total'], nan=meta['n_nan'])), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('prep', 'full', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--data-dir', default=os.environ.get('FW_DATA'))
        p.add_argument('--engine', default=os.environ.get('FW_ENGINE'))
        if name != 'prep':
            p.add_argument('--out', default=os.environ.get('FW_OUT'))
        if name in ('prep', 'run'):
            p.add_argument('--sets', default=os.environ.get('FW_POOL_SETS'))
        if name in ('prep', 'full'):
            p.add_argument('--cohort', required=True)
        if name == 'run':
            p.add_argument('--tasks', required=True)
            p.add_argument('--shard', required=True)
            p.add_argument('--index', type=int)
    p = sub.add_parser('plan')
    p.add_argument('--master', required=True)
    p.add_argument('--sets', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('pack')
    p.add_argument('--tasks', required=True)
    p.add_argument('--cost', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--budget-s', type=float, default=1800.0)
    a = ap.parse_args()
    dict(prep=cmd_prep, plan=cmd_plan, pack=cmd_pack, full=cmd_full, run=cmd_run)[a.cmd](a)


if __name__ == '__main__':
    main()
