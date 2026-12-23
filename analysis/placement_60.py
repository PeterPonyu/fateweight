"""Placement of the weights with 60-cell lists."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import corrections as CORR
import main_study_60 as MAIN  # noqa: E402  (the main study with 60-cell lists: main_study.py with K = 60)

SUBSETS = ('none', 'P', 'L', 'W', 'PL', 'PW', 'LW', 'PLW')


def arms_on_draw(E, np, D, cohort, pop, f, draw, seed):
    X, end_of, scored, n_ends = D['X'], D['end_of'], D['scored'], D['n_ends']
    n = X.shape[0]
    keep, _, n_orig, n_keep = CORR.thin_masks(np, D, pop, f, seed)
    w_exact = n_orig / float(n_keep)
    pos = np.flatnonzero(keep)
    inv = np.full(n, -1, dtype=np.int64)
    inv[pos] = np.arange(len(pos), dtype=np.int64)
    sc = inv[scored]
    if np.any(sc < 0):
        raise RuntimeError('a scored cell was dropped')
    eo = end_of[pos]
    w = np.ones(len(pos), dtype=np.float64)
    w[eo == pop] = w_exact
    one = np.ones(len(pos), dtype=np.float64)
    # the main study's GA-w fetch: enough candidates for a weight-cut list (20 here, since the smallest weight is 1)
    k_fetch = min(len(pos), max(20, int(math.ceil((MAIN.K - 1) / max(float(w.min()), 1e-9))) + 5))
    out, sec = {}, {}
    for emb in ('', 'P'):
        t = time.time()
        coords = E.weighted_pca(X[pos], w if emb else one, n_comps=MAIN.N_COMPS)
        d, i = E.exact_knn(coords, k_fetch)
        sec['embed_search' + (emb or '0')] = time.time() - t
        for lists in ('', 'L'):
            S = E.build_symmetric_kernel(d, i, w if lists else one, 'hard_cut' if lists else 'binary', k=MAIN.K)
            for walk in ('', 'W'):
                name = (emb + lists + walk) or 'none'
                t = time.time()
                out['H_' + name] = E.solve_absorbing_rev(S, w if walk else one, eo, n_ends, tol=MAIN.TOL)[sc]
                sec[name] = time.time() - t
    meta = dict(task=MAIN.task_id(cohort, pop, f, draw), cohort=cohort, pop=int(pop), f=float(f), draw=int(draw),
                seed=str(seed), n_orig=n_orig, n_keep=n_keep, w_exact=w_exact, n_kept=int(len(pos)),
                k_fetch=int(k_fetch), n_nan={k: int(np.isnan(v).any(axis=1).sum()) for k, v in out.items()},
                seconds={k: round(v, 3) for k, v in sec.items()})
    return out, meta


def cmd_run(a):
    np, E, out, rec = MAIN.prepare_run(a)
    tasks = {r['task']: r for r in MAIN.read_tasks(a.tasks)}
    if a.index is not None:
        with open(a.shard) as fh:
            fh.readline()
            line = next(ln for ln in fh if ln.split('\t', 1)[0] == str(a.index))
        names = line.rstrip('\n').split('\t')[2].split(',')
    else:
        names = [ln.strip() for ln in open(a.shard) if ln.strip()]
    loaded = {}
    for name in names:
        r = tasks[name]
        dest = out / 'placement' / r['cohort'] / ('%s.npz' % name)
        if dest.exists():
            continue
        if Path(a.pause).exists():
            print('PAUSE present; stopping before', name)
            break
        dest.parent.mkdir(parents=True, exist_ok=True)
        if r['cohort'] not in loaded:
            loaded.clear()
            loaded[r['cohort']] = MAIN.load_mat(np, a.data_dir, r['cohort'])
        t = time.time()
        arrs, meta = arms_on_draw(E, np, loaded[r['cohort']], r['cohort'], r['pop'], r['f'], r['draw'], r['seed'])
        meta['seconds_total'] = round(time.time() - t, 3)
        meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

        def _w(p, arrs=arrs, meta=meta):
            with open(p, 'wb') as fh:
                np.savez(fh, meta=json.dumps(meta), **arrs)
        MAIN.write_atomic(dest, _w)
        print(json.dumps(dict(task=name, s=meta['seconds_total'], nan=meta['n_nan'])), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', type=Path, default=Path(os.environ.get('FW_DATA', HERE / 'data')))
    ap.add_argument('--engine', type=Path, default=Path(os.environ.get('FW_ENGINE', HERE / 'engine.py')))
    ap.add_argument('--out', type=Path, default=Path(os.environ.get('FW_OUT', HERE / 'out')))
    ap.add_argument('--pause', type=Path, default=Path(os.environ.get('FW_PAUSE', HERE / 'PAUSE')))
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--shard', type=Path, required=True)
    p.add_argument('--index', type=int, default=None)
    a = ap.parse_args()
    cmd_run(a)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
