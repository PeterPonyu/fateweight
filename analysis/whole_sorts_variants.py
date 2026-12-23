"""Whole sorts on the same samples: lists of 30 and 120 cells (part K), and six other corrections (part M)."""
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

SMOTE_K = 5


def module(k):
    if k in (15, 60):
        return importlib.import_module({15: 'progenitors_base', 60: 'progenitors_60'}[k])
    m = importlib.import_module('progenitors_60')
    m.K_LIST, m.K_FETCH = k, k + 4
    return m


def cmd_full(a):
    np, E, out, rec = MAIN.prepare_run(a)
    dest = out / ('k%d' % a.k) / 'full' / (a.cohort + '.npz')
    if dest.exists():
        return
    POOL, D, t = module(a.k), MAIN.load_mat(np, a.data_dir, a.cohort), time.time()
    one = np.ones(D['X'].shape[0])
    d, i = POOL.embed_search(E, np, D['X'], one)
    H = POOL.solve(E, np, d, i, one, one, D['end_of'], D['n_ends'], False)[D['scored']]
    meta = dict(cohort=a.cohort, k=a.k, n_cells=len(one), n_nan=int(np.isnan(H).any(axis=1).sum()), seconds=round(time.time() - t, 2))
    dest.parent.mkdir(parents=True, exist_ok=True)

    def _w(p):
        with open(p, 'wb') as fh:
            np.savez(fh, H_full=H, scored=D['scored'], meta=json.dumps(meta))
    MAIN.write_atomic(dest, _w)
    print(json.dumps(meta))


def corrections(E, np, POOL, D, gate, keep, w_all, seed, k_list):
    from scipy import sparse
    n_ends = D['n_ends']
    p = np.flatnonzero(keep)
    inv = np.full(len(keep), -1, dtype=np.int64)
    inv[p] = np.arange(len(p))
    s, X, eo, g, w = inv[D['scored']], D['X'][p], D['end_of'][p], gate[p], w_all[p]
    assert (s >= 0).all()
    out, sec, t0 = {}, {}, time.time()

    def walk(coords, ends):
        d, i = E.exact_knn(coords, min(coords.shape[0], POOL.K_FETCH))
        one = np.ones(coords.shape[0])
        S = E.build_symmetric_kernel(d, i, one, 'binary', k=k_list)
        return S, E.solve_absorbing_rev(S, one, ends, n_ends, tol=MAIN.TOL)
    co = E.weighted_pca(X, np.ones(len(p)), n_comps=MAIN.N_COMPS)
    S, H = walk(co, eo)
    out['H_none'] = H[s]
    sec['none'], t = time.time() - t0, time.time()
    te = eo >= 0
    kept = np.bincount(eo[te], minlength=n_ends).astype(float)
    des = np.bincount(eo[te], weights=w[te], minlength=n_ends)
    kept, des = kept / kept.sum(), des / des.sum()
    tr = (~te) & np.isfinite(H).all(1)
    mass = H[tr].sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        C = H * np.where(mass > 0, des * tr.sum() / mass, 0.0)
        out['H_cmn'] = (C / C.sum(1, keepdims=True))[s]
        B = H * (des / kept) ** 0.5
        out['H_db05'] = (B / B.sum(1, keepdims=True))[s]
    q = np.asarray(S.sum(axis=1)).ravel()
    out['H_dm1'] = E.solve_absorbing_rev(S, 1.0 / np.maximum(q, 1e-300), eo, n_ends, tol=MAIN.TOL)[s]
    sec['dm1'], t = time.time() - t, time.time()
    rng = np.random.default_rng(seed)
    extra = np.floor(w).astype(np.int64) + (rng.random(len(w)) < w - np.floor(w)) - 1
    src = np.repeat(np.arange(len(p)), extra)
    ends = np.concatenate([eo, eo[src]])
    cd = E.weighted_pca(sparse.vstack([X, X[src]], format='csr'), np.ones(len(ends)), n_comps=MAIN.N_COMPS)
    out['H_dup'] = walk(cd, ends)[1][s]
    sec['dup'], t = time.time() - t, time.time()
    syn = np.empty((len(src), co.shape[1]), dtype=np.float64)
    for k in np.unique(g[src]):
        at = np.flatnonzero(g[src] == k)
        mem = np.flatnonzero(g == k)
        loc = np.full(len(p), -1, dtype=np.int64)
        loc[mem] = np.arange(len(mem))
        kk = min(SMOTE_K, len(mem) - 1)
        _, nb = E.exact_knn(co[mem], kk + 1)
        a = loc[src[at]]
        b = nb[a, 1 + rng.integers(0, kk, size=len(at))]
        c0, c1 = co[mem[a]].astype(np.float64), co[mem[b]].astype(np.float64)
        syn[at] = c0 + rng.random(len(at))[:, None] * (c1 - c0)
    out['H_smote'] = walk(np.vstack([co.astype(np.float64), syn]).astype(np.float32), ends)[1][s]
    sec['smote'] = time.time() - t
    return out, dict(n_extra=int(len(src)), seconds_by_arm={k: round(v, 2) for k, v in sec.items()})


def cmd_run(a):
    np, E, out, rec = MAIN.prepare_run(a)
    POOL = module(a.k)
    master = json.loads(a.master_file.read_text())['seed'] if a.part == 'M' else None
    tasks = {r['task']: r for r in SORTS.read_tasks(a.tasks)}
    line = next(x for x in open(a.shards).read().splitlines()[1:] if x.split('\t', 1)[0] == str(a.index))
    have = {}
    for name in line.split('\t')[2].split(','):
        r = tasks[name]
        c = r['cohort']
        dest = out / ('k%d' % a.k) / ('draws' if a.part == 'K' else 'other') / c / (name + '.npz')
        if dest.exists():
            continue
        if Path(a.pause).exists():
            print('PAUSE before', name)
            return
        if c not in have:
            have.clear()
            have[c] = (MAIN.load_mat(np, a.data_dir, c), np.load(Path(a.gates) / (c + '.npz'), allow_pickle=False)['gate'])
        D, gate = have[c]
        t, more = time.time(), {}
        keep, w, keep_u, keep_d = SORTS.masks(np, D, gate, r)
        if a.part == 'K':
            res = SORTS.answers(E, np, POOL, D, keep, w, keep_u, (gate >= 0) & (gate < 100), keep_d)
        else:
            res, more = corrections(E, np, POOL, D, gate, keep, w, SORTS.seed('whole_sorts_variants|extra|%s|%s' % (name, master)), a.k)
        meta = dict(task=name, cohort=c, design=r['design'], draw=r['draw'], k=a.k, part=a.part, n_kept=int(keep.sum()), n_nan={h: int(np.isnan(v).any(axis=1).sum()) for h, v in res.items()}, seconds=round(time.time() - t, 2), **more)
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
    f, r = sp.add_parser('full'), sp.add_parser('run')
    for x in (f, r):
        x.add_argument('--data-dir', type=Path, required=True)
        x.add_argument('--out', type=Path, required=True)
        x.add_argument('--k', type=int, required=True)
    f.add_argument('--cohort', required=True)
    r.add_argument('--part', choices=('K', 'M'), required=True)
    for x in ('tasks', 'shards', 'gates', 'master-file'):
        r.add_argument('--' + x, type=Path, required=True)
    r.add_argument('--index', type=int, required=True)
    a = ap.parse_args()
    {'full': cmd_full, 'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
