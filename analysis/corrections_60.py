"""The other corrections with 60-cell lists."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study_60 as MAIN  # noqa: E402  (the main study with 60-cell lists: main_study.py with K = 60)

FE1 = (0.2, 0.05)
GAMMAS = (0.25, 0.5, 0.75, 1.0)
SMOTE_K = 5


def side_seed(tag, cohort, pop, f, draw, master):
    msg = 'corrections|%s|%s|%d|%s|%d|%s' % (tag, cohort, pop, MAIN.ftag(f), draw, master)
    return int.from_bytes(hashlib.sha256(msg.encode('ascii')).digest()[:8], 'big')


def thin_masks(np, D, pop, f, seed):
    """The design's keep mask exactly as main_study.run_draw draws it (the twin's draw follows and is not needed here)."""
    end_of, scored = D['end_of'], D['scored']
    n = D['X'].shape[0]
    is_scored = np.zeros(n, dtype=bool)
    is_scored[scored] = True
    rng = np.random.default_rng(seed)
    idx_e = np.flatnonzero((end_of == pop) & (~is_scored))
    n_orig = int(len(idx_e))
    n_keep = max(2, int(round(float(f) * n_orig)))
    chosen = rng.choice(idx_e, size=n_keep, replace=False)
    keep = np.ones(n, dtype=bool)
    keep[idx_e] = False
    keep[chosen] = True
    return keep, is_scored, n_orig, n_keep


def walk(E, np, coords, eo, n_ends, k_fetch=None):
    """Exact 15-NN on given coordinates, binary affinities joined either way, the absorbing walk; all rows."""
    n = coords.shape[0]
    w = np.ones(n, dtype=np.float64)
    d, i = E.exact_knn(coords, MAIN.K + 1 if k_fetch is None else k_fetch)
    S = E.build_symmetric_kernel(d, i, w, 'binary', k=MAIN.K)
    return E.solve_absorbing_rev(S, w, eo, n_ends, tol=MAIN.TOL), S


def design_shares(np, eo_kept, n_ends, pop, w):
    cnt = np.array([float((eo_kept == e).sum()) for e in range(n_ends)])
    kept_share = cnt / cnt.sum()
    des = cnt.copy()
    des[pop] *= w
    return des / des.sum(), kept_share


def arms_on_draw(E, np, D, cohort, pop, f, draw, seed, master):
    X, end_of, scored, n_ends = D['X'], D['end_of'], D['scored'], D['n_ends']
    n = X.shape[0]
    keep, is_scored, n_orig, n_keep = thin_masks(np, D, pop, f, seed)
    w = n_orig / float(n_keep)
    r = int(round(w))
    pos = np.flatnonzero(keep)
    inv = np.full(n, -1, dtype=np.int64)
    inv[pos] = np.arange(len(pos), dtype=np.int64)
    sc = inv[scored]
    eo = end_of[pos]
    Xk = X[pos]
    out, sec = {}, {}

    # GA on the thinned data, all rows (for CMN's masses), and its coordinates (for SMOTE)
    t = time.time()
    coords = E.weighted_pca(Xk, np.ones(len(pos)), n_comps=MAIN.N_COMPS)
    H_ga, S_ga = walk(E, np, coords, eo, n_ends)
    out['H_ga_check'] = H_ga[sc]
    sec['ga'] = time.time() - t

    q_des, q_kept = design_shares(np, eo, n_ends, pop, w)
    trans = (eo < 0) & np.isfinite(H_ga).all(1)
    # CMN
    mass = H_ga[trans].sum(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        scale = np.where(mass > 0, q_des * trans.sum() / mass, 0.0)
    Hc = H_ga * scale[None, :]
    Hc = Hc / Hc.sum(1, keepdims=True)
    out['H_cmn'] = Hc[sc]
    # damped Bayes and the known-prior adjustment
    for g in GAMMAS:
        fac = (q_des / q_kept) ** g
        Hb = H_ga * fac[None, :]
        out['H_db%s' % MAIN.ftag(g)] = (Hb / Hb.sum(1, keepdims=True))[sc]
    # DM1: alpha = 1 normalisation of GA's graph: walk W = A diag(1/q) gives P_ij = (A_ij/q_j) / sum_j (A_ij/q_j)
    t = time.time()
    qdeg = np.asarray(S_ga.sum(axis=1)).ravel()
    H_dm = E.solve_absorbing_rev(S_ga, 1.0 / np.maximum(qdeg, 1e-300), eo, n_ends, tol=MAIN.TOL)
    out['H_dm1'] = H_dm[sc]
    sec['dm1'] = time.time() - t

    # DUP: r copies of each kept cell of p (the original plus r - 1)
    t = time.time()
    pk = np.flatnonzero(eo == pop)
    extra = np.repeat(pk, r - 1)
    Xd = stack_csr(np, Xk, Xk[extra])
    eod = np.concatenate([eo, eo[extra]])
    cd = E.weighted_pca(Xd, np.ones(Xd.shape[0]), n_comps=MAIN.N_COMPS)
    # copies sit at distance 0: fetch enough candidates that the 15 nearest distinct positions are reachable
    H_dup, _ = walk(E, np, cd, eod, n_ends)
    out['H_dup'] = H_dup[sc]
    sec['dup'] = time.time() - t

    # SMOTE in GA's components
    t = time.time()
    rng = np.random.default_rng(side_seed('smote', cohort, pop, f, draw, master))
    cp = coords[pk].astype(np.float64)
    kk = min(SMOTE_K, len(pk) - 1)
    dd, ii = E.exact_knn(cp.astype(np.float32), kk + 1)
    nb = ii[:, 1:kk + 1]
    src = np.repeat(np.arange(len(pk)), r - 1)
    pick = nb[src, rng.integers(0, kk, size=len(src))]
    u = rng.random(len(src))[:, None]
    syn = cp[src] + u * (cp[pick] - cp[src])
    cs = np.vstack([coords.astype(np.float64), syn]).astype(np.float32)
    eos = np.concatenate([eo, np.full(len(syn), pop, dtype=eo.dtype)])
    H_sm, _ = walk(E, np, cs, eos, n_ends)
    out['H_smote'] = H_sm[sc]
    sec['smote'] = time.time() - t

    # DOWN: the other terminal populations' unscored cells thinned to n_keep / n_orig, from a stream of its own
    t = time.time()
    rng2 = np.random.default_rng(side_seed('down', cohort, pop, f, draw, master))
    keep2 = keep.copy()
    for e in range(n_ends):
        if e == pop:
            continue
        idx = np.flatnonzero((end_of == e) & (~is_scored) & keep)
        if len(idx) == 0:
            continue
        m = max(1, int(round(len(idx) * n_keep / float(n_orig))))
        drop = rng2.choice(idx, size=len(idx) - m, replace=False)
        keep2[drop] = False
    pos2 = np.flatnonzero(keep2)
    inv2 = np.full(n, -1, dtype=np.int64)
    inv2[pos2] = np.arange(len(pos2), dtype=np.int64)
    c2 = E.weighted_pca(X[pos2], np.ones(len(pos2)), n_comps=MAIN.N_COMPS)
    H_dn, _ = walk(E, np, c2, end_of[pos2], n_ends)
    out['H_down'] = H_dn[inv2[scored]]
    sec['down'] = time.time() - t

    meta = dict(task=MAIN.task_id(cohort, pop, f, draw), cohort=cohort, pop=int(pop), f=float(f), draw=int(draw),
                seed=str(seed), n_orig=n_orig, n_keep=n_keep, w=w, r=r, n_kept=int(len(pos)), n_down=int(len(pos2)),
                q_design=[float(v) for v in q_des], q_kept=[float(v) for v in q_kept],
                n_nan={k: int(np.isnan(v).any(axis=1).sum()) for k, v in out.items()},
                seconds={k: round(v, 3) for k, v in sec.items()})
    return out, meta


def stack_csr(np, A, B):
    from scipy import sparse
    return sparse.vstack([A, B], format='csr')


def cmd_run(a):
    np, E, out, rec = MAIN.prepare_run(a)
    tasks = {r['task']: r for r in MAIN.read_tasks(a.tasks)}
    master = json.load(open(a.study))['seed']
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
        if r['f'] not in FE1:
            continue
        dest = out / 'corrections' / r['cohort'] / ('%s.npz' % name)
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
        arrs, meta = arms_on_draw(E, np, loaded[r['cohort']], r['cohort'], r['pop'], r['f'], r['draw'], r['seed'],
                                  master)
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
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--shard', type=Path, required=True)
    p.add_argument('--index', type=int, default=None)
    a = ap.parse_args()
    cmd_run(a)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
