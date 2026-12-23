"""Simulated fan of three fates: list length, population size and placement of the weights."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study as MAIN  # noqa: E402
import placement as PLACE  # noqa: E402

GEOMETRIES = {
    'G1': dict(angles=(50.0, 0.0, -50.0), shares=(0.25, 0.20, 0.15), pop=1),
    'G2': dict(angles=(35.0, -5.0, -60.0), shares=(0.15, 0.25, 0.20), pop=2),
    'G3': dict(angles=(60.0, 15.0, -40.0), shares=(0.20, 0.15, 0.25), pop=0),
}
SHARE_THINNED = 0.20
SHARE_TRAJ = 0.40
NC = (300, 1000, 3000, 10000, 30000, 100000)
KS = (15, 30, 60)          # list sizes K (K - 1 neighbours), each a separate run over the same draws
FRACTIONS = (0.5, 0.2, 0.1, 0.05)
DRAWS_SMALL, DRAWS_LARGE, LARGE_FROM = 24, 12, 30000
PROG, BLOB, BLOB_DIST = 0.35, 0.25, 0.9
EXTRA, SIGMA_STATE, GENES, SIGMA_GENE = 3, 0.05, 20, 0.01
SCORED_MAX, SCORED_RADIUS = 500, 0.3


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(['simulation'] + [str(p) for p in parts]).encode()).digest()[:8], 'big')


def cohort_name(g, nc):
    return '%s_n%d' % (g, nc)


def parse_cohort(c):
    g, n = c.split('_n')
    return g, int(n)


def draws_for(nc):
    return DRAWS_LARGE if nc >= LARGE_FROM else DRAWS_SMALL


def snapshot(np, g, nc, master):
    """The snapshot of geometry g with nc cells in the thinned population, in the main study's prepared format."""
    G = GEOMETRIES[g]
    rng = np.random.default_rng(seed_of('make', g, nc, master))
    N = int(round(nc / SHARE_THINNED))
    counts = [int(round(s * N)) for s in G['shares']]
    counts[G['pop']] = int(nc)
    n_traj = N - sum(counts)
    ang = np.deg2rad(np.asarray(G['angles'], dtype=np.float64))
    dirs = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    B = np.array([0.0, 0.0])
    z_traj = B[None] + rng.normal(0.0, PROG, size=(n_traj, 2))
    zs, labels = [z_traj], [np.full(n_traj, -1, dtype=np.int32)]
    for e in range(3):
        c = B + BLOB_DIST * dirs[e]
        zs.append(c[None] + rng.normal(0.0, BLOB, size=(counts[e], 2)))
        labels.append(np.full(counts[e], e, dtype=np.int32))
    z2 = np.vstack(zs)
    end_of = np.concatenate(labels)
    n = z2.shape[0]
    perm = rng.permutation(n)
    z2, end_of = z2[perm], end_of[perm]
    z = np.hstack([z2, rng.normal(0.0, SIGMA_STATE, size=(n, EXTRA))])
    mrng = np.random.default_rng(seed_of('map', g, master))
    Q, _ = np.linalg.qr(mrng.normal(size=(GENES, 2 + EXTRA)))
    X = (z @ Q.T + rng.normal(0.0, SIGMA_GENE, size=(n, GENES))).astype(np.float32)
    near = np.flatnonzero((end_of < 0) & (np.linalg.norm(z2 - B[None], axis=1) < SCORED_RADIUS))
    scored = np.sort(rng.choice(near, size=min(SCORED_MAX, len(near)), replace=False)).astype(np.int32)
    return X, end_of, scored, z2


def cmd_make(a):
    import numpy as np
    from scipy import sparse
    X, end_of, scored, z2 = snapshot(np, a.geometry, a.nc, a.master)
    S = sparse.csr_matrix(X)
    dest = Path(a.data_dir) / ('%s.npz' % cohort_name(a.geometry, a.nc))
    dest.parent.mkdir(parents=True, exist_ok=True)

    def _w(p):
        with open(p, 'wb') as fh:
            np.savez(fh, X_data=S.data.astype(np.float32), X_indices=S.indices.astype(np.int32),
                     X_indptr=S.indptr.astype(np.int64), X_shape=np.array(S.shape, dtype=np.int64),
                     end_of=end_of.astype(np.int32), scored=scored, n_ends=np.array([3], dtype=np.int32),
                     latent=z2.astype(np.float32))
    MAIN.write_atomic(dest, _w)
    print(json.dumps(dict(cohort=dest.stem, n_cells=int(X.shape[0]), n_scored=int(len(scored)),
                          per_fate=[int((end_of == e).sum()) for e in range(3)])))


def full_graph(E, np, X):
    one = np.ones(X.shape[0], dtype=np.float64)
    coords = E.weighted_pca(X, one, n_comps=MAIN.N_COMPS)
    d, i = E.exact_knn(coords, MAIN.K + 1)
    return E.build_symmetric_kernel(d, i, one, 'binary', k=MAIN.K)


def cmd_full(a):
    np, E, out, rec = MAIN.prepare_run(a)
    from scipy import sparse
    dest = out / 'full' / ('%s.npz' % a.cohort)
    if dest.exists():
        print('exists', dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    D = MAIN.load_mat(np, a.data_dir, a.cohort)
    t = time.time()
    S = full_graph(E, np, D['X']).tocsr()
    H = E.solve_absorbing_rev(S, np.ones(S.shape[0]), D['end_of'], D['n_ends'], tol=MAIN.TOL)[D['scored']]
    S = sparse.triu(S, k=1).tocsr()
    meta = dict(cohort=a.cohort, n_cells=int(D['X'].shape[0]), seconds=round(time.time() - t, 3),
                n_nan=int(np.isnan(H).any(axis=1).sum()))

    def _w(p):
        with open(p, 'wb') as fh:
            np.savez(fh, H_full=H, scored=D['scored'], S_indptr=S.indptr.astype(np.int64),
                     S_indices=S.indices.astype(np.int32), meta=json.dumps(meta))
    MAIN.write_atomic(dest, _w)
    print(json.dumps(meta))


def load_full_graph(np, out, cohort, n):
    from scipy import sparse
    with np.load(Path(out) / 'full' / ('%s.npz' % cohort), allow_pickle=False) as z:
        U = sparse.csr_matrix((np.ones(len(z['S_indices'])), z['S_indices'], z['S_indptr']), shape=(n, n))
    return (U + U.T).tocsr()


def twin_mask(np, D, pop, f, seed):
    """main_study.run_draw's twin: after the design's draw, the same generator drops as many unscored cells uniformly."""
    end_of, scored = D['end_of'], D['scored']
    n = D['X'].shape[0]
    is_scored = np.zeros(n, dtype=bool)
    is_scored[scored] = True
    idx_bg = np.flatnonzero(~is_scored)
    rng = np.random.default_rng(seed)
    idx_e = np.flatnonzero((end_of == pop) & (~is_scored))
    n_keep = max(2, int(round(float(f) * len(idx_e))))
    chosen = rng.choice(idx_e, size=n_keep, replace=False)
    keep = np.ones(n, dtype=bool)
    keep[idx_e] = False
    keep[chosen] = True
    drop_u = rng.choice(idx_bg, size=int(n - keep.sum()), replace=False)
    keep_u = np.ones(n, dtype=bool)
    keep_u[drop_u] = False
    return keep, keep_u


def run_draw(E, np, D, S_full, cohort, pop, f, draw, seed):
    out, meta = PLACE.arms_on_draw(E, np, D, cohort, pop, f, draw, seed)
    keep, keep_u = twin_mask(np, D, pop, f, seed)
    t = time.time()
    out['H_twin'], _ = MAIN.ga(E, np, D['X'], keep_u, D['end_of'], D['scored'], D['n_ends'])
    meta['seconds']['twin'] = round(time.time() - t, 3)
    pos = np.flatnonzero(keep)
    inv = np.full(keep.shape[0], -1, dtype=np.int64)
    inv[pos] = np.arange(len(pos), dtype=np.int64)
    sc = inv[D['scored']]
    eo = D['end_of'][pos]
    w = np.ones(len(pos), dtype=np.float64)
    w[eo == pop] = meta['w_exact']
    t = time.time()
    out['H_OW'] = E.solve_absorbing_rev(S_full[pos][:, pos].tocsr(), w, eo, D['n_ends'], tol=MAIN.TOL)[sc]
    meta['seconds']['OW'] = round(time.time() - t, 3)
    G = out['H_none'].copy()
    G[:, pop] *= meta['w_exact']
    with np.errstate(invalid='ignore', divide='ignore'):
        out['H_resc'] = G / G.sum(axis=1, keepdims=True)
    meta['n_nan'] = {k: int(np.isnan(v).any(axis=1).sum()) for k, v in out.items()}
    return out, meta


def cmd_plan(a):
    import numpy as np
    rows = []
    for g in GEOMETRIES:
        for nc in NC:
            c = cohort_name(g, nc)
            z = np.load(Path(a.data_dir) / ('%s.npz' % c), allow_pickle=False)
            n = int(z['X_shape'][0])
            pop = GEOMETRIES[g]['pop']
            n_pop = int(((z['end_of'] == pop)).sum())
            for f in FRACTIONS:
                for d in range(draws_for(nc)):
                    rows.append((MAIN.task_id(c, pop, f, d), c, pop, MAIN.ftag(f), d, n, n_pop,
                                 MAIN.unit_seed(c, pop, f, d, a.master)))
    with open(a.out, 'w') as fh:
        fh.write('task\tcohort\tpop\tf\tdraw\tn_cells\tn_pop\tseed\n')
        for r in rows:
            fh.write('\t'.join(str(v) for v in r) + '\n')
    print('planned %d draws' % len(rows))


def cost_s(n_cells, k):
    """Seconds per draw: three embeddings with exact search, ten solves."""
    return 3 * 2.3e-9 * n_cells ** 2 + 10 * 5.7e-7 * n_cells * k + 1.0


def cmd_pack(a):
    rows = sorted(((cost_s(int(r['n_cells']), a.k), r['task']) for r in MAIN.read_tasks(a.tasks)), key=lambda x: (-x[0], x[1]))
    shards = []
    for e, t in rows:
        for s in shards:
            if s[0] + e <= a.budget_s:
                s[0] += e
                s[1].append(t)
                break
        else:
            shards.append([e, [t]])
    with open(a.out, 'w') as fh:
        fh.write('index\test_s\ttasks\n')
        for i, (e, ts) in enumerate(shards, 1):
            fh.write('%d\t%.0f\t%s\n' % (i, e, ','.join(sorted(ts))))
    print('%d draws in %d shards; estimated %.1f core-h' % (len(rows), len(shards), sum(s[0] for s in shards) / 3600.0))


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
            D = MAIN.load_mat(np, a.data_dir, r['cohort'])
            cache[r['cohort']] = (D, load_full_graph(np, out, r['cohort'], D['X'].shape[0]))
        D, S_full = cache[r['cohort']]
        t = time.time()
        res, meta = run_draw(E, np, D, S_full, r['cohort'], int(r['pop']), float(r['f']), int(r['draw']), int(r['seed']))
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
    p = sub.add_parser('make')
    p.add_argument('--geometry', required=True, choices=sorted(GEOMETRIES))
    p.add_argument('--nc', type=int, required=True)
    p.add_argument('--master', required=True)
    p.add_argument('--data-dir', default=os.environ.get('FW_DATA'))
    for name in ('full', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--data-dir', default=os.environ.get('FW_DATA'))
        p.add_argument('--out', default=os.environ.get('FW_OUT'))
        p.add_argument('--engine', default=os.environ.get('FW_ENGINE'))
        if name == 'full':
            p.add_argument('--cohort', required=True)
        else:
            p.add_argument('--tasks', required=True)
            p.add_argument('--shard', required=True)
            p.add_argument('--index', type=int)
        p.add_argument('--k', type=int, default=15, choices=KS)
    p = sub.add_parser('pack')
    p.add_argument('--tasks', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--k', type=int, required=True, choices=KS)
    p.add_argument('--budget-s', type=float, default=1800.0)
    p = sub.add_parser('plan')
    p.add_argument('--master', required=True)
    p.add_argument('--data-dir', default=os.environ.get('FW_DATA'))
    p.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.cmd in ('full', 'run'):
        MAIN.K = int(a.k)
    dict(make=cmd_make, full=cmd_full, plan=cmd_plan, pack=cmd_pack, run=cmd_run)[a.cmd](a)


if __name__ == '__main__':
    main()
