"""The representation study with 15- and 60-cell lists on the same samples and fits."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import representations as REPR  # noqa: E402

LENGTHS = (15, 60)
K0 = REPR.K
assert K0 == 15, K0
_walk = REPR.walk
_fit = REPR.fit_scvi
LAT = []


def walk2(E, np, coords, pos, end_of, scored, n_ends, w, weighted, knn):
    out = {}
    try:
        for k in LENGTHS:
            REPR.K = k
            out[k] = _walk(E, np, coords, pos, end_of, scored, n_ends, w, weighted, knn)
    finally:
        REPR.K = K0
    return out


def fit_keep(np, Xc, w, seed, device, max_epochs=None, model_cls=None):
    z, info = _fit(np, Xc, w, seed, device, max_epochs, model_cls)
    LAT.append(np.asarray(z, dtype=np.float32))
    return z, info


REPR.walk = walk2
REPR.fit_scvi = fit_keep


def paths(a, name):
    o = Path(a.out)
    return {k: o / ('K%d' % k) / ('%s.npz' % name) for k in LENGTHS}, o / 'Z' / ('%s.npz' % name)


def nan_rows(np, res):
    return {k: int(np.isnan(v).any(axis=-1).sum()) for k, v in res.items()}


def cmd_run(a):
    outs, zp = paths(a, a.task)
    if all(p.exists() for p in outs.values()) and zp.exists():
        print('exists', a.task)
        return 0
    np, E = REPR.prepare(a)
    if a.device != 'cpu':
        REPR.torch_setup()
    row = next(r for r in REPR.read_tasks(a.task_file) if r['task'] == a.task)
    del LAT[:]
    c, pop, d = row['cohort'], int(row['pop']), int(row['draw'])
    D = REPR.load_inputs(np, a.data, a.counts, c, need_counts='S' in a.reps)
    keep, keep_u, w_pop, nn = REPR.masks(np, D['end_of'], D['scored'], pop, REPR.F, int(row['seed_thin']))
    res, sec, fits = {}, {}, {}
    if 'P' in a.reps:
        o, s = REPR.answers_P(E, np, D, keep, keep_u, pop, w_pop)
        res.update(o)
        sec.update(s)
    if 'S' in a.reps:
        seeds = dict(twin=int(row['seed_twin']), u=int(row['seed_u']), w=int(row['seed_w']))
        o, s, fits = REPR.answers_S(E, np, D, keep, keep_u, pop, w_pop, seeds, a.device, a.max_epochs)
        res.update(o)
        sec.update(s)
    if 'U' in a.reps:
        U = REPR.load_U(np, a, c)
        if U is None:
            raise SystemExit('no UCE embedding for %s' % c)
        o, s = REPR.answers_U(E, np, D, U, keep, keep_u, pop, w_pop, REPR.knn_for(E, 'U', a.device))
        res.update(o)
        sec.update(s)
    assert len(LAT) == (3 if 'S' in a.reps else 0), len(LAT)
    for k in LENGTHS:
        rk = {name: v[k] for name, v in res.items()}
        meta = dict(task=a.task, cohort=c, pop=pop, f=REPR.F, draw=d, w_exact=w_pop, reps=a.reps, device=a.device,
                    max_epochs=a.max_epochs, scvi_fits=fits, seconds=sec, list_length=k, **nn, n_nan=nan_rows(np, rk))
        REPR.save(np, outs[k], rk, meta)
    zs = {'Z_' + n: z for n, z in zip(('twin', 'u', 'w'), LAT)}
    REPR.save(np, zp, zs, dict(task=a.task, cohort=c, fits=sorted(zs), dtype='float32', note='scVI latents of the kept '
                              'cells in index order (twin: the uniform twin; u: unweighted; w: weighted objective)'))
    print(a.task, json.dumps(dict(seconds=sec, fits=fits)))
    return 0


def cmd_full(a):
    outs, zp = paths(a, 'full_%s' % a.cohort)
    if all(p.exists() for p in outs.values()) and zp.exists():
        print('exists full', a.cohort)
        return 0
    np, E = REPR.prepare(a)
    if a.device != 'cpu':
        REPR.torch_setup()
    c = a.cohort
    del LAT[:]
    D = REPR.load_inputs(np, a.data, a.counts, c, need_counts='S' in a.reps)
    n = D['X'].shape[0]
    pos = np.arange(n)
    ones = np.ones(n, dtype=np.float64)
    res = {k: {} for k in LENGTHS}
    meta = dict(cohort=c, reps=a.reps, device=a.device, max_epochs=a.max_epochs, seconds={}, fits=[])
    if 'P' in a.reps:
        t = time.time()
        coords = E.weighted_pca(D['X'], ones, n_comps=REPR.N_COMPS)
        h = walk2(E, np, coords, pos, D['end_of'], D['scored'], D['n_ends'], ones, False, E.exact_knn)
        for k in LENGTHS:
            res[k]['H_P'] = h[k]
        meta['seconds']['P'] = round(time.time() - t, 2)
    if 'S' in a.reps:
        seeds = [int(r[2]) for r in (ln.split('\t') for ln in open(a.full_seeds).read().splitlines()[1:]) if r[0] == c]
        Hs = {k: [] for k in LENGTHS}
        for s in seeds:
            z, info = REPR.fit_scvi(np, D['counts_hvg'], ones, s, a.device, a.max_epochs)
            t = time.time()
            h = walk2(E, np, z, pos, D['end_of'], D['scored'], D['n_ends'], ones, False, E.exact_knn)
            for k in LENGTHS:
                Hs[k].append(h[k])
            info['walk_seconds'] = round(time.time() - t, 2)
            meta['fits'].append(info)
        for k in LENGTHS:
            res[k]['H_S_fits'] = np.stack(Hs[k])
            res[k]['H_S'] = res[k]['H_S_fits'].mean(0)
    if 'U' in a.reps:
        U = REPR.load_U(np, a, c)
        if U is None:
            raise SystemExit('no UCE embedding for %s' % c)
        t = time.time()
        h = walk2(E, np, U, pos, D['end_of'], D['scored'], D['n_ends'], ones, False, REPR.knn_for(E, 'U', a.device))
        for k in LENGTHS:
            res[k]['H_U'] = h[k]
        meta['seconds']['U'] = round(time.time() - t, 2)
    for k in LENGTHS:
        REPR.save(np, outs[k], res[k], dict(meta, list_length=k, n_nan=nan_rows(np, res[k])))
    zs = {'Z_fit%d' % m: z for m, z in enumerate(LAT)}
    REPR.save(np, zp, zs, dict(cohort=c, fits=sorted(zs), dtype='float32', note='scVI latents of all cells, one per seed'))
    print('full', c, json.dumps(meta))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'full'):
        q = sub.add_parser(name)
        q.add_argument('--data', required=True, help="the prepared datasets of the main study")
        q.add_argument('--counts', required=True, help="the counts of the representation study")
        q.add_argument('--uce-dir', default=None)
        q.add_argument('--engine', required=True)
        q.add_argument('--out', required=True, help='output folder (K15/, K60/, Z/)')
        q.add_argument('--reps', default='PSU')
        q.add_argument('--device', default='gpu', help="'gpu' (the one visible card) or 'cpu'")
        q.add_argument('--max-epochs', type=int, default=None, help='for trials; the reported runs use the default')
    sub.choices['run'].add_argument('--task-file', required=True)
    sub.choices['run'].add_argument('--task', required=True)
    sub.choices['full'].add_argument('--cohort', required=True)
    sub.choices['full'].add_argument('--full-seeds', required=True)
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == 'run' else cmd_full(a)


if __name__ == '__main__':
    sys.exit(main())
