"""Simulated whole sorts: gates, designs, samples, and the answer of every recipe."""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study as MAIN  # noqa: E402

DESIGNS, DRAWS, LOW, MIN_KEEP, PROG = 12, 12, 0.05, 20, 3


def seed(msg):
    return int.from_bytes(hashlib.sha256(msg.encode('ascii')).digest()[:8], 'big')


def cmd_prep(a):
    np, E, out, _ = MAIN.prepare_run(a)
    from sklearn.cluster import KMeans
    D = MAIN.load_mat(np, a.data_dir, a.cohort)
    n = D['X'].shape[0]
    sc = np.zeros(n, dtype=bool)
    sc[D['scored']] = True
    gate = np.full(n, -1, dtype=np.int16)                       # -1: never thinned
    for e in range(D['n_ends']):
        idx = np.flatnonzero((D['end_of'] == e) & ~sc)
        if len(idx) >= MAIN.MIN_CELLS:
            gate[idx] = e
    tr = np.flatnonzero((D['end_of'] < 0) & ~sc)
    P = E.weighted_pca(D['X'], np.ones(n), n_comps=MAIN.N_COMPS)
    lab = KMeans(PROG, n_init=10, random_state=0).fit(P[tr]).labels_
    order = np.argsort(-np.bincount(lab, minlength=PROG))       # gate 100 is the largest
    for g, k in enumerate(order):
        gate[tr[lab == k]] = 100 + g
    ids, cnt = np.unique(gate[gate >= 0], return_counts=True)

    def _w(p):
        with open(p, 'wb') as fh:
            np.savez(fh, gate=gate, ids=ids, counts=cnt, n_cells=n)
    Path(a.gates).mkdir(parents=True, exist_ok=True)
    MAIN.write_atomic(Path(a.gates) / (a.cohort + '.npz'), _w)
    print(a.cohort, n, dict(zip(ids.tolist(), cnt.tolist())))


def cmd_plan(a):
    import numpy as np
    rows = []
    for c in a.codes.split(','):
        z = np.load(Path(a.gates) / (c + '.npz'), allow_pickle=False)
        ids, cnt = z['ids'].tolist(), z['counts'].tolist()
        for g in range(DESIGNS):
            r = np.exp(np.random.default_rng(seed('whole_sorts|rates|%s|%d|%s' % (c, g, a.master))).uniform(np.log(LOW), 0.0, size=len(ids)))
            r = r / r.max()
            keep = [min(m, max(MIN_KEEP, int(round(x * m)))) for x, m in zip(r, cnt)]
            n_kept = int(z['n_cells']) - sum(cnt) + sum(keep)
            spec = ','.join('%d:%d' % (i, k) for i, k in zip(ids, keep))
            for d in range(a.draws):
                rows.append(('%s_g%d_d%02d' % (c, g, d), c, g, d, int(z['n_cells']), n_kept, spec, seed('whole_sorts|draw|%s|%d|%d|%s' % (c, g, d, a.master))))
    with open(a.out, 'w') as fh:
        fh.write('task\tcohort\tdesign\tdraw\tn_cells\tn_kept\tkeep\tseed\n')
        for r in rows:
            fh.write('\t'.join(map(str, r)) + '\n')
    print('%d draws, %d designs, %d cohorts' % (len(rows), len(rows) // a.draws, len(a.codes.split(','))))


def cmd_pack(a):
    """Shards of whole draws of one cohort, about a.minutes long each. The seconds per draw are a power law in the number of kept cells."""
    shards, cur, t = [], [], 0.0
    for r in sorted(read_tasks(a.tasks), key=lambda r: (-r['n_cells'], r['cohort'], r['design'], r['draw'])):
        s = 1.35 * max(1.2e-4 * r['n_kept'] ** 1.2, 1.82e-6 * r['n_kept'] ** 1.623)
        if cur and (t + s > 60 * a.minutes or cur[-1]['cohort'] != r['cohort']):
            shards.append((t, cur))
            cur, t = [], 0.0
        cur.append(r)
        t += s
    shards.append((t, cur))
    with open(a.out, 'w') as fh:
        fh.write('index\tseconds\ttasks\n')
        for i, (t, rs) in enumerate(shards, 1):
            fh.write('%d\t%.0f\t%s\n' % (i, t, ','.join(r['task'] for r in rs)))
    print('%d shards, %.1f core-h, longest %.0f s' % (len(shards), sum(t for t, _ in shards) / 3600, max(t for t, _ in shards)))


def read_tasks(path):
    ln = open(path).read().splitlines()
    h = ln[0].split('\t')
    out = [dict(zip(h, x.split('\t'))) for x in ln[1:]]
    for r in out:
        r.update({k: int(r[k]) for k in ('design', 'draw', 'n_cells', 'n_kept', 'seed')})
    return out


def masks(np, D, gate, r):
    n = D['X'].shape[0]
    rng = np.random.default_rng(r['seed'])
    keep, w = np.ones(n, dtype=bool), np.ones(n, dtype=np.float64)
    for g, k in (tuple(map(int, x.split(':'))) for x in r['keep'].split(',')):
        idx = np.flatnonzero(gate == g)
        chosen = rng.choice(idx, size=k, replace=False)
        keep[idx] = False
        keep[chosen] = True
        w[chosen] = len(idx) / float(k)
    sc = np.zeros(n, dtype=bool)
    sc[D['scored']] = True
    drop = rng.choice(np.flatnonzero(~sc), size=int(n - keep.sum()), replace=False)
    keep_u = np.ones(n, dtype=bool)
    keep_u[drop] = False
    low = 1.0 / w.max()
    keep_d = sc.copy()
    for g in np.unique(gate[(gate >= 0) & ~sc]):
        idx = np.flatnonzero((gate == g) & keep)
        keep_d[rng.choice(idx, size=min(len(idx), max(2, int(round(low * (gate == g).sum())))), replace=False)] = True
    for e in range(D['n_ends']):                                # terminal populations too small for a gate
        idx = np.flatnonzero((D['end_of'] == e) & (gate < 0) & ~sc)
        if len(idx):
            keep_d[rng.choice(idx, size=min(len(idx), max(2, int(round(low * len(idx))))), replace=False)] = True
    return keep, w, keep_u, keep_d


def answers(E, np, POOL, D, keep, w_all, keep_u, terminal, keep_d=None):
    """One answer per arm on the scored cells. `terminal`: which cells lie in a terminal gate."""
    X, end_of, n_ends = D['X'], D['end_of'], D['n_ends']

    def kept(m):
        pos = np.flatnonzero(m)
        inv = np.full(m.shape[0], -1, dtype=np.int64)
        inv[pos] = np.arange(len(pos))
        assert (inv[D['scored']] >= 0).all()
        return pos, inv[D['scored']]
    out = {}
    pu, su = kept(keep_u)
    one = np.ones(len(pu))
    d, i = POOL.embed_search(E, np, X[pu], one)
    out['H_twin'] = POOL.solve(E, np, d, i, one, one, end_of[pu], n_ends, False)[su]
    p, s = kept(keep)
    eo, w, one = end_of[p], w_all[p], np.ones(len(p))
    d, i = POOL.embed_search(E, np, X[p], one)
    out['H_none'] = POOL.solve(E, np, d, i, one, one, eo, n_ends, False)[s]
    out['H_W'] = POOL.solve(E, np, d, i, one, w, eo, n_ends, False)[s]
    out['H_LW'] = POOL.solve(E, np, d, i, w, w, eo, n_ends, True)[s]
    for name, v in (('H_PLW', w), ('H_T', np.where(terminal[p], w, 1.0))):
        d, i = POOL.embed_search(E, np, X[p], v)
        out[name] = POOL.solve(E, np, d, i, v, v, eo, n_ends, True)[s]
    if keep_d is not None:
        p, s = kept(keep_d)
        one = np.ones(len(p))
        d, i = POOL.embed_search(E, np, X[p], one)
        out['H_down'] = POOL.solve(E, np, d, i, one, one, end_of[p], n_ends, False)[s]
    return out


def cmd_run(a):
    np, E, out, rec = MAIN.prepare_run(a)
    POOL = importlib.import_module({15: 'progenitors_base', 60: 'progenitors_60'}[a.k])
    tasks = {r['task']: r for r in read_tasks(a.tasks)}
    line = next(x for x in open(a.shards).read().splitlines()[1:] if x.split('\t', 1)[0] == str(a.index))
    have = {}
    for name in line.split('\t')[2].split(','):
        r = tasks[name]
        c = r['cohort']
        dest = out / ('k%d' % a.k) / 'draws' / c / (name + '.npz')
        if dest.exists():
            continue
        if Path(a.pause).exists():
            print('PAUSE before', name)
            return
        if c not in have:
            have.clear()
            have[c] = (MAIN.load_mat(np, a.data_dir, c), np.load(Path(a.gates) / (c + '.npz'), allow_pickle=False)['gate'])
        D, gate = have[c]
        t = time.time()
        keep, w, keep_u, keep_d = masks(np, D, gate, r)
        res = answers(E, np, POOL, D, keep, w, keep_u, (gate >= 0) & (gate < 100), keep_d)
        meta = dict(task=name, cohort=c, design=r['design'], draw=r['draw'], k=a.k, n_kept=int(keep.sum()), n_down=int(keep_d.sum()), keep=r['keep'], n_nan={h: int(np.isnan(v).any(axis=1).sum()) for h, v in res.items()}, seconds=round(time.time() - t, 2))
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
    P = {c: sp.add_parser(c) for c in ('prep', 'plan', 'run', 'pack')}
    P['pack'].add_argument('--tasks', type=Path, required=True)
    P['pack'].add_argument('--minutes', type=float, default=20)
    P['pack'].add_argument('--out', type=Path, required=True)
    for c in ('prep', 'plan', 'run'):
        P[c].add_argument('--data-dir', type=Path, required=True)
        P[c].add_argument('--gates', required=True)
        P[c].add_argument('--out', type=Path, default=Path('.'))
    P['prep'].add_argument('--cohort', required=True)
    P['plan'].add_argument('--master', required=True)
    P['plan'].add_argument('--codes', required=True)
    P['plan'].add_argument('--draws', type=int, default=DRAWS)
    P['run'].add_argument('--k', type=int, choices=(15, 60), required=True)
    P['run'].add_argument('--tasks', type=Path, required=True)
    P['run'].add_argument('--shards', type=Path, required=True)
    P['run'].add_argument('--index', type=int, required=True)
    a = ap.parse_args()
    {'prep': cmd_prep, 'plan': cmd_plan, 'run': cmd_run, 'pack': cmd_pack}[a.cmd](a)


if __name__ == '__main__':
    main()
