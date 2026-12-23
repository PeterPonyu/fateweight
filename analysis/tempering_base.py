"""Tempered weights and intervals from random halves. Shared functions and the development run."""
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
import progenitors_base as POOL

COHORTS = ('blood_transplanted_12000', 'blood_cytokine_culture_12000', 'blood_lsk_culture_12000', 'reprogramming_12000', 'ventral_midbrain_12000', 'cord_blood_12000')
FRACTIONS = (0.2, 0.05)
DRAWS = 6
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
B = 100
HALF = 0.5
PARTS = {'A': range(0, 50), 'B': range(50, 100)}


def task_id(cohort, end, f, draw, part):
    return '%s_e%d_f%s_d%02d_%s' % (cohort, end, MAIN.ftag(f), draw, part)


def unit_seed(cohort, end, f, draw, master):
    h = hashlib.sha256(('tempering_dev|%s|%d|%s|%d|%s' % (cohort, end, MAIN.ftag(f), draw, master)).encode()).digest()
    return int.from_bytes(h[:8], 'big')


def cmd_plan(a):
    import numpy as np
    rows = []
    for c in COHORTS:
        counts, n = MAIN.eligible(np, a.data_dir, c)
        for f in FRACTIONS:
            floor = MAIN.MIN_CELLS_F005 if f == 0.05 else MAIN.MIN_CELLS
            for e in sorted(counts):
                if counts[e] < floor:
                    continue
                for dr in range(DRAWS):
                    seed = unit_seed(c, e, f, dr, a.master)
                    for part in PARTS:
                        rows.append((task_id(c, e, f, dr, part), c, e, MAIN.ftag(f), dr, part, n, counts[e], seed))
    with open(a.out, 'w') as fh:
        fh.write('task\tcohort\tend\tf\tdraw\tpart\tn_cells\tn_e\tseed\n')
        for r in rows:
            fh.write('\t'.join(str(v) for v in r) + '\n')
    print('planned %d parts of %d draws in %d units' % (len(rows), len(rows) // len(PARTS),
                                                        len(rows) // len(PARTS) // DRAWS))


def read_tasks(path):
    rows = []
    with open(path) as fh:
        head = fh.readline().rstrip('\n').split('\t')
        for line in fh:
            v = dict(zip(head, line.rstrip('\n').split('\t')))
            for k in ('end', 'draw', 'n_cells', 'n_e', 'seed'):
                v[k] = int(v[k])
            v['f'] = float(v['f'])
            rows.append(v)
    return rows


def searches(part):
    return (1 + len(LAMBDAS) if part == 'A' else 0) + len(PARTS[part]) * len(LAMBDAS)


def cmd_pack(a):
    """First-fit decreasing on estimated seconds: (alpha n^beta) per search, times the part's searches."""
    cost = json.load(open(a.cost))
    rows = read_tasks(a.tasks)

    def est(r):
        n_kept = r['n_cells'] - (1.0 - r['f']) * r['n_e']
        return cost['factor'] * searches(r['part']) * cost['alpha'] * n_kept ** cost['beta']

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
    print('packed %d parts into %d shards; estimated %.1f core-h; largest shard %.0f s'
          % (len(rows), len(shards), sum(s[0] for s in shards) / 3600.0, max(s[0] for s in shards)))


def stream(np, seed, *key):
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=tuple(key)))


def draw_masks(np, D, r):
    """the main study's draw: the kept cells of e, then the twin's uniform drop, from the unit's generator."""
    n = D['X'].shape[0]
    is_sc = np.zeros(n, dtype=bool)
    is_sc[D['scored']] = True
    idx = np.flatnonzero((D['end_of'] == r['end']) & ~is_sc)
    n_k = max(2, int(round(r['f'] * len(idx))))
    g = stream(np, r['seed'], 0)
    kept = np.sort(g.choice(idx, size=n_k, replace=False))
    keep = np.ones(n, dtype=bool)
    keep[idx] = False
    keep[kept] = True
    n_drop = len(idx) - n_k
    drop_u = g.choice(np.flatnonzero(~is_sc), size=n_drop, replace=False)
    keep_u = np.ones(n, dtype=bool)
    keep_u[drop_u] = False
    return idx, kept, keep, keep_u, n_drop


def estimate(E, np, D, mask, wcells, w_value, lam):
    """GA (lambda = 0) or tempered GA-w on the cells in mask, with weight w_value ** lam on wcells."""
    X, end_of, scored, n_ends = D['X'], D['end_of'], D['scored'], D['n_ends']
    pos = np.flatnonzero(mask)
    inv = np.full(mask.shape[0], -1, dtype=np.int64)
    inv[pos] = np.arange(len(pos), dtype=np.int64)
    sc = inv[scored]
    if np.any(sc < 0):
        raise RuntimeError('a scored cell was dropped')
    w = np.ones(len(pos), dtype=np.float64)
    if lam > 0:
        w[inv[wcells]] = float(w_value) ** lam
    d, i = POOL.embed_search(E, np, X[pos], w)
    return POOL.solve(E, np, d, i, w, w, end_of[pos], n_ends, lam > 0)[sc]


def run_part(E, np, D, r):
    idx, kept, keep, keep_u, n_drop = draw_masks(np, D, r)
    N_e, n_k = len(idx), len(kept)
    n_h = max(1, int(round(HALF * n_k)))
    out, sec = {}, {}
    t = time.time()
    if r['part'] == 'A':
        out['H_twin'] = estimate(E, np, D, keep_u, kept, 1.0, 0.0)
        out['H_obs'] = np.stack([estimate(E, np, D, keep, kept, N_e / float(n_k), lam) for lam in LAMBDAS])
        sec['draw'] = round(time.time() - t, 3)
    reps, bs = [], list(PARTS[r['part']])
    t = time.time()
    for b in bs:
        half = np.sort(stream(np, r['seed'], 1, b).choice(kept, size=n_h, replace=False))
        m = keep.copy()
        m[kept] = False
        m[half] = True
        reps.append(np.stack([estimate(E, np, D, m, half, N_e / float(n_h), lam) for lam in LAMBDAS]))
    out['H_rep'] = np.stack(reps).astype(np.float32)
    out['b'] = np.asarray(bs, dtype=np.int32)
    sec['replicates'] = round(time.time() - t, 3)
    meta = dict(task=r['task'], cohort=r['cohort'], end=r['end'], f=r['f'], draw=r['draw'], part=r['part'],
                seed=str(r['seed']), N_e=int(N_e), n_k=int(n_k), n_h=int(n_h), n_drop=int(n_drop),
                lambdas=list(LAMBDAS),
                n_nan={k: int(np.isnan(v).sum()) for k, v in out.items() if k.startswith('H_')}, seconds=sec)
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
            cache[r['cohort']] = MAIN.load_mat(np, a.data_dir, r['cohort'])
        t = time.time()
        res, meta = run_part(E, np, cache[r['cohort']], r)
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
    env = os.environ.get
    p = sub.add_parser('full')
    p.add_argument('--cohort', required=True)
    p.add_argument('--data-dir', default=env('FW_DATA'))
    p.add_argument('--engine', default=env('FW_ENGINE'))
    p.add_argument('--out', default=env('FW_OUT'))
    p = sub.add_parser('run')
    p.add_argument('--tasks', required=True)
    p.add_argument('--shard', required=True)
    p.add_argument('--index', type=int)
    p.add_argument('--data-dir', default=env('FW_DATA'))
    p.add_argument('--engine', default=env('FW_ENGINE'))
    p.add_argument('--out', default=env('FW_OUT'))
    p = sub.add_parser('plan')
    p.add_argument('--master', required=True)
    p.add_argument('--data-dir', default=env('FW_DATA'))
    p.add_argument('--out', required=True)
    p = sub.add_parser('pack')
    p.add_argument('--tasks', required=True)
    p.add_argument('--cost', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--budget-s', type=float, default=1800.0)
    a = ap.parse_args()
    if a.cmd == 'full':
        POOL.cmd_full(a)
    elif a.cmd == 'run':
        cmd_run(a)
    elif a.cmd == 'plan':
        cmd_plan(a)
    else:
        cmd_pack(a)


if __name__ == '__main__':
    main()
