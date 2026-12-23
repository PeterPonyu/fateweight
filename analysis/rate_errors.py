"""Weights computed from a recorded rate that is 1/3 to 3 times the true one, on the samples of the main study."""
import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FACTORS = (('0.333', 1 / 3.0), ('0.5', 0.5), ('0.667', 2 / 3.0), ('0.8', 0.8), ('1.25', 1.25), ('1.5', 1.5), ('2', 2.0), ('3', 3.0))
MIN_W = 1.01                                   # at or below it the arm is the unweighted answer
F_USED = {'A': (0.2, 0.5, 0.05), 'F': (0.2,), 'new': (0.2,)}
CHUNK_S = 600.0
SEC = {15: (1.98e-06, 1.473), 60: (2.16e-06, 1.476)}  # seconds per arm = a * n ** b, fitted to the draw-0 records of the main study and the main study with 60-cell lists


def group(cohort):
    """F, lineage-tracing datasets; A, atlas datasets; new, all others."""
    from main_study_analysis import FAMILIES
    return next((g for g, names in FAMILIES.items() if cohort in names), 'new')


def arms(w_exact, draw):
    out = [(t, w_exact / c) for t, c in FACTORS if w_exact / c >= MIN_W]
    return ([('1', w_exact)] if draw == 0 else []) + out


def cmd_plan(a):
    MAIN = importlib.import_module('main_study')
    rows = [r for r in MAIN.read_tasks(a.tasks) if r['f'] in F_USED[group(r['cohort'])]]
    chunks = []
    for k in (15, 60):
        for fam in ('new', 'A', 'F'):
            for f in F_USED[fam]:
                part, new = {}, []
                for r in rows:
                    if group(r['cohort']) == fam and r['f'] == f:
                        part.setdefault(r['cohort'], []).append(r)
                for c, rs in sorted(part.items()):
                    s, cur = 0.0, []
                    for r in rs:
                        n = r['n_cells'] - r['n_pop'] + int(round(f * r['n_pop']))
                        e = SEC[k][0] * float(n) ** SEC[k][1] * len(arms(1.0 / f, r['draw']))
                        if cur and s + e > CHUNK_S:
                            new.append((k, c, s, cur))
                            s, cur = 0.0, []
                        s, cur = s + e, cur + [r['task']]
                    new.append((k, c, s, cur))
                seen = {}
                for x in new:
                    seen[x[1]] = seen.get(x[1], 0) + 1
                    chunks.append((k, ('new', 'A', 'F').index(fam), F_USED[fam].index(f), seen[x[1]], x))
    # shorter lists first, then the primary family and rate; within them the cohorts take turns, so the largest never fills every core
    chunks = [x[4] for x in sorted(chunks, key=lambda x: x[:4] + (x[4][1],))]
    with open(a.out, 'w') as fh:
        fh.write('chunk\tk\tcohort\test_s\ttasks\n')
        for i, (k, c, s, ts) in enumerate(chunks, 1):
            fh.write('%d\t%d\t%s\t%.0f\t%s\n' % (i, k, c, s, ','.join(ts)))
    print('%d chunks, %d draws per length, about %.0f core-h' % (len(chunks), len(rows), sum(x[2] for x in chunks) / 3600.0))


def one_draw(mod, E, np, D, r):
    """The first lines of run_draw in the main study, which draw the kept cells, then one weighted answer per factor."""
    end_of, scored = D['end_of'], D['scored']
    n = D['X'].shape[0]
    is_scored = np.zeros(n, dtype=bool)
    is_scored[scored] = True
    rng = np.random.default_rng(r['seed'])
    idx_e = np.flatnonzero((end_of == r['pop']) & (~is_scored))
    n_orig = int(len(idx_e))
    n_keep = max(2, int(round(float(r['f']) * n_orig)))
    chosen = rng.choice(idx_e, size=n_keep, replace=False)
    keep = np.ones(n, dtype=bool)
    keep[idx_e] = False
    keep[chosen] = True
    out, sec, w_exact = {}, {}, n_orig / float(n_keep)
    for tag, w in arms(w_exact, r['draw']):
        t = time.time()
        H, _ = mod.ga(E, np, D['X'], keep, end_of, scored, D['n_ends'], r['pop'], w)
        out['H_c' + tag] = H if tag == '1' else H.astype(np.float32)
        sec[tag] = round(time.time() - t, 3)
    return out, dict(task=r['task'], cohort=r['cohort'], pop=r['pop'], f=r['f'], draw=r['draw'], n_orig=n_orig, n_keep=n_keep,
                     w_exact=w_exact, seconds=sec)


def cmd_run(a):
    MAIN = importlib.import_module('main_study')
    np, E, out, rec = MAIN.prepare_run(a)
    tasks = {r['task']: r for r in MAIN.read_tasks(a.tasks)}
    Path(a.claims).mkdir(parents=True, exist_ok=True)
    loaded = {}
    for ln in open(a.queue).read().splitlines()[1:]:
        i, k, c, _, names = ln.split('\t')
        if a.only and c not in a.only.split(','):
            continue
        if not (Path(a.data_dir) / ('%s.npz' % c)).exists():
            continue                                     # its data are not here yet: a later pass takes it
        try:
            os.mkdir(Path(a.claims) / i)
        except FileExistsError:
            continue
        k = int(k)
        mod = importlib.import_module({15: 'main_study', 60: 'main_study_60'}[k])
        assert mod.K == k and mod.TOL == 1e-12
        if c not in loaded:
            loaded.clear()
            loaded[c] = MAIN.load_mat(np, a.data_dir, c)
        dest = out / ('k%d' % k) / 'draws' / c
        dest.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for name in names.split(','):
            p = dest / ('%s.npz' % name)
            if p.exists():
                continue
            if Path(a.pause).exists():
                os.rmdir(Path(a.claims) / i)
                print('PAUSE before', name, flush=True)
                return
            arrs, meta = one_draw(mod, E, np, loaded[c], tasks[name])
            meta.update(k=k, finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))

            def _w(q, arrs=arrs, meta=meta):
                with open(q, 'wb') as fh:
                    np.savez(fh, meta=json.dumps(meta), **arrs)
            MAIN.write_atomic(p, _w)
        (Path(a.claims) / i / 'done').touch()
        print('chunk %s k%d %s %d draws %.0f s' % (i, k, c, len(names.split(',')), time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('plan')
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    r = sp.add_parser('run')
    for x in ('queue', 'tasks', 'claims', 'out'):
        r.add_argument('--' + x, type=Path, required=True)
    r.add_argument('--only')
    r.add_argument('--data-dir', type=Path, default=Path(os.environ.get('FW_DATA', HERE / 'data')))
    r.add_argument('--engine', type=Path, default=Path(os.environ.get('FW_ENGINE', HERE / 'engine.py')))
    r.add_argument('--pause', type=Path, default=Path(os.environ.get('FW_PAUSE', HERE / 'PAUSE')))
    a = ap.parse_args()
    {'plan': cmd_plan, 'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
