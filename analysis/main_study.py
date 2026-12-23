"""Main study, 15-cell lists: thins one terminal population at a time and computes the unweighted, uniform and weighted answers."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

CONTRACT = dict(OPENBLAS_CORETYPE='Haswell', NUMBA_CPU_NAME='haswell', NUMBA_CPU_FEATURES='',
                NPY_DISABLE_CPU_FEATURES='AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR')
THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
COHORTS = ('blood_transplanted', 'blood_cytokine_culture', 'blood_lsk_culture', 'reprogramming', 'ventral_midbrain', 'cord_blood',) + ('blood_in_vitro', 'reprogramming_2', 'human_lung', 'mouse_marrow_2', 'cancer_persisters', 'zebrafish_brain', 'postnatal_forebrain', 'brain_organoid', 'lung_tumour', 'mouse_marrow_1', 'human_marrow', 'pancreas', 'lung_regeneration', 'hippocampus', 'muscle', 't_cells',)
FRACTIONS = (0.5, 0.2, 0.1, 0.05)
DRAWS = 12
MIN_CELLS = 200          # every terminal population with at least 200 unscored cells is thinned ...
MIN_CELLS_F005 = 400     # ... and at f = 0.05 only those with at least 400
N_COMPS = 50
K = 15
TOL = 1e-12


def contract_problems():
    bad = [k for k, v in CONTRACT.items() if os.environ.get(k) != v]
    bad += [k for k in THREAD_VARS if os.environ.get(k) != '1']
    return bad


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_engine(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location('engine', str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not getattr(mod, 'HAS_PYAMG', False):
        raise SystemExit('pyamg is not importable: the engine would fall back to splu')
    return mod


def ftag(f):
    return '%g' % f


def task_id(cohort, pop, f, draw):
    return '%s_e%d_f%s_d%02d' % (cohort, pop, ftag(f), draw)


def unit_seed(cohort, pop, f, draw, master):
    msg = 'main|%s|%d|%s|%d|%s' % (cohort, pop, ftag(f), draw, master)
    return int.from_bytes(hashlib.sha256(msg.encode('ascii')).digest()[:8], 'big')


def eligible(np, data_dir, cohort):
    """{population: unscored cell count} for the populations the main study thins in this cohort, and n_cells."""
    z = np.load(Path(data_dir) / ('%s.npz' % cohort), allow_pickle=False)
    end_of = np.asarray(z['end_of'])
    n = int(z['X_shape'][0])
    sc = np.zeros(n, dtype=bool)
    sc[np.asarray(z['scored'])] = True
    counts = {}
    for e in range(int(z['n_ends'][0])):
        c = int(((end_of == e) & ~sc).sum())
        if c >= MIN_CELLS:
            counts[e] = c
    return counts, n


def load_mat(np, data_dir, cohort):
    """The prepared cohort: expression (CSR, float32), terminal labels, scored cells and fate count."""
    from scipy import sparse
    z = np.load(Path(data_dir) / ('%s.npz' % cohort), allow_pickle=False)
    X = sparse.csr_matrix((z['X_data'], z['X_indices'], z['X_indptr']),
                          shape=tuple(int(v) for v in z['X_shape']), dtype=np.float32)
    return dict(X=X, end_of=np.asarray(z['end_of'], dtype=np.int16), scored=np.asarray(z['scored'], dtype=np.int32),
                n_ends=int(z['n_ends'][0]))


def write_atomic(path, payload_fn):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp%d' % os.getpid())
    payload_fn(tmp)
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def ga(E, np, X, keep, end_of, scored, n_ends, pop=None, w_pop=None):
    """Graph absorption on the kept cells; with w_pop, the kept cells of `pop` carry weight w_pop."""
    pos = np.flatnonzero(keep)
    inv = np.full(keep.shape[0], -1, dtype=np.int64)
    inv[pos] = np.arange(len(pos), dtype=np.int64)
    sc = inv[scored]
    if np.any(sc < 0):
        raise RuntimeError('a scored cell was dropped')
    eo = end_of[pos]
    w = np.ones(len(pos), dtype=np.float64)
    if w_pop is not None:
        w[eo == pop] = float(w_pop)
    coords = E.weighted_pca(X[pos], w, n_comps=N_COMPS)
    if w_pop is None:
        k_fetch = K + 1
        variant = 'binary'
    else:
        k_fetch = min(len(pos), max(20, int(math.ceil((K - 1) / max(float(w.min()), 1e-9))) + 5))
        variant = 'hard_cut'
    d, i = E.exact_knn(coords, k_fetch)
    S = E.build_symmetric_kernel(d, i, w, variant, k=K)
    H = E.solve_absorbing_rev(S, w, eo, n_ends, tol=TOL)[sc]
    return H, S


def run_draw(E, np, D, cohort, pop, f, draw, seed):
    X, end_of, scored, n_ends = D['X'], D['end_of'], D['scored'], D['n_ends']
    n = X.shape[0]
    is_scored = np.zeros(n, dtype=bool)
    is_scored[scored] = True
    idx_bg = np.flatnonzero(~is_scored)
    rng = np.random.default_rng(seed)
    idx_e = np.flatnonzero((end_of == pop) & (~is_scored))
    n_orig = int(len(idx_e))
    n_keep = max(2, int(round(float(f) * n_orig)))
    chosen = rng.choice(idx_e, size=n_keep, replace=False)
    keep = np.ones(n, dtype=bool)
    keep[idx_e] = False
    keep[chosen] = True
    n_drop = int(n - keep.sum())
    drop_u = rng.choice(idx_bg, size=n_drop, replace=False)
    keep_u = np.ones(n, dtype=bool)
    keep_u[drop_u] = False
    w_exact = n_orig / float(n_keep)
    w_nom = 1.0 / float(f)
    out, sec = {}, {}
    t = time.time()
    out['H_twin'], _ = ga(E, np, X, keep_u, end_of, scored, n_ends)
    sec['twin'] = time.time() - t
    t = time.time()
    out['H_ga'], _ = ga(E, np, X, keep, end_of, scored, n_ends)
    sec['ga'] = time.time() - t
    t = time.time()
    out['H_gaw'], _ = ga(E, np, X, keep, end_of, scored, n_ends, pop, w_exact)
    sec['gaw'] = time.time() - t
    if abs(w_exact - w_nom) > 1e-12:
        t = time.time()
        out['H_gawn'], _ = ga(E, np, X, keep, end_of, scored, n_ends, pop, w_nom)
        sec['gawn'] = time.time() - t
    meta = dict(task=task_id(cohort, pop, f, draw), cohort=cohort, pop=int(pop), f=float(f), draw=int(draw),
                seed=str(seed), n_cells=int(n), n_orig=n_orig, n_keep=n_keep, n_drop=n_drop, w_exact=w_exact,
                w_nom=w_nom, nominal_computed='H_gawn' in out,
                n_nan={k: int(np.isnan(v).any(axis=1).sum()) for k, v in out.items()},
                seconds={k: round(v, 3) for k, v in sec.items()})
    return out, meta


def setting_record(np, scipy, sklearn):
    cpu = ''
    try:
        with open('/proc/cpuinfo') as fh:
            cpu = next((ln.split(':', 1)[1].strip() for ln in fh if ln.startswith('model name')), '')
    except OSError:
        pass
    import pyamg
    rec = dict(threads=1, cores_per_worker=1, python=platform.python_version(), numpy=np.__version__,
               scipy=scipy.__version__, sklearn=sklearn.__version__, pyamg=pyamg.__version__,
               cpu=cpu)
    rec.update(CONTRACT)
    return rec


def cmd_plan(a):
    import numpy as np
    rows = []
    for c in COHORTS:
        counts, n = eligible(np, a.data_dir, c)
        for pop in sorted(counts):
            for f in FRACTIONS:
                if f == 0.05 and counts[pop] < MIN_CELLS_F005:
                    continue
                for d in range(DRAWS):
                    rows.append((task_id(c, pop, f, d), c, pop, ftag(f), d, n, counts[pop],
                                 unit_seed(c, pop, f, d, a.master)))
    with open(a.out, 'w') as fh:
        fh.write('task\tcohort\tpop\tf\tdraw\tn_cells\tn_pop\tseed\n')
        for r in rows:
            fh.write('\t'.join(str(v) for v in r) + '\n')
    print('planned %d draws in %d units' % (len(rows), len(rows) // DRAWS))


def read_tasks(path):
    rows = []
    with open(path) as fh:
        head = fh.readline().rstrip('\n').split('\t')
        for line in fh:
            v = dict(zip(head, line.rstrip('\n').split('\t')))
            v['pop'], v['draw'], v['n_cells'], v['n_pop'] = int(v['pop']), int(v['draw']), int(v['n_cells']), int(v['n_pop'])
            v['f'] = float(v['f'])
            v['seed'] = int(v['seed'])
            rows.append(v)
    return rows


def cmd_pack(a):
    cost = json.load(open(a.cost))   # seconds per arm = alpha * n_kept ** beta; times arms and a safety factor
    rows = read_tasks(a.tasks)

    def est(r):
        n_keep = max(2, int(round(r['f'] * r['n_pop'])))
        n = r['n_cells'] - r['n_pop'] + n_keep
        return cost['factor'] * cost['arms'] * cost['alpha'] * float(n) ** cost['beta']

    rows.sort(key=lambda r: (-est(r), r['task']))
    shards = []   # first-fit decreasing on estimated seconds; a draw longer than the budget gets its own shard
    for r in rows:
        e = est(r)
        for s in shards:
            if s[0] + e <= a.budget_s:
                s[0] += e
                s[1].append(r['task'])
                break
        else:
            shards.append([e, [r['task']]])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'shards.tsv', 'w') as fh:
        fh.write('index\test_s\ttasks\n')
        for i, (e, ts) in enumerate(shards, 1):
            fh.write('%d\t%.0f\t%s\n' % (i, e, ','.join(sorted(ts))))
    tot = sum(s[0] for s in shards)
    print('packed %d draws into %d shards; estimated %.1f core-h; largest shard %.0f s'
          % (len(rows), len(shards), tot / 3600.0, max(s[0] for s in shards)))


def prepare_run(a):
    bad = contract_problems()
    if bad:
        raise SystemExit('reproducibility contract not set: %s' % ', '.join(bad))
    import numpy as np
    import scipy
    import sklearn
    E = load_engine(a.engine)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = setting_record(np, scipy, sklearn)
    sp = out / 'setting.json'
    if not sp.exists():
        write_atomic(sp, lambda p: p.write_text(json.dumps(rec, indent=1)))
    return np, E, out, rec


def cmd_full(a):
    np, E, out, rec = prepare_run(a)
    dest = out / 'full' / ('%s.npz' % a.cohort)
    if dest.exists():
        print('exists', dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    D = load_mat(np, a.data_dir, a.cohort)
    t = time.time()
    H, _ = ga(E, np, D['X'], np.ones(D['X'].shape[0], dtype=bool), D['end_of'], D['scored'], D['n_ends'])
    meta = dict(cohort=a.cohort, n_cells=int(D['X'].shape[0]), n_ends=int(D['n_ends']), seconds=round(time.time() - t, 3),
                n_nan=int(np.isnan(H).any(axis=1).sum()))
    def _w(p):
        with open(p, 'wb') as fh:
            np.savez(fh, H_full=H, scored=D['scored'], meta=json.dumps(meta))
    write_atomic(dest, _w)
    print(json.dumps(meta))


def cmd_run(a):
    np, E, out, rec = prepare_run(a)
    tasks = {r['task']: r for r in read_tasks(a.tasks)}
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
        dest = out / 'draws' / r['cohort'] / ('%s.npz' % name)
        if dest.exists():
            continue
        if Path(a.pause).exists():
            print('PAUSE present; stopping before', name)
            break
        dest.parent.mkdir(parents=True, exist_ok=True)
        if r['cohort'] not in loaded:
            loaded.clear()
            loaded[r['cohort']] = load_mat(np, a.data_dir, r['cohort'])
        D = loaded[r['cohort']]
        t = time.time()
        arrs, meta = run_draw(E, np, D, r['cohort'], r['pop'], r['f'], r['draw'], r['seed'])
        meta['seconds_total'] = round(time.time() - t, 3)
        meta['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        def _w(p, arrs=arrs, meta=meta):
            with open(p, 'wb') as fh:
                np.savez(fh, meta=json.dumps(meta), **arrs)
        write_atomic(dest, _w)
        print(json.dumps(dict(task=name, s=meta['seconds_total'], nan=meta['n_nan'])), flush=True)


def cmd_gate(a):
    """GA-w from this runner against fateweight.fate_probabilities on the same thinned draw."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(a.fateweight_src))
    import fateweight as fw
    E = load_engine(a.engine)
    D = load_mat(np, a.data_dir, a.cohort)
    X, end_of, scored, n_ends = D['X'], D['end_of'], D['scored'], D['n_ends']
    n = X.shape[0]
    seed = unit_seed(a.cohort, a.pop, a.f, a.draw, a.master)
    is_scored = np.zeros(n, dtype=bool)
    is_scored[scored] = True
    rng = np.random.default_rng(seed)
    idx_e = np.flatnonzero((end_of == a.pop) & (~is_scored))
    n_orig = len(idx_e)
    n_keep = max(2, int(round(a.f * n_orig)))
    chosen = rng.choice(idx_e, size=n_keep, replace=False)
    keep = np.ones(n, dtype=bool)
    keep[idx_e] = False
    keep[chosen] = True
    t = time.time()
    H_run, S_run = ga(E, np, X, keep, end_of, scored, n_ends, a.pop, n_orig / float(n_keep))
    t_run = time.time() - t
    pos = np.flatnonzero(keep)
    eo = end_of[pos]
    obs = pd.DataFrame(index=[str(i) for i in pos])
    obs['end'] = pd.Series([('E%d' % e) if e >= 0 else np.nan for e in eo], index=obs.index, dtype=object)
    obs['grp'] = np.where(eo == a.pop, 'thin', 'rest')
    A = ad.AnnData(X=X[pos].astype(np.float64), obs=obs)
    t = time.time()
    fw.fate_probabilities(A, group_key='grp', inclusion_fractions={'thin': n_keep / float(n_orig), 'rest': 1.0},
                          terminal_key='end', terminal_states=['E%d' % e for e in range(n_ends)], store_graph=True)
    t_pkg = time.time() - t
    inv = np.full(n, -1, dtype=np.int64)
    inv[pos] = np.arange(len(pos))
    H_pkg = np.asarray(A.obsm['fateweight_probs'])[inv[scored]]
    adj = A.obsp['fateweight_adjacency']
    same_graph = int(((adj != 0).astype(np.int8) != (S_run != 0).astype(np.int8)).nnz) == 0
    diff = np.abs(H_pkg - H_run)
    res = dict(cohort=a.cohort, pop=a.pop, f=a.f, draw=a.draw, n_kept=int(len(pos)), same_graph=same_graph,
               max_abs_diff=float(np.nanmax(diff)), nan_run=int(np.isnan(H_run).any(axis=1).sum()),
               nan_pkg=int(np.isnan(H_pkg).any(axis=1).sum()), seconds_runner=round(t_run, 2),
               seconds_package=round(t_pkg, 2), package=getattr(fw, '__version__', '?'))
    print(json.dumps(res))


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', type=Path, default=Path(os.environ.get('FW_DATA', here / 'data')))
    ap.add_argument('--engine', type=Path, default=Path(os.environ.get('FW_ENGINE', here / 'engine.py')))
    ap.add_argument('--out', type=Path, default=Path(os.environ.get('FW_OUT', here / 'out')))
    ap.add_argument('--pause', type=Path, default=Path(os.environ.get('FW_PAUSE', here / 'PAUSE')))
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--master', required=True)
    p.add_argument('--out', dest='out', type=Path, required=True)
    p = sub.add_parser('pack')
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--cost', type=Path, required=True)
    p.add_argument('--budget-s', type=float, default=1500.0)
    p.add_argument('--out', dest='out', type=Path, required=True)
    p = sub.add_parser('full')
    p.add_argument('--cohort', required=True)
    p = sub.add_parser('run')
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--shard', type=Path, required=True)
    p.add_argument('--index', type=int, default=None)
    p = sub.add_parser('gate')
    p.add_argument('--cohort', required=True)
    p.add_argument('--pop', type=int, required=True)
    p.add_argument('--f', type=float, required=True)
    p.add_argument('--draw', type=int, default=0)
    p.add_argument('--master', default='gate')
    p.add_argument('--fateweight-src', type=Path, required=True)
    a = ap.parse_args()
    dict(plan=cmd_plan, pack=cmd_pack, full=cmd_full, run=cmd_run, gate=cmd_gate)[a.cmd](a)
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
