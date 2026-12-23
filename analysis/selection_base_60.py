"""Selection inside a gate: shared functions with 60-cell lists."""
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
import progenitors_60 as POOL  # noqa: E402  (the progenitor study with 60-cell lists: progenitors_base.py with 64 fetched, 60-cell lists)

COHORTS = ('blood_transplanted', 'blood_cytokine_culture', 'blood_lsk_culture', 'reprogramming', 'ventral_midbrain', 'cord_blood')
F_KEEP = 0.2
DRAWS = 6
REGIMES = ('MAR_rand', 'MAR_weak', 'orth_1.5', 'orth_3.0', 'orth_hard', 'mat_+0.5', 'mat_+1.0', 'mat_+1.5',
           'mat_+2.0', 'mat_+3.0', 'mat_hard_core', 'mat_-1.5', 'mat_-3.0')
HARD_PI = 0.95
PI_CLIP = (1e-4, 1.0)
KS = (2, 3, 5)
NOISY_R2 = 0.5
N_REF = (200, 500)
N_PCS_PROP = 10
FOLDS = 5
CAP = 10.0
PARTS = ('A', 'B', 'C', 'D')


def regime_spec(name):
    """(axis, kind, slope) of a regime."""
    if name == 'MAR_rand':
        return 'rand', 'flat', 0.0
    if name == 'MAR_weak':
        return 'rand', 'logit', 0.15
    axis, tag = name.split('_', 1)
    if tag in ('hard', 'hard_core'):
        return axis, 'hard', None
    return axis, 'logit', float(tag)


def oracle_defined(regime):
    return regime_spec(regime)[1] == 'logit'


def searches(regime, part):
    return {'A': 3 + (1 if oracle_defined(regime) else 0), 'B': 3, 'C': 3, 'D': 4}[part]


def task_id(cohort, regime, draw, part):
    return '%s_%s_d%02d_%s' % (cohort, regime, draw, part)


def unit_seed(cohort, regime, draw, master):
    h = hashlib.sha256(('selection_dev|%s|%s|%d|%s' % (cohort, regime, draw, master)).encode()).digest()
    return int.from_bytes(h[:8], 'big')


def sets_path(sets_dir, cohort):
    return Path(sets_dir) / ('%s.npz' % cohort)


def cmd_prep(a):
    """The gate's cells and axes, from GA's graph of the full snapshot (all rows)."""
    np, E, _, rec = MAIN.prepare_run(argparse.Namespace(engine=a.engine, out=a.sets))
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve
    D = MAIN.load_mat(np, a.data_dir, a.cohort)
    z = np.load(Path(a.data_dir) / ('%s.npz' % a.cohort), allow_pickle=False)
    gate = int(z['sel_ends'][0])
    X, end_of, scored = D['X'], D['end_of'], D['scored']
    n = X.shape[0]
    t = time.time()
    one = np.ones(n, dtype=np.float64)
    coords = E.weighted_pca(X, one, n_comps=MAIN.N_COMPS)
    d, i = E.exact_knn(coords, min(n, POOL.K_FETCH))
    S = E.build_symmetric_kernel(d, i, one, 'binary', k=MAIN.K).tocsr()
    is_sc = np.zeros(n, dtype=bool)
    is_sc[scored] = True
    if is_sc[end_of == gate].any():
        raise SystemExit('a scored cell lies in the gate')
    G = np.flatnonzero(end_of == gate).astype(np.int64)
    tr = np.flatnonzero(end_of < 0)
    SG = S[G]
    b_deg = np.asarray(SG[:, tr].sum(axis=1), dtype=np.float64).ravel()
    Sgg = SG[:, G].tocsr()
    d_in = np.asarray(Sgg.sum(axis=1), dtype=np.float64).ravel()
    d_tot = b_deg + d_in
    b_frac = np.divide(b_deg, d_tot, out=np.zeros(len(G)), where=d_tot > 0)
    # Cells that can reach the boundary inside the gate: components of the gate's graph that hold a boundary cell.
    n_comp, lab = connected_components(Sgg, directed=False)
    has_b = np.zeros(n_comp, dtype=bool)
    has_b[lab[b_deg > 0]] = True
    reach = has_b[lab] & (d_tot > 0)
    tau = np.full(len(G), np.nan)
    r = np.flatnonzero(reach)
    if len(r):
        L = (sparse.diags(d_tot[r]) - Sgg[r][:, r]).tocsc()
        tau[r] = spsolve(L, d_tot[r])
    fin = np.isfinite(tau)
    tau = np.where(fin, np.maximum(tau, 1.0), (np.max(tau[fin]) + 1.0) if fin.any() else 1.0)
    lt = np.log1p(tau)
    z_mat = (lt - lt.mean()) / max(float(lt.std()), 1e-12)
    C = np.asarray(coords[G], dtype=np.float64)
    C = C - C.mean(axis=0, keepdims=True)
    B = np.column_stack([np.ones(len(G)), z_mat, b_frac])
    coef = np.linalg.lstsq(B, C, rcond=None)[0]
    Rm = C - B @ coef
    v = np.linalg.svd(Rm, full_matrices=False)[2][0]
    v = v if v[np.argmax(np.abs(v))] >= 0 else -v
    zo = Rm @ v
    z_orth = (zo - zo.mean()) / max(float(zo.std()), 1e-12)
    meta = dict(cohort=a.cohort, n_cells=int(n), gate=gate, n_gate=int(len(G)), n_unreachable=int((~reach).sum()),
                corr_mat_orth=float(np.corrcoef(z_mat, z_orth)[0, 1]),
                corr_mat_bfrac=float(np.corrcoef(z_mat, b_frac)[0, 1]),
                share_boundary=float((b_deg > 0).mean()), seconds=round(time.time() - t, 3))
    dest = sets_path(a.sets, a.cohort)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def _w(p):
        with open(p, 'wb') as fh:
            np.savez(fh, G=G.astype(np.int32), z_mat=z_mat, z_orth=z_orth, b_frac=b_frac, tau=tau,
                     meta=json.dumps(meta))
    MAIN.write_atomic(dest, _w)
    print(json.dumps(meta))


def load_sets(np, sets_dir, cohort):
    with np.load(sets_path(sets_dir, cohort), allow_pickle=False) as z:
        sets = {k: np.asarray(z[k]) for k in z.files if k != 'meta'}
        meta = json.loads(str(z['meta']))
    return sets, meta


def cmd_plan(a):
    import numpy as np
    rows = []
    for c in COHORTS:
        _, meta = load_sets(np, a.sets, c)
        for reg in REGIMES:
            for dr in range(DRAWS):
                seed = unit_seed(c, reg, dr, a.master)
                for part in PARTS:
                    rows.append((task_id(c, reg, dr, part), c, meta['gate'], reg, dr, part, meta['n_cells'],
                                 meta['n_gate'], seed))
    with open(a.out, 'w') as fh:
        fh.write('task\tcohort\tgate\tregime\tdraw\tpart\tn_cells\tn_gate\tseed\n')
        for r in rows:
            fh.write('\t'.join(str(v) for v in r) + '\n')
    print('planned %d parts of %d draws in %d units' % (len(rows), len(rows) // len(PARTS),
                                                        len(COHORTS) * len(REGIMES)))


def read_tasks(path):
    rows = []
    with open(path) as fh:
        head = fh.readline().rstrip('\n').split('\t')
        for line in fh:
            v = dict(zip(head, line.rstrip('\n').split('\t')))
            for k in ('gate', 'draw', 'n_cells', 'n_gate', 'seed'):
                v[k] = int(v[k])
            rows.append(v)
    return rows


def cmd_pack(a):
    """First-fit decreasing on estimated seconds: (alpha n^beta) per search, times the part's searches."""
    cost = json.load(open(a.cost))
    rows = read_tasks(a.tasks)

    def est(r):
        n_kept = r['n_cells'] - (1.0 - F_KEEP) * r['n_gate']
        return cost['factor'] * searches(r['regime'], r['part']) * cost['alpha'] * n_kept ** cost['beta']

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


def logistic_pi(np, z, slope, f):
    lo, hi = -40.0, 40.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        p = 1.0 / (1.0 + np.exp(-np.clip(slope * z + mid, -50.0, 50.0)))
        if float(p.mean()) < f:
            lo = mid
        else:
            hi = mid
    p = 1.0 / (1.0 + np.exp(-np.clip(slope * z + 0.5 * (lo + hi), -50.0, 50.0)))
    return np.clip(p, PI_CLIP[0], PI_CLIP[1])


def hard_pi(np, z, f):
    m = int(round(f * len(z) / HARD_PI))
    top = np.argsort(-z, kind='stable')[:m]
    pi = np.zeros(len(z))
    pi[top] = HARD_PI
    return pi


def draw_design(np, D, sets, r):
    """The design's kept gate cells, the twin's keep mask, the covariates and the reference cells."""
    n = D['X'].shape[0]
    G = sets['G'].astype(np.int64)
    N = len(G)
    axis, kind, slope = regime_spec(r['regime'])
    g_noise = stream(np, r['seed'], 1)
    a_rand = g_noise.standard_normal(N)
    eps = g_noise.standard_normal(N)
    z = a_rand if axis == 'rand' else np.asarray(sets['z_' + axis], dtype=np.float64)
    if kind == 'flat':
        pi = np.full(N, F_KEEP)
    elif kind == 'logit':
        pi = logistic_pi(np, z, slope, F_KEEP)
    else:
        pi = hard_pi(np, z, F_KEEP)
    g_design = stream(np, r['seed'], 0)
    kept_loc = np.flatnonzero(g_design.random(N) < pi)
    keep = np.ones(n, dtype=bool)
    keep[G] = False
    keep[G[kept_loc]] = True
    is_sc = np.zeros(n, dtype=bool)
    is_sc[D['scored']] = True
    n_drop = N - len(kept_loc)
    drop_u = g_design.choice(np.flatnonzero(~is_sc), size=n_drop, replace=False)
    keep_u = np.ones(n, dtype=bool)
    keep_u[drop_u] = False
    cov_noisy = np.sqrt(NOISY_R2) * z + np.sqrt(1.0 - NOISY_R2) * eps
    ref = stream(np, r['seed'], 2).choice(N, size=min(max(N_REF), N), replace=False)
    return dict(G=G, N=N, z=z, cov_noisy=cov_noisy, pi=pi, kept_loc=kept_loc, keep=keep, keep_u=keep_u,
                n_drop=int(n_drop), ref=ref)


def cap_normalise(np, w, N):
    """Scale to sum N, cap at CAP times N / len(w), and spread the excess over the uncapped cells (exact)."""
    w = np.asarray(w, dtype=np.float64)
    M = CAP * N / float(len(w))
    ws = np.sort(w)[::-1]
    tail = np.cumsum(ws[::-1])[::-1]
    j = np.arange(len(ws))
    s = (N - j * M) / tail
    ok = (s * ws <= M * (1.0 + 1e-12)) & (N - j * M > 0)
    jj = int(np.argmax(ok))
    out = np.minimum(s[jj] * w, M)
    return out, dict(n_capped=jj, max_ratio=float(out.max() / (N / float(len(w)))),
                     ess=float(out.sum() ** 2 / (out ** 2).sum()))


def subgate_w(np, cov, kept_loc, N, k):
    edges = np.quantile(cov, np.linspace(0.0, 1.0, k + 1)[1:-1])
    b_all = np.searchsorted(edges, cov, side='right')
    b_kept = b_all[kept_loc]
    Nb = np.bincount(b_all, minlength=k).astype(np.float64)
    nb = np.bincount(b_kept, minlength=k).astype(np.float64)
    w, info = cap_normalise(np, Nb[b_kept] / nb[b_kept], N)
    info['empty_bins'] = int((nb == 0).sum())
    return w, info


def propensity_features(np, E, X, G, kept_loc, ref):
    rows = np.concatenate([G[kept_loc], G[ref]])
    Z = np.asarray(E.weighted_pca(X[rows], np.ones(len(rows)), n_comps=N_PCS_PROP), dtype=np.float64)
    sd = Z.std(axis=0)
    return (Z - Z.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def fold_ids(np, seed, n_ref, n_pos, n_neg):
    g = stream(np, seed, 3, n_ref)
    f = np.empty(n_pos + n_neg, dtype=np.int64)
    f[:n_pos] = g.permutation(n_pos) % FOLDS
    f[n_pos:] = g.permutation(n_neg) % FOLDS
    return f


def make_model(kind):
    if kind == 'l':
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=1.0, max_iter=5000)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=20,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


def propensity_w(np, Z, n_pos, folds, kind, N):
    from scipy.stats import rankdata
    y = np.r_[np.ones(n_pos), np.zeros(len(Z) - n_pos)]
    p = np.empty(len(Z))
    for k in range(FOLDS):
        te = folds == k
        m = make_model(kind)
        m.fit(Z[~te], y[~te])
        p[te] = m.predict_proba(Z[te])[:, 1]
    rk = rankdata(p)
    auc = float((rk[:n_pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * (len(Z) - n_pos)))
    pk = np.clip(p[:n_pos], 1e-6, 1.0 - 1e-6)
    w, info = cap_normalise(np, (1.0 - pk) / pk, N)
    info['auc'] = auc
    return w, info


def run_part(E, np, D, sets, r):
    X, end_of, scored, n_ends = D['X'], D['end_of'], D['scored'], D['n_ends']
    dz = draw_design(np, D, sets, r)
    out, sec, info = {}, {}, {}

    def kept(mask):
        pos = np.flatnonzero(mask)
        inv = np.full(mask.shape[0], -1, dtype=np.int64)
        inv[pos] = np.arange(len(pos), dtype=np.int64)
        sc = inv[scored]
        if np.any(sc < 0):
            raise RuntimeError('a scored cell was dropped')
        return pos, sc, inv

    pos, sc, inv = kept(dz['keep'])
    eo = end_of[pos]
    kept_pos = inv[dz['G'][dz['kept_loc']]]
    N, nk = dz['N'], len(dz['kept_loc'])

    def weighted(name, w_kept):
        w = np.ones(len(pos), dtype=np.float64)
        w[kept_pos] = w_kept
        t = time.time()
        d, i = POOL.embed_search(E, np, X[pos], w)
        out['H_' + name] = POOL.solve(E, np, d, i, w, w, eo, n_ends, True)[sc]
        sec[name] = round(time.time() - t, 3)

    part = r['part']
    if part == 'A':
        pos_u, sc_u, _ = kept(dz['keep_u'])
        one_u = np.ones(len(pos_u), dtype=np.float64)
        t = time.time()
        d, i = POOL.embed_search(E, np, X[pos_u], one_u)
        out['H_twin'] = POOL.solve(E, np, d, i, one_u, one_u, end_of[pos_u], n_ends, False)[sc_u]
        sec['twin'] = round(time.time() - t, 3)
        one = np.ones(len(pos), dtype=np.float64)
        t = time.time()
        d, i = POOL.embed_search(E, np, X[pos], one)
        out['H_none'] = POOL.solve(E, np, d, i, one, one, eo, n_ends, False)[sc]
        sec['none'] = round(time.time() - t, 3)
        weighted('gate', np.full(nk, N / float(nk)))
        if oracle_defined(r['regime']):
            w, info['oracle'] = cap_normalise(np, 1.0 / dz['pi'][dz['kept_loc']], N)
            weighted('oracle', w)
    elif part in ('B', 'C'):
        cov = dz['z'] if part == 'B' else dz['cov_noisy']
        for k in KS:
            name = 'sg%d%s' % (k, 'x' if part == 'B' else 'n')
            w, info[name] = subgate_w(np, cov, dz['kept_loc'], N, k)
            weighted(name, w)
    else:
        for n_ref in N_REF:
            ref = dz['ref'][:n_ref]
            t = time.time()
            Z = propensity_features(np, E, X, dz['G'], dz['kept_loc'], ref)
            folds = fold_ids(np, r['seed'], n_ref, nk, len(ref))
            sec['features%d' % n_ref] = round(time.time() - t, 3)
            for kind in ('l', 'g'):
                name = 'p%s%d' % (kind, n_ref)
                t = time.time()
                w, info[name] = propensity_w(np, Z, nk, folds, kind, N)
                sec['fit_' + name] = round(time.time() - t, 3)
                weighted(name, w)
    meta = dict(task=r['task'], cohort=r['cohort'], gate=r['gate'], regime=r['regime'], draw=r['draw'], part=part,
                seed=str(r['seed']), n_gate=int(N), n_kept_gate=int(nk), n_drop=dz['n_drop'], n_kept=int(len(pos)),
                weights=info, n_nan={k: int(np.isnan(v).any(axis=1).sum()) for k, v in out.items()},
                seconds=sec)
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
        res, meta = run_part(E, np, D, sets, r)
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
    p = sub.add_parser('prep')
    p.add_argument('--cohort', required=True)
    p.add_argument('--data-dir', default=env('FW_DATA'))
    p.add_argument('--engine', default=env('FW_ENGINE'))
    p.add_argument('--sets', default=env('FW_SELECTION_SETS'))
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
    p.add_argument('--sets', default=env('FW_SELECTION_SETS'))
    p.add_argument('--out', default=env('FW_OUT'))
    p = sub.add_parser('plan')
    p.add_argument('--master', required=True)
    p.add_argument('--sets', default=env('FW_SELECTION_SETS'))
    p.add_argument('--out', required=True)
    p = sub.add_parser('pack')
    p.add_argument('--tasks', required=True)
    p.add_argument('--cost', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--budget-s', type=float, default=1800.0)
    a = ap.parse_args()
    if a.cmd == 'prep':
        cmd_prep(a)
    elif a.cmd == 'full':
        POOL.cmd_full(a)
    elif a.cmd == 'run':
        cmd_run(a)
    elif a.cmd == 'plan':
        cmd_plan(a)
    else:
        cmd_pack(a)


if __name__ == '__main__':
    main()
