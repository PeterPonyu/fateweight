"""Physically sorted libraries against samples at the native shares and uniform samples of the same size."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'

# The seed bases of the two preparation runs are not included; they are read from the environment.
SEED_BASES = json.loads(os.environ.get('SORTED_SEED_BASES', '{}'))

# library, preparation run, index of the library within that run
LIBS = [('cancer_persisters', 'run_1', 0), ('marrow_lin_neg', 'run_1', 1), ('marrow_cd34_pos', 'run_1', 2), ('mouse_marrow_kit_pos', 'run_1', 3), ('fetal_liver_4', 'run_1', 4),
        ('fetal_liver_3', 'run_1', 5), ('fetal_liver_1', 'run_2', 0), ('fetal_liver_2', 'run_2', 0), ('crypt_lineage', 'run_2', 0), ('fetal_marrow_1', 'run_2', 0),
        ('fetal_marrow_2', 'run_2', 1), ('fetal_marrow_3', 'run_2', 2), ('fetal_marrow_4', 'run_2', 3), ('fetal_marrow_5', 'run_2', 4), ('fetal_marrow_6', 'run_2', 5),
        ('fetal_marrow_7', 'run_2', 6)]
LS = (15, 60)
R = 48
CAP = {15: 400, 60: 1600}
FLOOR = {15: 80, 60: 320}


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()[:8], 'big')


def k_pool(w, L):
    """The records' candidate pool for the weighted hard cut (L = 15), and its scaling for L = 60."""
    import numpy as np
    return int(min(CAP[L], max(FLOOR[L], math.ceil((L - 1.0) / max(float(np.min(w)), 1e-4)) + 20)))


def prepare(np, sp, path, code, origin, ci):
    """The library as the record's script prepared it: cells, ends, gates, target sizes, weights, evaluation cells."""
    z = np.load(path)
    X_all = sp.csr_matrix((z['X_data'], z['X_indices'], z['X_indptr']), shape=tuple(z['X_shape']), dtype=np.float32)
    if code == 'cancer_persisters':
        X_s = X_all
        eo_s = z['end_of'].astype(np.int32)
        g_s = eo_s.copy()
        scored_s = z['scored'].astype(np.int64)
        p_nat = z['p_unsorted'].astype(np.float64)
        K, G = 3, 3
    else:
        is_ref = z['is_ref'].astype(bool)
        s_idx = np.flatnonzero(~is_ref)
        X_s = X_all[s_idx].tocsr()
        eo_s = z['end_of'].astype(np.int32)[s_idx]
        g_s = z['gate_id'].astype(np.int32)[s_idx]
        scored_s = z['scored_strat'].astype(np.int64)
        p_nat = z['p_gate_native'].astype(np.float64)
        K = int(z['n_ends'][0])
        G = len(p_nat)
    p_nat = p_nat / p_nat.sum()
    n_seq = np.array([(g_s == g).sum() for g in range(G)], dtype=np.float64)
    n_prop_max = float(np.min(n_seq / p_nat))
    n_target = np.array([max(1, min(int(n_seq[g]), int(round(n_prop_max * p_nat[g])))) for g in range(G)],
                        dtype=np.int64)
    f_exact = n_target / n_seq
    if origin == 'run_1' and (g_s[scored_s] < 0).all():
        eval_local = scored_s
    else:
        rng_ev = np.random.default_rng(SEED_BASES[origin]['scored'] + ci + 1)
        ev_parts = []
        for g in range(G):
            sc_g = scored_s[g_s[scored_s] == g]
            if len(sc_g) == 0:
                continue
            cap_g = min(len(sc_g), max(1, int(round(0.60 * n_target[g]))))
            ev_parts.append(sc_g if len(sc_g) <= cap_g else np.sort(rng_ev.choice(sc_g, size=cap_g, replace=False)))
        if origin == 'run_2' and (g_s[scored_s] < 0).any():
            ev_parts.append(scored_s[g_s[scored_s] < 0])
        eval_local = np.sort(np.concatenate(ev_parts))
    return dict(X_s=X_s, eo_s=eo_s, g_s=g_s, scored_s=scored_s, p_nat=p_nat, n_seq=n_seq, n_target=n_target,
                f_exact=f_exact, K=K, G=G, eval_local=eval_local, origin=origin, ci=ci)


def target_keep(np, d, r):
    """Native-proportion draw r, exactly as run_draw of the record's script."""
    g_s, eval_local, n_target = d['g_s'], d['eval_local'], d['n_target']
    rng = np.random.default_rng(SEED_BASES[d['origin']]['native'] + (d['ci'] + 1) * 1000 + r)
    eval_set = set(eval_local.tolist())
    keep_parts = []
    ungated = np.flatnonzero(g_s < 0)
    if len(ungated):
        keep_parts.append(ungated)
    for g in range(d['G']):
        ev_g = eval_local[g_s[eval_local] == g]
        rem_g = np.array([i for i in np.flatnonzero(g_s == g) if i not in eval_set], dtype=np.int64)
        need = max(0, int(n_target[g]) - len(ev_g))
        if need > 0 and len(rem_g) > 0:
            pick = rng.choice(rem_g, size=min(need, len(rem_g)), replace=False)
            keep_parts.append(np.concatenate([ev_g, pick]))
        else:
            keep_parts.append(ev_g)
    return np.sort(np.concatenate(keep_parts))


def twin_keep(np, d, seed):
    """A uniform draw of the same size as every target: the cells every target keeps, plus a draw of the rest."""
    g_s, eval_local = d['g_s'], d['eval_local']
    n_keep = len(target_keep(np, d, 0))
    always = np.union1d(np.flatnonzero(g_s < 0), eval_local)
    rest = np.setdiff1d(np.arange(len(g_s)), always)
    rng = np.random.default_rng(seed)
    pick = rng.choice(rest, size=n_keep - len(always), replace=False)
    return np.sort(np.concatenate([always, pick]))


def answer_subset(np, CE, d, keep, L):
    """The records' draw answer: unweighted PCA, exact L-nearest-neighbour graph, unweighted walk, AMG at 1e-12."""
    eval_local = d['eval_local']
    pos = np.searchsorted(keep, eval_local)
    assert np.array_equal(keep[pos], eval_local)
    X_sub = d['X_s'][keep].tocsr()
    n_pcs = min(50, min(X_sub.shape) - 2)
    Z = CE.weighted_pca(X_sub, None, n_comps=n_pcs, random_state=0)
    Dm = CE.knn_distances_exact(Z, n_neighbors=L, cast_float32=True)
    W = CE.build_weighted_adjacency(Dm, None, n_neighbors=L, mode='unweighted')
    H, info = CE.solve_absorption(W, d['eo_s'][keep], d['K'], solver='amg', rtol=1e-12, maxiter=5000)
    return H[pos], dict(n_sub=int(len(keep)), info=str(info))


def answer_library(np, CE, d, name, L):
    """The records' estimator on the whole library: unweighted, or anchor_max1_hc (weights f_exact, hard cut)."""
    X_s, g_s = d['X_s'], d['g_s']
    if name == 'unweighted':
        wp, k_cand = None, L
    elif name == 'max1_hc':
        wp = np.ones(X_s.shape[0], dtype=np.float64)
        m = g_s >= 0
        wp[m] = d['f_exact'][g_s[m]]
        k_cand = k_pool(d['f_exact'], L)
    else:
        raise SystemExit('unknown estimator %s' % name)
    n_pcs = min(50, min(X_s.shape) - 2)
    Z = CE.weighted_pca(X_s, wp, n_comps=n_pcs, random_state=0)
    Dm = CE.knn_distances_exact(Z, n_neighbors=min(k_cand, X_s.shape[0] - 1), cast_float32=True)
    if wp is None:
        W = CE.build_weighted_adjacency(Dm, None, n_neighbors=L, mode='unweighted')
    else:
        W = CE.build_weighted_adjacency(Dm, wp, n_neighbors=L, mode='hard_cut')
    H, info = CE.solve_absorption(W, d['eo_s'], d['K'], solver='amg', rtol=1e-12, maxiter=5000)
    return H[d['eval_local']], dict(n_sub=int(X_s.shape[0]), k_cand=int(k_cand), info=str(info))


def cmd_plan(a):
    rows = ['\t'.join(['task', 'lib', 'L', 'kind', 'idx', 'seed'])]
    t = 0
    for code, _, _ in LIBS:
        for L in LS:
            for name in ('unweighted', 'max1_hc'):
                rows.append('\t'.join(map(str, [t, code, L, 'est', name, '-'])))
                t += 1
            for r in range(R):
                rows.append('\t'.join(map(str, [t, code, L, 'tgt', r, '-'])))
                t += 1
            for r in range(R):
                rows.append('\t'.join(map(str, [t, code, L, 'twin', r, seed_of('sorted', 'twin', code, r, a.master)])))
                t += 1
    Path(a.out).write_text('\n'.join(rows) + '\n')
    print('tasks', t)
    return 0


def out_name(code, L, kind, idx):
    return 'sorted_%s_L%d_%s_%s.npz' % (code, L, kind, idx)


def cmd_run(a):
    lines = [ln.rstrip('\n').split('\t') for ln in open(a.tasks) if ln.strip()]
    head, body = lines[0], lines[1:]
    row = dict(zip(head, body[int(a.index)]))
    code, L, kind, idx = row['lib'], int(row['L']), row['kind'], row['idx']
    out = Path(a.out)
    dest = out / out_name(code, L, kind, idx)
    if dest.exists():
        print('exists', dest.name)
        return 0
    sys.path.insert(0, str(Path(a.stage).resolve()))
    import core_engine as CE
    import numpy as np
    import scipy.sparse as sp
    origin, ci = {c: (o, i) for c, o, i in LIBS}[code]
    t0 = time.time()
    d = prepare(np, sp, Path(a.data) / ('%s.npz' % code), code, origin, ci)
    if kind == 'tgt':
        H, meta = answer_subset(np, CE, d, target_keep(np, d, int(idx)), L)
    elif kind == 'twin':
        H, meta = answer_subset(np, CE, d, twin_keep(np, d, int(row['seed'])), L)
    elif kind == 'est':
        H, meta = answer_library(np, CE, d, idx, L)
    else:
        raise SystemExit('unknown kind %s' % kind)
    meta.update(task=int(row['task']), lib=code, L=L, kind=kind, idx=idx, n_eval=int(len(d['eval_local'])),
                seconds=round(time.time() - t0, 2), finite=bool(np.isfinite(H).all()))
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / ('.%s.%d.npz' % (dest.stem, os.getpid()))
    np.savez(tmp, H_ev=H, meta=np.array(json.dumps(meta)))
    os.replace(tmp, dest)
    print(json.dumps(meta))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--master', required=True)
    p.add_argument('--out', required=True)
    q = sub.add_parser('run')
    q.add_argument('--stage', required=True, help='folder holding engine_sorted.py')
    q.add_argument('--data', required=True, help='folder holding the 16 library .npz files')
    q.add_argument('--tasks', required=True)
    q.add_argument('--index', required=True, help='0-based row of the task file, after its header')
    q.add_argument('--out', required=True)
    a = ap.parse_args()
    return dict(plan=cmd_plan, run=cmd_run)[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
