"""The walk on principal components, on scVI trained with and without weights in its loss, and on UCE."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_study as MAIN  # noqa: E402  (contract, engine loader, atomic writes)

F = 0.2
DRAWS = tuple(range(6))
N_LATENT = 10
FULL_FITS = 3
K = MAIN.K
N_COMPS = MAIN.N_COMPS
TOL = MAIN.TOL
W_KEY = 'design_w'


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()[:8], 'big')


def scvi_seed(s):
    return int(s % 2147483647)


# ---------------------------------------------------------------------------------------------------- inputs

def load_inputs(np, data_dir, counts_dir, cohort, need_counts=True):
    """the main study's prepared file (P's input, terminal labels, scored cells) and the representation study's counts on the same cells."""
    D = MAIN.load_mat(np, data_dir, cohort)
    if need_counts:
        from scipy import sparse
        z = np.load(Path(counts_dir) / ('%s.npz' % cohort), allow_pickle=False)
        C = sparse.csr_matrix((z['counts_data'], z['counts_indices'], z['counts_indptr']),
                              shape=tuple(int(v) for v in z['counts_shape']))
        if C.shape[0] != D['X'].shape[0]:
            raise SystemExit('%s: counts and prepared file differ in cells' % cohort)
        if not (np.array_equal(z['end_of'], D['end_of']) and np.array_equal(z['scored'], D['scored'])):
            raise SystemExit('%s: counts file labels differ from the prepared file' % cohort)
        D['counts_hvg'] = C[:, np.asarray(z['hvg'])].tocsr().astype(np.float32)
    return D


def masks(np, end_of, scored, pop, f, seed):
    """the main study's thinning (main_study.run_draw), the same random stream: kept cells, twin's kept cells and the weight."""
    n = len(end_of)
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
    return keep, keep_u, n_orig / float(n_keep), dict(n_orig=n_orig, n_keep=n_keep, n_drop=n_drop)


# ------------------------------------------------------------------------------------------------- the walk

def walk(E, np, coords, pos, end_of, scored, n_ends, w, weighted, knn):
    """Lists and absorption on the kept cells `pos` from their coordinates, as main_study.ga does after its PCA."""
    inv = np.full(len(end_of), -1, dtype=np.int64)
    inv[pos] = np.arange(len(pos), dtype=np.int64)
    sc = inv[scored]
    if np.any(sc < 0):
        raise RuntimeError('a scored cell was dropped')
    eo = end_of[pos]
    if weighted:
        k_fetch = min(len(pos), max(20, int(math.ceil((K - 1) / max(float(w.min()), 1e-9))) + 5))
        variant = 'hard_cut'
    else:
        k_fetch = K + 1
        variant = 'binary'
    d, i = knn(coords, k_fetch)
    S = E.build_symmetric_kernel(d, np.asarray(i, dtype=np.int32), w, variant, k=K)
    return E.solve_absorbing_rev(S, w, eo, n_ends, tol=TOL)[sc]


def weights(np, end_of, pos, pop, w_pop):
    w = np.ones(len(pos), dtype=np.float64)
    if w_pop is not None:
        w[end_of[pos] == pop] = float(w_pop)
    return w


# ------------------------------------------------------------------------------------------------- scVI

def wscvi_class():
    """SCVI whose loss is the weighted mean of the per-cell ELBO terms (weights from obs[W_KEY])."""
    import torch
    from scvi import REGISTRY_KEYS
    from scvi.data import AnnDataManager
    from scvi.data.fields import (
        CategoricalJointObsField,
        CategoricalObsField,
        LayerField,
        NumericalJointObsField,
        NumericalObsField,
    )
    from scvi.model import SCVI
    from scvi.module import VAE
    from scvi.module._constants import MODULE_KEYS
    from scvi.module.base import LossOutput
    from torch.distributions import kl_divergence

    class WVAE(VAE):
        def loss(self, tensors, inference_outputs, generative_outputs, kl_weight=1.0):
            x = tensors[REGISTRY_KEYS.X_KEY]
            kl_z = kl_divergence(inference_outputs[MODULE_KEYS.QZ_KEY],
                                 generative_outputs[MODULE_KEYS.PZ_KEY]).sum(dim=-1)
            if not self.use_observed_lib_size:
                kl_l = kl_divergence(inference_outputs[MODULE_KEYS.QL_KEY],
                                     generative_outputs[MODULE_KEYS.PL_KEY]).sum(dim=1)
            else:
                kl_l = torch.zeros_like(kl_z)
            rec = -generative_outputs[MODULE_KEYS.PX_KEY].log_prob(x).sum(-1)
            w = tensors[W_KEY].reshape(-1).to(rec.dtype)
            loss = torch.sum(w * (rec + kl_weight * kl_z + kl_l)) / torch.sum(w)
            return LossOutput(loss=loss, reconstruction_loss=rec,
                              kl_local={MODULE_KEYS.KL_L_KEY: kl_l, MODULE_KEYS.KL_Z_KEY: kl_z})

    class WSCVI(SCVI):
        _module_cls = WVAE

        @classmethod
        def setup_anndata(cls, adata, w_key=W_KEY, layer=None, batch_key=None, labels_key=None,
                          size_factor_key=None, categorical_covariate_keys=None, continuous_covariate_keys=None,
                          **kwargs):
            # SCVI's own arguments are kept so that its constructor finds them in the registry
            setup_method_args = cls._get_setup_method_args(**locals())
            fields = [LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=True),
                      CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key),
                      CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, labels_key),
                      NumericalObsField(REGISTRY_KEYS.SIZE_FACTOR_KEY, size_factor_key, required=False),
                      CategoricalJointObsField(REGISTRY_KEYS.CAT_COVS_KEY, categorical_covariate_keys),
                      NumericalJointObsField(REGISTRY_KEYS.CONT_COVS_KEY, continuous_covariate_keys),
                      NumericalObsField(W_KEY, w_key)]
            mgr = AnnDataManager(fields=fields, setup_method_args=setup_method_args)
            mgr.register_fields(adata, **kwargs)
            cls.register_manager(mgr)

    return WSCVI


def torch_setup():
    import torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(1)


def fit_scvi(np, Xc, w, seed, device, max_epochs=None, model_cls=None):
    """Latent means (n x N_LATENT, float64) of one fit on the counts Xc (cells x 2,000 genes) with weights w."""
    import anndata
    import scvi
    from scipy import sparse
    scvi.settings.seed = scvi_seed(seed)
    # held dense: the same values and the same latent as CSR, with faster minibatches
    X = np.asarray(Xc.todense() if sparse.issparse(Xc) else Xc, dtype=np.float32)
    ad = anndata.AnnData(X=X)
    ad.obs[W_KEY] = np.asarray(w, dtype=np.float32)
    M = model_cls or wscvi_class()
    if model_cls is None:
        M.setup_anndata(ad, w_key=W_KEY)
    else:
        M.setup_anndata(ad)
    m = M(ad, n_latent=N_LATENT)
    kw = dict(train_size=1.0, batch_size=128, early_stopping=False, enable_progress_bar=False,
              max_epochs=max_epochs, accelerator='cpu' if device == 'cpu' else 'gpu', devices=1)
    t = time.time()
    m.train(**kw)
    sec = time.time() - t
    z = np.asarray(m.get_latent_representation(batch_size=4096), dtype=np.float64)
    hist = m.history.get('elbo_train')
    info = dict(seconds=round(sec, 2), epochs=int(len(hist)) if hist is not None else None,
                elbo_last=float(hist.iloc[-1, 0]) if hist is not None else None)
    return z, info


# ------------------------------------------------------------------------------------------------- tasks

def read_tasks(path):
    rows = [ln.rstrip('\n').split('\t') for ln in open(path) if ln.strip()]
    head = rows[0]
    return [dict(zip(head, r)) for r in rows[1:]]


def cmd_plan(a):
    from main_study_analysis import FAMILIES
    main_rows = read_tasks(a.main_tasks)
    out = ['\t'.join(['task', 'cohort', 'pop', 'f', 'draw', 'n_cells', 'n_pop', 'seed_thin', 'seed_twin', 'seed_u',
                      'seed_w'])]
    full = ['\t'.join(['cohort', 'fit', 'seed'])]
    uce = ['\t'.join(['cohort', 'seed'])]
    cohorts = a.cohorts or sorted({r['cohort'] for r in main_rows if r['cohort'] in FAMILIES['A']})
    for c in cohorts:
        rows = [r for r in main_rows if r['cohort'] == c and abs(float(r['f']) - F) < 1e-12]
        if not rows:
            print('%s: main thins no population at f = %.1f; left out' % (c, F))
            continue
        pop = max({int(r['pop']) for r in rows}, key=lambda p: (int(next(r['n_pop'] for r in rows if int(r['pop']) == p)), -p))
        for d in DRAWS:
            r = next(r for r in rows if int(r['pop']) == pop and int(r['draw']) == d)
            tid = 'repr_%s_e%d_d%02d' % (c, pop, d)
            fs = [seed_of('representations', 'S', c, pop, d, arm, a.master) for arm in ('twin', 'u', 'w')]
            out.append('\t'.join([tid, c, str(pop), '%.1f' % F, str(d), r['n_cells'], r['n_pop'], r['seed']]
                                 + [str(s) for s in fs]))
        for m in range(FULL_FITS):
            full.append('\t'.join([c, str(m), str(seed_of('representations', 'S', 'full', c, m, a.master))]))
        uce.append('\t'.join([c, str(seed_of('representations', 'U', c, a.master))]))
    Path(a.out).write_text('\n'.join(out) + '\n')
    Path(a.full_out).write_text('\n'.join(full) + '\n')
    Path(a.uce_out).write_text('\n'.join(uce) + '\n')
    print('planned %d draws over %d cohorts; %d full fits' % (len(out) - 1, len({x.split('\t')[0] for x in full[1:]}), len(full) - 1))


# ------------------------------------------------------------------------------------------------- run

def prepare(a, need_engine=True):
    bad = MAIN.contract_problems()
    if bad:
        raise SystemExit('thread contract not met: %s' % ', '.join(bad))
    import numpy as np
    E = MAIN.load_engine(a.engine) if need_engine else None
    return np, E


def knn_for(E, rep, device):
    if rep != 'U' or device == 'cpu':
        return E.exact_knn
    import gpu_solver

    def knn(coords, k):
        d, i = gpu_solver.exact_knn_gpu(coords, k, device='cuda:0')
        return d, i
    return knn


def answers_P(E, np, D, keep, keep_u, pop, w_pop):
    X, eo, sc, ne = D['X'], D['end_of'], D['scored'], D['n_ends']
    out, sec = {}, {}
    for arm, km, wrep, wwalk in (('twin', keep_u, None, None), ('ga', keep, None, None), ('lw', keep, None, w_pop),
                                 ('plw', keep, w_pop, w_pop)):
        t = time.time()
        pos = np.flatnonzero(km)
        coords = E.weighted_pca(X[pos], weights(np, eo, pos, pop, wrep), n_comps=N_COMPS)
        w = weights(np, eo, pos, pop, wwalk)
        out['H_P_' + arm] = walk(E, np, coords, pos, eo, sc, ne, w, wwalk is not None, E.exact_knn)
        sec['P_' + arm] = round(time.time() - t, 2)
    return out, sec


def answers_S(E, np, D, keep, keep_u, pop, w_pop, seeds, device, max_epochs):
    eo, sc, ne, Xc = D['end_of'], D['scored'], D['n_ends'], D['counts_hvg']
    out, sec, fits = {}, {}, {}
    lat = {}
    for fit, km, wfit, s in (('twin', keep_u, None, seeds['twin']), ('u', keep, None, seeds['u']),
                             ('w', keep, w_pop, seeds['w'])):
        pos = np.flatnonzero(km)
        z, info = fit_scvi(np, Xc[pos], weights(np, eo, pos, pop, wfit), s, device, max_epochs)
        lat[fit] = (z, pos)
        fits[fit] = info
    for arm, fit, wwalk in (('twin', 'twin', None), ('ga', 'u', None), ('lw', 'u', w_pop), ('plw', 'w', w_pop)):
        t = time.time()
        z, pos = lat[fit]
        w = weights(np, eo, pos, pop, wwalk)
        out['H_S_' + arm] = walk(E, np, z, pos, eo, sc, ne, w, wwalk is not None, E.exact_knn)
        sec['S_' + arm] = round(time.time() - t, 2)
    return out, sec, fits


def answers_U(E, np, D, U, keep, keep_u, pop, w_pop, knn):
    eo, sc, ne = D['end_of'], D['scored'], D['n_ends']
    out, sec = {}, {}
    for arm, km, wwalk in (('twin', keep_u, None), ('ga', keep, None), ('lw', keep, w_pop)):
        t = time.time()
        pos = np.flatnonzero(km)
        w = weights(np, eo, pos, pop, wwalk)
        out['H_U_' + arm] = walk(E, np, U[pos], pos, eo, sc, ne, w, wwalk is not None, knn)
        sec['U_' + arm] = round(time.time() - t, 2)
    return out, sec


def load_U(np, a, cohort):
    p = Path(a.uce_dir) / ('U_%s.npy' % cohort) if a.uce_dir else None
    if p is None or not p.exists():
        return None
    return np.load(p, allow_pickle=False)


def save(np, out_p, res, meta):
    """The answers (npz, through a file handle so no suffix is added) and their record (json), each atomically."""
    out_p.parent.mkdir(parents=True, exist_ok=True)

    def _w(p):
        with open(p, 'wb') as fh:
            np.savez(fh, meta=json.dumps(meta), **res)
    MAIN.write_atomic(out_p, _w)
    MAIN.write_atomic(out_p.with_suffix('.json'), lambda p: Path(p).write_text(json.dumps(meta, indent=1)))


def cmd_run(a):
    np, E = prepare(a)
    if a.device != 'cpu':
        torch_setup()
    row = next(r for r in read_tasks(a.task_file) if r['task'] == a.task)
    out_p = Path(a.out) / ('%s.npz' % a.task)
    if out_p.exists():
        print('exists', out_p.name)
        return 0
    c, pop, d = row['cohort'], int(row['pop']), int(row['draw'])
    D = load_inputs(np, a.data, a.counts, c, need_counts='S' in a.reps)
    keep, keep_u, w_pop, nn = masks(np, D['end_of'], D['scored'], pop, F, int(row['seed_thin']))
    res, sec, fits = {}, {}, {}
    if 'P' in a.reps:
        o, s = answers_P(E, np, D, keep, keep_u, pop, w_pop)
        res.update(o)
        sec.update(s)
    if 'S' in a.reps:
        seeds = dict(twin=int(row['seed_twin']), u=int(row['seed_u']), w=int(row['seed_w']))
        o, s, fits = answers_S(E, np, D, keep, keep_u, pop, w_pop, seeds, a.device, a.max_epochs)
        res.update(o)
        sec.update(s)
    if 'U' in a.reps:
        U = load_U(np, a, c)
        if U is None:
            raise SystemExit('no UCE embedding for %s' % c)
        o, s = answers_U(E, np, D, U, keep, keep_u, pop, w_pop, knn_for(E, 'U', a.device))
        res.update(o)
        sec.update(s)
    meta = dict(task=a.task, cohort=c, pop=pop, f=F, draw=d, w_exact=w_pop, reps=a.reps, device=a.device,
                max_epochs=a.max_epochs, scvi_fits=fits, seconds=sec, **nn,
                n_nan={k: int(np.isnan(v).any(axis=1).sum()) for k, v in res.items()})
    save(np, out_p, res, meta)
    print(a.task, json.dumps(dict(seconds=sec, fits=fits)))
    return 0


def cmd_full(a):
    np, E = prepare(a)
    if a.device != 'cpu':
        torch_setup()
    c = a.cohort
    out_p = Path(a.out) / ('full_%s.npz' % c)
    if out_p.exists():
        print('exists', out_p.name)
        return 0
    D = load_inputs(np, a.data, a.counts, c, need_counts='S' in a.reps)
    n = D['X'].shape[0]
    pos = np.arange(n)
    ones = np.ones(n, dtype=np.float64)
    res, meta = {}, dict(cohort=c, reps=a.reps, device=a.device, max_epochs=a.max_epochs, seconds={}, fits=[])
    if 'P' in a.reps:
        t = time.time()
        coords = E.weighted_pca(D['X'], ones, n_comps=N_COMPS)
        res['H_P'] = walk(E, np, coords, pos, D['end_of'], D['scored'], D['n_ends'], ones, False, E.exact_knn)
        meta['seconds']['P'] = round(time.time() - t, 2)
    if 'S' in a.reps:
        seeds = [int(r[2]) for r in (ln.split('\t') for ln in open(a.full_seeds).read().splitlines()[1:]) if r[0] == c]
        Hs = []
        for m, s in enumerate(seeds):
            z, info = fit_scvi(np, D['counts_hvg'], ones, s, a.device, a.max_epochs)
            t = time.time()
            Hs.append(walk(E, np, z, pos, D['end_of'], D['scored'], D['n_ends'], ones, False, E.exact_knn))
            info['walk_seconds'] = round(time.time() - t, 2)
            meta['fits'].append(info)
        res['H_S_fits'] = np.stack(Hs)
        res['H_S'] = res['H_S_fits'].mean(0)
    if 'U' in a.reps:
        U = load_U(np, a, c)
        if U is None:
            raise SystemExit('no UCE embedding for %s' % c)
        t = time.time()
        res['H_U'] = walk(E, np, U, pos, D['end_of'], D['scored'], D['n_ends'], ones, False, knn_for(E, 'U', a.device))
        meta['seconds']['U'] = round(time.time() - t, 2)
    save(np, out_p, res, meta)
    print('full', c, json.dumps(meta))
    return 0


def cmd_wcheck(a):
    """The weighted model at w = 1 against scvi-tools' own SCVI, same seed and data (CPU)."""
    np, _ = prepare(a, need_engine=False)
    import scvi
    D = load_inputs(np, a.data, a.counts, a.cohort)
    n = min(a.n_cells, D['counts_hvg'].shape[0])
    X = D['counts_hvg'][:n]
    ones = np.ones(n)
    z1, i1 = fit_scvi(np, X, ones, 12345, 'cpu', a.max_epochs)
    z2, i2 = fit_scvi(np, X, ones, 12345, 'cpu', a.max_epochs, model_cls=scvi.model.SCVI)
    z3, i3 = fit_scvi(np, X, ones, 12345, 'cpu', a.max_epochs)
    rep = dict(n_cells=n, max_epochs=a.max_epochs, weighted_vs_scvi_max_abs=float(np.max(np.abs(z1 - z2))),
               weighted_rerun_max_abs=float(np.max(np.abs(z1 - z3))), elbo=[i1['elbo_last'], i2['elbo_last']],
               latent_scale=float(np.max(np.abs(z2))))
    print(json.dumps(rep))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--master', required=True)
    p.add_argument('--main-tasks', required=True)
    p.add_argument('--cohorts', nargs='*')
    p.add_argument('--out', required=True)
    p.add_argument('--full-out', required=True)
    p.add_argument('--uce-out', required=True, help='per-cohort seeds of the UCE gene sampling')
    for name in ('run', 'full'):
        q = sub.add_parser(name)
        q.add_argument('--data', required=True, help="the prepared datasets of the main study")
        q.add_argument('--counts', required=True, help="the counts of the representation study")
        q.add_argument('--uce-dir', default=None)
        q.add_argument('--engine', required=True)
        q.add_argument('--out', required=True)
        q.add_argument('--reps', default='PSU')
        q.add_argument('--device', default='gpu', help="'gpu' (the one visible card) or 'cpu'")
        q.add_argument('--max-epochs', type=int, default=None, help='for trials; the reported runs use the default')
    sub.choices['run'].add_argument('--task-file', required=True)
    sub.choices['run'].add_argument('--task', required=True)
    sub.choices['full'].add_argument('--cohort', required=True)
    sub.choices['full'].add_argument('--full-seeds', required=True)
    w = sub.add_parser('wcheck')
    w.add_argument('--data', required=True)
    w.add_argument('--counts', required=True)
    w.add_argument('--cohort', required=True)
    w.add_argument('--n-cells', type=int, default=2000)
    w.add_argument('--max-epochs', type=int, default=5)
    a = ap.parse_args()
    return dict(plan=cmd_plan, run=cmd_run, full=cmd_full, wcheck=cmd_wcheck)[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
