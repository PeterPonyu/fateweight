"""Variable genes chosen on each sample, and 20 or 100 principal components in place of 50."""
import argparse
import importlib
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cellrank_kernel as KERNEL  # noqa: E402
import main_study as MAIN  # noqa: E402
import whole_sorts as SORTS  # noqa: E402

SETTINGS, KS, N_HVG, MIN_CELLS = dict(genes=50, c20=20, c100=100), (15, 60), 2000, 3


def variable_genes(np, A):
    import anndata
    import scanpy as sc
    det = np.flatnonzero(np.bincount(A.indices, minlength=A.shape[1]) >= MIN_CELLS)
    ad = anndata.AnnData(X=A[:, det])
    sc.pp.highly_variable_genes(ad, flavor='seurat', n_top_genes=N_HVG)
    return det[np.flatnonzero(ad.var['highly_variable'].to_numpy())]


def load_all(np, folder, cohort):
    from scipy import sparse
    z = np.load(Path(folder) / (cohort + '_all.npz'), allow_pickle=False)
    return sparse.csr_matrix((z['X_data'], z['X_indices'], z['X_indptr']), shape=tuple(int(v) for v in z['X_shape']), dtype=np.float32), z['hv']


def module(k):
    return importlib.import_module({15: 'progenitors_base', 60: 'progenitors_60'}[k])


def search(E, X, w, d):
    c = E.weighted_pca(X, w, n_comps=d)
    return E.exact_knn(c, min(X.shape[0], max(module(k).K_FETCH for k in KS)))


def solve(E, np, found, wl, ww, eo, ne, s, weighted):
    out = {}
    for k in KS:
        M = module(k)
        m = min(found[0].shape[1], M.K_FETCH)
        out[k] = M.solve(E, np, found[0][:, :m], found[1][:, :m], wl, ww, eo, ne, weighted)[s]
    return out


def expression(np, setting, D, A, pos):
    """The sample's matrix: the fixed genes, or the genes that the sample chooses."""
    if setting != 'genes':
        return D['X'][pos], None
    S = A[0][pos]
    g = variable_genes(np, S)
    S = S[:, g].tocsr()
    S.sort_indices()
    return S, g


def answers(E, np, setting, D, A, keep, w_all, keep_u):
    d, ne, res, shared = SETTINGS[setting], D['n_ends'], {}, {}
    for name, m in (('twin', keep_u), ('sample', keep)):
        pos = np.flatnonzero(m)
        inv = np.full(m.shape[0], -1, dtype=np.int64)
        inv[pos] = np.arange(len(pos))
        s, eo, one, w = inv[D['scored']], D['end_of'][pos], np.ones(len(pos)), w_all[pos]
        assert (s >= 0).all()
        X, g = expression(np, setting, D, A, pos)
        if g is not None:
            shared[name] = int(np.isin(g, A[1]).sum())
        found = search(E, X, one, d)
        if name == 'twin':
            res['twin'] = solve(E, np, found, one, one, eo, ne, s, False)
            continue
        res['none'] = solve(E, np, found, one, one, eo, ne, s, False)
        res['LW'] = solve(E, np, found, w, w, eo, ne, s, True)
        res['PLW'] = solve(E, np, search(E, X, w, d), w, w, eo, ne, s, True)
    return res, shared


def cmd_full(a):
    np, E, out, rec = MAIN.prepare_run(a)
    if all((out / ('k%d' % k) / 'full' / (a.cohort + '.npz')).exists() for k in KS):
        return
    D, A, t = MAIN.load_mat(np, a.data_dir, a.cohort), load_all(np, a.genes_dir, a.cohort), time.time()
    n = D['X'].shape[0]
    one, H, g = np.ones(n), {k: {} for k in KS}, None
    for s in SETTINGS:
        X, g0 = expression(np, s, D, A, np.arange(n))
        if g0 is not None:
            g = g0
            assert np.array_equal(g, A[1]) and (X != D['X']).nnz == 0, 'the full data do not choose the stored genes'
        for k, v in solve(E, np, search(E, X, one, SETTINGS[s]), one, one, D['end_of'], D['n_ends'], D['scored'], False).items():
            H[k]['H_' + s] = v
    for k in KS:
        KERNEL.save(np, out / ('k%d' % k) / 'full' / (a.cohort + '.npz'), H[k], dict(cohort=a.cohort, k=k, n_nan={h: int(np.isnan(v).any(axis=1).sum()) for h, v in H[k].items()}, seconds=round(time.time() - t, 2)))
    print(a.cohort, 'full', round(time.time() - t, 1), flush=True)


def cmd_run(a):
    """Part I of N, dealt in turn over the draws sorted from the largest sample to the smallest."""
    np, E, out, rec = MAIN.prepare_run(a)
    codes = a.codes.split(',') if a.codes else None
    todo = sorted((r for r in KERNEL.rows(a) if not codes or r['cohort'] in codes), key=lambda r: (-r['n_cells'], r['cohort'], r['task']))[a.part - 1::a.parts]
    have = {}
    for r in todo:
        c = r['cohort']
        dest = {k: out / ('k%d' % k) / a.setting / a.kind / c / (r['task'] + '.npz') for k in KS}
        if all(p.exists() for p in dest.values()):
            continue
        if os.path.exists(os.environ.get('FW_PAUSE', '/nonexistent')):
            print('PAUSE before', r['task'])
            return
        if c not in have:
            have.clear()
            have[c] = MAIN.load_mat(np, a.data_dir, c), (load_all(np, a.genes_dir, c) if a.setting == 'genes' else None)
        (D, A), t = have[c], time.time()
        if a.kind == 'sort':
            keep, w, keep_u, _ = SORTS.masks(np, D, np.load(Path(a.gates) / (c + '.npz'), allow_pickle=False)['gate'], r)
        else:
            keep, w, keep_u = KERNEL.single_masks(np, D, r)
        res, shared = answers(E, np, a.setting, D, A, keep, w, keep_u)
        for k in KS:
            KERNEL.save(np, dest[k], {'H_' + h: v[k].astype(np.float32) for h, v in res.items()},
                     dict(task=r['task'], cohort=c, k=k, kind=a.kind, setting=a.setting, n_kept=int(keep.sum()), genes_shared=shared,
                          n_nan={h: int(np.isnan(v[k]).any(axis=1).sum()) for h, v in res.items()}, seconds=round(time.time() - t, 2)))
        print(r['task'], round(time.time() - t, 1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', type=Path, default=Path(os.environ.get('FW_ENGINE', HERE / 'engine.py')))
    sp = ap.add_subparsers(dest='cmd', required=True)
    for c in ('full', 'run'):
        p = sp.add_parser(c)
        p.add_argument('--data-dir', type=Path, required=True)
        p.add_argument('--genes-dir', type=Path, required=True)
        p.add_argument('--out', type=Path, required=True)
        if c == 'full':
            p.add_argument('--cohort', required=True)
        else:
            p.add_argument('--setting', choices=tuple(SETTINGS), required=True)
            p.add_argument('--kind', choices=('one', 'sort'), required=True)
            p.add_argument('--tasks', type=Path, required=True)
            p.add_argument('--fractions', default='0.2')
            p.add_argument('--codes')
            p.add_argument('--part', type=int, required=True)
            p.add_argument('--parts', type=int, required=True)
            p.add_argument('--gates')
    a = ap.parse_args()
    {'full': cmd_full, 'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
