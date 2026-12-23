"""The new datasets with all their detected genes, so that a sample can choose its own variable genes."""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import new_datasets_prepare as PREPARE  # noqa: E402


def cells(np, h, code):
    cfg, ob = PREPARE.LABELS[code], h['obs']
    lab, dis = PREPARE.column(np, ob, cfg['label']), PREPARE.column(np, ob, 'disease')
    role = np.full(len(lab), -2, np.int16)
    role[np.isin(lab, cfg['transient'])] = -1
    names = list(cfg['ends'])
    for k, e in enumerate(names):
        role[np.isin(lab, cfg['ends'][e])] = k
    rows = np.flatnonzero((dis == 'normal') & (role > -2))
    if len(rows) > PREPARE.CAP:
        rows = np.sort(np.random.Generator(np.random.PCG64(PREPARE.seed('cap', code))).choice(rows, size=PREPARE.CAP, replace=False))
    cnt = np.bincount(role[rows][role[rows] >= 0], minlength=len(names))
    small = [k for k in range(len(names)) if cnt[k] < PREPARE.MIN_END]
    rows = rows[~np.isin(role[rows], small)]
    end_of = np.full(len(rows), -1, np.int16)
    for new, k in enumerate(k for k in range(len(names)) if k not in small):
        end_of[role[rows] == k] = new
    return rows, end_of


def main():
    os.umask(0o077)
    import h5py
    import numpy as np
    from scipy import sparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--codes', nargs='+', required=True)
    ap.add_argument('--data', type=Path, required=True, help='one .h5ad file per dataset')
    ap.add_argument('--stored', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    import genes_components as GENES
    for code in a.codes:
        with h5py.File(a.data / (code + '.h5ad'), 'r') as h:
            rows, end_of = cells(np, h, code)
            X = h['raw/X'] if 'raw' in h and 'X' in h['raw'] else h['X']
            var = h['raw/var'] if 'raw' in h and 'var' in h['raw'] else h['var']
            U = PREPARE.take_rows(np, sparse, X, rows)
            gene = PREPARE.column(np, var, 'feature_biotype') == 'gene' if 'feature_biotype' in var else np.ones(U.shape[1], bool)
        U = U[:, np.flatnonzero(gene)]
        U.eliminate_zeros()
        U.sort_indices()
        tot = np.asarray(U.sum(1)).ravel()
        L = sparse.csr_matrix((np.log1p(1e4 * U.data / np.repeat(tot, np.diff(U.indptr))).astype(np.float32), U.indices, U.indptr), shape=U.shape)
        A = L[:, np.flatnonzero(np.bincount(U.indices, minlength=U.shape[1]) >= PREPARE.MIN_CELLS)].tocsr()
        A.sort_indices()
        hv = GENES.variable_genes(np, A)
        z = np.load(a.stored / (code + '.npz'), allow_pickle=False)
        S = A[:, hv].tocsr()
        S.sort_indices()
        same = np.array_equal(end_of, z['end_of']) and all(np.array_equal(getattr(S, k), z['X_' + k]) for k in ('data', 'indices', 'indptr'))
        if not same:
            raise SystemExit(code + ': does not reproduce the stored cohort')
        p = a.out / (code + '_all.npz')
        with open(p.with_suffix('.tmp'), 'wb') as fh:
            np.savez_compressed(fh, X_data=A.data, X_indices=A.indices.astype(np.int32), X_indptr=A.indptr.astype(np.int64), X_shape=np.array(A.shape, np.int64), hv=hv.astype(np.int32))
        os.replace(p.with_suffix('.tmp'), p)
        print(code, 'equals the stored cohort;', A.shape, 'entries %.1f M' % (A.nnz / 1e6), 'file %.0f MB' % (p.stat().st_size / 1e6), flush=True)


if __name__ == '__main__':
    main()
