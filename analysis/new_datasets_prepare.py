"""Prepares the eleven new datasets: roles of the labels, at most 30,000 cells, 2,000 variable genes, scored cells."""
import argparse
import hashlib
import json
import os
from pathlib import Path

CAP, MIN_END, MIN_ELIGIBLE, N_HVG, MIN_CELLS, N_SCORED = 30000, 50, 200, 2000, 3, 1000
LABELS = json.loads((Path(__file__).resolve().parent / 'new_datasets_labels.json').read_text())


def seed(tag, code):
    return int.from_bytes(hashlib.sha256(('new_datasets|%s|%s' % (tag, code)).encode('ascii')).digest()[:8], 'big')


def column(np, ob, k):
    import h5py
    o = ob[k]
    if isinstance(o, h5py.Group):
        cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in o['categories'][:]] + ['<missing>'])
        return cats[o['codes'][:]]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in o[:]])


def take_rows(np, sparse, g, rows):
    """The given rows (increasing) of an on-disk CSR or CSC matrix, as CSR float64."""
    shape = tuple(int(s) for s in (g.attrs['shape'] if 'shape' in g.attrs else g.shape))
    if not hasattr(g, 'keys'):                                                     # dense
        return sparse.vstack([sparse.csr_matrix(np.asarray(g[a:a + 2000], np.float64)) for a in range(0, shape[0], 2000)]).tocsr()[rows]
    enc = g.attrs['encoding-type']
    enc = enc.decode() if isinstance(enc, bytes) else enc
    if 'csc' in enc:
        return sparse.csc_matrix((g['data'][:], g['indices'][:], g['indptr'][:]), shape=shape).tocsr()[rows].astype(np.float64)
    ptr = g['indptr'][:].astype(np.int64)
    D, J, L = [], [], []
    step = 4000
    want = np.zeros(shape[0], bool)
    want[rows] = True
    for a in range(0, shape[0], step):
        b = min(a + step, shape[0])
        w = want[a:b]
        if not w.any():
            continue
        lo, hi = ptr[a], ptr[b]
        d, j = g['data'][lo:hi], g['indices'][lo:hi]
        ln = np.diff(ptr[a:b + 1])
        m = np.repeat(w, ln)
        D.append(d[m])
        J.append(j[m])
        L.append(ln[w])
    ln = np.concatenate(L)
    return sparse.csr_matrix((np.concatenate(D).astype(np.float64), np.concatenate(J), np.concatenate([[0], np.cumsum(ln)])),
                             shape=(len(rows), shape[1]))


def prep(code, data, out):
    import anndata
    import h5py
    import numpy as np
    import scanpy as sc
    from scipy import sparse
    cfg = LABELS[code]
    src = data / (code + '.h5ad')
    with h5py.File(src, 'r') as h:
        ob = h['obs']
        lab = column(np, ob, cfg['label'])
        dis = column(np, ob, 'disease')
        groups = [('end', e) for e in cfg['ends']] + [('transient', cfg['transient']), ('drop', cfg['drop'])]
        known = set(cfg['transient']) | set(cfg['drop']) | {x for v in cfg['ends'].values() for x in v}
        seen = set(np.unique(lab[dis == 'normal']).tolist())
        if seen - known:
            raise SystemExit('%s: labels without a role: %s' % (code, sorted(seen - known)))
        role = np.full(len(lab), -2, np.int16)
        role[np.isin(lab, cfg['transient'])] = -1
        names = list(cfg['ends'])
        for k, e in enumerate(names):
            role[np.isin(lab, cfg['ends'][e])] = k
        rows = np.flatnonzero((dis == 'normal') & (role > -2))
        n_avail = len(rows)
        if n_avail > CAP:
            g = np.random.Generator(np.random.PCG64(seed('cap', code)))
            rows = np.sort(g.choice(rows, size=CAP, replace=False))
        cnt = np.bincount(role[rows][role[rows] >= 0], minlength=len(names))
        small = [k for k in range(len(names)) if cnt[k] < MIN_END]
        rows = rows[~np.isin(role[rows], small)]
        keep = [k for k in range(len(names)) if k not in small]
        end_of = np.full(len(rows), -1, np.int16)
        for new, k in enumerate(keep):
            end_of[role[rows] == k] = new
        X = h['raw/X'] if 'raw' in h and 'X' in h['raw'] else h['X']
        var = h['raw/var'] if 'raw' in h and 'var' in h['raw'] else h['var']
        U = take_rows(np, sparse, X, rows)
        gene = column(np, var, 'feature_biotype') == 'gene' if 'feature_biotype' in var else np.ones(U.shape[1], bool)
        raw_from = 'raw/X' if 'raw' in h and 'X' in h['raw'] else 'X'
    U = U[:, np.flatnonzero(gene)]
    U.eliminate_zeros()
    U.sort_indices()
    if U.data.min() < 0 or not np.array_equal(U.data, np.round(U.data)):
        raise SystemExit('%s: counts are not non-negative integers' % code)
    tot = np.asarray(U.sum(1)).ravel()
    if (tot <= 0).any():
        raise SystemExit('%s: %d cells without counts' % (code, int((tot <= 0).sum())))
    L = sparse.csr_matrix((np.log1p(1e4 * U.data / np.repeat(tot, np.diff(U.indptr))).astype(np.float32), U.indices, U.indptr), shape=U.shape)
    det = np.flatnonzero(np.bincount(U.indices, minlength=U.shape[1]) >= MIN_CELLS)
    if len(det) < N_HVG:
        raise SystemExit('%s: %d detected genes' % (code, len(det)))
    ad = anndata.AnnData(X=L[:, det])
    sc.pp.highly_variable_genes(ad, flavor='seurat', n_top_genes=N_HVG)
    hv = np.flatnonzero(ad.var['highly_variable'].to_numpy())
    if len(hv) != N_HVG:
        raise SystemExit('%s: %d variable genes' % (code, len(hv)))
    X = L[:, det[hv]].tocsr()
    X.sort_indices()
    nonterm = np.flatnonzero(end_of < 0)
    g = np.random.Generator(np.random.PCG64(seed('scored', code)))
    scored = np.sort(g.choice(nonterm, size=min(N_SCORED, len(nonterm) // 2), replace=False)).astype(np.int32)
    ec = np.bincount(end_of[end_of >= 0], minlength=len(keep)).astype(np.int32)
    elig = [k for k in range(len(keep)) if ec[k] >= MIN_ELIGIBLE]
    if len(elig) < 2:
        raise SystemExit('%s: fewer than two ends with %d cells' % (code, MIN_ELIGIBLE))
    p = out / ('%s.npz' % code)
    tmp = p.with_name(p.name + '.tmp')
    with open(tmp, 'wb') as fh:
        np.savez(fh, X_data=X.data, X_indices=X.indices.astype(np.int32), X_indptr=X.indptr.astype(np.int32),
                 X_shape=np.array(X.shape, np.int64), end_of=end_of, scored=scored, n_ends=np.array([len(keep)], np.int32),
                 end_counts=ec, sel_ends=np.array(elig, np.int32))
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)
    rec = dict(code=code, counts_from=raw_from,
               label_column=cfg['label'], n_source=int(len(lab)), n_normal_kept_labels=int(n_avail), n_cells=int(len(rows)), n_genes=int(U.shape[1]),
               n_detected=int(len(det)), ends=[names[k] for k in keep], end_counts=[int(x) for x in ec],
               eligible=[names[keep[k]] for k in elig], ends_dropped_small={names[k]: int(cnt[k]) for k in small}, n_transient=int(len(nonterm)),
               n_scored=int(len(scored)), median_counts=float(np.median(tot)), nnz=int(X.nnz),
               software=dict(numpy=np.__version__, scanpy=sc.__version__, anndata=anndata.__version__))
    (out / ('%s.json' % code)).write_text(json.dumps(rec, indent=1) + '\n')
    os.chmod(out / ('%s.json' % code), 0o600)
    print(json.dumps({k: rec[k] for k in ('code', 'n_cells', 'n_detected', 'ends', 'end_counts', 'eligible', 'ends_dropped_small',
                                          'n_transient', 'n_scored', 'median_counts')}), flush=True)


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument('--codes', nargs='+', required=True)
    ap.add_argument('--data', type=Path, required=True, help='one .h5ad file per dataset')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    os.chmod(a.out, 0o700)
    for c in a.codes:
        prep(c, a.data, a.out)


if __name__ == '__main__':
    main()
