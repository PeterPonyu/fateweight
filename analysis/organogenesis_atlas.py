"""Components, neighbours, matrix and walk on the organogenesis atlas."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
F = 0.2
K = 15
K_FETCH = 20
N_COMPS = 50
N_HVG = 2000
MIN_DETECT_FRAC = 0.001
MIN_END = 200
N_SCORED = 10000
LAST_DAY = 13.5
FIRST_DAY = 9.5
CODE = 'organogenesis'


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(str(p) for p in parts).encode()).digest()[:8], 'big')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def read_mtx_coo(path, chunk=20_000_000, max_cells=None):
    """Stream a gzip Matrix Market file (genes x cells, coordinate integer) into compact preallocated COO arrays:
    gene uint16 (0-based), cell uint32 (0-based), value uint16 (checked). Entries come in cell order."""
    import pandas as pd
    p = subprocess.Popen(['zcat', str(path)], stdout=subprocess.PIPE)
    hdr = p.stdout.readline().decode()
    assert hdr.startswith('%%MatrixMarket matrix coordinate integer'), hdr
    line = p.stdout.readline().decode()
    while line.startswith('%'):
        line = p.stdout.readline().decode()
    n_genes, n_cells, nnz = (int(x) for x in line.split())
    assert n_genes < 65536
    g = np.empty(nnz, dtype=np.uint16)
    c = np.empty(nnz, dtype=np.uint32)
    v = np.empty(nnz, dtype=np.uint16)
    seen = 0
    last_cell = -1
    for df in pd.read_csv(p.stdout, sep=' ', header=None, names=['g', 'c', 'v'], dtype=np.int64,
                          chunksize=chunk, engine='c'):
        gg = df['g'].to_numpy() - 1
        cc = df['c'].to_numpy() - 1
        vv = df['v'].to_numpy()
        assert vv.min() >= 1 and vv.max() < 65536, (vv.min(), vv.max())
        assert cc[0] >= last_cell and np.all(np.diff(cc) >= 0), 'entries not in cell order'
        if max_cells is not None:
            m = cc < max_cells
            gg, cc, vv = gg[m], cc[m], vv[m]
        k = len(gg)
        g[seen:seen + k], c[seen:seen + k], v[seen:seen + k] = gg, cc, vv
        seen += k
        last_cell = int(df['c'].iat[-1]) - 1
        print('  read %.0fM entries (cell %d)' % (seen / 1e6, last_cell), flush=True)
        if max_cells is not None and last_cell >= max_cells:
            break
    p.stdout.close()
    p.kill()
    p.wait()
    if max_cells is None:
        assert seen == nnz, (seen, nnz)
        n_used = n_cells
    else:
        n_used = min(n_cells, max_cells)
    return g[:seen], c[:seen], v[:seen], n_genes, n_used, n_cells, nnz


def cmd_prep(a):
    import pandas as pd
    from scipy import sparse
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ann = pd.read_csv(a.cells, low_memory=False)
    genes = pd.read_csv(a.genes)
    g, c, v, n_genes, n_used, n_cells_file, nnz = read_mtx_coo(a.counts, max_cells=a.max_cells)
    assert len(ann) == n_cells_file and len(genes) == n_genes
    ann = ann.iloc[:n_used]
    print('read %d entries in %.0f s' % (len(g), time.time() - t0), flush=True)
    sel = (ann['Main_Cluster'].notna() & (ann['detected_doublet'] == False)).to_numpy()  # noqa: E712
    tot = np.bincount(c, weights=v.astype(np.float64), minlength=n_used)
    assert np.all(tot[sel] > 0)
    rows = np.full(n_used, -1, dtype=np.int64)
    rows[sel] = np.arange(int(sel.sum()))
    n = int(sel.sum())
    # gene detection and the variance of log1p(CP10k) over the selected cells (zeros included), in chunks
    det = np.zeros(n_genes)
    s1 = np.zeros(n_genes)
    s2 = np.zeros(n_genes)
    step = 100_000_000
    for s in range(0, len(g), step):
        gg, cc, vv = g[s:s + step], c[s:s + step], v[s:s + step]
        m = sel[cc]
        gg, cc, vv = gg[m].astype(np.int64), cc[m], vv[m]
        y = np.log1p(vv.astype(np.float64) * 1e4 / tot[cc])
        det += np.bincount(gg, minlength=n_genes)
        s1 += np.bincount(gg, weights=y, minlength=n_genes)
        s2 += np.bincount(gg, weights=y * y, minlength=n_genes)
    mean = s1 / n
    var = s2 / n - mean * mean
    ok = det >= MIN_DETECT_FRAC * n
    order = np.argsort(np.where(ok, -var, np.inf), kind='stable')
    hvg = np.sort(order[:N_HVG])
    assert ok[hvg].all()
    assert N_HVG < 65536
    col = np.full(n_genes, -1, dtype=np.int64)
    col[hvg] = np.arange(N_HVG)
    # the CSR of the selected cells on the chosen genes (entries are in cell order, genes ascending within a cell)
    tot_keep = 0
    for s in range(0, len(g), step):
        tot_keep += int((sel[c[s:s + step]] & (col[g[s:s + step].astype(np.int64)] >= 0)).sum())
    data = np.empty(tot_keep, dtype=np.float32)
    idx = np.empty(tot_keep, dtype=np.int32)
    rw = np.empty(tot_keep, dtype=np.int32)
    at = 0
    for s in range(0, len(g), step):
        gg, cc, vv = g[s:s + step].astype(np.int64), c[s:s + step], v[s:s + step]
        m = sel[cc] & (col[gg] >= 0)
        gg, cc, vv = gg[m], cc[m], vv[m]
        k = len(gg)
        data[at:at + k] = np.log1p(vv.astype(np.float64) * 1e4 / tot[cc])
        idx[at:at + k] = col[gg]
        rw[at:at + k] = rows[cc]
        at += k
    assert at == tot_keep
    del g, c, v
    assert np.all(np.diff(rw) >= 0)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(rw, minlength=n), out=indptr[1:])
    X = sparse.csr_matrix((data, idx, indptr), shape=(n, N_HVG))
    assert X.has_sorted_indices
    a_sel = ann[sel].reset_index(drop=True)
    day = a_sel['day'].to_numpy(dtype=np.float64)
    clus = a_sel['Main_Cluster'].to_numpy(dtype=np.float64).astype(np.int64)
    last = day == LAST_DAY
    cl_ids = np.unique(clus)
    counts_last = {int(k): int(((clus == k) & last).sum()) for k in cl_ids}
    end_clusters = [k for k in cl_ids if counts_last[int(k)] >= MIN_END]
    end_of = np.full(n, -1, dtype=np.int16)
    for e, k in enumerate(end_clusters):
        end_of[(clus == k) & last] = e
    first = np.flatnonzero(day == FIRST_DAY)
    rng = np.random.default_rng(seed_of('organogenesis', 'scored'))
    scored = np.sort(rng.choice(first, size=min(N_SCORED, len(first)), replace=False)).astype(np.int32)
    assert np.all(end_of[scored] < 0)
    stage = np.round((day - FIRST_DAY)).astype(np.int8)          # 0..4 for E9.5..E13.5
    end_counts = np.bincount(end_of[end_of >= 0].astype(np.int64), minlength=len(end_clusters)).astype(np.int32)
    f = out / ('%s.npz' % CODE)
    np.savez_compressed(f, X_data=X.data, X_indices=X.indices.astype(np.uint16), X_indptr=X.indptr,
                        X_shape=np.array(X.shape, dtype=np.int64),
             end_of=end_of, scored=scored, stage=stage, cluster=clus.astype(np.int16),
             n_ends=np.array([len(end_clusters)], dtype=np.int32), end_counts=end_counts)
    meta = dict(code=CODE, n_cells=n, n_genes_kept=int(ok.sum()), n_hvg=N_HVG, nnz=int(X.nnz),
                n_ends=len(end_clusters), end_counts=end_counts.tolist(), n_transient=int((end_of < 0).sum()),
                n_scored=int(len(scored)), cells_per_stage=np.bincount(stage).tolist(),
                min_end=MIN_END, max_cells=a.max_cells, seconds=round(time.time() - t0, 1), sha256=sha256_file(f))
    (out / ('%s.meta.json' % CODE)).write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


# ----------------------------------------------------------------------------- run (GPU)
def pipeline(name, X, w, eo, n_ends, E, G, torch, device, cpu):
    """Weighted PCA -> exact lists -> weight-cut kernel -> SPD system -> three solves. Returns (record, H_gpu)."""
    r = dict(pipeline=name, n=int(X.shape[0]))
    sync = (lambda: torch.cuda.synchronize()) if torch.cuda.is_available() else (lambda: None)
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t = time.time()
    Y = G.weighted_pca_gpu(X, w, n_comps=N_COMPS, device=device)
    sync()
    r['seconds_pca_gpu'] = round(time.time() - t, 2)
    t = time.time()
    d, i, st = G.exact_knn_gpu(Y, K_FETCH, device=device, return_stats=True)
    sync()
    r.update(seconds_knn_gpu=round(time.time() - t, 2), knn_fallback_rows=st['fallback_rows'])
    del Y
    t = time.time()
    S = E.build_symmetric_kernel(d, i.astype(np.int32), w, 'hard_cut', k=K)
    del d, i
    M, B, trans = G.absorb_system(S, w, eo, n_ends)
    r.update(seconds_system=round(time.time() - t, 2), n_transient=int(len(trans)), nnz_M=int(M.nnz))
    t = time.time()
    Xg, info = G.pcg_gpu(M, B, tol=1e-12, device=device)
    sync()
    r.update(seconds_pcg_gpu=round(time.time() - t, 3), pcg_iterations=info['iterations'],
             pcg_rel_residual=info['rel_residual'],
             gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None)
    Hg = G.absorb_from_solution(Xg, trans, eo, n_ends)
    r['nan_gpu'] = int(np.isnan(Hg).any(axis=1).sum())
    t = time.time()
    Xt, info_t = G.pcg_gpu(M, B, tol=1e-14, maxiter=100000, device=device)
    sync()
    Ht = G.absorb_from_solution(Xt, trans, eo, n_ends)
    r.update(seconds_pcg_tight=round(time.time() - t, 3), pcg_tight_iterations=info_t['iterations'],
             pcg_tight_rel_residual=info_t['rel_residual'], max_abs_diff_gpu_vs_tight=float(np.nanmax(np.abs(Hg - Ht))))
    del M, B, Xg, Xt
    if cpu:
        t = time.time()
        Hc = E.solve_absorbing_rev(S, w, eo, n_ends, tol=1e-12)
        r.update(seconds_amg_cpu=round(time.time() - t, 2), nan_cpu=int(np.isnan(Hc).any(axis=1).sum()),
                 max_abs_diff=float(np.nanmax(np.abs(Hg - Hc))),
                 max_abs_diff_cpu_vs_tight=float(np.nanmax(np.abs(Hc - Ht))))
    return r, Hg


def cmd_run(a):
    import gpu_solver as G
    import main_study as MAIN
    import torch
    from scipy import sparse
    bad = MAIN.contract_problems()
    if bad:
        raise SystemExit('reproducibility contract not set: %s' % ', '.join(bad))
    E = MAIN.load_engine(a.engine)
    z = np.load(a.data, allow_pickle=False)
    X = sparse.csr_matrix((z['X_data'], z['X_indices'].astype(np.int32), z['X_indptr']), shape=tuple(z['X_shape']))
    end_of = z['end_of'].astype(np.int64)
    scored = z['scored'].astype(np.int64)
    n_ends = int(z['n_ends'][0])
    rec = dict(data=a.data.name, data_sha256=sha256_file(a.data), master=a.master,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, torch=torch.__version__,
               numpy=np.__version__, n=int(X.shape[0]), n_ends=n_ends, nnz_X=int(X.nnz), pipelines=[])
    sizes = np.bincount(end_of[end_of >= 0], minlength=n_ends)
    pop = int(np.argmax(sizes))
    idx = np.flatnonzero(end_of == pop)
    n_keep = max(2, int(round(F * len(idx))))
    rng = np.random.default_rng(seed_of('organogenesis', CODE, 'thin', a.master))
    keep = np.ones(len(end_of), dtype=bool)
    keep[idx] = False
    keep[rng.choice(idx, size=n_keep, replace=False)] = True
    assert keep[scored].all()
    pos = np.cumsum(keep) - 1                      # row of each kept cell in the thinned data
    rec.update(thinned_end=pop, n_orig=int(len(idx)), n_keep=n_keep, weight=len(idx) / float(n_keep))
    # warm-up outside the timed steps
    t = time.time()
    Xw = np.random.default_rng(0).standard_normal((4096, N_COMPS))
    dw, iw = G.exact_knn_gpu(Xw, K_FETCH, device=a.device)
    Sw = E.build_symmetric_kernel(dw, iw.astype(np.int32), np.ones(len(Xw)), 'hard_cut', k=K)
    eow = np.full(len(Xw), -1, dtype=np.int64)
    eow[:64], eow[64:128] = 0, 1
    Mw, Bw, _ = G.absorb_system(Sw, np.ones(len(Xw)), eow, 2)
    G.pcg_gpu(Mw, Bw, tol=1e-12, device=a.device)
    G.weighted_pca_gpu(sparse.random(4096, 300, density=0.05, format='csr', random_state=0), np.ones(4096), 20,
                       device=a.device)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    rec['seconds_warmup'] = round(time.time() - t, 2)
    del Xw, dw, iw, Sw, Mw, Bw
    H = {}
    out_tmp = a.out.with_name(a.out.name + '.tmp')
    for name in a.pipelines.split(','):
        if name == 'full':
            r, H[name] = pipeline(name, X, np.ones(X.shape[0]), end_of, n_ends, E, G, torch, a.device, a.cpu)
            Hs = H[name][scored]
        else:
            w = np.ones(int(keep.sum()))
            if name == 'GA-w':
                w[end_of[keep] == pop] = len(idx) / float(n_keep)
            elif name != 'GA':
                raise SystemExit('unknown pipeline %s' % name)
            r, Hk = pipeline(name, X[keep], w, end_of[keep], n_ends, E, G, torch, a.device, a.cpu)
            Hs = Hk[pos[scored]]
            H[name] = Hs
        r['scored_thinned_fate_mean'] = float(np.nanmean(Hs[:, pop]))
        r['scored_nan'] = int(np.isnan(Hs).any(axis=1).sum())
        if name != 'full' and 'full' in H:
            Hf = H['full'][scored]
            tv = 0.5 * np.abs(Hs - Hf).sum(axis=1)
            r.update(scored_tv_vs_full_mean=float(np.nanmean(tv)), scored_tv_vs_full_max=float(np.nanmax(tv)),
                     scored_thinned_fate_shift_mean=float(np.nanmean(Hs[:, pop] - Hf[:, pop])))
        r['max_rss_gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2)
        rec['pipelines'].append(r)
        out_tmp.write_text(json.dumps(rec, indent=1))
        os.replace(out_tmp, a.out)
        print(json.dumps(r), flush=True)
    rec['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    out_tmp.write_text(json.dumps(rec, indent=1))
    os.replace(out_tmp, a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep')
    p.add_argument('--counts', type=Path, required=True)
    p.add_argument('--cells', type=Path, required=True)
    p.add_argument('--genes', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-cells', type=int, default=None, help='testing only: the first cells of the file')
    r = sub.add_parser('run')
    r.add_argument('--data', type=Path, required=True)
    r.add_argument('--master', required=True)
    r.add_argument('--engine', type=Path, required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--pipelines', default='full,GA,GA-w')
    r.add_argument('--cpu', action='store_true', help='also solve with the CPU AMG reference')
    r.add_argument('--device', default=None)
    a = ap.parse_args()
    cmd_prep(a) if a.cmd == 'prep' else cmd_run(a)


if __name__ == '__main__':
    main()
