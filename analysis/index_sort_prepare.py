"""Prepares the index-sorted dataset and its recorded surface markers."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

CHANNELS = ('FSC.H', 'CD34', 'CD16', 'c.Kit', 'EPCR', 'Flk2', 'CD150', 'CD48', 'Lin', 'Sca1')
NARROW = ('LTHSC', 'LMPP', 'MPP', 'CMP', 'MEP', 'GMP', 'MPP1', 'MPP2', 'MPP3', 'STHSC')
ENDS = ('MEP', 'GMP', 'LMPP')
GATES = {'index_sort_mep': 'MEP', 'index_sort_lmpp': 'LMPP'}
N_HVG = 2000
MIN_CELLS = 3
N_SCORED = 1000
SRC = {'counts': 'GSE81682_HTSeq_counts.txt.gz',
       'flow': 'coordinates_gene_counts_flow_cytometry.txt.gz',
       'types': 'all_cell_types.txt'}


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def canon(name):
    return name.replace('LT.HSC', 'LT-HSC')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    import anndata
    import numpy as np
    import scanpy as sc
    from scipy import sparse

    paths = {k: a.src / v for k, v in SRC.items()}
    rec: dict = dict(sources={k: dict(file=SRC[k], sha256=sha256(p), bytes=os.path.getsize(p)) for k, p in paths.items()})

    # Index intensities: the cells, in the flow file's order.
    with gzip.open(paths['flow'], 'rt') as fh:
        hdr = fh.readline().rstrip('\n').split('\t')
        col = [hdr.index(c) for c in CHANNELS]
        cells, facs, no_index = [], [], []
        for line in fh:
            f = line.rstrip('\n').split('\t')
            vals = [f[i] for i in col]
            if any(v in ('NA', '') for v in vals):
                no_index.append(canon(f[0]))
                continue
            cells.append(canon(f[0]))
            facs.append([float(v) for v in vals])
    facs = np.asarray(facs, dtype=np.float64)
    if len(set(cells)) != len(cells) or not np.isfinite(facs).all():
        raise SystemExit('flow file: duplicate names or non-finite intensities')
    n = len(cells)

    # Recorded types.
    with open(paths['types']) as fh:
        thdr = fh.readline().rstrip('\n').split('\t')
        types = {}
        for line in fh:
            f = line.rstrip('\n').split('\t')
            types[f[0]] = dict(zip(thdr, (int(float(v)) for v in f[1:])))
    missing = [c for c in cells if c not in types]
    if missing:
        raise SystemExit('cells without a type row: %d' % len(missing))
    end_of = np.full(n, -1, dtype=np.int16)
    for i, c in enumerate(cells):
        t = [k for k in NARROW if types[c][k] == 1]
        if len(t) == 1 and t[0] in ENDS:
            end_of[i] = ENDS.index(t[0])
    end_counts = np.bincount(end_of[end_of >= 0], minlength=len(ENDS)).astype(np.int32)

    # Counts of those cells, Ensembl rows only.
    with gzip.open(paths['counts'], 'rt') as fh:
        chdr = fh.readline().rstrip('\n').split('\t')
        pos = {c: j for j, c in enumerate(chdr[1:])}
        miss = [c for c in cells if c not in pos]
        if miss:
            raise SystemExit('cells without counts: %d' % len(miss))
        take = np.array([pos[c] for c in cells], dtype=np.int64)
        genes, rows, n_rows, n_drop = [], [], 0, 0
        for line in fh:
            n_rows += 1
            g, rest = line.split('\t', 1)
            if not g.startswith('ENSMUSG'):
                n_drop += 1
                continue
            v = np.array(rest.split('\t'), dtype=np.float64)[take]
            genes.append(g)
            rows.append(v)
    C = np.vstack(rows).T  # cells x genes
    if (C < 0).any() or not np.allclose(C, np.round(C)):
        raise SystemExit('counts are not non-negative integers')
    total = C.sum(axis=1)
    if (total <= 0).any():
        raise SystemExit('a cell has no counts')
    L = np.log1p(1e4 * C / total[:, None])
    detected = (C > 0).sum(axis=0) >= MIN_CELLS
    gi = np.flatnonzero(detected)
    ad = anndata.AnnData(X=sparse.csr_matrix(L[:, gi].astype(np.float32)))
    ad.var_names = [genes[j] for j in gi]
    sc.pp.highly_variable_genes(ad, flavor='seurat', n_top_genes=N_HVG)
    hv = np.flatnonzero(ad.var['highly_variable'].to_numpy())
    if len(hv) != N_HVG:
        raise SystemExit('expected %d variable genes, got %d' % (N_HVG, len(hv)))
    keep_genes = gi[hv]
    X = sparse.csr_matrix(L[:, keep_genes].astype(np.float32))
    X.sort_indices()

    # Scored cells.
    seed = int.from_bytes(hashlib.sha256(b'index_sort|scored').digest()[:8], 'big')
    nonterm = np.flatnonzero(end_of < 0)
    g = np.random.Generator(np.random.PCG64(seed))
    scored = np.sort(g.choice(nonterm, size=min(N_SCORED, len(nonterm)), replace=False)).astype(np.int32)

    sort_group = np.array([c.rsplit('_', 1)[0] for c in cells])
    a.out.mkdir(parents=True, exist_ok=True)
    os.chmod(a.out, 0o700)
    outs = {}
    for cid, gate_name in GATES.items():
        gate = ENDS.index(gate_name)
        p = a.out / ('%s.npz' % cid)
        tmp = p.with_name(p.name + '.tmp')
        with open(tmp, 'wb') as fh:
            np.savez(fh, X_data=X.data, X_indices=X.indices.astype(np.int32), X_indptr=X.indptr.astype(np.int32),
                     X_shape=np.array(X.shape, dtype=np.int64), end_of=end_of, scored=scored,
                     n_ends=np.array([len(ENDS)], dtype=np.int32), end_counts=end_counts,
                     sel_ends=np.array([gate], dtype=np.int32), facs=facs, facs_names=np.array(CHANNELS),
                     sort_group=sort_group, cells=np.array(cells))
        os.chmod(tmp, 0o600)
        os.replace(tmp, p)
        outs[cid] = dict(file=p.name, sha256=sha256(p), gate=gate_name, gate_index=gate)
    rec.update(
        n_cells=int(n), n_without_index=len(no_index), n_count_rows=int(n_rows), n_rows_dropped=int(n_drop), n_genes_ensembl=len(genes),
        n_genes_detected=int(detected.sum()), n_hvg=int(len(keep_genes)), ends=list(ENDS),
        end_counts=[int(v) for v in end_counts], n_nonterminal=int(len(nonterm)), n_scored=int(len(scored)),
        sort_groups={k: int(v) for k, v in zip(*np.unique(sort_group, return_counts=True))},
        channels=list(CHANNELS), outputs=outs,
        settings=dict(norm='log1p(1e4*counts/total over Ensembl rows)', hvg="scanpy seurat flavour, 2,000 genes",
                      min_cells=MIN_CELLS, scored_seed='derived from index_sort|scored'))
    with open(a.out / 'index_sort_prepared.json', 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps({k: rec[k] for k in ('n_cells', 'n_without_index', 'n_genes_ensembl', 'n_genes_detected', 'n_hvg', 'end_counts',
                                         'n_nonterminal', 'n_scored', 'sort_groups')}))


if __name__ == '__main__':
    main()
