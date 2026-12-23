"""Maps genes to UCE tokens and computes the frozen embeddings."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

SPECIES = {'Mouse': 'mouse', 'Human': 'human', 'Zebrafish': 'zebrafish'}
PE_FILES = {'human': 'Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt',
            'mouse': 'Mus_musculus.GRCm39.gene_symbol_to_embedding_ESM2.pt',
            'zebrafish': 'Danio_rerio.GRCz11.gene_symbol_to_embedding_ESM2.pt'}
MODEL_FILE = '33l_8ep_1024t_1280.torch'
N_TOKENS = 145469
MIN_CELLS = 10
UCE = SimpleNamespace(pad_length=1536, sample_size=1024, cls_token_idx=3, CHROM_TOKEN_OFFSET=143574,
                      chrom_token_left_idx=1, chrom_token_right_idx=2, pad_token_idx=0, token_dim=5120, d_hid=5120,
                      output_dim=1280, nlayers=33, nhead=20, d_model=1280, dropout=0.05, batch_size=25)


class NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError('global %s.%s refused' % (module, name))


def uce_functions(code_dir, names):
    """Compile the named top-level functions of data_proc/data_utils.py from their source, without its imports."""
    import numpy as np
    import pandas as pd
    import torch
    src = (Path(code_dir) / 'data_proc' / 'data_utils.py').read_text()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if sorted(n.name for n in keep) != sorted(names):
        raise SystemExit('UCE functions not found: %s' % names)
    ns = dict(np=np, pd=pd, torch=torch, print=lambda *a, **k: None)
    exec(compile(ast.Module(body=keep, type_ignores=[]), 'data_utils.py', 'exec'), ns)
    return [ns[n] for n in names]


def load_cohort(np, counts_dir, cohort):
    from scipy import sparse
    z = np.load(Path(counts_dir) / ('%s.npz' % cohort), allow_pickle=False)
    C = sparse.csr_matrix((z['counts_data'], z['counts_indices'], z['counts_indptr']),
                          shape=tuple(int(v) for v in z['counts_shape']))
    return C, [str(g) for g in z['genes']], SPECIES[str(z['species'])]


def gene_mapping(a, np, C, genes, species):
    """UCE's gene filter, then its token rows, chromosome codes and start positions for the kept genes."""
    import torch
    get_spec_chrom_csv, adata_path_to_prot_chrom_starts = uce_functions(
        a.uce_code, ['get_spec_chrom_csv', 'adata_path_to_prot_chrom_starts'])
    files = Path(a.files)
    pe = torch.load(files / 'protein_embeddings' / PE_FILES[species], map_location='cpu', weights_only=True)
    spec_pe_genes = list({k.upper(): None for k in pe.keys()})
    del pe
    with open(files / 'species_offsets.pkl', 'rb') as fh:
        offsets = NoGlobals(fh).load()
    offset = offsets[species]
    block = min([o for o in offsets.values() if o > offset] + [UCE.CHROM_TOKEN_OFFSET]) - offset
    if len(spec_pe_genes) != block:
        raise SystemExit('%s: %d upper-cased genes against a token block of %d' % (species, len(spec_pe_genes), block))
    n_cells_of_gene = np.diff(C.tocsc().indptr)
    lower = {k.lower() for k in spec_pe_genes}
    gene_to_chrom_pos = get_spec_chrom_csv(str(files / 'species_chrom.csv'))
    rows = gene_to_chrom_pos.loc[gene_to_chrom_pos['species'] == species, 'gene_symbol'].value_counts()
    once = set(rows.index[rows == 1])
    base = np.array([n_cells_of_gene[i] >= MIN_CELLS and g.lower() in lower for i, g in enumerate(genes)])
    keep = np.array([bool(base[i]) and g.upper() in once for i, g in enumerate(genes)])
    kept = np.flatnonzero(keep)
    var_names = [genes[i] for i in kept]
    pe_idx, chroms, starts = adata_path_to_prot_chrom_starts(SimpleNamespace(var_names=var_names), species,
                                                             spec_pe_genes, gene_to_chrom_pos, offset)
    if len(chroms) != len(var_names) or len(starts) != len(var_names):
        raise SystemExit('chromosome table does not map one row per gene')
    info = dict(species=species, genes_source=len(genes), genes_min_cells=int((n_cells_of_gene >= MIN_CELLS).sum()),
                genes_used=int(len(kept)), genes_dropped_repeated_chrom=int(sum(bool(base[i]) and rows.get(g.upper(), 0) > 1 for i, g in enumerate(genes))),
                genes_dropped_no_chrom=int(sum(bool(base[i]) and rows.get(g.upper(), 0) == 0 for i, g in enumerate(genes))), token_rows=[int(pe_idx.min()), int(pe_idx.max())], offset=int(offset))
    return kept, pe_idx, chroms, starts, info


def cmd_genes(a):
    import numpy as np
    C, genes, species = load_cohort(np, a.counts, a.cohort)
    kept, pe_idx, chroms, starts, info = gene_mapping(a, np, C, genes, species)
    X = C[:, kept]
    info['cells_below_25_genes'] = int((np.diff(X.indptr) < 25).sum())
    info['cells_without_genes'] = int((np.diff(X.indptr) == 0).sum())
    print(json.dumps(info))


def cmd_embed(a):
    import numpy as np
    import torch
    from torch import nn
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(a.out)
    dest = out / ('U_%s.npy' % a.cohort)
    if dest.exists():
        print('exists', dest.name)
        return 0
    seeds = dict(ln.rstrip('\n').split('\t') for ln in open(a.seed_file) if ln.strip() and not ln.startswith('cohort'))
    seed = int(seeds[a.cohort]) % (2 ** 32)
    sys.path.insert(0, str(Path(a.uce_code).resolve()))
    from eval_data import MultiDatasetSentenceCollator, sample_cell_sentences
    from model import TransformerModel
    C, genes, species = load_cohort(np, a.counts, a.cohort)
    kept, pe_idx, chroms, starts, info = gene_mapping(a, np, C, genes, species)
    X = C[:, kept].tocsr()
    if np.any(np.diff(X.indptr) == 0):
        raise SystemExit('%s: a cell has no counts on the genes UCE uses' % a.cohort)
    t0 = time.time()
    model = TransformerModel(token_dim=UCE.token_dim, d_model=UCE.d_model, nhead=UCE.nhead, d_hid=UCE.d_hid,
                             nlayers=UCE.nlayers, dropout=UCE.dropout, output_dim=UCE.output_dim)
    model.pe_embedding = nn.Embedding.from_pretrained(torch.zeros(N_TOKENS, UCE.token_dim))
    sd = torch.load(Path(a.files) / MODEL_FILE, map_location='cpu', weights_only=True)
    model.load_state_dict(sd, strict=True)
    del sd
    if model.pe_embedding.weight.shape[0] != N_TOKENS:
        raise SystemExit('unexpected token table')
    model = model.eval().to(a.device)
    name = a.cohort
    d_pe, d_ch, d_st = {name: pe_idx}, {name: chroms}, {name: starts}
    collate = MultiDatasetSentenceCollator(UCE)
    np.random.seed(seed)
    n = X.shape[0]
    U = np.empty((n, UCE.output_dim), dtype=np.float32)
    lens = np.empty(n, dtype=np.int32)
    with torch.no_grad():
        for s in range(0, n, UCE.batch_size):
            e = min(n, s + UCE.batch_size)
            batch = []
            for i in range(s, e):
                counts = torch.tensor(np.asarray(X[i].todense(), dtype=np.int64)[0]).unsqueeze(0)
                w = torch.log1p(counts)
                w = w / torch.sum(w)
                bs, msk, seq_len, cs = sample_cell_sentences(counts, w, name, UCE, dataset_to_protein_embeddings=d_pe,
                                                             dataset_to_chroms=d_ch, dataset_to_starts=d_st)
                batch.append((bs, msk, i, seq_len, cs))
                lens[i] = seq_len
            sent, mask, _, _ = collate(batch)
            sent = sent.permute(1, 0).to(a.device)
            sent = nn.functional.normalize(model.pe_embedding(sent.long()), dim=2)
            _, emb = model.forward(sent, mask=mask.to(a.device))
            U[s:e] = emb.detach().cpu().numpy()
            if a.limit and e >= a.limit:
                n = e
                U, lens = U[:n], lens[:n]
                break
    info.update(cohort=a.cohort, n_cells=int(n), seconds=round(time.time() - t0, 1), batch_size=UCE.batch_size,
                sentence_length=[int(lens.min()), int(lens.max())], device=a.device, torch=torch.__version__,
                cuda=torch.version.cuda, finite=bool(np.isfinite(U).all()),
                norm_range=[float(np.linalg.norm(U, axis=1).min()), float(np.linalg.norm(U, axis=1).max())],
                cells_below_25_genes=int((np.diff(X.indptr) < 25).sum()), limit=a.limit)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / ('.U_%s.%d.npy' % (a.cohort, os.getpid()))
    np.save(tmp, U)
    info['sha256'] = hashlib.sha256(tmp.read_bytes()).hexdigest()
    os.replace(tmp, dest)
    (out / ('U_%s.json' % a.cohort)).write_text(json.dumps(info, indent=1))
    print(json.dumps(info))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('embed', 'genes'):
        p = sub.add_parser(name)
        p.add_argument('--uce-code', required=True)
        p.add_argument('--files', required=True, help='species_offsets.pkl, species_chrom.csv, protein_embeddings/, model')
        p.add_argument('--counts', required=True)
        p.add_argument('--cohort', required=True)
    e = sub.choices['embed']
    e.add_argument('--seed-file', required=True, help='tab-separated cohort and seed, from the representations plan')
    e.add_argument('--out', required=True)
    e.add_argument('--device', default='cuda')
    e.add_argument('--limit', type=int, default=0, help='for trials: stop after this many cells')
    a = ap.parse_args()
    return dict(embed=cmd_embed, genes=cmd_genes)[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
