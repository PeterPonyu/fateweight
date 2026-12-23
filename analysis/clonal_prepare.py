"""Prepares the clonal datasets: at most 12,000 cells, scored cells, clones and their fate shares."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

CAP = 12000


def reduce_cells(X, end_of, scored, rng):
    """A dataset over the cap keeps every scored cell and a uniform sample of the others."""
    n = X.shape[0]
    if n <= CAP:
        return X, end_of, scored
    is_scored = np.zeros(n, dtype=bool)
    is_scored[scored] = True
    keep = is_scored.copy()
    keep[rng.choice(np.flatnonzero(~is_scored), size=CAP - len(scored), replace=False)] = True
    pos = np.flatnonzero(keep)
    inv = np.full(n, -1, dtype=np.int64)
    inv[pos] = np.arange(len(pos))
    return X[pos], end_of[pos], inv[scored]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True, help='one prepared dataset (.npz)')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    z = np.load(a.data, allow_pickle=False)
    X = sparse.csr_matrix((z['X_data'], z['X_indices'], z['X_indptr']), shape=tuple(int(v) for v in z['X_shape']))
    X, end_of, scored = reduce_cells(X, np.asarray(z['end_of']), np.asarray(z['scored']), np.random.default_rng(a.seed))
    X = sparse.csr_matrix(X, dtype=np.float32)
    X.sort_indices()
    n_ends = int(z['n_ends'][0])
    end_cells = np.bincount(end_of[end_of >= 0], minlength=n_ends)
    # grp_id: clone of each scored cell; grp_y: fate shares of the clone's later cells; var_corr: their sampling variance
    np.savez(a.out, X_data=X.data, X_indices=X.indices.astype(np.int32), X_indptr=X.indptr.astype(np.int64),
             X_shape=np.array(X.shape, dtype=np.int64), end_of=end_of.astype(np.int32), scored=scored.astype(np.int32),
             n_ends=np.array([n_ends], dtype=np.int32), grp_id=z['grp_id'].astype(np.int64),
             grp_y=z['grp_y'].astype(np.float64), var_corr=z['var_corr'].astype(np.float64), end_cells=end_cells.astype(np.int64))
    print(json.dumps(dict(n_cells=int(X.shape[0]), n_scored=int(len(scored)), n_ends=n_ends,
                          n_clones=int(len(np.unique(z['grp_id']))))))


if __name__ == '__main__':
    main()
