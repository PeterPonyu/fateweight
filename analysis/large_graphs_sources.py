"""Components and neighbour distances of the two datasets from which large graphs are generated."""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gpu_solver as G  # noqa: E402
import main_study as MAIN  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--engine', required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('cohorts', nargs='+')
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location('engine', a.engine)
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    for c in a.cohorts:
        D = MAIN.load_mat(np, a.data_dir, c)
        coords = E.weighted_pca(D['X'], np.ones(D['X'].shape[0]), n_comps=50).astype(np.float64)
        d, _ = G.exact_knn_gpu(coords, 16)
        np.savez(a.out_dir / ('source_%s.npz' % c), coords=coords, end_of=np.asarray(D['end_of'], dtype=np.int64),
                 kth15=d[:, 15])
        print(c, coords.shape, flush=True)


if __name__ == '__main__':
    main()
