"""Distance of the fate probabilities from the average fate shares after whole sorts of the clonal datasets."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import clonal_skill as KS
import numpy as np

ARMS = ('none', 'PLW', 'down', 'twin')


def spread(Z, H):
    """Mean over clones of the squared distance between a cell's fate probabilities and the average shares."""
    P = np.where(np.isfinite(H).all(axis=1, keepdims=True), H, Z['floor'])
    _, m = KS.by_clone(((P - Z['floor']) ** 2).sum(axis=1), Z['grp_id'])
    return float(np.mean(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--codes', required=True)
    ap.add_argument('--bundles', type=Path, required=True, help='the prepared clonal datasets')
    ap.add_argument('--full', type=Path, required=True, help='the answers of the unthinned graphs, k15/ and k60/')
    ap.add_argument('--out', type=Path, required=True, help='the answers after whole sorts, k15/draws/ and k60/draws/')
    ap.add_argument('--json', type=Path, required=True)
    a = ap.parse_args()
    res = {'60': {}, '15': {}}
    for k in res:
        for c in a.codes.split(','):
            Z, v = KS.load_clonal(a.bundles / (c + '.npz')), defaultdict(list)
            full = spread(Z, np.load(a.full / ('k' + k) / (c + '.npz'), allow_pickle=False)['H_full'].astype(float))
            for f in sorted((a.out / ('k' + k) / 'draws' / c).glob('*.npz')):
                z = np.load(f, allow_pickle=False)
                for x in ARMS:
                    v[x].append(spread(Z, z['H_' + x].astype(float)))
            res[k][c] = dict(full=full, **{x: float(np.mean(y)) / full for x, y in v.items()})
    a.json.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
