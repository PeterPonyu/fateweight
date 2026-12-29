"""The real example of Figure 1: human retinal organoids after a sort that keeps 20% of the retinal ganglion cells, without and with weights.

python figure1_example.py --data DIR --out figure1_example.tsv
DIR holds retinal_organoid.npz and retinal_organoid.json, written by new_datasets_prepare.py. The components and the graph are those of
the package fateweight, the walk is solved by conjugate gradients, and umap-learn places the cells. Takes about one minute."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import umap
from scipy import sparse
from scipy.sparse.linalg import cg

from fateweight.embed import weighted_pca
from fateweight.graph import build_weighted_graph

FATE, KEPT, NEIGHBORS = "retinal ganglion cell", 0.2, 60


def fate_probability(X, terminal, in_fate, w):
    """Weighted components, and the probability that the weighted walk from each cell ends in the fate."""
    components = weighted_pca(X, w, n_comps=50)
    links = sparse.csr_matrix(build_weighted_graph(components, w, n_neighbors=NEIGHBORS, n_jobs=8).adjacency)
    links.data[:] = 1.0
    S = sparse.csr_matrix(sparse.diags(w) @ links @ sparse.diags(w))
    t, e = np.flatnonzero(~terminal), np.flatnonzero(in_fate)
    d = np.asarray(S.sum(1)).ravel()[t]
    h, info = cg((sparse.diags(d) - S[t][:, t]).tocsr(), np.asarray(S[t][:, e].sum(1)).ravel(), rtol=1e-10, M=sparse.diags(1 / d), maxiter=5000)
    if info:
        raise SystemExit("the solver did not converge")
    p = in_fate.astype(float)
    p[t] = np.clip(h, 0, 1)
    return components, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    z = np.load(a.data / "retinal_organoid.npz")
    names = np.array([*json.loads((a.data / "retinal_organoid.json").read_text())["ends"], "transient"])
    X = sparse.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), shape=tuple(z["X_shape"]))
    population = names[z["end_of"]]
    terminal, in_fate = population != "transient", population == FATE
    kept = np.random.default_rng(a.seed).choice(np.flatnonzero(in_fate), size=round(KEPT * in_fate.sum()), replace=False)
    keep = ~in_fate
    keep[kept] = True

    components, full = fate_probability(X, terminal, in_fate, np.ones(len(keep)))
    out = pd.DataFrame({"population": population, "kept in the sort": keep, "full data": full, "sorted": np.nan, "sorted, weighted": np.nan})
    sample = X[keep], terminal[keep], in_fate[keep]
    out.loc[keep, "sorted"] = fate_probability(*sample, np.ones(keep.sum()))[1]
    out.loc[keep, "sorted, weighted"] = fate_probability(*sample, np.where(in_fate[keep], in_fate.sum() / len(kept), 1.0))[1]
    out[["map 1", "map 2"]] = umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(components)
    out.to_csv(a.out, sep="\t", index=False)

    transient = out[~terminal]
    for k in ("full data", "sorted", "sorted, weighted"):
        error = np.sqrt(np.mean((transient[k] - transient["full data"]) ** 2))
        print(f"{k:<17} mean {transient[k].mean():.3f}  error {error:.3f}")


if __name__ == "__main__":
    main()
