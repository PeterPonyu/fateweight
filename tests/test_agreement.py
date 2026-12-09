"""Core mathematical agreement and invariance tests for fateweight.

Verifies:
1. Unit weights (all weights == 1) reproduce unweighted PCA, adjacency, and absorption to < 1e-12.
2. Integer weights equal explicit cell replication identically (< 1e-10) for PCA and absorption.
3. Absorption probability rows lie in [0, 1] and sum to 1 (with NaN for unreachable cells).
4. AMG-CG matches direct sparse LU to < 1e-8 on symmetric, unnormalized weighted, and
   row-normalized reversible transition matrices (when pyamg is installed).
5. Bit-for-bit / machine-precision agreement with the reference paper scripts (jumplib.py,
   test_b.py, jumplib_amg.py, e21_list_cut.py) when executed within the companion study workspace.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import fateweight as fw
from fateweight.embed import _canonicalize_svd_signs

_COMPANION_CODE_DIR = Path(__file__).resolve().parents[2] / "code"


def _load_companion_module(name: str):
    path = _COMPANION_CODE_DIR / f"{name}.py"
    if not path.exists():
        pytest.skip(f"Companion reference script {name}.py not present in standalone checkout.")
    if str(_COMPANION_CODE_DIR) not in sys.path:
        sys.path.insert(0, str(_COMPANION_CODE_DIR))
    spec = importlib.util.spec_from_file_location(f"_companion_{name}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_small_graph_problem(n: int = 180, n_vars: int = 25, seed: int = 7):
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.0, 2.0, size=n)
    br = np.where(t < 0.8, 0, rng.integers(1, 3, size=n))
    latent = np.zeros((n, 4), dtype=np.float64)
    latent[:, 0] = np.minimum(t, 1.0) * 2.5
    up = np.clip(t - 0.8, 0.0, None) * 2.5
    latent[br == 1, 1] = up[br == 1]
    latent[br == 2, 2] = up[br == 2]
    latent[:, 3] = rng.normal(0.0, 0.3, size=n)
    Q, _ = np.linalg.qr(rng.normal(size=(n_vars, 4)))
    X = latent @ (Q * 2.5).T + rng.normal(0.0, 0.3, size=(n, n_vars))
    term_mask = ((br == 1) & (t > 1.65)) | ((br == 2) & (t > 1.65))
    labels = np.where((br == 1) & (t > 1.65), "E0", np.where((br == 2) & (t > 1.65), "E1", "transient"))
    return X, term_mask, labels


# ---------------------------------------------------------------------------- (1) weights == 1
def test_unit_weights_reproduce_unweighted_pca_dense_and_sparse():
    rng = np.random.default_rng(1)
    X_dense = rng.normal(size=(120, 30))
    X_sparse = sp.csr_matrix(np.where(rng.uniform(size=(120, 30)) < 0.35, X_dense, 0.0))

    # Reference unweighted SVD
    mu = X_dense.mean(axis=0)
    _, _, Vt_ref = np.linalg.svd(X_dense - mu, full_matrices=False)
    Vt_ref = _canonicalize_svd_signs(Vt_ref[:12])
    Z_ref = (X_dense - mu) @ Vt_ref.T

    Z_full = fw.weighted_pca(X_dense, np.ones(120), n_comps=12, svd_solver="full")
    Z_arpack = fw.weighted_pca(X_dense, np.ones(120), n_comps=12, svd_solver="arpack")
    Z_none = fw.weighted_pca(X_dense, None, n_comps=12, svd_solver="full")

    np.testing.assert_allclose(Z_full, Z_ref, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(Z_arpack, Z_ref, atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(Z_none, Z_ref, atol=1e-12, rtol=0.0)

    # Sparse ARPACK vs dense full SVD
    Z_sp_arpack, info_sp = fw.weighted_pca(
        X_sparse, np.ones(120), n_comps=10, svd_solver="arpack", return_info=True
    )
    Z_sp_full, info_dn = fw.weighted_pca(
        X_sparse.toarray(), np.ones(120), n_comps=10, svd_solver="full", return_info=True
    )
    np.testing.assert_allclose(Z_sp_arpack, Z_sp_full, atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(info_sp["variance_ratio"], info_dn["variance_ratio"], atol=1e-12)


def test_unit_weights_reproduce_unweighted_graph_and_absorption():
    X, term_mask, labels = _make_small_graph_problem()
    n = X.shape[0]
    coords = fw.weighted_pca(X, np.ones(n), n_comps=10, svd_solver="full")
    g_ones = fw.build_weighted_graph(coords, np.ones(n), n_neighbors=12)
    g_none = fw.build_weighted_graph(coords, None, n_neighbors=12)

    # Adjacency equals binary OR of positive-distance kNN
    A_ref = (g_ones.distances > 0).astype(float)
    A_ref = ((A_ref + A_ref.T) > 0).astype(float).tocsr()
    assert (g_ones.adjacency != A_ref).nnz == 0
    assert (g_ones.weights_matrix != A_ref).nnz == 0
    assert (g_ones.adjacency != g_none.adjacency).nnz == 0

    res_weighted = fw.solve_absorption(g_ones, term_mask, labels, terminal_states=["E0", "E1"])
    res_unweighted = fw.solve_absorption(A_ref, term_mask, labels, terminal_states=["E0", "E1"])
    np.testing.assert_allclose(
        res_weighted.probabilities, res_unweighted.probabilities, atol=1e-12, rtol=0.0
    )

    # Passing row-normalized transition matrix gives identical absorption probabilities
    res_trans = fw.solve_absorption(
        g_ones.transition, term_mask, labels, terminal_states=["E0", "E1"]
    )
    np.testing.assert_allclose(
        res_trans.probabilities, res_unweighted.probabilities, atol=1e-12, rtol=0.0
    )


# -------------------------------------------------------------------- (2) integer replication
def test_integer_weights_pca_equals_explicit_cell_replication():
    rng = np.random.default_rng(42)
    n, g = 90, 24
    X = rng.normal(size=(n, g))
    X_sparse = sp.csr_matrix(np.where(rng.uniform(size=(n, g)) < 0.4, X, 0.0))
    m = rng.choice([1, 2, 3, 5], size=n, p=[0.5, 0.2, 0.15, 0.15])
    rep_idx = np.repeat(np.arange(n), m)
    first_idx = np.cumsum(m) - m

    # Dense explicit replication
    X_rep = X[rep_idx]
    mu_rep = X_rep.mean(axis=0)
    _, s_rep, Vt_rep = np.linalg.svd(X_rep - mu_rep, full_matrices=False)
    Vt_rep = _canonicalize_svd_signs(Vt_rep[:10])
    Z_rep_unique = ((X_rep - mu_rep) @ Vt_rep.T)[first_idx]

    Z_full, info_full = fw.weighted_pca(X, m, n_comps=10, svd_solver="full", return_info=True)
    Z_arpack, info_arpack = fw.weighted_pca(X, m, n_comps=10, svd_solver="arpack", return_info=True)
    np.testing.assert_allclose(Z_full, Z_rep_unique, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(Z_arpack, Z_rep_unique, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(info_full["singular_values"], s_rep[:10], atol=1e-11)
    np.testing.assert_allclose(info_arpack["mean"], mu_rep, atol=1e-12)

    # Sparse explicit replication
    X_sp_rep = X_sparse.toarray()[rep_idx]
    mu_sp = X_sp_rep.mean(axis=0)
    _, _, Vt_sp = np.linalg.svd(X_sp_rep - mu_sp, full_matrices=False)
    Vt_sp = _canonicalize_svd_signs(Vt_sp[:10])
    Z_sp_rep_unique = ((X_sp_rep - mu_sp) @ Vt_sp.T)[first_idx]
    Z_sp_w = fw.weighted_pca(X_sparse, m, n_comps=10, svd_solver="arpack")
    np.testing.assert_allclose(Z_sp_w, Z_sp_rep_unique, atol=1e-10, rtol=0.0)


def test_integer_weights_absorption_equals_explicit_graph_replication():
    """For any symmetric binary graph A and integer cell multiplicities m_i,
    unweighted absorption on the explicitly replicated graph (each cell i replaced by m_i
    copies connected to all copies of i's neighbours, with or without intra-copy cliques)
    equals weighted absorption with W_ij = A_ij * m_j to machine precision (< 1e-12)."""
    X, term_mask, labels = _make_small_graph_problem(n=140, n_vars=20, seed=11)
    n = X.shape[0]
    m = np.ones(n, dtype=int)
    m[labels == "E0"] = 5
    m[labels == "E1"] = 2
    # Also assign integer weights > 1 to a subset of transient cells
    m[np.arange(n) % 7 == 0] = 3

    coords = fw.weighted_pca(X, m, n_comps=10, svd_solver="full")
    graph = fw.build_weighted_graph(coords, m, n_neighbors=15)

    # Weighted solve on original n cells
    res_weighted = fw.solve_absorption(graph, term_mask, labels, terminal_states=["E0", "E1"])

    # Explicitly construct the replicated unweighted graph of N_rep = sum(m) nodes:
    # M_exp (N_rep x n) maps each unique cell i to its m_i copies.
    rep_idx = np.repeat(np.arange(n), m)
    n_rep = rep_idx.size
    first_idx = np.cumsum(m) - m
    M_exp = sp.csr_matrix(
        (np.ones(n_rep, dtype=np.float64), (np.arange(n_rep), rep_idx)),
        shape=(n_rep, n),
    )
    # Without self-cliques: A_rep = M_exp @ A @ M_exp^T (since A has 0 diagonal)
    A_rep = (M_exp @ graph.adjacency @ M_exp.T).tocsr()
    # With intra-copy cliques (adding 1s between distinct copies of the same cell)
    block_self = (M_exp @ M_exp.T).tocsr()
    block_self.setdiag(0.0)
    block_self.eliminate_zeros()
    A_rep_clique = (A_rep + block_self).tocsr()

    term_rep = term_mask[rep_idx]
    labels_rep = labels[rep_idx]

    res_rep = fw.solve_absorption(A_rep, term_rep, labels_rep, terminal_states=["E0", "E1"])
    res_rep_clique = fw.solve_absorption(
        A_rep_clique, term_rep, labels_rep, terminal_states=["E0", "E1"]
    )

    np.testing.assert_allclose(
        res_weighted.probabilities, res_rep.probabilities[first_idx], atol=1e-12, rtol=0.0
    )
    np.testing.assert_allclose(
        res_weighted.probabilities, res_rep_clique.probabilities[first_idx], atol=1e-12, rtol=0.0
    )
    # All copies of any cell have identical probabilities
    for i in range(n):
        copies = np.flatnonzero(rep_idx == i)
        np.testing.assert_allclose(
            res_rep.probabilities[copies],
            np.broadcast_to(res_weighted.probabilities[i], (copies.size, 2)),
            atol=1e-12,
        )


def test_weight_cut_neighbour_list_invariant():
    """Every cell's directed weight-cut list reaches cumulative weight >= k - 1,
    and dropping its farthest kept neighbour brings cumulative weight strictly < k - 1."""
    X, _, labels = _make_small_graph_problem(n=200, n_vars=20, seed=19)
    rng = np.random.default_rng(19)
    m = rng.choice([1.0, 2.5, 5.0], size=X.shape[0], p=[0.6, 0.2, 0.2])
    k = 15
    graph = fw.build_weighted_graph(X, m, n_neighbors=k)
    Dm = graph.distances.tocsr()
    for i in range(X.shape[0]):
        js = Dm.indices[Dm.indptr[i] : Dm.indptr[i + 1]]
        ds = Dm.data[Dm.indptr[i] : Dm.indptr[i + 1]]
        order = np.argsort(ds, kind="stable")
        js = js[order][ds[order] > 0.0]
        cnt = int(graph.neighbor_counts[i])
        kept = js[:cnt]
        total_w = float(m[kept].sum())
        if cnt < js.size:
            assert total_w >= (k - 1) - 1e-12
        if cnt > 1:
            assert float(m[kept[:-1]].sum()) < (k - 1) + 1e-12
        # Every directed cut neighbour has exact transition weight m_j in weights_matrix
        row_vals = np.asarray(graph.weights_matrix[i, kept].todense()).ravel()
        np.testing.assert_allclose(row_vals, m[kept], atol=1e-15)


# ----------------------------------------------------------- (3) row sums, bounds, unreachable
def test_rows_sum_to_one_in_unit_interval_and_unreachable_nan():
    X, term_mask, labels = _make_small_graph_problem(n=150, n_vars=20, seed=3)
    m = fw.inclusion_weights(labels, {"E0": 0.2})
    coords = fw.weighted_pca(X, m, n_comps=10)
    graph = fw.build_weighted_graph(coords, m, n_neighbors=12)

    # Append 2 disconnected transient nodes that cannot reach any terminal state
    n = X.shape[0]
    W_ext = sp.block_diag(
        [graph.weights_matrix, sp.csr_matrix([[0.0, 1.0], [1.0, 0.0]])], format="csr"
    )
    term_ext = np.concatenate([term_mask, [False, False]])
    labels_ext = np.concatenate([labels, ["transient", "transient"]])

    res = fw.solve_absorption(W_ext, term_ext, labels_ext, terminal_states=["E0", "E1"])
    P = res.probabilities
    assert P.shape == (n + 2, 2)

    # Disconnected nodes are NaN
    assert np.all(np.isnan(P[-2:]))
    assert not res.reachable_mask[-1] and not res.reachable_mask[-2]

    # Connected nodes are in [0, 1] and sum to 1
    fin = np.isfinite(P).all(axis=1)
    assert fin[:n].all()
    assert np.all(P[fin] >= 0.0) and np.all(P[fin] <= 1.0)
    np.testing.assert_allclose(P[fin].sum(axis=1), 1.0, atol=1e-12, rtol=0.0)

    # Terminal nodes are exact one-hot
    np.testing.assert_array_equal(P[labels_ext == "E0"], np.tile([1.0, 0.0], ((labels_ext == "E0").sum(), 1)))
    np.testing.assert_array_equal(P[labels_ext == "E1"], np.tile([0.0, 1.0], ((labels_ext == "E1").sum(), 1)))

    # Transition matrix row sums are 1.0 for every connected row
    row_sums = np.asarray(graph.transition.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-14)


# ------------------------------------------------------------------ (4) AMG vs direct sparse LU
def test_amg_matches_direct_sparse_lu():
    pytest.importorskip("pyamg")
    X, term_mask, labels = _make_small_graph_problem(n=300, n_vars=25, seed=5)
    m = fw.inclusion_weights(labels, {"E0": 0.2})
    coords = fw.weighted_pca(X, m, n_comps=12)

    # Case A: Unweighted symmetric adjacency
    g_unw = fw.build_weighted_graph(coords, np.ones(X.shape[0]), n_neighbors=15)
    r_lu_u = fw.solve_absorption(g_unw.adjacency, term_mask, labels, solver="direct")
    r_amg_u = fw.solve_absorption(g_unw.adjacency, term_mask, labels, solver="amg", tol=1e-11)
    assert r_amg_u.solver_used == "amg"
    assert r_amg_u.scaling_mode == "symmetric"
    assert r_amg_u.iterations is not None and all(i > 0 for i in r_amg_u.iterations)
    np.testing.assert_allclose(r_amg_u.probabilities, r_lu_u.probabilities, atol=1e-8, rtol=0.0)

    # Case B: Unnormalized weighted matrix W = A @ diag(m)
    g_w = fw.build_weighted_graph(coords, m, n_neighbors=15)
    r_lu_w = fw.solve_absorption(g_w.weights_matrix, term_mask, labels, solver="direct")
    r_amg_w = fw.solve_absorption(g_w.weights_matrix, term_mask, labels, solver="amg", tol=1e-11)
    assert r_amg_w.solver_used == "amg"
    np.testing.assert_allclose(r_amg_w.probabilities, r_lu_w.probabilities, atol=1e-8, rtol=0.0)

    # Case C: Row-normalized reversible transition matrix P = D^{-1} A diag(m)
    r_amg_p = fw.solve_absorption(g_w.transition, term_mask, labels, solver="amg", tol=1e-11)
    assert r_amg_p.solver_used == "amg"
    assert "detailed-balance" in (r_amg_p.scaling_mode or "")
    np.testing.assert_allclose(r_amg_p.probabilities, r_lu_w.probabilities, atol=1e-8, rtol=0.0)

    # Case D: solver="auto" triggers AMG when transient count >= amg_threshold
    r_auto = fw.solve_absorption(g_w, term_mask, labels, solver="auto", amg_threshold=10, tol=1e-11)
    assert r_auto.solver_used == "amg"
    np.testing.assert_allclose(r_auto.probabilities, r_lu_w.probabilities, atol=1e-8, rtol=0.0)

    # Case E: Non-reversible directed graph raises under solver="amg", warns & falls back under "auto"
    g_dir = fw.build_weighted_graph(coords, m, n_neighbors=15, symmetrize="none")
    with pytest.raises(ValueError, match="reversible"):
        fw.solve_absorption(g_dir.weights_matrix, term_mask, labels, solver="amg")
    with pytest.warns(UserWarning, match="non-reversible"):
        r_fb = fw.solve_absorption(
            g_dir.weights_matrix, term_mask, labels, solver="auto", amg_threshold=10
        )
    assert r_fb.solver_used == "direct"


# -------------------------------------------- (5) exact agreement against companion code/*.py
def test_exact_agreement_with_companion_reference_scripts():
    J = _load_companion_module("jumplib")
    TB = _load_companion_module("test_b")
    E21 = _load_companion_module("e21_list_cut")

    X, term_mask, labels = _make_small_graph_problem(n=220, n_vars=25, seed=13)
    m = fw.inclusion_weights(labels, {"E0": 0.2})
    ends = ["E0", "E1"]
    end_of = np.array([ends.index(s) if s in ends else -1 for s in labels], dtype=int)

    # 1. Exact kNN distances vs jumplib.knn_distances
    coords = fw.weighted_pca(X, m, n_comps=12, svd_solver="full")
    Dm_fw = fw.knn_distances(coords, n_neighbors=15, exact=True)
    Dm_ref = J.knn_distances(coords, 15)
    np.testing.assert_allclose(Dm_fw.toarray(), Dm_ref.toarray(), atol=1e-14, rtol=0.0)

    # 2. Weight-cut graph vs test_b.weighted_lists (bit-for-bit identical)
    g_fw = fw.weight_cut_graph(Dm_fw, m, n_neighbors=15)
    W_ref = TB.weighted_lists(Dm_ref, m, k=15)
    assert (g_fw.weights_matrix != W_ref).nnz == 0

    # 3. min_neighbors=5 floor vs e21_list_cut.lists_M5 (bit-for-bit identical)
    m_extreme = fw.inclusion_weights(labels, {"E0": 0.02})
    g_m5 = fw.weight_cut_graph(Dm_fw, m_extreme, n_neighbors=15, min_neighbors=5)
    W_m5_ref = E21.lists_M5(Dm_ref, m_extreme, k=15, floor=5)
    assert (g_m5.weights_matrix != W_m5_ref).nnz == 0

    # 4. Direct absorption vs jumplib.solve
    res_fw = fw.solve_absorption(g_fw, term_mask, labels, terminal_states=ends, solver="direct")
    res_ref = J.solve(W_ref, end_of, len(ends))
    np.testing.assert_allclose(res_fw.probabilities, res_ref.H, atol=1e-13, rtol=0.0)

    # 5. AMG absorption vs jumplib_amg.solve (if pyamg installed)
    if importlib.util.find_spec("pyamg") is not None:
        JA = _load_companion_module("jumplib_amg")
        res_amg_fw = fw.solve_absorption(
            g_fw, term_mask, labels, terminal_states=ends, solver="amg", tol=1e-12
        )
        res_amg_ref = JA.solve(W_ref, end_of, len(ends))
        np.testing.assert_allclose(res_amg_fw.probabilities, res_amg_ref.H, atol=1e-10, rtol=0.0)
