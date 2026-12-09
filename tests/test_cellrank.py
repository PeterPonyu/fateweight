"""Tests for fateweight.cellrank (pure helpers + optional CellRank 2 kernel adapters)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scanpy as sc
import scipy.sparse as sp

import fateweight as fw

_REFERENCE_CODE_DIR = Path(__file__).resolve().parents[2] / "code"


def test_reweight_transition_matrix_properties():
    T = sp.csr_matrix(
        [
            [0.0, 0.5, 0.5],
            [0.2, 0.0, 0.8],
            [0.4, 0.6, 0.0],
        ]
    )
    m = np.array([1.0, 5.0, 1.0])
    Tw = fw.reweight_transition_matrix(T, m)
    np.testing.assert_allclose(np.asarray(Tw.sum(axis=1)).ravel(), 1.0, atol=1e-14)
    # Row 0: [0, 0.5*5, 0.5*1] = [0, 2.5, 0.5] -> [0, 5/6, 1/6]
    np.testing.assert_allclose(Tw.toarray()[0], [0.0, 5.0 / 6.0, 1.0 / 6.0], atol=1e-14)

    # Unit weights leave a row-stochastic matrix unchanged
    T1 = fw.reweight_transition_matrix(T, np.ones(3))
    np.testing.assert_allclose(T1.toarray(), T.toarray(), atol=1e-14)


def test_weighted_dpt_matches_scanpy_at_unit_weights():
    adata = fw.load_synthetic_bifurcation()
    coords = fw.weighted_pca(adata.X, None, n_comps=30, svd_solver="full")
    tmp = ad.AnnData(np.zeros((adata.n_obs, 1), dtype=np.float32))
    tmp.obsm["X_pca"] = coords.astype(np.float32)
    sc.pp.neighbors(tmp, n_neighbors=15, n_pcs=30, use_rep="X_pca", random_state=0, transformer="sklearn")
    start_mask = adata.obs["is_progenitor"].to_numpy()

    # Scanpy reference DPT
    sc.tl.diffmap(tmp, n_comps=15)
    st = np.flatnonzero(start_mask)
    tmp.uns["iroot"] = int(st[np.argmin(((coords[st] - coords[st].mean(0)) ** 2).sum(1))])
    sc.tl.dpt(tmp, n_dcs=10)
    dpt_sc = tmp.obs["dpt_pseudotime"].to_numpy(dtype=np.float64)

    dpt_fw = fw.weighted_dpt(coords, tmp.obsp["connectivities"], start_mask, np.ones(adata.n_obs))
    np.testing.assert_allclose(dpt_fw, dpt_sc, atol=1e-5)

    # Cross-check against local reference weighted-DPT script when available
    ref_dpt_path = _REFERENCE_CODE_DIR / "e29_weighted_dpt.py"
    if ref_dpt_path.exists():
        if str(_REFERENCE_CODE_DIR) not in sys.path:
            sys.path.insert(0, str(_REFERENCE_CODE_DIR))
        spec = importlib.util.spec_from_file_location("_ref_weighted_dpt", ref_dpt_path)
        assert spec is not None and spec.loader is not None
        ref_dpt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref_dpt)
        w = fw.inclusion_weights(adata.obs["state"], {"fate_A": 0.2})
        dpt_w_fw = fw.weighted_dpt(coords, tmp.obsp["connectivities"], start_mask, w)
        dpt_w_ref = ref_dpt.dpt_weighted(coords, tmp.obsp["connectivities"], start_mask, w)
        np.testing.assert_allclose(dpt_w_fw, dpt_w_ref, atol=1e-12)


def test_cellrank_weighted_connectivity_and_pseudotime_kernels():
    cr = pytest.importorskip("cellrank")
    from cellrank.estimators import GPCCA

    adata = fw.load_synthetic_bifurcation()
    w1 = np.ones(adata.n_obs, dtype=np.float64)
    w5 = fw.inclusion_weights(adata.obs["state"], {"fate_A": 0.2})
    term_mask = adata.obs["state"].isin(["fate_A", "fate_B"]).to_numpy()
    start_mask = adata.obs["is_progenitor"].to_numpy()

    # 1. Weighted ConnectivityKernel
    ck_w = fw.weighted_connectivity_kernel(adata, w5, n_comps=30, n_neighbors=15)
    assert isinstance(ck_w, cr.kernels.PrecomputedKernel)
    T_ck = sp.csr_matrix(ck_w.transition_matrix)
    np.testing.assert_allclose(np.asarray(T_ck.sum(axis=1)).ravel(), 1.0, atol=1e-12)

    # Compare GPCCA fate probabilities on ck_w vs fateweight.solve_absorption
    est = GPCCA(ck_w)
    names = np.asarray(adata.obs_names)
    est.set_terminal_states(
        {
            "fate_A": list(names[adata.obs["state"].to_numpy() == "fate_A"]),
            "fate_B": list(names[adata.obs["state"].to_numpy() == "fate_B"]),
        }
    )
    est.compute_fate_probabilities(solver="direct", use_petsc=False, show_progress_bar=False)
    P_gpcca = np.asarray(est.fate_probabilities[["fate_A", "fate_B"]].X, dtype=np.float64)
    P_fw = fw.solve_absorption(
        T_ck, term_mask, adata.obs["state"], terminal_states=["fate_A", "fate_B"]
    ).probabilities
    np.testing.assert_allclose(P_gpcca, P_fw, atol=1e-8)

    # 2. Weighted PseudotimeKernel with design-weighted DPT and with explicit time_key
    pk_dpt = fw.weighted_pseudotime_kernel(
        adata, w5, start_mask=start_mask, use_weighted_dpt=True, n_comps=30, n_neighbors=15
    )
    assert isinstance(pk_dpt, cr.kernels.PrecomputedKernel)
    T_pt = sp.csr_matrix(pk_dpt.transition_matrix)
    np.testing.assert_allclose(np.asarray(T_pt.sum(axis=1)).ravel(), 1.0, atol=1e-12)

    pk_col = fw.weighted_pseudotime_kernel(
        adata, w1, time_key="pseudotime", n_comps=30, n_neighbors=15
    )
    assert isinstance(pk_col, cr.kernels.PrecomputedKernel)
    T_col = sp.csr_matrix(pk_col.transition_matrix)
    np.testing.assert_allclose(np.asarray(T_col.sum(axis=1)).ravel(), 1.0, atol=1e-12)

    # 3. Thinning bias reduction with weighted ConnectivityKernel (paper default n_comps=50)
    prog = start_mask
    ck_full = fw.weighted_connectivity_kernel(adata, w1, n_comps=50, n_neighbors=15)
    P_full = fw.solve_absorption(
        ck_full.transition_matrix, term_mask, adata.obs["state"], terminal_states=["fate_A", "fate_B"]
    ).probabilities[prog]

    fa_idx = np.flatnonzero(adata.obs["state"].to_numpy() == "fate_A")
    kept = np.random.default_rng(100).choice(fa_idx, size=int(round(0.2 * fa_idx.size)), replace=False)
    keep = np.ones(adata.n_obs, dtype=bool)
    keep[fa_idx] = False
    keep[kept] = True
    sub = adata[keep].copy()
    sub_prog = sub.obs["is_progenitor"].to_numpy()
    sub_term = sub.obs["state"].isin(["fate_A", "fate_B"]).to_numpy()

    ck_u = fw.weighted_connectivity_kernel(sub, np.ones(sub.n_obs), n_comps=50, n_neighbors=15)
    ck_wt = fw.weighted_connectivity_kernel(
        sub, fw.inclusion_weights(sub.obs["state"], {"fate_A": 0.2}), n_comps=50, n_neighbors=15
    )
    P_u = fw.solve_absorption(
        ck_u.transition_matrix, sub_term, sub.obs["state"], terminal_states=["fate_A", "fate_B"]
    ).probabilities[sub_prog]
    P_wt = fw.solve_absorption(
        ck_wt.transition_matrix, sub_term, sub.obs["state"], terminal_states=["fate_A", "fate_B"]
    ).probabilities[sub_prog]

    tv_u = float(0.5 * np.abs(P_u - P_full).sum(axis=1).mean())
    tv_wt = float(0.5 * np.abs(P_wt - P_full).sum(axis=1).mean())
    assert tv_wt < tv_u
