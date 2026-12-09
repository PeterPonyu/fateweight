"""Regression tests for fateweight v2.0.0 bug fixes and features (M1, M2, M4, M5, diagnose_selection)."""

from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest

import fateweight as fw


def test_version_and_defaults():
    assert fw.__version__ == "2.0.0"
    sig_abs = inspect.signature(fw.solve_absorption)
    assert sig_abs.parameters["tol"].default == 1e-12
    assert sig_abs.parameters["maxiter"].default == 5000
    sig_api = inspect.signature(fw.fate_probabilities)
    assert sig_api.parameters["tol"].default == 1e-12
    assert sig_api.parameters["maxiter"].default == 5000
    assert sig_api.parameters["affinity"].default == "binary"
    sig_pt = inspect.signature(fw.weighted_pseudotime_kernel)
    assert sig_pt.parameters["use_weighted_dpt"].default is False


def test_dynamic_k_query_prevents_starvation_when_min_weight_below_one():
    """M2 regression: weights < 1 (FACS enrichment / stage-mass-conserved) must expand k_query."""
    rng = np.random.default_rng(42)
    coords = rng.normal(0.0, 1.0, size=(200, 10))
    # Half the cells have weight 0.25 (4x enriched gate), half have weight 1.0
    m = np.where(np.arange(200) < 100, 0.25, 1.0)
    g = fw.build_weighted_graph(coords, weights=m, n_neighbors=15)
    # Every enriched cell must retain > 14 distinct neighbours so cumulative weight reaches >= 14.0!
    assert g.neighbor_counts[:100].min() >= 15
    assert g.distances.shape == (200, 200)
    # Verify actual cumulative neighbour weight reaches target 14.0 for all cells
    indptr, indices, data = g.distances.indptr, g.distances.indices, g.distances.data
    for i in range(200):
        js = indices[indptr[i] : indptr[i + 1]]
        ds = data[indptr[i] : indptr[i + 1]]
        o = np.argsort(ds, kind="stable")
        js_p = js[o][ds[o] > 0.0]
        kept = js_p[: g.neighbor_counts[i]]
        assert float(m[kept].sum()) >= 14.0 - 1e-9


@pytest.mark.parametrize("affinity", ["binary", "soft_taper", "gaussian"])
def test_affinity_modes_and_reversibility(affinity):
    """M4 regression: soft_taper and gaussian affinities build valid reversible graphs and absorb cleanly."""
    adata = fw.make_synthetic_bifurcation(seed=7)
    adata_out = fw.fate_probabilities(
        adata,
        group_key="state",
        inclusion_fractions={"fate_A": 0.2},
        terminal_key="state",
        terminal_states=["fate_A", "fate_B"],
        n_comps=15,
        n_neighbors=15,
        min_neighbors=5,
        affinity=affinity,
        store_graph=True,
        copy=True,
    )
    assert adata_out is not None
    P = adata_out.obsm["fateweight_probs"]
    assert np.all(np.isfinite(P))
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-10)
    assert adata_out.uns["fateweight"]["params"]["affinity"] == affinity
    # Verify detailed-balance reversibility of weights_matrix for AMG-CG compatibility
    W = adata_out.obsp["fateweight_adjacency"].multiply(
        adata_out.obs["fateweight_weight"].to_numpy()[None, :]
    ).tocsr()
    s_vec, _ = fw.absorb._reversible_scaling(W)
    assert np.all(s_vec > 0.0)


def test_diagnose_selection_modes_mar_vs_mnar():
    """Verify Three-Mode Selection Diagnostic distinguishes MAR (safe) from MNAR (high_risk)."""
    adata = fw.make_synthetic_bifurcation(n_progenitor=200, n_transition_per_branch=100, n_terminal_per_fate=150, seed=11)
    X_pca = fw.weighted_pca(adata.X, n_comps=15, random_state=0)
    g = fw.build_weighted_graph(X_pca, n_neighbors=15)
    state = adata.obs["state"].to_numpy()
    term_mask = np.isin(state, ["fate_A", "fate_B"])
    gate_mask = state == "fate_A"

    # Compute intrinsic boundary depth inside fate_A
    gd = fw.gate_boundary_depth(g, term_mask, gate_mask)
    g_idx = gd["gate_indices"]
    z_tau = gd["z_tau"]

    # 1. Mode 1 MAR: random reference drawn from same gate -> low score ("safe")
    rng = np.random.default_rng(123)
    ref_mar = X_pca[rng.choice(g_idx, size=min(80, g_idx.size), replace=False)]
    res_mar = fw.diagnose_selection(
        g, term_mask, gate_mask, coords=X_pca, reference_coords=ref_mar
    )
    assert res_mar.mode1_score is not None and res_mar.mode1_score < 0.15

    # 2. Mode 1 MNAR: reference is shifted to deep core (top 30% of z_tau) vs observed full gate
    core_idx = g_idx[np.argsort(z_tau)[-max(20, int(0.25 * g_idx.size)) :]]
    res_mnar = fw.diagnose_selection(
        g, term_mask, gate_mask, coords=X_pca, reference_coords=X_pca[core_idx]
    )
    assert res_mnar.mode1_score is not None
    assert res_mnar.mode1_score > res_mar.mode1_score

    # 3. Mode 2 (zero unsorted aliquot): random covariate vs maturation-aligned covariate
    rand_cov = rng.normal(0.0, 1.0, size=g_idx.size)
    res_m2_rand = fw.diagnose_selection(g, term_mask, gate_mask, gate_covariate=rand_cov)
    res_m2_mat = fw.diagnose_selection(g, term_mask, gate_mask, gate_covariate=z_tau)
    assert res_m2_mat.morans_i is not None and res_m2_rand.morans_i is not None
    assert res_m2_mat.morans_i > res_m2_rand.morans_i + 0.15
    assert res_m2_mat.mode2_score > res_m2_rand.mode2_score

    # 4. Mode 3: unanchored stage-mass inflation triggers warning
    w_unanc = np.where(term_mask, 3.5, 1.0)
    res_m3 = fw.diagnose_selection(g, term_mask, gate_mask, weights=w_unanc)
    assert res_m3.stage_mass_ratio is not None and res_m3.stage_mass_ratio > 3.0
    assert any("stage" in w.lower() or "weight ratio" in w.lower() for w in res_m3.warnings)


def test_weighted_pseudotime_kernel_warns_on_true():
    """Explicit use_weighted_dpt=True must emit a UserWarning noting increased residual shift."""
    pytest.importorskip("cellrank")
    adata = fw.make_synthetic_bifurcation(n_progenitor=60, n_transition_per_branch=30, n_terminal_per_fate=40, seed=3)
    w = fw.inclusion_weights(adata.obs["state"], {"fate_A": 0.5})
    start_mask = adata.obs["state"].to_numpy() == "progenitor"
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fw.weighted_pseudotime_kernel(
            adata, w, start_mask=start_mask, use_weighted_dpt=True, n_comps=10
        )
    assert any("residual shift" in str(x.message) and "use_weighted_dpt=False" in str(x.message) for x in rec)
