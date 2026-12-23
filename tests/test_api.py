"""End-to-end AnnData API tests on the bundled synthetic_bifurcation.h5ad dataset."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pytest

import fateweight as fw


def test_bundled_dataset_loads_and_matches_generator():
    bundled = fw.load_synthetic_bifurcation()
    generated = fw.make_synthetic_bifurcation()
    assert bundled.shape == (500, 55)
    assert bundled.shape == generated.shape
    np.testing.assert_allclose(bundled.X, generated.X, atol=1e-6)
    assert list(bundled.obs["state"].cat.categories) == ["progenitor", "transition", "fate_A", "fate_B"]


def test_api_end_to_end_copy_and_inplace_and_h5ad_roundtrip(tmp_path):
    adata = fw.load_synthetic_bifurcation()

    out = fw.fate_probabilities(
        adata,
        group_key="state",
        inclusion_fractions={"fate_A": 0.2},
        terminal_states=["fate_A", "fate_B"],
        store_graph=True,
        copy=True,
    )
    assert isinstance(out, ad.AnnData)
    assert "fateweight_probs" not in adata.obsm
    assert "fateweight_probs" in out.obsm
    assert "X_fateweight_pca" in out.obsm
    assert "fateweight_weight" in out.obs
    assert "fateweight_distances" in out.obsp
    assert "fateweight_adjacency" in out.obsp
    assert "fateweight_transitions" in out.obsp
    assert out.uns["fateweight"]["terminal_states"] == ["fate_A", "fate_B"]
    assert out.uns["fateweight"]["solver_used"] == "direct"
    assert out.obsm["fateweight_probs"].shape == (adata.n_obs, 2)
    np.testing.assert_allclose(out.obsm["fateweight_probs"].sum(axis=1), 1.0, atol=1e-12)

    # In-place call returns None and matches copy=True identically
    ret = fw.fate_probabilities(
        adata,
        group_key="state",
        inclusion_fractions={"fate_A": 0.2},
        terminal_states=["fate_A", "fate_B"],
        copy=False,
    )
    assert ret is None
    np.testing.assert_allclose(adata.obsm["fateweight_probs"], out.obsm["fateweight_probs"], atol=1e-15)

    # h5ad serialization round-trip succeeds cleanly
    h5_path = tmp_path / "roundtrip.h5ad"
    out.write_h5ad(h5_path)
    reloaded = ad.read_h5ad(h5_path)
    np.testing.assert_allclose(reloaded.obsm["fateweight_probs"], out.obsm["fateweight_probs"])
    assert list(reloaded.uns["fateweight"]["terminal_states"]) == ["fate_A", "fate_B"]


def test_api_thinning_bias_recovery_on_bundled_dataset():
    adata = fw.load_synthetic_bifurcation()
    prog = adata.obs["is_progenitor"].to_numpy()

    # Reference unthinned fate probabilities
    full = fw.fate_probabilities(
        adata,
        terminal_key="state",
        terminal_states=["fate_A", "fate_B"],
        copy=True,
    )
    P_full = full.obsm["fateweight_probs"][prog]

    # Thin fate_A to 20%
    fa_idx = np.flatnonzero(adata.obs["state"].to_numpy() == "fate_A")
    rng = np.random.default_rng(100)
    kept_fa = rng.choice(fa_idx, size=int(round(0.2 * fa_idx.size)), replace=False)
    keep = np.ones(adata.n_obs, dtype=bool)
    keep[fa_idx] = False
    keep[kept_fa] = True
    thinned = adata[keep].copy()
    sub_prog = thinned.obs["is_progenitor"].to_numpy()

    unw = fw.fate_probabilities(
        thinned,
        terminal_key="state",
        terminal_states=["fate_A", "fate_B"],
        copy=True,
    )
    weighted = fw.fate_probabilities(
        thinned,
        group_key="state",
        inclusion_fractions={"fate_A": 0.2},
        terminal_states=["fate_A", "fate_B"],
        copy=True,
    )
    tv_unw = float(0.5 * np.abs(unw.obsm["fateweight_probs"][sub_prog] - P_full).sum(axis=1).mean())
    tv_w = float(0.5 * np.abs(weighted.obsm["fateweight_probs"][sub_prog] - P_full).sum(axis=1).mean())

    # Thinning creates substantial bias (> 0.08 TV) and fateweight removes > 60% of it
    assert tv_unw > 0.08
    assert tv_w < 0.4 * tv_unw


def test_api_weight_key_and_nan_terminal_key_and_use_rep_and_layer():
    adata = fw.load_synthetic_bifurcation()
    adata.obs["custom_w"] = fw.inclusion_weights(adata.obs["state"], {"fate_A": 0.2})
    adata.obs["term_only"] = adata.obs["state"].astype(object).where(
        adata.obs["state"].isin(["fate_A", "fate_B"]), other=np.nan
    )
    adata.layers["scaled"] = adata.X.copy()

    r_frac = fw.fate_probabilities(
        adata,
        group_key="state",
        inclusion_fractions={"fate_A": 0.2},
        terminal_states=["fate_A", "fate_B"],
        copy=True,
    )
    r_wkey = fw.fate_probabilities(
        adata,
        weight_key="custom_w",
        terminal_key="term_only",  # terminal_states inferred from non-NaN entries
        layer="scaled",
        copy=True,
    )
    np.testing.assert_allclose(
        r_frac.obsm["fateweight_probs"], r_wkey.obsm["fateweight_probs"], atol=1e-13
    )

    # Precomputed weighted PCA via use_rep produces identical result
    adata.obsm["X_pre"] = r_frac.obsm["X_fateweight_pca"]
    r_rep = fw.fate_probabilities(
        adata,
        group_key="state",
        inclusion_fractions={"fate_A": 0.2},
        terminal_states=["fate_A", "fate_B"],
        use_rep="X_pre",
        copy=True,
    )
    np.testing.assert_allclose(
        r_frac.obsm["fateweight_probs"], r_rep.obsm["fateweight_probs"], atol=1e-13
    )


def test_api_min_neighbors_floor_under_extreme_weight():
    adata = fw.load_synthetic_bifurcation()
    # Extreme weight m = 100 > k - 1 = 14 collapses pure weight-cut lists around fate_A to 1 neighbour
    out_pure = fw.fate_probabilities(
        adata,
        group_key="state",
        inclusion_fractions={"fate_A": 0.01},
        terminal_states=["fate_A", "fate_B"],
        min_neighbors=None,
        store_graph=True,
        copy=True,
    )
    out_floor = fw.fate_probabilities(
        adata,
        group_key="state",
        inclusion_fractions={"fate_A": 0.01},
        terminal_states=["fate_A", "fate_B"],
        min_neighbors=5,
        store_graph=True,
        copy=True,
    )
    # With min_neighbors=5, every cell's adjacency degree is at least 5
    deg_floor = np.asarray(out_floor.obsp["fateweight_adjacency"].sum(axis=1)).ravel()
    assert np.all(deg_floor >= 5)
    assert out_floor.obsp["fateweight_adjacency"].nnz > out_pure.obsp["fateweight_adjacency"].nnz
    np.testing.assert_allclose(out_floor.obsm["fateweight_probs"].sum(axis=1), 1.0, atol=1e-12)


def test_api_solver_direct_vs_amg():
    pytest.importorskip("pyamg")
    adata = fw.load_synthetic_bifurcation()
    r_direct = fw.fate_probabilities(
        adata,
        group_key="state",
        inclusion_fractions={"fate_A": 0.2},
        terminal_states=["fate_A", "fate_B"],
        solver="direct",
        copy=True,
    )
    r_amg = fw.fate_probabilities(
        adata,
        group_key="state",
        inclusion_fractions={"fate_A": 0.2},
        terminal_states=["fate_A", "fate_B"],
        solver="amg",
        tol=1e-11,
        copy=True,
    )
    assert r_direct.uns["fateweight"]["solver_used"] == "direct"
    assert r_amg.uns["fateweight"]["solver_used"] == "amg"
    np.testing.assert_allclose(
        r_amg.obsm["fateweight_probs"], r_direct.obsm["fateweight_probs"], atol=1e-8
    )


def test_api_validation_errors():
    adata = fw.load_synthetic_bifurcation()
    adata.obs["w"] = 1.0
    with pytest.raises(ValueError, match="at most one"):
        fw.fate_probabilities(
            adata,
            group_key="state",
            inclusion_fractions={"fate_A": 0.2},
            weight_key="w",
            terminal_states=["fate_A", "fate_B"],
        )
    with pytest.raises(ValueError, match="Pass terminal_states"):
        fw.fate_probabilities(adata, group_key="state", inclusion_fractions={"fate_A": 0.2})
    with pytest.raises(ValueError, match="0 cells"):
        fw.fate_probabilities(
            adata,
            group_key="state",
            inclusion_fractions={"fate_A": 0.2},
            terminal_states=["fate_A", "NONEXISTENT"],
        )
    with pytest.raises(KeyError):
        fw.fate_probabilities(
            adata,
            group_key="missing_col",
            inclusion_fractions={"fate_A": 0.2},
            terminal_states=["fate_A", "fate_B"],
        )
