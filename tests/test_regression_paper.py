"""Regression tests verifying paper-reported mechanism invariants and stored paper records."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import fateweight as fw

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def _cross_draw_shift(dev_list: list[np.ndarray]) -> float:
    """Mean over pairs of independent draws of cell-averaged squared-shift inner product C."""
    arr = np.asarray(dev_list, dtype=np.float64)
    pairs = list(itertools.combinations(range(arr.shape[0]), 2))
    return float(np.mean([(arr[i] * arr[j]).sum(axis=1).mean() for i, j in pairs]))


def test_mechanism_invariants_on_bundled_synthetic_bifurcation():
    """Verify the paper's core algorithmic invariants on the bundled offline dataset:

    1. Thinning a terminal population shifts unweighted graph absorption well above the
       uniform-thinning baseline (guard holds: C_twin <= 0.25 * C_unweighted).
    2. Full inverse-probability weighting (fateweight) removes nearly all excess shift
       (residual shift e_S < 0.25).
    3. Weighting PCA and neighbour lists WITHOUT transition weights fails to remove the shift
       (e_S > 1.0).
    4. Rescaling unweighted output probabilities by 1/f overshoots severely (e_S > 1.0).
    5. Weighting transitions alone removes part of the shift (outperforming PCA+lists alone),
       while full fateweight achieves lower residual shift than transitions alone.
    """
    adata = fw.load_synthetic_bifurcation()
    prog = adata.obs["is_progenitor"].to_numpy()
    prog_idx = np.flatnonzero(prog)
    other_idx = np.flatnonzero(~prog)
    fa_idx = np.flatnonzero(adata.obs["state"].to_numpy() == "fate_A")

    full = fw.fate_probabilities(
        adata,
        terminal_key="state",
        terminal_states=["fate_A", "fate_B"],
        copy=True,
    )
    ref = full.obsm["fateweight_probs"][prog]

    devs: dict[str, list[np.ndarray]] = {
        "unweighted": [],
        "fateweight": [],
        "transitions_only": [],
        "pca_lists_only": [],
        "output_rescaled": [],
        "twin": [],
    }

    for draw in range(6):
        rng = np.random.default_rng(100 + draw)
        kept = rng.choice(fa_idx, size=int(round(0.2 * fa_idx.size)), replace=False)
        keep = np.ones(adata.n_obs, dtype=bool)
        keep[fa_idx] = False
        keep[kept] = True

        sub = adata[keep].copy()
        sub_prog = sub.obs["is_progenitor"].to_numpy()
        tmask = sub.obs["state"].isin(["fate_A", "fate_B"]).to_numpy()
        w = fw.inclusion_weights(sub.obs["state"], {"fate_A": 0.2})

        # Unweighted GA
        u = fw.fate_probabilities(
            sub,
            terminal_key="state",
            terminal_states=["fate_A", "fate_B"],
            store_graph=True,
            copy=True,
        )
        Pu = u.obsm["fateweight_probs"][sub_prog]

        # Full fateweight
        wf = fw.fate_probabilities(
            sub,
            group_key="state",
            inclusion_fractions={"fate_A": 0.2},
            terminal_states=["fate_A", "fate_B"],
            copy=True,
        )
        Pw = wf.obsm["fateweight_probs"][sub_prog]

        # Naive output rescaling (GA-out)
        Po = Pu.copy()
        Po[:, 0] /= 0.2
        Po /= Po.sum(axis=1, keepdims=True)

        # Transitions only on unweighted adjacency
        W_tr = (u.obsp["fateweight_adjacency"] @ sp.diags(w)).tocsr()
        Ptr = fw.solve_absorption(
            W_tr, tmask, sub.obs["state"], terminal_states=["fate_A", "fate_B"]
        ).probabilities[sub_prog]

        # PCA + weight-cut lists WITHOUT transition weighting
        pcs_w = fw.weighted_pca(sub.X, w, n_comps=50)
        g_no_tr = fw.build_weighted_graph(pcs_w, w, n_neighbors=15, weight_transitions=False)
        Ppl = fw.solve_absorption(
            g_no_tr, tmask, sub.obs["state"], terminal_states=["fate_A", "fate_B"]
        ).probabilities[sub_prog]

        # Uniform-thinning twin of the same size keeping all scored progenitor cells
        rng_t = np.random.default_rng(200 + draw)
        keep_t = np.zeros(adata.n_obs, dtype=bool)
        keep_t[prog_idx] = True
        keep_t[rng_t.choice(other_idx, size=int(keep.sum()) - prog_idx.size, replace=False)] = True
        sub_t = adata[keep_t].copy()
        Pt = fw.fate_probabilities(
            sub_t,
            terminal_key="state",
            terminal_states=["fate_A", "fate_B"],
            copy=True,
        ).obsm["fateweight_probs"][sub_t.obs["is_progenitor"].to_numpy()]

        for key, mat in (
            ("unweighted", Pu),
            ("fateweight", Pw),
            ("transitions_only", Ptr),
            ("pca_lists_only", Ppl),
            ("output_rescaled", Po),
            ("twin", Pt),
        ):
            devs[key].append(mat - ref)

    C = {k: _cross_draw_shift(v) for k, v in devs.items()}
    denom = C["unweighted"] - C["twin"]
    assert denom > 0.0
    assert C["twin"] <= 0.25 * C["unweighted"]

    e_fw = (C["fateweight"] - C["twin"]) / denom
    e_tr = (C["transitions_only"] - C["twin"]) / denom
    e_pl = (C["pca_lists_only"] - C["twin"]) / denom
    e_out = (C["output_rescaled"] - C["twin"]) / denom

    assert e_fw < 0.25, f"Expected fateweight e_S < 0.25, got {e_fw:.4f}"
    assert e_tr < 1.0, f"Expected transitions_only e_S < 1.0, got {e_tr:.4f}"
    assert e_fw < e_tr, f"Expected full fateweight ({e_fw:.4f}) < transitions_only ({e_tr:.4f})"
    assert e_pl > 1.0, f"Expected PCA+lists without transition weights to fail (e_S > 1.0), got {e_pl:.4f}"
    assert e_out > 1.0, f"Expected output rescaling to overshoot (e_S > 1.0), got {e_out:.4f}"


def test_stored_paper_headline_records_when_present():
    """Verify exact numerical consistency with stored paper records when present in the study checkout."""
    conf_path = _WORKSPACE_ROOT / "results" / "protocol" / "confirmation" / "analysis.json"
    prep_path = _WORKSPACE_ROOT / "results" / "prep" / "analysis.json"
    amg_path = _WORKSPACE_ROOT / "results" / "prep" / "E26" / "agreement.json"
    if not (conf_path.exists() and prep_path.exists() and amg_path.exists()):
        pytest.skip("Local study results/ records not present in standalone package checkout.")

    conf = json.loads(conf_path.read_text())
    prep = json.loads(prep_path.read_text())
    amg = json.loads(amg_path.read_text())

    # Headline locked confirmation values (5 qualifying cohorts)
    across = conf["across_design_A"]
    assert len(across["datasets"]) == 5
    np.testing.assert_allclose(across["S"]["mean"], 0.018, atol=0.001)
    np.testing.assert_allclose(across["S"]["upper"], 0.043, atol=0.001)
    np.testing.assert_allclose(across["P"]["mean"], 0.136, atol=0.001)
    np.testing.assert_allclose(across["P"]["upper"], 0.210, atol=0.001)
    np.testing.assert_allclose(across["K"]["upper"], 0.069, atol=0.001)
    assert across["S"]["holds"] is True
    assert across["P"]["holds"] is True
    assert across["K"]["holds"] is False

    # Output rescaling overshoots (317%)
    np.testing.assert_allclose(conf["correction_of_the_output"]["rules"]["S"]["mean"], 3.17, atol=0.01)

    # Exact-neighbour ablation (E9/E12) and CellRank 2 kernels (E1)
    np.testing.assert_allclose(prep["analyses"]["E1|GA"]["across"]["S"]["mean"], 0.041, atol=0.001)
    np.testing.assert_allclose(prep["analyses"]["E9_walk|GA"]["across"]["S"]["mean"], 0.184, atol=0.001)
    assert prep["analyses"]["E9_pca|GA"]["across"]["S"]["mean"] > 1.0
    assert prep["analyses"]["E9_lists|GA"]["across"]["S"]["mean"] > 1.0
    assert prep["analyses"]["E12_pca_lists|GA"]["across"]["S"]["mean"] > 1.5
    np.testing.assert_allclose(prep["analyses"]["E1|CR-CK"]["across"]["S"]["mean"], 0.044, atol=0.001)
    np.testing.assert_allclose(prep["analyses"]["E1|CR-PT"]["across"]["S"]["mean"], 0.111, atol=0.001)

    # AMG vs SuperLU agreement across all 6 cohorts (< 1e-11)
    assert amg["passed"] is True
    for ds_rec in amg["datasets"].values():
        assert ds_rec["unweighted"]["max_abs_diff"] < 1e-11
        assert ds_rec["weighted"]["max_abs_diff"] < 1e-11
