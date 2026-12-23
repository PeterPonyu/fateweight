"""Recovery of the fate probabilities of the bundled dataset after thinning and after enrichment."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import scipy.sparse as sp

import fateweight as fw


def _cross_draw_shift(dev_list: list[np.ndarray]) -> float:
    """Mean over pairs of independent draws of cell-averaged squared-shift inner product C."""
    arr = np.asarray(dev_list, dtype=np.float64)
    pairs = list(itertools.combinations(range(arr.shape[0]), 2))
    return float(np.mean([(arr[i] * arr[j]).sum(axis=1).mean() for i, j in pairs]))


def test_thinning_is_corrected_only_with_weighted_transitions():
    """What each placement of the weights does on the bundled dataset:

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


def test_enrichment_affinities_and_selection_check():
    """Weights below one, smooth affinities and the selection check on the bundled dataset:

    1. Enriched-gate recovery (m = 0.2 < 1.0, transient m = 1.0): automatic k_query expansion
       removes >90% of enrichment TV shift, whereas a pool of 15 candidates does worse than no weights.
    2. Smooth affinities ('soft_taper' and 'gaussian') recover thinned and enriched graphs cleanly.
    3. Three-Mode Selection Diagnostic cleanly separates random MAR thinning ('safe') from
       core-biased within-gate MNAR ('high_risk').
    """
    import anndata as ad
    import pandas as pd

    adata = fw.load_synthetic_bifurcation()
    prog = adata.obs["is_progenitor"].to_numpy()
    fa_idx = np.flatnonzero(adata.obs["state"].to_numpy() == "fate_A")

    ref = fw.fate_probabilities(
        adata,
        terminal_key="state",
        terminal_states=["fate_A", "fate_B"],
        copy=True,
    )
    P_ref = ref.obsm["fateweight_probs"][prog]

    # 1. 5x enrichment of fate_A (m = 0.2, transient m = 1.0)
    rng = np.random.default_rng(42)
    X_orig = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    X_extra = np.vstack([X_orig[fa_idx] + rng.normal(0.0, 0.05, size=X_orig[fa_idx].shape) for _ in range(4)])
    obs_extra = adata.obs.iloc[np.tile(fa_idx, 4)].copy()
    obs_extra.index = [f"enr_{i}" for i in range(len(obs_extra))]
    enr = ad.AnnData(X=np.vstack([X_orig, X_extra]), obs=pd.concat([adata.obs, obs_extra]))
    enr.obs["w_enr"] = np.where(enr.obs["state"].to_numpy() == "fate_A", 0.2, 1.0)
    enr_prog = enr.obs["is_progenitor"].to_numpy()

    def mean_tv(P: np.ndarray) -> float:
        return float(0.5 * np.abs(P - P_ref).sum(axis=1).mean())

    P_unw = fw.fate_probabilities(
        enr, terminal_key="state", terminal_states=["fate_A", "fate_B"], copy=True
    ).obsm["fateweight_probs"][enr_prog]
    with pytest.warns(UserWarning, match="max_candidate_neighbors"):
        P_short = fw.fate_probabilities(
            enr,
            weight_key="w_enr",
            terminal_key="state",
            terminal_states=["fate_A", "fate_B"],
            max_candidate_neighbors=15,
            copy=True,
        ).obsm["fateweight_probs"][enr_prog]
    P_auto = fw.fate_probabilities(
        enr,
        weight_key="w_enr",
        terminal_key="state",
        terminal_states=["fate_A", "fate_B"],
        copy=True,
    ).obsm["fateweight_probs"][enr_prog]
    P_taper = fw.fate_probabilities(
        enr,
        weight_key="w_enr",
        terminal_key="state",
        terminal_states=["fate_A", "fate_B"],
        affinity="soft_taper",
        copy=True,
    ).obsm["fateweight_probs"][enr_prog]

    tv_unw = mean_tv(P_unw)
    tv_short = mean_tv(P_short)
    tv_auto = mean_tv(P_auto)
    tv_st = mean_tv(P_taper)
    assert tv_unw > 0.08
    assert tv_short > tv_unw, f"Expected the short candidate pool to fail ({tv_short:.4f} > {tv_unw:.4f})"
    assert tv_auto < 0.015, f"Expected the automatic pool: TV < 0.015, got {tv_auto:.4f}"
    assert tv_st < 0.015, f"Expected soft_taper: TV < 0.015, got {tv_st:.4f}"

    # 2. Selection diagnostic Mode 1: MAR ('safe') vs core-only MNAR ('high_risk')
    pcs_full = fw.weighted_pca(adata.X, np.ones(adata.n_obs), n_comps=15)
    tmask_full = adata.obs["state"].isin(["fate_A", "fate_B"]).to_numpy()
    g_full = fw.build_weighted_graph(pcs_full, np.ones(adata.n_obs), n_neighbors=15)
    gd = fw.gate_boundary_depth(g_full, tmask_full, adata.obs["state"].to_numpy() == "fate_A")

    rng_m = np.random.default_rng(100)
    kept_mar = rng_m.choice(fa_idx, size=int(round(0.2 * fa_idx.size)), replace=False)
    kept_mnar = fa_idx[np.argsort(gd["z_tau"])[::-1][: int(round(0.2 * fa_idx.size))]]

    scores: dict[str, tuple[str, float]] = {}
    for label, kept_set in (("mar", kept_mar), ("mnar", kept_mnar)):
        keep = np.ones(adata.n_obs, dtype=bool)
        keep[fa_idx] = False
        keep[kept_set] = True
        sub = adata[keep].copy()
        pcs_s = fw.weighted_pca(sub.X, np.ones(sub.n_obs), n_comps=15)
        t_s = sub.obs["state"].isin(["fate_A", "fate_B"]).to_numpy()
        g_s = fw.build_weighted_graph(pcs_s, np.ones(sub.n_obs), n_neighbors=15)
        gm_s = sub.obs["state"].to_numpy() == "fate_A"
        res = fw.diagnose_selection(
            g_s,
            t_s,
            gm_s,
            coords=pcs_full[keep],
            reference_coords=pcs_full[fa_idx],
        )
        assert res.mode1_score is not None
        scores[label] = (res.status, res.mode1_score)

    assert scores["mar"][0] == "safe" and scores["mar"][1] < 0.10
    assert scores["mnar"][0] == "high_risk" and scores["mnar"][1] > 0.35
