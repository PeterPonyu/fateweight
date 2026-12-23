"""Selection-identifiability and weight-anchoring diagnostics for design-weighted graph absorption.

Implements the Three-Mode Selection Diagnostic:
  - Mode 1 (small unsorted reference aliquot, >=50 cells): combines dimensionless within-gate
    Energy Distance and Boundary-Conductance Distortion |1 - rho_bnd_hat|.
  - Mode 2 (gate covariate only, zero unsorted aliquot): combines within-gate spatial
    autocorrelation (Moran's I on W_gg) and boundary-vs-interior covariate shift |d_cov|.
  - Mode 3 (purely internal, zero external data): boundary effective sample size N_eff_bnd
    and terminal-to-transient weight-anchoring stage-mass ratio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.neighbors import NearestNeighbors

from .graph import WeightedGraph
from .weights import validate_weights


@dataclass
class SelectionDiagnosticResult:
    """Output of :func:`diagnose_selection` for a single terminal gate."""

    status: Literal["safe", "caution", "high_risk"]
    n_gate_cells: int
    n_boundary_cells: int
    boundary_cell_fraction: float
    n_eff_boundary: float
    stage_mass_ratio: float | None = None
    # Mode 1 (unsorted reference aliquot)
    energy_distance_std: float | None = None
    rho_bnd_hat: float | None = None
    abs_1m_rho_bnd: float | None = None
    mode1_score: float | None = None
    # Mode 2 (gate covariate, zero unsorted aliquot)
    morans_i: float | None = None
    abs_d_cov: float | None = None
    cov_boundary_pvalue: float | None = None
    r_cov_tau: float | None = None
    mode2_score: float | None = None
    warnings: list[str] = field(default_factory=list)


def gate_boundary_depth(
    W: sp.spmatrix | WeightedGraph,
    terminal_mask: np.ndarray,
    gate_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute intrinsic graph boundary contact and expected hitting time to transient cells.

    Solves ``(D_tot - W_gg) tau = d_tot`` over gate cells reachable to transient cells
    (``~terminal_mask``), returning boundary degree ``b_deg``, boundary contact fraction
    ``b_frac``, hitting time ``tau``, and standardized log hitting time ``z_tau``.
    """
    W_csr = (W.weights_matrix if isinstance(W, WeightedGraph) else sp.csr_matrix(W)).tocsr().astype(np.float64, copy=False)
    n_obs = W_csr.shape[0]
    term = np.asarray(terminal_mask, dtype=bool)
    gate = np.asarray(gate_mask, dtype=bool)
    if term.shape != (n_obs,) or gate.shape != (n_obs,):
        raise ValueError(f"terminal_mask and gate_mask must be 1D arrays of length {n_obs}.")

    g_idx = np.flatnonzero(gate)
    tr_idx = np.flatnonzero(~term)
    ng = int(g_idx.size)
    if ng == 0 or tr_idx.size == 0:
        return {
            "gate_indices": g_idx,
            "b_deg": np.zeros(ng, dtype=np.float64),
            "b_frac": np.zeros(ng, dtype=np.float64),
            "tau": np.ones(ng, dtype=np.float64),
            "z_tau": np.zeros(ng, dtype=np.float64),
        }

    Wg = W_csr[g_idx]
    b_deg = np.asarray(Wg[:, tr_idx].sum(axis=1), dtype=np.float64).ravel()
    Wgg = Wg[:, g_idx].tocsr()
    d_in = np.asarray(Wgg.sum(axis=1), dtype=np.float64).ravel()
    d_tot = b_deg + d_in
    b_frac = np.divide(b_deg, d_tot, out=np.zeros(ng, dtype=np.float64), where=d_tot > 0.0)

    reach = b_deg > 0.0
    if reach.any():
        frontier = np.flatnonzero(reach)
        R_adj = (Wgg.T.tocsr() != 0).astype(np.int8)
        while frontier.size > 0:
            nxt = np.unique(R_adj[frontier].indices)
            nxt = nxt[~reach[nxt]]
            reach[nxt] = True
            frontier = nxt

    tau = np.full(ng, np.nan, dtype=np.float64)
    r_idx = np.flatnonzero(reach & (d_tot > 0.0))
    if r_idx.size > 0:
        L_sub = (sp.diags(d_tot[r_idx]) - Wgg[r_idx][:, r_idx]).tocsc()
        tau[r_idx] = spsolve(L_sub, d_tot[r_idx])
    fin = np.isfinite(tau)
    if fin.any():
        fill = float(np.max(tau[fin])) + 1.0
        tau = np.where(fin, np.maximum(tau, 1.0), fill)
    else:
        tau = np.ones(ng, dtype=np.float64)
    lt = np.log1p(tau)
    z_tau = (lt - float(lt.mean())) / max(float(lt.std()), 1e-8)
    return {
        "gate_indices": g_idx,
        "b_deg": b_deg,
        "b_frac": b_frac,
        "tau": tau,
        "z_tau": z_tau,
    }


def _energy_distance_standardized(X_s: np.ndarray, X_u: np.ndarray) -> float:
    d_su = cdist(X_s, X_u, metric="euclidean")
    d_ss = cdist(X_s, X_s, metric="euclidean")
    d_uu = cdist(X_u, X_u, metric="euclidean")
    ns, nu = X_s.shape[0], X_u.shape[0]
    term_su = float(d_su.mean())
    term_ss = float(d_ss.sum() / max(ns * (ns - 1), 1))
    term_uu = float(d_uu.sum() / max(nu * (nu - 1), 1))
    ed = max(0.0, 2.0 * term_su - term_ss - term_uu)
    return float(ed / max(term_uu, 1e-12))


def _morans_i(W_sub: sp.csr_matrix, x: np.ndarray) -> float:
    xc = np.asarray(x, dtype=np.float64) - float(np.mean(x))
    denom = float(np.dot(xc, xc))
    w_sum = float(W_sub.sum())
    if denom <= 1e-15 or w_sum <= 1e-15:
        return 0.0
    num = float(xc @ (W_sub @ xc))
    return float((xc.size / w_sum) * (num / denom))


def diagnose_selection(
    W: sp.spmatrix | WeightedGraph,
    terminal_mask: np.ndarray,
    gate_mask: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    coords: np.ndarray | None = None,
    reference_coords: np.ndarray | None = None,
    reference_boundary_frac: np.ndarray | None = None,
    gate_covariate: np.ndarray | None = None,
    n_neighbors: int = 15,
    max_subsample: int = 1000,
    random_state: int = 0,
) -> SelectionDiagnosticResult:
    """Assess whether constant gate-level inverse-probability weighting is identifiable.

    Parameters
    ----------
    W
        Graph adjacency/weight matrix or :class:`WeightedGraph`.
    terminal_mask
        1D boolean mask of length ``n_obs`` identifying all absorbing terminal cells.
    gate_mask
        1D boolean mask of length ``n_obs`` identifying cells belonging to the target gate.
    weights
        Optional 1D strictly positive per-cell weights (inferred from ``W`` if
        :class:`WeightedGraph`). Used for Mode 3 stage-mass anchoring ratio.
    coords
        Optional 2D embedding of shape ``(n_obs, n_dims)`` for the observed dataset
        (required for Mode 1 Energy Distance and k-NN boundary estimation on a reference
        aliquot).
    reference_coords
        Optional 2D embedding of shape ``(n_ref, n_dims)`` in the same PCA basis for a small
        unsorted reference aliquot from the same gate (enables Mode 1; as few as 50 cells
        suffice).
    reference_boundary_frac
        Optional precomputed transient-contact fractions for ``reference_coords``. If
        ``None`` and ``coords`` + ``reference_coords`` are given, estimated automatically
        via exact ``n_neighbors`` search against observed transient + gate coordinates.
    gate_covariate
        Optional 1D numeric selection covariate (e.g., FACS fluorescence intensity or
        reporter score) of length ``gate_mask.sum()`` (or ``n_obs``). Enables zero-aliquot
        Mode 2 diagnostics (within-gate Moran's I and boundary-vs-interior shift).
    n_neighbors
        Neighbourhood size used when estimating Mode 1 boundary contact (default ``15``).
    max_subsample
        Maximum cells per group used when computing pairwise Energy Distance (default ``1000``).
    random_state
        Seed for optional subsampling in Energy Distance (default ``0``).

    Returns
    -------
    SelectionDiagnosticResult
        Diagnostic metrics, overall risk status (``"safe"``, ``"caution"``, or
        ``"high_risk"``), and actionable warnings.
    """
    if isinstance(W, WeightedGraph):
        W_csr = W.weights_matrix.tocsr().astype(np.float64, copy=False)
        A_csr = W.adjacency.tocsr().astype(np.float64, copy=False)
        m = W.cell_weights if weights is None else validate_weights(weights, n_obs=W_csr.shape[0])
    else:
        W_csr = sp.csr_matrix(W, dtype=np.float64).tocsr()
        A_csr = W_csr
        m = None if weights is None else validate_weights(weights, n_obs=W_csr.shape[0])

    n_obs = W_csr.shape[0]
    term = np.asarray(terminal_mask, dtype=bool)
    gate = np.asarray(gate_mask, dtype=bool)
    gd = gate_boundary_depth(W_csr, term, gate)
    g_idx = gd["gate_indices"]
    b_deg = gd["b_deg"]
    b_frac = gd["b_frac"]
    z_tau = gd["z_tau"]

    bw_pos = b_deg[b_deg > 0.0]
    n_eff_bnd = float((bw_pos.sum() ** 2) / max(float((bw_pos ** 2).sum()), 1e-12)) if bw_pos.size else 0.0
    bnd_frac_cells = float((b_deg > 0.0).mean()) if g_idx.size else 0.0

    warn_msgs: list[str] = []
    stage_ratio: float | None = None
    if m is not None and term.any() and (~term).any():
        stage_ratio = float(m[term].mean() / max(float(m[~term].mean()), 1e-12))
        if stage_ratio > 1.5 or stage_ratio < 0.5:
            warn_msgs.append(
                f"Terminal-to-transient mean weight ratio is {stage_ratio:.2f}x; ensure weights are "
                "anchored to the target stage (e.g., m_g = p_unsorted / p_sequenced) rather than "
                "arbitrarily rescaled."
            )

    if n_eff_bnd < 10.0:
        warn_msgs.append(
            f"Low boundary effective sample size (N_eff_bnd = {n_eff_bnd:.1f} < 10); expect elevated "
            "draw variance or boundary starvation."
        )

    # Mode 1: Unsorted reference aliquot
    ed_std: float | None = None
    rho_hat: float | None = None
    abs_1m_rho: float | None = None
    mode1_score: float | None = None
    if reference_coords is not None:
        if coords is None:
            raise ValueError("coords is required when reference_coords is provided.")
        Z_all = np.asarray(coords, dtype=np.float64)
        Z_ref = np.asarray(reference_coords, dtype=np.float64)
        if Z_all.ndim != 2 or Z_all.shape[0] != n_obs:
            raise ValueError(f"coords must have shape ({n_obs}, n_dims), got {Z_all.shape}.")
        if Z_ref.ndim != 2 or Z_ref.shape[1] != Z_all.shape[1]:
            raise ValueError(f"reference_coords must have {Z_all.shape[1]} columns, got {Z_ref.shape}.")
        Z_gate = Z_all[g_idx]
        rng = np.random.default_rng(int(random_state))
        Xs = Z_gate[rng.choice(Z_gate.shape[0], size=max_subsample, replace=False)] if Z_gate.shape[0] > max_subsample else Z_gate
        Xu = Z_ref[rng.choice(Z_ref.shape[0], size=max_subsample, replace=False)] if Z_ref.shape[0] > max_subsample else Z_ref
        ed_std = _energy_distance_standardized(Xs, Xu)

        if reference_boundary_frac is not None:
            bf_ref = np.asarray(reference_boundary_frac, dtype=np.float64).ravel()
            bf_gate = b_frac
        else:
            # Estimate comparable 15-NN transient-contact fractions for both gate & reference against observed transient + gate pool
            pool_idx = np.flatnonzero((~term) | gate)
            pool_is_tr = ~term[pool_idx]
            k_eff = min(int(n_neighbors), pool_idx.size)
            nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean", n_jobs=1).fit(Z_all[pool_idx])
            _, idx_s = nn.kneighbors(Z_gate)
            _, idx_u = nn.kneighbors(Z_ref)
            bf_gate = pool_is_tr[idx_s].mean(axis=1)
            bf_ref = pool_is_tr[idx_u].mean(axis=1)

        rho_hat = float(bf_gate.mean() / max(float(bf_ref.mean()), 1e-8))
        abs_1m_rho = abs(1.0 - rho_hat)
        mode1_score = float(math.sqrt(max(ed_std, 0.0)) + 0.5 * abs_1m_rho)

    # Mode 2: Zero-aliquot gate covariate
    mi_val: float | None = None
    dcov_val: float | None = None
    pcov_val: float | None = None
    rtau_val: float | None = None
    mode2_score: float | None = None
    if gate_covariate is not None:
        cov_arr = np.asarray(gate_covariate, dtype=np.float64).ravel()
        if cov_arr.size == n_obs:
            c_g = cov_arr[g_idx]
        elif cov_arr.size == g_idx.size:
            c_g = cov_arr
        else:
            raise ValueError(
                f"gate_covariate must have length n_obs ({n_obs}) or gate_mask.sum() ({g_idx.size}), "
                f"got {cov_arr.size}."
            )
        if not np.all(np.isfinite(c_g)):
            raise ValueError("gate_covariate contains non-finite values on gate cells.")
        W_gg = A_csr[g_idx][:, g_idx].tocsr()
        mi_val = _morans_i(W_gg, c_g)
        rtau_val = float(spearmanr(c_g, z_tau).statistic) if (np.std(c_g) > 1e-12 and np.std(z_tau) > 1e-12) else 0.0
        is_bnd = b_deg > 0.0
        if int(is_bnd.sum()) >= 3 and int((~is_bnd).sum()) >= 3:
            dcov_val = abs(float((c_g[is_bnd].mean() - c_g[~is_bnd].mean()) / max(float(c_g.std()), 1e-8)))
            _, pv = mannwhitneyu(c_g[is_bnd], c_g[~is_bnd], alternative="two-sided")
            pcov_val = float(pv)
        else:
            dcov_val, pcov_val = 0.0, 1.0
        mode2_score = float(max(0.0, mi_val) + 0.5 * dcov_val)

    # Overall risk classification calibrated from parity benchmarks
    status: Literal["safe", "caution", "high_risk"] = "safe"
    if mode1_score is not None:
        if mode1_score >= 0.20 or (abs_1m_rho is not None and abs_1m_rho >= 0.30):
            status = "high_risk"
            warn_msgs.append(
                f"Mode 1 detected strong within-gate selection bias (score={mode1_score:.3f}, "
                f"rho_bnd_hat={rho_hat:.2f}, ED={ed_std:.4f}); constant gate weights are not identifiable. "
                "Sub-stratify the gate into 2-3 subgates or apply cell-level inclusion weights."
            )
        elif mode1_score >= 0.10 or (abs_1m_rho is not None and abs_1m_rho >= 0.15):
            status = "caution"
            warn_msgs.append(
                f"Mode 1 detected moderate within-gate shift (score={mode1_score:.3f}, rho_bnd_hat={rho_hat:.2f})."
            )
    elif mode2_score is not None:
        if mode2_score >= 0.40 or (mi_val is not None and mi_val >= 0.35):
            status = "high_risk"
            warn_msgs.append(
                f"Mode 2 detected strong within-gate spatial/boundary alignment of gate_covariate "
                f"(Moran's I={mi_val:.3f}, |d_cov|={dcov_val:.3f}); consider sub-stratifying along this covariate."
            )
        elif mode2_score >= 0.20 or (mi_val is not None and mi_val >= 0.20):
            status = "caution"
    if n_eff_bnd < 5.0 and status == "safe":
        status = "caution"

    return SelectionDiagnosticResult(
        status=status,
        n_gate_cells=int(g_idx.size),
        n_boundary_cells=int(bw_pos.size),
        boundary_cell_fraction=bnd_frac_cells,
        n_eff_boundary=n_eff_bnd,
        stage_mass_ratio=stage_ratio,
        energy_distance_std=ed_std,
        rho_bnd_hat=rho_hat,
        abs_1m_rho_bnd=abs_1m_rho,
        mode1_score=mode1_score,
        morans_i=mi_val,
        abs_d_cov=dcov_val,
        cov_boundary_pvalue=pcov_val,
        r_cov_tau=rtau_val,
        mode2_score=mode2_score,
        warnings=warn_msgs,
    )
