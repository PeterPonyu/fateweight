"""Markov-chain graph absorption solvers (direct sparse LU and AMG conjugate gradient)."""

from __future__ import annotations

import inspect
import warnings
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import cg, splu

from .graph import WeightedGraph

_CG_USES_RTOL = "rtol" in inspect.signature(cg).parameters


@dataclass
class AbsorptionResult:
    """Output of :func:`solve_absorption`.

    Attributes
    ----------
    probabilities
        Normalized absorption probabilities of shape ``(n_obs, n_states)`` as ``float64``.
        Rows for reachable transient cells and terminal cells lie in ``[0, 1]`` and sum to
        ``1.0``; unreachable cells receive ``NaN``.
    raw_probabilities
        Unnormalized solution matrix prior to row-sum normalization and tiny-negative clipping.
    absorbed_mass
        1D ``float64`` array of row sums of ``raw_probabilities``.
    terminal_states
        Ordered list of terminal state labels matching columns ``0 .. n_states - 1``.
    transient_indices
        1D ``int64`` array of cell indices solved as reachable transient states.
    reachable_mask
        1D boolean array indicating which cells can reach at least one terminal cell.
    solver_used
        Linear solver actually used: ``"direct"`` or ``"amg"``.
    iterations
        Per-fate conjugate-gradient iteration counts when ``solver_used == "amg"``,
        otherwise ``None``.
    scaling_mode
        Symmetrization scaling mode used by AMG when ``solver_used == "amg"``,
        otherwise ``None``.
    """

    probabilities: np.ndarray
    raw_probabilities: np.ndarray
    absorbed_mass: np.ndarray
    terminal_states: list[Any]
    transient_indices: np.ndarray
    reachable_mask: np.ndarray
    solver_used: str
    iterations: list[int] | None = None
    scaling_mode: str | None = None


def reach_any_end(W: sp.spmatrix, terminal_mask: np.ndarray) -> np.ndarray:
    """Return a boolean mask of cells that can reach any terminal cell along directed edges of ``W``."""
    W_csr = sp.csr_matrix(W)
    ends = np.flatnonzero(terminal_mask)
    R = (W_csr.T.tocsr() != 0).astype(np.int8)
    seen = np.zeros(W_csr.shape[0], dtype=bool)
    seen[ends] = True
    frontier = ends
    while frontier.size > 0:
        nxt = np.unique(R[frontier].indices)
        nxt = nxt[~seen[nxt]]
        seen[nxt] = True
        frontier = nxt
    return seen


def _reversible_scaling(W: sp.csr_matrix, *, rtol: float = 1e-10) -> tuple[np.ndarray, str]:
    """Find positive diagonal scaling ``s`` such that ``diag(s) @ W`` is symmetric, or raise."""
    n = W.shape[0]
    asym = abs(W - W.T)
    scale_ref = max(float(abs(W).max()) if W.nnz else 1.0, 1.0)
    if asym.nnz == 0 or float(asym.max()) <= rtol * scale_ref:
        return np.ones(n, dtype=np.float64), "symmetric"

    # Fast path for W = A @ diag(m) with binary symmetric A (matching jumplib_amg._scaling)
    s_col = np.asarray(W.max(axis=0).todense(), dtype=np.float64).ravel()
    if np.all(s_col > 0.0):
        S = sp.diags(s_col) @ W
        s_ref = max(float(abs(S).max()) if S.nnz else 1.0, 1.0)
        err = float(abs(S - S.T).max()) if S.nnz else 0.0
        if err <= rtol * s_ref:
            return s_col, "reversible (column maxima of W)"

    # General O(nnz) detailed-balance scaling recovery for reversible matrices
    # (including row-normalized P = D^{-1} A diag(m) and weighted symmetric kernels).
    # First check symmetry of sparsity support: if W_ij > 0 then W_ji > 0 must hold.
    W_csc = W.tocsc()
    Wt_csr = W_csc.T.tocsr()
    # Check support match
    supp_diff = ((W != 0).astype(np.int8) - (Wt_csr != 0).astype(np.int8))
    if supp_diff.nnz != 0:
        raise ValueError(
            "Transition matrix is not reversible (asymmetric sparsity support); "
            "AMG-CG requires a reversible Markov chain. Use solver='direct'."
        )

    W_sorted = W.copy()
    W_sorted.sort_indices()
    Wt_sorted = Wt_csr.copy()
    Wt_sorted.sort_indices()
    indptr = W_sorted.indptr
    indices = W_sorted.indices
    data = W_sorted.data
    data_t = Wt_sorted.data

    log_s = np.full(n, np.nan, dtype=np.float64)
    for start in range(n):
        if not np.isnan(log_s[start]):
            continue
        if indptr[start] == indptr[start + 1]:
            log_s[start] = 0.0
            continue
        log_s[start] = 0.0
        comp_nodes = [start]
        queue = deque([start])
        while queue:
            i = queue.popleft()
            ls_i = log_s[i]
            for ptr in range(indptr[i], indptr[i + 1]):
                j = int(indices[ptr])
                if j == i:
                    continue
                w_ij = data[ptr]
                w_ji = data_t[ptr]
                if w_ij <= 0.0 or w_ji <= 0.0:
                    raise ValueError(
                        "Transition matrix has non-positive bidirectional edge weights; "
                        "cannot symmetrize for AMG-CG."
                    )
                cand = ls_i + np.log(w_ij) - np.log(w_ji)
                if np.isnan(log_s[j]):
                    log_s[j] = cand
                    comp_nodes.append(j)
                    queue.append(j)
                elif abs(log_s[j] - cand) > 1e-7:
                    raise ValueError(
                        "Transition matrix violates Kolmogorov cycle condition (non-reversible); "
                        "AMG-CG requires a reversible walk. Use solver='direct'."
                    )
        # Center log_s per component for numerical stability
        comp_arr = np.asarray(comp_nodes, dtype=np.int64)
        log_s[comp_arr] -= float(np.median(log_s[comp_arr]))

    s = np.exp(log_s)
    S = sp.diags(s) @ W_sorted
    s_ref = max(float(abs(S).max()) if S.nnz else 1.0, 1.0)
    err = float(abs(S - S.T).max()) if S.nnz else 0.0
    if err > rtol * s_ref:
        raise ValueError(
            f"diag(s) @ W is not symmetric (max asymmetry {err:.3g} > {rtol * s_ref:.3g}); "
            "use solver='direct'."
        )
    return s, "reversible (detailed-balance BFS scaling)"


def _run_cg(A: sp.csr_matrix, b: np.ndarray, *, tol: float, maxiter: int, M: Any) -> tuple[np.ndarray, int, int]:
    iters = [0]

    def cb(_x: np.ndarray) -> None:
        iters[0] += 1

    if _CG_USES_RTOL:
        x, info = cg(A, b, rtol=tol, atol=0.0, M=M, maxiter=maxiter, callback=cb)
    else:
        x, info = cg(A, b, tol=tol, atol=0.0, M=M, maxiter=maxiter, callback=cb)
    return x, int(info), iters[0]


def _resolve_terminal_encoding(
    n_obs: int,
    terminal_mask: np.ndarray | Sequence[bool],
    terminal_labels: np.ndarray | Sequence[Any],
    terminal_states: Sequence[Any] | None,
) -> tuple[np.ndarray, np.ndarray, list[Any]]:
    ab = np.asarray(terminal_mask, dtype=bool)
    if ab.ndim != 1 or ab.shape[0] != n_obs:
        raise ValueError(f"terminal_mask must be a 1D boolean array of length {n_obs}, got shape {ab.shape}.")
    n_term = int(ab.sum())
    if n_term == 0:
        raise ValueError("terminal_mask must contain at least one terminal (True) cell.")

    if isinstance(terminal_labels, (pd.Series, pd.Categorical, pd.Index)):
        lbl_arr = np.asarray(terminal_labels)
    else:
        lbl_arr = np.asarray(terminal_labels)
    if lbl_arr.ndim != 1:
        raise ValueError(f"terminal_labels must be 1-dimensional, got shape {lbl_arr.shape}.")

    if lbl_arr.shape[0] == n_obs:
        term_vals = lbl_arr[ab]
    elif lbl_arr.shape[0] == n_term:
        term_vals = lbl_arr
    else:
        raise ValueError(
            f"terminal_labels must have length n_obs ({n_obs}) or terminal_mask.sum() ({n_term}), "
            f"got {lbl_arr.shape[0]}."
        )

    if pd.isna(term_vals).any():
        raise ValueError("terminal_labels contains missing (NaN/None) values on terminal cells.")

    if terminal_states is None:
        uniq = list(dict.fromkeys(term_vals.tolist()))
        try:
            states = sorted(uniq)
        except TypeError:
            states = uniq
    else:
        states = list(terminal_states)
        if len(states) == 0:
            raise ValueError("terminal_states must be non-empty when provided.")
        if len(set(states)) != len(states):
            raise ValueError("terminal_states must not contain duplicate entries.")
        state_set = set(states)
        unknown = [v for v in dict.fromkeys(term_vals.tolist()) if v not in state_set]
        if unknown:
            raise ValueError(f"Terminal cell label(s) not in terminal_states: {unknown!r}.")

    state_to_idx = {s: idx for idx, s in enumerate(states)}
    end_of = np.full(n_obs, -1, dtype=np.int64)
    term_indices = np.flatnonzero(ab)
    end_of[term_indices] = np.array([state_to_idx[v] for v in term_vals.tolist()], dtype=np.int64)
    return ab, end_of, states


def solve_absorption(
    W: sp.spmatrix | np.ndarray | WeightedGraph,
    terminal_mask: np.ndarray | Sequence[bool],
    terminal_labels: np.ndarray | Sequence[Any],
    *,
    terminal_states: Sequence[Any] | None = None,
    solver: Literal["auto", "direct", "amg"] = "auto",
    amg_threshold: int = 50000,
    tol: float = 1e-12,
    maxiter: int = 5000,
) -> AbsorptionResult:
    """Compute Markov-chain absorption probabilities onto terminal populations.

    Solves the grounded Laplacian system :math:`(D_T - W_{TT}) H_T = W_{TE} E` over all
    transient cells that can reach at least one terminal state, where :math:`D_T` is the
    diagonal out-degree matrix of :math:`W` and :math:`E` is the one-hot terminal-state
    indicator matrix. Accepts either an unnormalized non-negative weight matrix
    :math:`W_{ij} = A_{ij} m_j`, a row-normalized transition matrix :math:`P`, or a
    :class:`WeightedGraph` object directly.

    Parameters
    ----------
    W
        Square ``(n_obs, n_obs)`` non-negative sparse/dense edge-weight or transition
        matrix, or a :class:`WeightedGraph` instance.
    terminal_mask
        1D boolean array of length ``n_obs`` identifying absorbing terminal cells.
    terminal_labels
        1D sequence of terminal fate labels, either of length ``n_obs`` (labels for all
        cells; non-terminal entries are ignored) or of length ``terminal_mask.sum()``
        (labels for terminal cells only).
    terminal_states
        Optional explicit ordered sequence of terminal state names determining the output
        column order. Defaults to sorted unique labels among terminal cells.
    solver
        Linear solver backend:
        ``"auto"`` (default; direct SuperLU when transient count ``< amg_threshold``,
        smoothed-aggregation AMG-CG at or above ``amg_threshold`` when ``pyamg`` is
        installed and ``W`` is reversible),
        ``"direct"`` (SuperLU via ``scipy.sparse.linalg.splu``), or
        ``"amg"`` (smoothed-aggregation AMG-preconditioned CG via ``pyamg``).
    amg_threshold
        Transient-cell count threshold at which ``solver="auto"`` switches from direct
        sparse LU to AMG-CG (default ``50000``).
    tol
        Relative convergence tolerance ``rtol`` for AMG-CG (default ``1e-12``).
    maxiter
        Maximum CG iterations per terminal fate when using AMG (default ``5000``).

    Returns
    -------
    AbsorptionResult
        Dataclass containing normalized ``probabilities``, ``raw_probabilities``,
        ``absorbed_mass``, ``terminal_states``, ``transient_indices``,
        ``reachable_mask``, ``solver_used``, ``iterations``, and ``scaling_mode``.
    """
    if isinstance(W, WeightedGraph):
        W_csr = W.weights_matrix.tocsr().astype(np.float64, copy=False)
    elif sp.issparse(W):
        W_csr = W.tocsr().astype(np.float64, copy=False)
    else:
        W_arr = np.asarray(W, dtype=np.float64)
        if W_arr.ndim != 2:
            raise ValueError(f"W must be 2-dimensional, got shape {W_arr.shape}.")
        W_csr = sp.csr_matrix(W_arr, dtype=np.float64)

    if W_csr.ndim != 2 or W_csr.shape[0] != W_csr.shape[1]:
        raise ValueError(f"W must be a square 2D matrix, got shape {W_csr.shape}.")
    if W_csr.nnz > 0:
        if not np.all(np.isfinite(W_csr.data)):
            raise ValueError("W contains non-finite values (NaN or Inf).")
        if np.any(W_csr.data < 0.0):
            raise ValueError("W must be non-negative (found entries < 0).")

    if solver not in ("auto", "direct", "amg"):
        raise ValueError(f"solver must be 'auto', 'direct', or 'amg', got {solver!r}.")
    if isinstance(amg_threshold, (bool, np.bool_)) or not isinstance(amg_threshold, (int, np.integer)):
        raise TypeError(f"amg_threshold must be an integer, got {type(amg_threshold).__name__}.")
    if amg_threshold < 0:
        raise ValueError(f"amg_threshold must be >= 0, got {amg_threshold}.")
    if isinstance(tol, (bool, np.bool_)) or not np.isfinite(float(tol)) or float(tol) <= 0.0:
        raise ValueError(f"tol must be a strictly positive finite float, got {tol!r}.")
    if isinstance(maxiter, (bool, np.bool_)) or not isinstance(maxiter, (int, np.integer)) or maxiter < 1:
        raise ValueError(f"maxiter must be an integer >= 1, got {maxiter!r}.")

    n_obs = W_csr.shape[0]
    ab, end_of, states = _resolve_terminal_encoding(n_obs, terminal_mask, terminal_labels, terminal_states)
    n_states = len(states)

    d = np.asarray(W_csr.sum(axis=1), dtype=np.float64).ravel()
    reach = reach_any_end(W_csr, ab)
    idx = np.flatnonzero(~ab & reach & (d > 0.0)).astype(np.int64)

    H = np.full((n_obs, n_states), np.nan, dtype=np.float64)
    iterations: list[int] | None = None
    scaling_mode: str | None = None
    solver_used = "direct"

    if idx.size > 0:
        use_amg = False
        pyamg_mod = None
        scaling_vec: np.ndarray | None = None

        if solver == "amg":
            try:
                import pyamg as pyamg_mod
            except ImportError as exc:
                raise ImportError(
                    "solver='amg' requires pyamg. Install it with: pip install 'fateweight[amg]'"
                ) from exc
            scaling_vec, scaling_mode = _reversible_scaling(W_csr)
            use_amg = True
        elif solver == "auto" and idx.size >= int(amg_threshold):
            try:
                import pyamg as pyamg_mod
            except ImportError:
                warnings.warn(
                    f"Transient cell count ({idx.size}) >= amg_threshold ({amg_threshold}), "
                    "but pyamg is not installed; falling back to direct sparse LU. "
                    "Install pyamg with `pip install 'fateweight[amg]'` for large graphs.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                try:
                    scaling_vec, scaling_mode = _reversible_scaling(W_csr)
                    use_amg = True
                except ValueError:
                    warnings.warn(
                        "Transition matrix is non-reversible; falling back from AMG-CG to direct sparse LU.",
                        UserWarning,
                        stacklevel=2,
                    )

        Wt = W_csr[idx]
        onehot = sp.csr_matrix(
            (np.ones(int(ab.sum()), dtype=np.float64), (np.flatnonzero(ab), end_of[ab])),
            shape=(n_obs, n_states),
            dtype=np.float64,
        )
        rhs = np.asarray((Wt @ onehot).todense(), dtype=np.float64)

        if use_amg:
            assert pyamg_mod is not None and scaling_vec is not None
            solver_used = "amg"
            st = scaling_vec[idx]
            L = (sp.diags(d[idx]) - Wt[:, idx]).tocsr()
            A_spd = (sp.diags(st) @ L).tocsr()
            A_spd = (0.5 * (A_spd + A_spd.T)).tocsr()
            rhs_scaled = st[:, None] * rhs
            ml = pyamg_mod.smoothed_aggregation_solver(A_spd, symmetry="hermitian")
            M_precond = ml.aspreconditioner(cycle="V")
            X_sol = np.zeros_like(rhs)
            iterations = []
            for k in range(n_states):
                if not np.any(rhs_scaled[:, k]):
                    iterations.append(0)
                    continue
                xk, info, n_it = _run_cg(A_spd, rhs_scaled[:, k], tol=float(tol), maxiter=int(maxiter), M=M_precond)
                if info != 0:
                    raise RuntimeError(
                        f"AMG-CG did not converge to tol={tol} on terminal state {states[k]!r} "
                        f"(column {k}, cg info={info}, maxiter={maxiter})."
                    )
                X_sol[:, k] = xk
                iterations.append(n_it)
            H[idx] = X_sol
        else:
            solver_used = "direct"
            L_csc = (sp.diags(d[idx]) - Wt[:, idx]).tocsc()
            lu = splu(L_csc)
            H[idx] = lu.solve(rhs)
    elif solver == "amg":
        solver_used = "amg"
        iterations = [0] * n_states

    H[ab] = np.eye(n_states, dtype=np.float64)[end_of[ab]]
    raw = H.copy()
    mass = raw.sum(axis=1)

    H_clean = np.where(np.isfinite(raw), np.clip(raw, 0.0, None), np.nan)
    clean_mass = H_clean.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        probs = np.where(clean_mass[:, None] > 0.0, H_clean / clean_mass[:, None], np.nan)

    return AbsorptionResult(
        probabilities=probs,
        raw_probabilities=raw,
        absorbed_mass=mass,
        terminal_states=states,
        transient_indices=idx,
        reachable_mask=reach,
        solver_used=solver_used,
        iterations=iterations,
        scaling_mode=scaling_mode,
    )
