"""High-level single-call AnnData interface for design-weighted graph absorption."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd

from .absorb import solve_absorption
from .embed import weighted_pca
from .graph import build_weighted_graph
from .weights import inclusion_weights, validate_weights


def _resolve_terminal_mask_and_labels(
    adata: ad.AnnData,
    *,
    terminal_key: str | None,
    group_key: str | None,
    terminal_states: Sequence[Any] | None,
) -> tuple[str, np.ndarray, np.ndarray, list[Any]]:
    key = terminal_key if terminal_key is not None else group_key
    if key is None:
        raise ValueError("Specify terminal_key (or group_key) to identify terminal populations in adata.obs.")
    if key not in adata.obs:
        raise KeyError(f"Terminal column {key!r} not found in adata.obs.")

    col = adata.obs[key]
    if terminal_states is None:
        is_na = pd.isna(col).to_numpy(dtype=bool)
        if not np.any(is_na):
            raise ValueError(
                f"adata.obs[{key!r}] contains no missing (NaN/None) entries separating transient "
                "cells from terminal cells. Pass terminal_states=[...] explicitly."
            )
        if np.all(is_na):
            raise ValueError(f"adata.obs[{key!r}] contains only missing values; no terminal cells found.")
        terminal_mask = ~is_na
        labels_arr = col.to_numpy()
        uniq = list(dict.fromkeys(labels_arr[terminal_mask].tolist()))
        try:
            states = sorted(uniq)
        except TypeError:
            states = uniq
    else:
        states = list(terminal_states)
        if len(states) == 0:
            raise ValueError("terminal_states must be non-empty.")
        if len(set(states)) != len(states):
            raise ValueError("terminal_states must not contain duplicate entries.")
        terminal_mask = col.isin(states).to_numpy(dtype=bool)
        labels_arr = col.to_numpy()
        present = set(labels_arr[terminal_mask].tolist())
        missing = [s for s in states if s not in present]
        if missing:
            raise ValueError(
                f"Terminal state(s) {missing!r} have 0 cells in adata.obs[{key!r}]."
            )

    return key, terminal_mask, labels_arr, states


def _clean_uns_dict(d: dict[str, Any]) -> dict[str, Any]:
    """Strip None values from metadata dictionaries so h5ad serialization always succeeds."""
    cleaned: dict[str, Any] = {}
    for k, v in d.items():
        if v is None:
            continue
        if isinstance(v, dict):
            cleaned[str(k)] = _clean_uns_dict(v)
        elif isinstance(v, (list, tuple)):
            cleaned[str(k)] = [str(x) if not isinstance(x, (int, float, bool, str)) else x for x in v]
        elif isinstance(v, (np.integer,)):
            cleaned[str(k)] = int(v)
        elif isinstance(v, (np.floating,)):
            cleaned[str(k)] = float(v)
        elif isinstance(v, (np.bool_,)):
            cleaned[str(k)] = bool(v)
        else:
            cleaned[str(k)] = v
    return cleaned


def fate_probabilities(
    adata: ad.AnnData,
    *,
    group_key: str | None = None,
    inclusion_fractions: Mapping[Any, float] | None = None,
    terminal_key: str | None = None,
    terminal_states: Sequence[Any] | None = None,
    weight_key: str | None = None,
    reference: float = 1.0,
    default_fraction: float = 1.0,
    allow_unknown_groups: bool = False,
    layer: str | None = None,
    use_rep: str | None = None,
    n_comps: int = 50,
    svd_solver: Literal["auto", "arpack", "full"] = "auto",
    n_neighbors: int = 15,
    metric: str = "euclidean",
    exact: bool = True,
    min_neighbors: int | None = None,
    affinity: Literal["binary", "soft_taper", "gaussian"] = "binary",
    symmetrize: Literal["or", "mutual", "none"] = "or",
    max_candidate_neighbors: int = 256,
    solver: Literal["auto", "direct", "amg"] = "auto",
    amg_threshold: int = 50000,
    tol: float = 1e-12,
    maxiter: int = 5000,
    random_state: int = 0,
    n_jobs: int = 1,
    key_added: str = "fateweight",
    store_graph: bool = False,
    copy: bool = False,
) -> ad.AnnData | None:
    """Estimate design-weighted graph-absorption fate probabilities on an ``AnnData`` object.

    Implements the full inverse-probability weighted graph absorption pipeline in one call:

    1. Compute per-cell weights ``m_i = reference / f_g`` from ``group_key`` and
       ``inclusion_fractions`` (or read precomputed weights from ``adata.obs[weight_key]``).
    2. Compute weighted PCA (:func:`weighted_pca`) without replicating rows (unless a
       precomputed representation is provided via ``use_rep``).
    3. Build weight-cut neighbour lists (cumulative neighbour weight ``>= n_neighbors - 1``),
       binary symmetrized adjacency, and weighted transitions ``W_ij = A_ij * m_j``
       (:func:`build_weighted_graph`).
    4. Solve Markov-chain absorption onto ``terminal_states`` via direct sparse LU or
       smoothed-aggregation AMG-CG (:func:`solve_absorption`).

    Results are written to:

    - ``adata.obsm[f"{key_added}_probs"]``: ``(n_obs, K)`` ``float64`` fate probabilities
      (column order stored in ``adata.uns[key_added]["terminal_states"]``).
    - ``adata.obs[f"{key_added}_weight"]``: per-cell inverse-probability weights used.
    - ``adata.obsm[f"X_{key_added}_pca"]``: weighted PCA coordinates (when ``use_rep is None``).
    - ``adata.uns[key_added]``: parameters, terminal state names, and solver diagnostics.
    - Optionally (``store_graph=True``): ``adata.obsp[f"{key_added}_distances"]``,
      ``adata.obsp[f"{key_added}_adjacency"]``, and ``adata.obsp[f"{key_added}_transitions"]``.

    Parameters
    ----------
    adata
        Annotated single-cell dataset.
    group_key
        Column in ``adata.obs`` naming the sampling/sorting group of each cell. Required
        when ``inclusion_fractions`` is provided.
    inclusion_fractions
        Mapping ``{group_label: f}`` of known inclusion fractions (``0 < f <= 1``).
        Mutually exclusive with ``weight_key``. If both are ``None``, uniform weights
        (all ``1.0``) are used.
    terminal_key
        Column in ``adata.obs`` identifying terminal populations (defaults to ``group_key``).
    terminal_states
        Ordered sequence of label values in ``adata.obs[terminal_key]`` defining absorbing
        terminal fates. May be omitted only if ``adata.obs[terminal_key]`` encodes transient
        cells as ``NaN``/``None`` and terminal cells with non-missing fate labels.
    weight_key
        Column in ``adata.obs`` containing precomputed positive cell weights. Mutually
        exclusive with ``inclusion_fractions``.
    reference
        Reference inclusion scale passed to :func:`inclusion_weights` (default ``1.0``).
    default_fraction
        Default inclusion fraction for groups absent from ``inclusion_fractions``
        (default ``1.0``).
    allow_unknown_groups
        Passed as ``allow_unknown`` to :func:`inclusion_weights` (default ``False``).
    layer
        Optional layer in ``adata.layers`` used as input to :func:`weighted_pca` instead
        of ``adata.X``. Ignored if ``use_rep`` is given.
    use_rep
        Optional precomputed embedding key in ``adata.obsm``. When provided, skips
        :func:`weighted_pca` and builds the neighbour graph directly on ``adata.obsm[use_rep]``.
    n_comps
        Number of weighted principal components (default ``50``).
    svd_solver
        SVD backend for :func:`weighted_pca`: ``"auto"`` (default), ``"arpack"``, or ``"full"``.
    n_neighbors
        Neighbourhood size :math:`k` including self (default ``15``); lists are cut where
        cumulative weight reaches ``k - 1``.
    metric
        Distance metric for neighbour search (default ``"euclidean"``).
    exact
        Use exact scikit-learn neighbours (``True``, default) or Scanpy approximate search
        (``False``).
    min_neighbors
        Optional minimum distinct positive-distance neighbours kept per cell before
        symmetrization (default ``None``).
    affinity
        Edge-affinity kernel applied to weight-cut neighbour lists before multiplying
        by ``m_j``: ``"binary"`` (default), ``"soft_taper"`` (fractional crossing edge
        mass), or ``"gaussian"`` (smooth distance-weighted affinity).
    symmetrize
        Adjacency symmetrization rule: ``"or"`` (default), ``"mutual"``, or ``"none"``.
    max_candidate_neighbors
        Upper cap on the automatic candidate neighbour pool size ``k_query`` queried
        when ``min(weights) < 1.0`` (default ``256``).
    solver
        Absorption linear solver: ``"auto"`` (default), ``"direct"``, or ``"amg"``.
    amg_threshold
        Transient-cell threshold at which ``solver="auto"`` uses AMG-CG (default ``50000``).
    tol
        Relative convergence tolerance for AMG-CG (default ``1e-12``).
    maxiter
        Maximum CG iterations per fate when using AMG (default ``5000``).
    random_state
        Random seed for ARPACK SVD and approximate neighbour search (default ``0``).
    n_jobs
        Parallel workers for exact neighbour search (default ``1``).
    key_added
        Prefix for entries written to ``obsm``, ``obs``, ``obsp``, and ``uns``
        (default ``"fateweight"``).
    store_graph
        If ``True``, also store sparse distance, adjacency, and transition matrices in
        ``adata.obsp`` (default ``False``).
    copy
        If ``True``, operate on and return a copy of ``adata``; if ``False`` (default),
        modify ``adata`` in place and return ``None``.

    Returns
    -------
    anndata.AnnData or None
        Updated ``AnnData`` copy if ``copy=True``, else ``None``.
    """
    if not isinstance(adata, ad.AnnData):
        raise TypeError(f"adata must be an AnnData object, got {type(adata).__name__}.")
    if weight_key is not None and inclusion_fractions is not None:
        raise ValueError("Provide at most one of weight_key or inclusion_fractions, not both.")
    if layer is not None and use_rep is not None:
        raise ValueError("Provide at most one of layer or use_rep, not both.")

    if weight_key is not None:
        if weight_key not in adata.obs:
            raise KeyError(f"weight_key {weight_key!r} not found in adata.obs.")
        weights = validate_weights(adata.obs[weight_key], n_obs=adata.n_obs)
        fractions_meta: dict[str, float] = {}
    elif inclusion_fractions is not None:
        if group_key is None:
            raise ValueError("group_key is required when inclusion_fractions is provided.")
        if group_key not in adata.obs:
            raise KeyError(f"group_key {group_key!r} not found in adata.obs.")
        weights = inclusion_weights(
            adata.obs[group_key],
            inclusion_fractions,
            reference=reference,
            default_fraction=default_fraction,
            allow_unknown=allow_unknown_groups,
        )
        fractions_meta = {str(k): float(v) for k, v in inclusion_fractions.items()}
    else:
        weights = np.ones(adata.n_obs, dtype=np.float64)
        fractions_meta = {}

    resolved_terminal_key, terminal_mask, terminal_labels, states = _resolve_terminal_mask_and_labels(
        adata,
        terminal_key=terminal_key,
        group_key=group_key,
        terminal_states=terminal_states,
    )

    pca_variance_ratio: np.ndarray | None = None
    if use_rep is not None:
        if use_rep not in adata.obsm:
            raise KeyError(f"use_rep {use_rep!r} not found in adata.obsm.")
        coords = np.asarray(adata.obsm[use_rep], dtype=np.float64)
    else:
        if layer is not None:
            if layer not in adata.layers:
                raise KeyError(f"layer {layer!r} not found in adata.layers.")
            X = adata.layers[layer]
        else:
            X = adata.X
        coords, pca_info = weighted_pca(
            X,
            weights,
            n_comps=n_comps,
            svd_solver=svd_solver,
            random_state=random_state,
            return_info=True,
        )
        pca_variance_ratio = pca_info["variance_ratio"]

    graph = build_weighted_graph(
        coords,
        weights,
        n_neighbors=n_neighbors,
        metric=metric,
        exact=exact,
        min_neighbors=min_neighbors,
        affinity=affinity,
        symmetrize=symmetrize,
        max_candidate_neighbors=max_candidate_neighbors,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    result = solve_absorption(
        graph,
        terminal_mask,
        terminal_labels,
        terminal_states=states,
        solver=solver,
        amg_threshold=amg_threshold,
        tol=tol,
        maxiter=maxiter,
    )

    target = adata.copy() if copy else adata
    target.obsm[f"{key_added}_probs"] = result.probabilities
    target.obs[f"{key_added}_weight"] = weights
    if use_rep is None:
        target.obsm[f"X_{key_added}_pca"] = coords

    if store_graph:
        target.obsp[f"{key_added}_distances"] = graph.distances
        target.obsp[f"{key_added}_adjacency"] = graph.adjacency
        target.obsp[f"{key_added}_transitions"] = graph.transition

    uns_entry: dict[str, Any] = {
        "terminal_states": [str(s) for s in result.terminal_states],
        "inclusion_fractions": fractions_meta,
        "solver_used": result.solver_used,
        "n_transient": int(result.transient_indices.size),
        "n_terminal": int(terminal_mask.sum()),
        "n_unreachable": int((~result.reachable_mask & ~terminal_mask).sum()),
        "params": {
            "group_key": group_key,
            "terminal_key": resolved_terminal_key,
            "weight_key": weight_key,
            "reference": float(reference),
            "default_fraction": float(default_fraction),
            "allow_unknown_groups": bool(allow_unknown_groups),
            "layer": layer,
            "use_rep": use_rep,
            "n_comps": int(n_comps),
            "svd_solver": svd_solver,
            "n_neighbors": int(n_neighbors),
            "metric": metric,
            "exact": bool(exact),
            "min_neighbors": min_neighbors,
            "affinity": affinity,
            "symmetrize": symmetrize,
            "max_candidate_neighbors": int(max_candidate_neighbors),
            "solver": solver,
            "amg_threshold": int(amg_threshold),
            "tol": float(tol),
            "maxiter": int(maxiter),
            "random_state": int(random_state),
            "n_jobs": int(n_jobs),
            "key_added": key_added,
            "store_graph": bool(store_graph),
        },
    }
    if result.iterations is not None:
        uns_entry["amg_iterations"] = [int(i) for i in result.iterations]
    if result.scaling_mode is not None:
        uns_entry["amg_scaling"] = result.scaling_mode
    if pca_variance_ratio is not None:
        uns_entry["pca_variance_ratio"] = pca_variance_ratio

    target.uns[key_added] = _clean_uns_dict(uns_entry)
    return target if copy else None
