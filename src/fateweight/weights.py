"""Inverse-probability inclusion weight computation and validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd


def _validate_positive_finite_scalar(value: Any, name: str, *, upper_bound: float | None = None) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.") from exc
    if not np.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if val <= 0.0:
        raise ValueError(f"{name} must be strictly positive (> 0), got {val}.")
    if upper_bound is not None and val > upper_bound:
        raise ValueError(f"{name} must be <= {upper_bound}, got {val}.")
    return val


def validate_weights(weights: Sequence[float] | np.ndarray, n_obs: int | None = None) -> np.ndarray:
    """Validate and coerce per-cell design weights into a 1D positive float64 array.

    Parameters
    ----------
    weights
        1D array-like of strictly positive finite weights.
    n_obs
        Expected number of cells. When provided, length mismatch raises ``ValueError``.

    Returns
    -------
    numpy.ndarray
        Contiguous 1D ``float64`` array of validated cell weights.
    """
    if isinstance(weights, (pd.Series, pd.Index)):
        arr = weights.to_numpy(dtype=np.float64, copy=False)
    else:
        arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"weights must be 1-dimensional, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("weights must be non-empty.")
    if n_obs is not None and arr.shape[0] != n_obs:
        raise ValueError(f"weights length ({arr.shape[0]}) does not match n_obs ({n_obs}).")
    if not np.all(np.isfinite(arr)):
        raise ValueError("weights must contain only finite values (no NaN or Inf).")
    if np.any(arr <= 0.0):
        min_val = float(np.min(arr))
        raise ValueError(f"All weights must be strictly positive (> 0); minimum is {min_val}.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def inclusion_weights(
    groups: Sequence[Any] | np.ndarray | pd.Series | pd.Categorical,
    fractions: Mapping[Any, float],
    *,
    reference: float = 1.0,
    default_fraction: float = 1.0,
    allow_unknown: bool = False,
) -> np.ndarray:
    """Compute inverse-probability per-cell weights ``reference / f_g`` from group inclusion fractions.

    Cells belonging to a group ``g`` listed in ``fractions`` receive weight
    ``reference / fractions[g]``; cells in any other group receive
    ``reference / default_fraction`` (default ``1.0``).

    Parameters
    ----------
    groups
        1D sequence, NumPy array, or pandas Series/Categorical giving each cell's group label.
    fractions
        Mapping ``{group_label: f}`` of known inclusion fractions with ``0 < f <= 1``.
    reference
        Positive reference inclusion scale (default ``1.0``). Under the standard setting
        (``reference=1.0``, ``default_fraction=1.0``), unthinned cells receive weight ``1.0``
        and a population retained at fraction ``f`` receives weight ``1.0 / f``.
    default_fraction
        Inclusion fraction assigned to groups not present in ``fractions`` (default ``1.0``).
        Must satisfy ``0 < default_fraction <= 1``.
    allow_unknown
        If ``False`` (default), every key in ``fractions`` must appear at least once in
        ``groups``; unknown keys raise ``ValueError``. Set ``True`` to ignore keys absent
        from ``groups``.

    Returns
    -------
    numpy.ndarray
        1D ``float64`` array of length ``len(groups)`` containing strictly positive weights.
    """
    if not isinstance(fractions, Mapping):
        raise TypeError(f"fractions must be a mapping (e.g. dict), got {type(fractions).__name__}.")

    ref = _validate_positive_finite_scalar(reference, "reference")
    def_frac = _validate_positive_finite_scalar(default_fraction, "default_fraction", upper_bound=1.0)

    if isinstance(groups, (pd.Series, pd.Categorical, pd.Index)):
        if pd.isna(groups).any():
            raise ValueError("groups contains missing (NaN/None) values.")
        group_arr = np.asarray(groups)
    else:
        group_arr = np.asarray(groups)
        if group_arr.ndim == 1 and group_arr.size > 0 and pd.isna(group_arr).any():
            raise ValueError("groups contains missing (NaN/None) values.")

    if group_arr.ndim != 1:
        raise ValueError(f"groups must be 1-dimensional, got shape {group_arr.shape}.")
    if group_arr.size == 0:
        raise ValueError("groups must be non-empty.")

    validated_fractions: dict[Any, float] = {}
    for key, val in fractions.items():
        if pd.isna(key):
            raise ValueError("fractions keys must not be NaN/None.")
        validated_fractions[key] = _validate_positive_finite_scalar(
            val, f"fractions[{key!r}]", upper_bound=1.0
        )

    present = set(group_arr.tolist())
    if not allow_unknown:
        unknown = [k for k in validated_fractions if k not in present]
        if unknown:
            raise ValueError(
                f"Group(s) in fractions not found in groups: {sorted(unknown, key=str)}. "
                "Pass allow_unknown=True to ignore absent groups."
            )

    out = np.full(group_arr.shape[0], ref / def_frac, dtype=np.float64)
    for key, frac in validated_fractions.items():
        mask = group_arr == key
        if np.any(mask):
            out[mask] = ref / frac

    return out


def _is_ungated_entry(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (bool, np.bool_)):
        return False
    if isinstance(val, (int, np.integer)):
        return int(val) == -1
    if isinstance(val, (float, np.floating)):
        return bool(np.isnan(val) or val == -1.0)
    return bool(pd.isna(val))


def weights_from_gate_proportions(
    gate_ids: Sequence[Any] | np.ndarray | pd.Series | pd.Categorical | pd.Index,
    native_proportions: Mapping[Any, float] | Sequence[float] | np.ndarray,
    *,
    anchor: Literal["max1", "mean1", "progenitor"] = "max1",
    progenitor_mask: Sequence[bool] | np.ndarray | pd.Series | None = None,
) -> np.ndarray:
    """Compute anchored inverse-probability weights from native FACS gate proportions.

    Given per-cell FACS gate assignments ``gate_ids`` and native (unsorted) gate
    proportions ``native_proportions`` (automatically normalized over the sorted gates
    so raw percentages or event counts are accepted), computes the Horvitz--Thompson
    ratio :math:`r_g = \\pi_g / \\hat{\\pi}_g` where :math:`\\hat{\\pi}_g = n_g / N_{\\text{gated}}`
    is the observed sequenced share among gated cells, and anchors the resulting
    per-cell weights according to ``anchor``:

    - ``"max1"`` (default): :math:`m_g = r_g / \\max_h r_h \\in (0, 1]`. Matches the
      exact proportional-native inclusion probability :math:`N_{\\text{prop}} \\pi_g / n_g`
      so local weight-cut k-NN bandwidths match the proportionally subsampled graph.
    - ``"mean1"``: :math:`m_g = r_g = \\pi_g / \\hat{\\pi}_g`, so the mean weight across
      gated cells equals ``1.0`` (stage-mass conserved). Advised when several
      populations were sorted.
    - ``"progenitor"``: scales gated weights so ``mean(m[progenitor_mask]) == 1.0``,
      anchoring the local neighbourhood bandwidth around progenitor cells.

    Cells with ``gate_ids == -1`` or missing (``None`` / ``NaN`` / ``pd.NA``) are
    treated as belonging to an ungated stage (e.g., unsorted early timepoints) and
    receive weight ``1.0``.

    Parameters
    ----------
    gate_ids
        1D sequence, NumPy array, or pandas Series/Categorical/Index giving each cell's
        FACS gate identifier. Entries equal to ``-1`` or missing (``None``/``NaN``)
        denote ungated cells assigned weight ``1.0``.
    native_proportions
        Either a mapping ``{gate_id: p_g}`` of strictly positive finite native gate
        proportions/percentages/counts, or a 1D positive numeric sequence indexed
        ``0 .. G-1`` matching integer ``gate_ids``. Normalized automatically to sum to 1.
    anchor
        Weight anchoring rule: ``"max1"`` (default), ``"mean1"``, or ``"progenitor"``.
    progenitor_mask
        1D boolean mask of length ``len(gate_ids)`` identifying progenitor cells.
        Required (with at least one ``True`` entry) when ``anchor="progenitor"``.

    Returns
    -------
    numpy.ndarray
        Contiguous 1D ``float64`` array of strictly positive cell weights of length
        ``len(gate_ids)``.
    """
    if anchor not in ("max1", "mean1", "progenitor"):
        raise ValueError(f"anchor must be 'max1', 'mean1', or 'progenitor', got {anchor!r}.")

    if isinstance(gate_ids, (pd.Series, pd.Categorical, pd.Index)):
        raw_gates = gate_ids.to_numpy(dtype=object) if isinstance(gate_ids, pd.Categorical) else gate_ids.to_numpy()
    else:
        raw_gates = np.asarray(gate_ids)

    if raw_gates.ndim != 1:
        raise ValueError(f"gate_ids must be 1-dimensional, got shape {raw_gates.shape}.")
    n_obs = int(raw_gates.shape[0])
    if n_obs == 0:
        raise ValueError("gate_ids must be non-empty.")

    if isinstance(native_proportions, Mapping):
        if len(native_proportions) == 0:
            raise ValueError("native_proportions must be non-empty.")
        prop_map: dict[Any, float] = {}
        for key, val in native_proportions.items():
            if _is_ungated_entry(key):
                raise ValueError(
                    f"native_proportions key {key!r} is reserved for ungated cells (-1 / None / NaN)."
                )
            prop_map[key] = _validate_positive_finite_scalar(val, f"native_proportions[{key!r}]")
    else:
        if isinstance(native_proportions, (str, bytes)):
            raise TypeError(
                f"native_proportions must be a mapping or 1D numeric sequence, got {type(native_proportions).__name__}."
            )
        try:
            seq_list = list(native_proportions)
        except TypeError as exc:
            raise TypeError(
                f"native_proportions must be a mapping or 1D numeric sequence, got {type(native_proportions).__name__}."
            ) from exc
        if len(seq_list) == 0:
            raise ValueError("native_proportions must be non-empty.")
        prop_map = {}
        for idx, val in enumerate(seq_list):
            if isinstance(val, (list, tuple, np.ndarray)) and np.ndim(val) > 0:
                raise ValueError("native_proportions sequence must be 1-dimensional.")
            prop_map[idx] = _validate_positive_finite_scalar(val, f"native_proportions[{idx}]")

    # Identify ungated cells (-1 or None/NaN) cleanly without coercing None to string
    if np.issubdtype(raw_gates.dtype, np.integer):
        ungated_mask = raw_gates == -1
    elif np.issubdtype(raw_gates.dtype, np.floating):
        ungated_mask = np.isnan(raw_gates) | (raw_gates == -1.0)
    else:
        ungated_mask = np.fromiter(
            (_is_ungated_entry(v) for v in raw_gates.tolist()), dtype=bool, count=n_obs
        )

    gated_mask = ~ungated_mask
    n_gated = int(np.sum(gated_mask))
    if n_gated == 0:
        raise ValueError("gate_ids contains no gated cells (all entries are ungated -1 / None / NaN).")

    # Normalize native proportions over declared gates
    total_prop = float(sum(prop_map.values()))
    pi_norm = {k: v / total_prop for k, v in prop_map.items()}

    # Count observed gated cells per gate and verify exact gate coverage
    gated_vals = raw_gates[gated_mask].tolist()
    counts: dict[Any, int] = {k: 0 for k in pi_norm}
    unknown_labels: set[Any] = set()
    for v in gated_vals:
        if v in counts:
            counts[v] += 1
        else:
            unknown_labels.add(v)
    if unknown_labels:
        raise ValueError(
            f"Gated cell label(s) in gate_ids missing from native_proportions: "
            f"{sorted(unknown_labels, key=str)}."
        )

    empty_gates = [k for k, c in counts.items() if c == 0]
    if empty_gates:
        raise ValueError(
            f"Gate(s) in native_proportions have 0 observed cells in gate_ids: "
            f"{sorted(empty_gates, key=str)}."
        )

    # Raw mean-1 Horvitz-Thompson ratio r_g = pi_g / pi_hat_g
    ratios: dict[Any, float] = {k: pi_norm[k] / (counts[k] / n_gated) for k in pi_norm}

    if anchor == "max1":
        scale = max(ratios.values())
        gate_weights = {k: r / scale for k, r in ratios.items()}
    elif anchor == "mean1":
        gate_weights = dict(ratios)
    else:
        if progenitor_mask is None:
            raise ValueError("progenitor_mask is required when anchor='progenitor'.")
        if isinstance(progenitor_mask, (pd.Series, pd.Index)):
            pm = progenitor_mask.to_numpy()
        else:
            pm = np.asarray(progenitor_mask)
        if pm.ndim != 1 or pm.shape[0] != n_obs:
            raise ValueError(
                f"progenitor_mask must be a 1D boolean array of length {n_obs}, got shape {pm.shape}."
            )
        if pm.dtype != np.bool_:
            raise TypeError(f"progenitor_mask must have boolean dtype, got {pm.dtype}.")
        if not np.any(pm):
            raise ValueError("progenitor_mask must contain at least one True entry.")

        gated_prog = pm & gated_mask
        if np.any(gated_prog):
            prog_vals = np.fromiter(
                (ratios[v] for v in raw_gates[gated_prog].tolist()),
                dtype=np.float64,
                count=int(np.sum(gated_prog)),
            )
            prog_scale = float(np.mean(prog_vals))
            gate_weights = {k: r / prog_scale for k, r in ratios.items()}
        else:
            # All progenitors are ungated (weight 1.0), so mean(m[progenitor_mask]) == 1.0 holds
            # with mean-1 gated weights (so that the ungated cells keep their mass).
            gate_weights = dict(ratios)

    out = np.ones(n_obs, dtype=np.float64)
    gated_indices = np.flatnonzero(gated_mask)
    out[gated_indices] = np.fromiter(
        (gate_weights[v] for v in gated_vals), dtype=np.float64, count=n_gated
    )
    return np.ascontiguousarray(out, dtype=np.float64)
