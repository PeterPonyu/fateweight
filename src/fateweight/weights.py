"""Inverse-probability inclusion weight computation and validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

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
