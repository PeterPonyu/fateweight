"""Unit tests for fateweight.weights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fateweight.weights import (
    inclusion_weights,
    validate_weights,
    weights_from_gate_proportions,
)


def test_inclusion_weights_basic_strings_and_defaults():
    groups = ["progenitor", "fate_A", "fate_B", "fate_A"]
    w = inclusion_weights(groups, {"fate_A": 0.2})
    assert w.dtype == np.float64
    np.testing.assert_allclose(w, [1.0, 5.0, 1.0, 5.0], rtol=0.0, atol=1e-15)


def test_inclusion_weights_pandas_series_and_categorical():
    cat = pd.Categorical(["prog", "E1", "E2", "E1"], categories=["prog", "E1", "E2"])
    ser = pd.Series(cat, name="state")
    w_cat = inclusion_weights(cat, {"E1": 0.25, "E2": 0.5})
    w_ser = inclusion_weights(ser, {"E1": 0.25, "E2": 0.5})
    expected = np.array([1.0, 4.0, 2.0, 4.0], dtype=np.float64)
    np.testing.assert_allclose(w_cat, expected)
    np.testing.assert_allclose(w_ser, expected)


def test_inclusion_weights_reference_and_default_fraction():
    groups = np.array(["A", "B", "C"])
    w = inclusion_weights(groups, {"A": 0.2}, reference=0.5, default_fraction=0.5)
    np.testing.assert_allclose(w, [2.5, 1.0, 1.0])


def test_inclusion_weights_integer_labels():
    groups = np.array([0, 1, 2, 1])
    w = inclusion_weights(groups, {1: 0.1})
    np.testing.assert_allclose(w, [1.0, 10.0, 1.0, 10.0])


def test_inclusion_weights_empty_fractions_returns_uniform():
    groups = ["a", "b", "c"]
    w = inclusion_weights(groups, {})
    np.testing.assert_allclose(w, [1.0, 1.0, 1.0])


@pytest.mark.parametrize("bad_f", [0.0, -0.2, 1.01, np.nan, np.inf, -np.inf])
def test_inclusion_weights_rejects_invalid_fraction_bounds(bad_f):
    with pytest.raises(ValueError, match="fractions"):
        inclusion_weights(["A", "B"], {"A": bad_f})


def test_inclusion_weights_rejects_bool_fraction_and_reference():
    with pytest.raises(TypeError):
        inclusion_weights(["A", "B"], {"A": True})
    with pytest.raises(TypeError):
        inclusion_weights(["A", "B"], {"A": 0.5}, reference=True)
    with pytest.raises(TypeError):
        inclusion_weights(["A", "B"], {"A": 0.5}, default_fraction=True)


@pytest.mark.parametrize("bad_default", [0.0, -0.5, 1.5, np.nan, np.inf])
def test_inclusion_weights_rejects_invalid_default_fraction(bad_default):
    with pytest.raises(ValueError, match="default_fraction"):
        inclusion_weights(["A", "B"], {"A": 0.5}, default_fraction=bad_default)


@pytest.mark.parametrize("bad_ref", [0.0, -1.0, np.nan, np.inf])
def test_inclusion_weights_rejects_invalid_reference(bad_ref):
    with pytest.raises(ValueError, match="reference"):
        inclusion_weights(["A", "B"], {"A": 0.5}, reference=bad_ref)


def test_inclusion_weights_unknown_group_strict_and_permissive():
    groups = ["A", "B"]
    with pytest.raises(ValueError, match="not found in groups"):
        inclusion_weights(groups, {"A": 0.2, "MISSING": 0.5})

    w = inclusion_weights(groups, {"A": 0.2, "MISSING": 0.5}, allow_unknown=True)
    np.testing.assert_allclose(w, [5.0, 1.0])


def test_inclusion_weights_rejects_empty_non1d_or_missing_groups():
    with pytest.raises(ValueError, match="non-empty"):
        inclusion_weights([], {})
    with pytest.raises(ValueError, match="1-dimensional"):
        inclusion_weights(np.array([["A", "B"]]), {"A": 0.5})
    with pytest.raises(ValueError, match="missing"):
        inclusion_weights(["A", None, "B"], {"A": 0.5})
    with pytest.raises(ValueError, match="missing"):
        inclusion_weights(pd.Series(["A", np.nan, "B"]), {"A": 0.5})
    with pytest.raises(TypeError, match="mapping"):
        inclusion_weights(["A", "B"], [("A", 0.5)])  # type: ignore[arg-type]


def test_validate_weights_checks():
    w = validate_weights([1, 2.5, 3], n_obs=3)
    assert w.dtype == np.float64
    np.testing.assert_allclose(w, [1.0, 2.5, 3.0])

    with pytest.raises(ValueError, match="n_obs"):
        validate_weights([1.0, 2.0], n_obs=3)
    with pytest.raises(ValueError, match="strictly positive"):
        validate_weights([1.0, 0.0, 2.0])
    with pytest.raises(ValueError, match="strictly positive"):
        validate_weights([1.0, -2.0])
    with pytest.raises(ValueError, match="finite"):
        validate_weights([1.0, np.nan])
    with pytest.raises(ValueError, match="finite"):
        validate_weights([1.0, np.inf])
    with pytest.raises(ValueError, match="non-empty"):
        validate_weights([])
    with pytest.raises(ValueError, match="1-dimensional"):
        validate_weights(np.ones((2, 2)))


def test_weights_from_gate_proportions_max1_invariants_and_sequence_vs_mapping():
    import fateweight as fw

    assert fw.weights_from_gate_proportions is weights_from_gate_proportions

    # Tusi-like 5-gate counts & unnormalized native percentages
    counts = [31, 24, 20, 12, 25]
    raw_pct = [21.4, 6.6, 4.0, 0.8, 4.9]
    gate_ids = np.repeat(np.arange(5, dtype=np.int32), counts)

    w_seq = weights_from_gate_proportions(gate_ids, raw_pct)  # default anchor="max1"
    w_map = weights_from_gate_proportions(
        [f"P{g + 1}" for g in gate_ids],
        {f"P{g + 1}": p / sum(raw_pct) for g, p in enumerate(raw_pct)},
        anchor="max1",
    )
    assert w_seq.dtype == np.float64
    np.testing.assert_allclose(w_seq, w_map, rtol=0.0, atol=1e-15)

    # Exact max1 invariants: weights in (0, 1], max == 1.0, exact N_prop * pi_g / n_g match
    assert np.all(w_seq > 0.0)
    assert np.all(w_seq <= 1.0 + 1e-15)
    assert np.isclose(w_seq.max(), 1.0, atol=1e-15)

    pi = np.array(raw_pct, dtype=np.float64)
    pi /= pi.sum()
    n_seq = np.array(counts, dtype=np.float64)
    n_prop_max = float(np.min(n_seq / pi))
    expected_per_gate = (n_prop_max * pi) / n_seq
    expected = np.repeat(expected_per_gate, counts)
    np.testing.assert_allclose(w_seq, expected, rtol=1e-14, atol=1e-15)


def test_weights_from_gate_proportions_mean1_and_ungated_nodes():
    # Watermelon-like setup: ungated early cells (-1 / None / NaN) + 3 sorted gates
    gate_int = np.array([-1, -1, -1, 0, 0, 1, 1, 1, 2], dtype=np.int32)
    props_seq = [8320, 1949, 1276]
    w_mean1 = weights_from_gate_proportions(gate_int, props_seq, anchor="mean1")
    w_max1 = weights_from_gate_proportions(gate_int, props_seq, anchor="max1")

    # Ungated cells receive weight 1.0 under both anchors
    np.testing.assert_allclose(w_mean1[:3], 1.0, atol=1e-15)
    np.testing.assert_allclose(w_max1[:3], 1.0, atol=1e-15)

    # Mean weight over gated cells (and overall) equals 1.0 under anchor="mean1"
    assert np.isclose(w_mean1[3:].mean(), 1.0, atol=1e-14)
    assert np.isclose(w_mean1.mean(), 1.0, atol=1e-14)

    # Gate-to-gate weight ratios are identical between max1 and mean1
    np.testing.assert_allclose(
        w_max1[3:] / w_max1[3], w_mean1[3:] / w_mean1[3], rtol=1e-14, atol=1e-15
    )

    # None / NaN ungated labels in Python list, pandas Series, and Categorical match integer -1
    gate_str = [None, np.nan, None, "high", "high", "med", "med", "med", "low"]
    props_map = {"high": 8320.0, "med": 1949.0, "low": 1276.0}
    w_list = weights_from_gate_proportions(gate_str, props_map, anchor="max1")
    w_ser = weights_from_gate_proportions(pd.Series(gate_str), props_map, anchor="max1")
    w_cat = weights_from_gate_proportions(
        pd.Categorical(gate_str, categories=["high", "med", "low"]), props_map, anchor="max1"
    )
    np.testing.assert_allclose(w_list, w_max1, atol=1e-15)
    np.testing.assert_allclose(w_ser, w_max1, atol=1e-15)
    np.testing.assert_allclose(w_cat, w_max1, atol=1e-15)


def test_weights_from_gate_proportions_progenitor_anchor_all_cases():
    # Case 1: all progenitors belong to sorted gates
    gate_ids = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2], dtype=np.int32)
    props = {0: 0.1, 1: 0.2, 2: 0.7}
    prog_mask = np.array([True, True, False, True, False, False, False, False, False])
    w_prog = weights_from_gate_proportions(
        gate_ids, props, anchor="progenitor", progenitor_mask=prog_mask
    )
    w_mean1 = weights_from_gate_proportions(gate_ids, props, anchor="mean1")
    assert np.isclose(w_prog[prog_mask].mean(), 1.0, atol=1e-14)
    np.testing.assert_allclose(w_prog / w_prog[0], w_mean1 / w_mean1[0], rtol=1e-14, atol=1e-15)

    # Case 2: all progenitors are ungated (-1) -> matches mean1 gated weights, mean(prog)==1.0
    gate_ung = np.array([-1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
    prog_ung = np.array([True, True, False, False, False, False, False])
    w_u = weights_from_gate_proportions(
        gate_ung, [0.7, 0.3], anchor="progenitor", progenitor_mask=prog_ung
    )
    w_u_m1 = weights_from_gate_proportions(gate_ung, [0.7, 0.3], anchor="mean1")
    assert np.isclose(w_u[prog_ung].mean(), 1.0, atol=1e-14)
    np.testing.assert_allclose(w_u, w_u_m1, atol=1e-15)

    # Case 3: mixed ungated + gated progenitors -> ungated stay 1.0 and mean(m[prog]) == 1.0
    prog_mix = pd.Series([True, False, True, False, True, False, False])
    w_mix = weights_from_gate_proportions(
        gate_ung, [0.7, 0.3], anchor="progenitor", progenitor_mask=prog_mix
    )
    np.testing.assert_allclose(w_mix[:2], 1.0, atol=1e-15)
    assert np.isclose(w_mix[prog_mix.to_numpy()].mean(), 1.0, atol=1e-14)


def test_weights_from_gate_proportions_error_handling():
    with pytest.raises(ValueError, match="anchor"):
        weights_from_gate_proportions([0, 1], [0.5, 0.5], anchor="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        weights_from_gate_proportions([], [0.5, 0.5])
    with pytest.raises(ValueError, match="1-dimensional"):
        weights_from_gate_proportions(np.array([[0, 1]]), [0.5, 0.5])
    with pytest.raises(ValueError, match="no gated cells"):
        weights_from_gate_proportions([-1, -1], [0.5, 0.5])
    with pytest.raises(ValueError, match="no gated cells"):
        weights_from_gate_proportions([None, np.nan], {"A": 0.5})
    with pytest.raises(ValueError, match="non-empty"):
        weights_from_gate_proportions([0, 1], {})
    with pytest.raises(ValueError, match="reserved for ungated"):
        weights_from_gate_proportions([0, 1], {-1: 0.5, 0: 0.5})
    with pytest.raises(ValueError, match="reserved for ungated"):
        weights_from_gate_proportions(["A", "B"], {None: 0.5, "A": 0.5})
    with pytest.raises(ValueError, match="missing from native_proportions"):
        weights_from_gate_proportions(["A", "B", "C"], {"A": 0.5, "B": 0.5})
    with pytest.raises(ValueError, match="0 observed cells"):
        weights_from_gate_proportions(["A", "A"], {"A": 0.5, "B": 0.5})
    with pytest.raises(ValueError, match="strictly positive"):
        weights_from_gate_proportions([0, 1], [0.5, 0.0])
    with pytest.raises(TypeError, match="real number"):
        weights_from_gate_proportions([0, 1], [0.5, True])
    with pytest.raises(TypeError, match="mapping or 1D"):
        weights_from_gate_proportions([0, 1], "AB")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="progenitor_mask is required"):
        weights_from_gate_proportions([0, 1], [0.5, 0.5], anchor="progenitor")
    with pytest.raises(ValueError, match="length 2"):
        weights_from_gate_proportions([0, 1], [0.5, 0.5], anchor="progenitor", progenitor_mask=[True])
    with pytest.raises(TypeError, match="boolean dtype"):
        weights_from_gate_proportions([0, 1], [0.5, 0.5], anchor="progenitor", progenitor_mask=[1, 0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one True"):
        weights_from_gate_proportions([0, 1], [0.5, 0.5], anchor="progenitor", progenitor_mask=[False, False])
