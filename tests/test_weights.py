"""Unit tests for fateweight.weights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fateweight.weights import inclusion_weights, validate_weights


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
