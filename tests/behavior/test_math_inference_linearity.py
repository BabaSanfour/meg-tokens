"""Tests for meg_tokens.behavior.math.inference.departure_from_linearity."""

import numpy as np
import pytest

from meg_tokens.behavior.math.inference import departure_from_linearity


def _profiles(shape, n_subjects=30, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    x = np.arange(10.0)
    slopes = rng.normal(2.0, 1.0, size=(n_subjects, 1))
    return x, slopes * x + shape(x) + rng.normal(0.0, noise, size=(n_subjects, x.size))


def test_degrees_of_freedom_count_only_the_directions_left_after_a_line():
    x, data = _profiles(lambda x: 0 * x)
    omnibus = departure_from_linearity(data, x)["omnibus"]
    assert omnibus["df_effect"] == 8
    assert omnibus["df_error"] == 30 - 8


def test_straight_profiles_are_not_called_curved():
    p_values = [
        departure_from_linearity(*_profiles(lambda x: 0 * x, seed=seed)[::-1])["omnibus"]["p"]
        for seed in range(200)
    ]
    # A valid test rejects about 5% of the time under the null.
    assert 0.02 < np.mean(np.array(p_values) < 0.05) < 0.09


def test_a_u_shape_is_detected_with_positive_curvature():
    x, data = _profiles(lambda x: 0.5 * (x - 4.5) ** 2)
    result = departure_from_linearity(data, x)
    assert result["omnibus"]["p"] < 1e-6
    assert result["curvature"]["mean"] == pytest.approx(0.5, abs=0.05)


def test_too_few_subjects_leave_the_omnibus_undefined():
    x, data = _profiles(lambda x: 0 * x, n_subjects=8)
    assert np.isnan(departure_from_linearity(data, x)["omnibus"]["p"])
