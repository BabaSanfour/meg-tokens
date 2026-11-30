"""Tests for meg_tokens.behavior.math.regression."""

import numpy as np
import pytest
import statsmodels.api as sm

from meg_tokens.behavior.math.regression import firth_logistic


def test_intercept_only_matches_the_closed_form_half_count_correction():
    # With an intercept alone, Firth's estimate is log((k + 1/2) / (n - k + 1/2)).
    response = np.array([1.0] * 7 + [0.0] * 3)
    fit = firth_logistic(np.ones((10, 1)), response)
    assert fit["converged"]
    assert fit["params"][0] == pytest.approx(np.log(7.5 / 3.5), abs=1e-7)
    # All one response: maximum likelihood diverges, Firth gives log(n + 1/2) - log(1/2).
    fit = firth_logistic(np.ones((10, 1)), np.ones(10))
    assert fit["converged"]
    assert fit["params"][0] == pytest.approx(np.log(10.5 / 0.5), abs=1e-7)


def test_complete_separation_gives_finite_weights():
    x = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0])
    design = np.column_stack([np.ones_like(x), x])
    response = (x > 0).astype(float)
    fit = firth_logistic(design, response)
    assert fit["converged"]
    assert np.all(np.isfinite(fit["params"]))
    assert fit["params"][1] > 0


def test_close_to_maximum_likelihood_when_the_data_are_not_separated():
    rng = np.random.default_rng(3)
    predictors = rng.choice([-1.0, 1.0], size=(2000, 3))
    design = np.column_stack([np.ones(2000), predictors])
    truth = np.array([0.2, 1.0, 0.5, -0.3])
    response = (rng.random(2000) < 1.0 / (1.0 + np.exp(-design @ truth))).astype(float)
    firth = firth_logistic(design, response)["params"]
    mle = sm.Logit(response, design).fit(disp=False).params
    assert np.max(np.abs(firth - mle)) < 0.01
    # Firth shrinks toward zero relative to maximum likelihood.
    assert np.all(np.abs(firth[1:]) <= np.abs(mle[1:]) + 1e-12)


def test_rejects_a_rank_deficient_design_and_a_non_binary_response():
    with pytest.raises(ValueError):
        firth_logistic(np.ones((5, 2)), np.array([0.0, 1.0, 0.0, 1.0, 1.0]))
    with pytest.raises(ValueError):
        firth_logistic(np.ones((3, 1)), np.array([0.0, 2.0, 1.0]))
