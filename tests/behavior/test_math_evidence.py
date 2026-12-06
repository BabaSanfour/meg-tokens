"""Tests for meg_tokens.behavior.math.evidence."""

from math import log

import numpy as np
import pytest

from meg_tokens.behavior.math.evidence import (
    FIRST_ORDER_TOKEN_LOG_LR,
    MAX_LOG_ODDS,
    evidence_after_tokens,
    log_posterior_odds,
    token_lead_profile,
)


def test_token_lead_is_running_count_difference_from_reference_target():
    assert token_lead_profile([1, 1, 2, 1], target=1) == [1, 2, 1, 2]
    assert token_lead_profile([1, 1, 2, 1], target=2) == [-1, -2, -1, -2]
    assert token_lead_profile(np.array([1, 2, 1]), target=1) == [1, 0, 1]
    with pytest.raises(TypeError, match="sequence of integer"):
        token_lead_profile("1121", target=1)


def test_log_posterior_odds_are_logit_clipped_at_flagged_boundary():
    assert log_posterior_odds(0.5) == (pytest.approx(0.0), False)
    assert log_posterior_odds(0.8) == (pytest.approx(log(0.8 / 0.2)), False)
    assert log_posterior_odds(1.0) == (pytest.approx(MAX_LOG_ODDS), True)
    assert log_posterior_odds(0.0) == (pytest.approx(-MAX_LOG_ODDS), True)
    assert log_posterior_odds(255.0 / 256.0) == (pytest.approx(MAX_LOG_ODDS), True)

    for value in (1.5, -0.1):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            log_posterior_odds(value)


def test_first_order_increment_matches_cisek_2009_eq_22():
    # Cisek, Puskas & El-Murr (2009), Eq. 22: P(token -> winner | 15 tokens) = 9908 / 16384.
    assert FIRST_ORDER_TOKEN_LOG_LR == pytest.approx(log(0.604736328125 / 0.395263671875))


def test_evidence_after_tokens_indexes_profile_and_returns_prior_at_zero():
    profile = [0.6, 0.7, 0.8]
    assert evidence_after_tokens(profile, 0, prior=0.5) == 0.5
    assert evidence_after_tokens(profile, 2, prior=0.5) == 0.7
    with pytest.raises(ValueError, match="exceed"):
        evidence_after_tokens(profile, 4, prior=0.5)
