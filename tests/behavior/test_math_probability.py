"""Tests for meg_tokens.behavior.math.probability."""

import pytest

from meg_tokens.behavior.math.probability import (
    TOTAL_TOKENS,
    WINNING_TOKENS,
    classify_design_profile,
    success_probability,
    success_probability_profile,
    tokens_seen_at_decision,
)


def _directions(text):
    return [int(character) for character in text]


def test_the_success_probability_is_the_closed_form_equation_1_state():
    # 1 token gained of the 8 needed, 14 still to fall.
    assert success_probability(1, 0, 14) == pytest.approx(0.604736328125)
    assert success_probability(0, 1, 14) == pytest.approx(0.395263671875)
    # A secured majority is certain, a lost one impossible, an even split with
    # one token left a coin flip.
    assert success_probability(WINNING_TOKENS, 0, 7) == 1.0
    assert success_probability(0, WINNING_TOKENS, 7) == 0.0
    assert success_probability(7, 7, 1) == pytest.approx(0.5)
    # The two targets partition the outcome space at every reachable state.
    for target_tokens in range(0, 8):
        other = 7 - target_tokens
        assert success_probability(target_tokens, other, TOTAL_TOKENS - 7) + success_probability(
            other, target_tokens, TOTAL_TOKENS - 7
        ) == pytest.approx(1.0)


def test_the_profile_reports_one_state_per_observed_jump_referenced_to_its_target():
    profile = success_probability_profile(_directions("112112211121122"), target=1)
    assert len(profile) == 15
    assert profile[0] == pytest.approx(0.604736328125)
    assert profile[-1] == 1.0
    # A partially observed trial is legal.
    assert len(success_probability_profile([1, 2, 1], target=1)) == 3
    # Referencing to the other target complements every state.
    other = success_probability_profile(_directions("112112211121122"), target=2)
    for one, two in zip(profile, other):
        assert one + two == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("directions", "expected"),
    [
        ("111111112222222", (1, "easy_sp2_sp5_sp8")),
        ("121121122112212", (2, "ambiguous_sp2_sp3_sp5")),
        ("222111111112222", (3, "misleading_sp3")),
        # Its third-jump SP falls just under the misleading cut-off, so rule
        # order is what decides the class.
        ("212112111111212", (2, "ambiguous_sp11_boundary")),
        ("111122221111111", (0, "unclassified")),
    ],
)
def test_classify_design_profile_names_the_rule_it_matched(directions, expected):
    target = 1 if directions.count("1") > directions.count("2") else 2
    profile = success_probability_profile(_directions(directions), target=target)
    assert classify_design_profile(profile) == expected


def test_the_decision_counts_the_tokens_already_on_screen():
    times = [1200, 1400, 1600]
    assert tokens_seen_at_decision(times, decision_time=1500) == 2
    # A token landing exactly at the decision counts as seen.
    assert tokens_seen_at_decision(times, decision_time=1400) == 2
    assert tokens_seen_at_decision(times, decision_time=9000) == 3
    # Before the first token, none.
    assert tokens_seen_at_decision([1200], decision_time=1100) == 0
    with pytest.raises(ValueError, match="strictly increasing"):
        tokens_seen_at_decision([1200, 1200], decision_time=1300)
