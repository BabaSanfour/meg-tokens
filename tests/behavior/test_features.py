"""Tests for meg_tokens.behavior.features."""

import math

import pandas as pd
import pytest

from meg_tokens.behavior.features import (
    build_trial_features,
    chosen_frame_token_lead,
    decision_token_count,
    design_evidence,
    error_lead_counts,
    error_lead_favoured_unchosen,
    evidence_side_at_decision,
    side_label,
)
from meg_tokens.behavior.schema import OUTCOME_NEVER_STARTED

from tests.behavior.factories import GO_CUE_MS, stage1_run


BASELINE = 350.0


def _built(**run_kwargs):
    run = stage1_run(**run_kwargs)
    subject = str(run["subject"].iloc[0])
    return build_trial_features({subject: [run]}, {subject: BASELINE})


def test_decision_token_count_uses_motor_corrected_time():
    trial = pd.Series({"tTime": [1200, 1400, 1600], "tEnterTarget": GO_CUE_MS + 900.0})
    assert decision_token_count(trial, motor_baseline=400.0) == 2
    assert decision_token_count(trial, motor_baseline=0.0) == 3


def test_join_key_is_positional_and_counts_started_trials_separately():
    features = _built(raw_rts=[900.0, 1100.0, 1000.0], first_trial_index=7)
    assert features["run_trial_index"].tolist() == [1, 2, 3]
    assert features["nTrialIndex"].tolist() == [7, 8, 9]

    started = _built(raw_rts=[900.0, None, 1100.0], outcomes=[0, OUTCOME_NEVER_STARTED, 0])
    assert started["started_trial_index"].tolist()[0] == 1
    assert pd.isna(started["started_trial_index"].iloc[1])
    assert started["started_trial_index"].tolist()[2] == 2


def test_per_hand_baselines_fallback_and_anticipations():
    run = stage1_run(condition="Fast", raw_rts=[900.0, 900.0], choices=[1, 2])
    subject = str(run["subject"].iloc[0])

    pooled = build_trial_features({subject: [run]}, {subject: 350.0})
    assert pooled["dt_ms"].tolist() == pytest.approx([550.0, 550.0])

    per_hand = build_trial_features(
        {subject: [run]}, {subject: 350.0}, {subject: {1: 300.0, 2: 400.0}}
    )
    assert per_hand["dt_ms"].tolist() == pytest.approx([600.0, 500.0])
    assert per_hand["motor_baseline_ms"].tolist() == pytest.approx([300.0, 400.0])

    partial = build_trial_features({subject: [run]}, {subject: 350.0}, {subject: {1: 300.0}})
    assert partial["motor_baseline_ms"].tolist() == pytest.approx([300.0, 350.0])

    # Responses faster than motor baseline produce negative dt_ms and are flagged, not dropped.
    ant = _built(raw_rts=[200.0]).iloc[0]
    assert ant["dt_ms"] == pytest.approx(-150.0)
    assert ant["dt_anticipation"]


def test_design_evidence_is_measured_against_correct_target_or_withheld():
    features = _built(
        raw_rts=[1000.0, 1000.0], correct_choices=[1, 2], token_directions="112" + "1" * 12
    )
    leading, trailing = features["sp_design_early"].tolist()
    assert leading > 0.5 > trailing
    assert leading + trailing == pytest.approx(1.0)
    leading_odds, trailing_odds = features["sum_log_lr_design_early"].tolist()
    assert leading_odds == pytest.approx(-trailing_odds)

    seen = _built(raw_rts=[1000.0], token_directions="111" + "2" * 12)
    assert seen["decision_token_index"].tolist() == [3]
    assert seen["token_lead_at_decision"].tolist() == [3]

    withheld = _built(raw_rts=[900.0], correct_choices=[0]).iloc[0]
    assert pd.isna(withheld["sp_design_early"])
    assert pd.isna(withheld["sum_log_lr_design_early"])
    assert pd.isna(withheld["token_lead_at_decision"])
    assert pd.isna(withheld["correct_side"])


def test_spd_is_15_token_success_probability_of_chosen_target():
    # Three jumps for target 1 are seen by the press; 14-row log stays aligned.
    short = _built(
        raw_rts=[1000.0],
        token_directions="111" + "2" * 12,
        log_rows=14,
    ).iloc[0]
    assert short["decision_token_index"] == 3
    # 3-0 after three jumps, 12 left, target 1 needs 5 of them: 3302 / 4096.
    assert short["spd"] == pytest.approx(3302 / 4096)
    assert short["design_time_alignment_valid"]

    other = _built(raw_rts=[1000.0], choices=[2], token_directions="111" + "2" * 12).iloc[0]
    assert other["spd"] == pytest.approx(794 / 4096)


def test_chosen_frame_token_lead_and_evidence_side_at_decision():
    lead = pd.Series([3.0, 2.0, 0.0, -2.0, float("nan")])
    correct = pd.Series([True, False, False, False, True], dtype="boolean")
    target = pd.Series([1, 1, 2, 1, 1])

    chosen = chosen_frame_token_lead(lead, correct)
    assert chosen.iloc[:4].tolist() == pytest.approx([3.0, -2.0, 0.0, 2.0])
    assert pd.isna(chosen.iloc[4])

    side = evidence_side_at_decision(lead, target)
    assert side.tolist() == ["right", "right", "tie", "left", ""]


def test_design_evidence_returns_exact_early_and_decision_values():
    seq = "111" + "2" * 12
    # 3-0 after 3 jumps, 12 left: target 1 needs 5 -> 3302/4096; target 2 -> 794/4096.
    ev1 = design_evidence(seq, target=1, n_tokens_at_decision=3)
    assert ev1["sp_design_early"] == pytest.approx(3302 / 4096)
    assert ev1["sum_log_lr_design_early"] == pytest.approx(math.log(3302 / 794))
    assert ev1["token_lead_at_decision"] == 3
    assert ev1["sum_log_lr_at_decision"] == pytest.approx(math.log(3302 / 794))
    assert ev1["sum_log_lr_saturated"] is False

    ev2 = design_evidence(seq, target=2, n_tokens_at_decision=3)
    assert ev2["sp_design_early"] == pytest.approx(794 / 4096)
    assert ev2["token_lead_at_decision"] == -3
    assert ev2["sum_log_lr_at_decision"] == pytest.approx(-math.log(3302 / 794))

    blank = design_evidence(seq, target=0, n_tokens_at_decision=3)
    assert pd.isna(blank["sp_design_early"])
    assert pd.isna(blank["token_lead_at_decision"])


def test_side_label_maps_numeric_codes_to_names():
    codes = pd.Series([1, 2, 0, float("nan"), 1.0])
    assert side_label(codes).tolist() == ["right", "left", "", "", "right"]


def test_error_lead_favoured_unchosen_and_counts():
    is_correct = pd.Series([True, False, False, False, False, pd.NA], dtype="boolean")
    # Chosen-frame lead: positive favours chosen target, negative favours unchosen target.
    lead_chosen = pd.Series([3.0, -2.0, 0.0, 2.0, float("nan"), -1.0])

    assert error_lead_favoured_unchosen(is_correct, lead_chosen).tolist() == [
        False, True, False, False, False, False,
    ]
    assert error_lead_counts(is_correct, lead_chosen) == {
        "n_errors_lead_unchosen": 1,
        "n_errors_lead_tied": 1,
        "n_errors_lead_chosen": 1,
    }
