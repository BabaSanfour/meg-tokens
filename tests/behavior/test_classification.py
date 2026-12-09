"""Tests for meg_tokens.behavior.classification."""

from __future__ import annotations

import pytest
from pandas.testing import assert_frame_equal

from meg_tokens.behavior.classification import classify_trial, classify_trials
from meg_tokens.behavior.math.probability import success_probability_profile
from meg_tokens.behavior.schema import (
    CLASSIFICATION_COLUMNS,
    RAW_TRIAL_COLUMNS,
    parse_token_directions,
)
from meg_tokens.behavior.tables import read_raw_behavior_table
from meg_tokens.behavior.tdms import parse_tdms_file
from meg_tokens.io import save_table


EASY = "111111112222222"
AMBIGUOUS = "121121122112212"
MISLEADING = "222111111112222"


def _profile(directions: str, target: int) -> list[float]:
    return success_probability_profile(parse_token_directions(directions), target=target)


def test_random_trial_class_inference_and_fallbacks():
    for directions, trial_class, rule in (
        (EASY, 1, "easy_sp2_sp5_sp8"),
        (AMBIGUOUS, 2, "ambiguous_sp2_sp3_sp5"),
        (MISLEADING, 3, "misleading_sp3"),
    ):
        assert classify_trial("x", _profile(directions, target=1), infer_random_classes=True) == (
            trial_class,
            "inferred",
            rule,
        )

    assert classify_trial("x", _profile(EASY, target=1), infer_random_classes=False) == (
        0,
        "unclassified",
        "inference_disabled",
    )
    assert classify_trial("x", None, infer_random_classes=True) == (
        0,
        "unclassified",
        "no_correct_target",
    )
    assert classify_trial("x", float("nan"), infer_random_classes=True) == (
        0,
        "unclassified",
        "no_correct_target",
    )


def test_recorded_and_repeat_labels():
    assert classify_trial("e", None, infer_random_classes=False) == (1, "design", "recorded_label")
    assert classify_trial("a", None, infer_random_classes=False) == (2, "design", "recorded_label")
    assert classify_trial("m", None, infer_random_classes=False) == (3, "design", "recorded_label")
    for infer_random_classes in (True, False):
        assert classify_trial(
            "r", _profile(EASY, target=1), infer_random_classes=infer_random_classes
        ) == (0, "not_applicable", "not_applicable")
    with pytest.raises(ValueError, match="Unrecognized sTrialClassRaw"):
        classify_trial("bad", None, infer_random_classes=True)


def test_recorded_numeric_labels():
    assert classify_trial("1", None, infer_random_classes=False) == (
        1,
        "design",
        "recorded_numeric_label",
    )
    assert classify_trial(1, None, infer_random_classes=False) == (
        1,
        "design",
        "recorded_numeric_label",
    )
    assert classify_trial("2", None, infer_random_classes=False) == (
        2,
        "design",
        "recorded_numeric_label",
    )
    assert classify_trial("3", None, infer_random_classes=False) == (
        3,
        "design",
        "recorded_numeric_label",
    )
    assert classify_trial("0", None, infer_random_classes=False) == (
        0,
        "unclassified",
        "recorded_numeric_label",
    )
    assert classify_trial(9, None, infer_random_classes=False) == (
        9,
        "unclassified",
        "recorded_numeric_label",
    )


def test_real_run_classifies_and_round_trips_from_raw_bids(tmp_path, behavior_logs):
    table = parse_tdms_file(behavior_logs / "H02" / "H02Slow1_180213.tdms")
    assert list(table.columns) == RAW_TRIAL_COLUMNS

    classified = classify_trials(table)
    assert (classified["trial_class_source"] == "design").any()
    assert (classified["trial_class_source"] == "inferred").any()

    # Classification depends only on (sTrialClassRaw, sp_design_correct).
    projected = classify_trials(table[["sTrialClassRaw", "sp_design_correct"]])
    assert_frame_equal(
        classified[list(CLASSIFICATION_COLUMNS)], projected[list(CLASSIFICATION_COLUMNS)]
    )

    staged = tmp_path / "sub-H02_task-tokens_acq-slow_run-1_beh.tsv"
    save_table(staged, table, metadata={"stage": "raw_bids"})
    reloaded = classify_trials(read_raw_behavior_table(staged))
    assert_frame_equal(
        reloaded[list(CLASSIFICATION_COLUMNS)],
        classified[list(CLASSIFICATION_COLUMNS)],
    )
