"""Tests for meg_tokens.behavior.schema."""

import pytest

from meg_tokens.behavior.schema import validate_behavior_table, validate_trial_features
from meg_tokens.behavior.tables import read_behavior_table
from meg_tokens.io import save_table

from tests.behavior.factories import stage1_run, trial_features


def test_runtime_token_log_must_be_consistent_and_flagged_when_short():
    scalar = stage1_run(raw_rts=[900.0])
    scalar.at[0, "tTime"] = 1200.0
    with pytest.raises(ValueError, match="tTime must contain a sequence at row 0"):
        validate_behavior_table(scalar)

    ragged = stage1_run(raw_rts=[900.0])
    ragged.at[0, "nTokenDir"] = ragged.at[0, "nTokenDir"][:-1]
    with pytest.raises(ValueError, match="Runtime token fields must have equal lengths"):
        validate_behavior_table(ragged)

    mislabelled = stage1_run(raw_rts=[900.0])
    mislabelled["token_log_short"] = [True]
    with pytest.raises(ValueError, match="token_log_short must be true exactly for 14-row logs"):
        validate_behavior_table(mislabelled)

    short = stage1_run(raw_rts=[900.0], log_rows=14)
    assert short["token_log_short"].tolist() == [True]
    validate_behavior_table(short)

    bad_directions = stage1_run(raw_rts=[900.0, 1100.0])
    bad_directions.at[1, "sTokenDirs"] = "1231"
    with pytest.raises(ValueError, match="Invalid sTokenDirs at row 1"):
        validate_behavior_table(bad_directions)


def test_behavior_tables_with_extra_columns_still_load_and_validate(tmp_path):
    table = stage1_run(raw_rts=[900.0])
    table["tEnterCenter"] = [3]
    table["nTokenNum"] = [list(range(1, 16))]
    table["nProb"] = [[0.5] * 15]
    validate_behavior_table(table)

    path = tmp_path / "sub-H01_task-tokens_run-1_desc-fast_beh.tsv"
    save_table(path, table, metadata={"stage": "behavior_parsing"})
    loaded = read_behavior_table(path)
    assert len(loaded) == 1
    assert len(loaded.at[0, "tTime"]) == 15


def test_meg_join_key_identifies_exactly_one_trial_across_runs_and_conditions():
    with pytest.raises(ValueError, match="join keys must be unique"):
        validate_trial_features(
            trial_features(
                subject=["H01", "H01"],
                condition=["Fast", "Fast"],
                run=[1, 1],
                run_trial_index=[3, 3],
            )
        )

    validate_trial_features(
        trial_features(
            subject=["H01"] * 4,
            condition=["Fast", "Fast", "Slow", "Slow"],
            run=[1, 2, 1, 2],
            run_trial_index=[3, 3, 3, 3],
        )
    )
