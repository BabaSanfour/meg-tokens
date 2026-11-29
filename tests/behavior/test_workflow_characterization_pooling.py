"""Characterization pools whole-subject and per-condition model fits alike."""

import pandas as pd

from meg_tokens.io import DerivativeLayout, save_table
from meg_tokens.workflows.behavior_characterization import _pooled_sequential_sampling_fits


def _fits(subject, conditions):
    return pd.DataFrame({
        "subject": [subject] * len(conditions),
        "condition": list(conditions),
        "model": ["ddm"] * len(conditions),
    })


def test_condition_tables_are_pooled_like_a_whole_subject_table(tmp_path):
    """The pooling helper decides which subject fit tables enter the group
    analyses, so it is tested directly: one whole-subject table and one table
    per condition give the same rows, and a subject with neither is missing."""
    layout = DerivativeLayout(tmp_path)
    save_table(layout.behavior_subject_analysis("H01", "ssmcomparison"), _fits("H01", ["all", "fast", "slow"]))
    for condition in ("all", "fast", "slow"):
        save_table(
            layout.behavior_subject_analysis("H02", f"ssmcomparison{condition}"),
            _fits("H02", [condition]),
        )
    features = pd.DataFrame({"subject": ["H01", "H02", "H03"]})

    fits, missing = _pooled_sequential_sampling_fits(layout, features)

    assert missing == ["H03"]
    assert sorted(zip(fits["subject"], fits["condition"])) == [
        ("H01", "all"), ("H01", "fast"), ("H01", "slow"),
        ("H02", "all"), ("H02", "fast"), ("H02", "slow"),
    ]
