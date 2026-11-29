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
    # H03 has only one of its three condition tables: incomplete, not pooled.
    save_table(layout.behavior_subject_analysis("H03", "ssmcomparisonfast"), _fits("H03", ["fast"]))
    features = pd.DataFrame({"subject": ["H01", "H02", "H03", "H04"]})

    fits, missing = _pooled_sequential_sampling_fits(layout, features)

    assert missing == ["H03", "H04"]
    assert sorted(zip(fits["subject"], fits["condition"])) == [
        ("H01", "all"), ("H01", "fast"), ("H01", "slow"),
        ("H02", "all"), ("H02", "fast"), ("H02", "slow"),
    ]


def test_ssm_predict_rewrites_the_prediction_tables_beside_each_condition_fit(tmp_path, monkeypatch):
    """`behavior ssm-predict` evaluates saved fits without refitting: one set of
    prediction tables per condition fit table, and the fit tables untouched."""
    from meg_tokens.core import ProjectConfig
    from meg_tokens.io import load_table
    from meg_tokens.workflows import sequential_sampling as workflow

    from tests.behavior.factories import trial_features

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    features = trial_features(subject=["H01"] * 4, isCorrect=[True, False] * 2)
    save_table(layout.behavior_trial_features(), features)
    for condition in ("all", "fast", "slow"):
        save_table(
            layout.behavior_subject_analysis("H01", f"ssmcomparison{condition}"),
            _fits("H01", [condition]),
        )

    def _predictions(rows, fits):
        table = fits[["subject", "condition"]].copy()
        return table, table, table

    monkeypatch.setattr(workflow, "fitted_predictions", _predictions)
    workflow.predict_subject_sequential_sampling(project, subjects=["H01"])

    for condition in ("all", "fast", "slow"):
        fit = load_table(layout.behavior_subject_analysis("H01", f"ssmcomparison{condition}"))
        assert list(fit["condition"]) == [condition]
        for name in ("ssmtimecourse", "ssmtrialpredictions", "ssmdistributionchecks"):
            written = load_table(layout.behavior_subject_analysis("H01", f"{name}{condition}"))
            assert list(written["condition"]) == [condition]
