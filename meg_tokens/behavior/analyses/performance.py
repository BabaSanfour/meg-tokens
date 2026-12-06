"""Canonical task-performance analyses over trial features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from meg_tokens.behavior.math.inference import (
    confidence_interval,
    one_sample_statistics,
    paired_subject_statistics,
)
from meg_tokens.behavior.schema import validate_boolean_values
from meg_tokens.behavior.trials import (
    CLASS_NAMES,
    TASK_CONDITIONS,
    finite_values,
    require_columns,
    task_trials,
)


def compare_fast_slow(features: pd.DataFrame) -> dict:
    """Summarize finite decision times in Fast and Slow eligible task trials.

    Negative decision times stay included and are counted separately as
    anticipations. Empty means are ``NaN``.
    """
    trials = task_trials(features)
    require_columns(trials, ["condition", "dt_ms"])
    condition = trials["condition"].astype(str).str.lower()
    fast = finite_values(trials.loc[condition == "fast", "dt_ms"])
    slow = finite_values(trials.loc[condition == "slow", "dt_ms"])
    return {
        "n_fast": len(fast),
        "n_slow": len(slow),
        "n_fast_anticipations": int((fast < 0).sum()),
        "n_slow_anticipations": int((slow < 0).sum()),
        "mean_fast": float(fast.mean()) if len(fast) else np.nan,
        "mean_slow": float(slow.mean()) if len(slow) else np.nan,
    }


def analyze_trial_classes(features: pd.DataFrame) -> dict:
    """Summarize finite decision times for the three declared trial classes."""
    trials = task_trials(features)
    require_columns(trials, ["trial_class", "dt_ms"])
    values = {
        name: finite_values(trials.loc[trials["trial_class"] == code, "dt_ms"])
        for code, name in CLASS_NAMES.items()
    }
    return {
        **values,
        "counts": {name: len(data) for name, data in values.items()},
        "means": {
            name: float(np.mean(data)) if len(data) else np.nan
            for name, data in values.items()
        },
    }


def compare_correct_error(
    features: pd.DataFrame,
    *,
    condition: str | None = None,
) -> dict:
    """Summarize finite decision times and accuracy (0--100) by trial outcome.

    Optionally filters to one declared task condition (``Fast`` or ``Slow``).
    Only eligible trials with finite decision time and defined Boolean
    ``isCorrect`` contribute.
    """
    trials = task_trials(features)
    require_columns(trials, ["condition", "dt_ms", "isCorrect"])
    if condition is not None:
        declared_conditions = {name.lower() for name in TASK_CONDITIONS}
        if condition.lower() not in declared_conditions:
            raise ValueError(
                f"condition must be one of {sorted(declared_conditions)}"
            )
        trials = trials.loc[
            trials["condition"].astype(str).str.lower() == condition.lower()
        ]
    validate_boolean_values(trials["isCorrect"], field="isCorrect", optional=True)
    dt = pd.to_numeric(trials["dt_ms"], errors="coerce")
    correctness = trials["isCorrect"].astype("boolean")
    valid = np.isfinite(dt) & correctness.notna()
    valid_dt = dt.loc[valid]
    valid_correctness = correctness.loc[valid].astype(bool)
    correct = valid_dt.loc[valid_correctness].to_numpy(dtype=float)
    error = valid_dt.loc[~valid_correctness].to_numpy(dtype=float)
    n_responses = len(correct) + len(error)
    return {
        "n_correct": len(correct),
        "n_error": len(error),
        "mean_correct": float(correct.mean()) if len(correct) else np.nan,
        "mean_error": float(error.mean()) if len(error) else np.nan,
        "percent_correct": (
            float(len(correct)) / n_responses * 100 if n_responses else np.nan
        ),
    }


def analyze_post_error_slowing(features: pd.DataFrame) -> dict:
    """Summarize decision times immediately following correct and error trials.

    Pairs consecutive started Fast/Slow trials within each subject, condition,
    and run whose ``run_trial_index`` values differ by 1, excluding pairs with
    missing preceding correctness or non-finite following decision time.
    """
    require_columns(
        features,
        [
            "subject",
            "condition",
            "run",
            "run_trial_index",
            "is_started",
            "isCorrect",
            "dt_ms",
        ],
    )
    validate_boolean_values(features["is_started"], field="is_started")
    validate_boolean_values(features["isCorrect"], field="isCorrect", optional=True)
    trials = features.loc[features["is_started"].astype("boolean")].copy()
    trials = trials.loc[
        trials["condition"].astype(str).str.lower().isin({"fast", "slow"})
    ]
    post_correct = []
    post_error = []
    group_columns = ["subject", "condition", "run"]
    for _, run in trials.groupby(group_columns, sort=False):
        run = run.sort_values("run_trial_index")
        position = pd.to_numeric(run["run_trial_index"], errors="raise").to_numpy()
        for index in range(len(run) - 1):
            # A never-started row between two started trials leaves a gap in
            # ``run_trial_index``; the two are not adjacent and form no pair.
            if position[index + 1] - position[index] != 1:
                continue
            is_correct = run.iloc[index]["isCorrect"]
            next_dt = pd.to_numeric(run.iloc[index + 1]["dt_ms"], errors="coerce")
            if pd.isna(is_correct) or not np.isfinite(next_dt):
                continue
            target = post_correct if is_correct else post_error
            target.append(float(next_dt))
    return {
        "n_post_correct": len(post_correct),
        "n_post_error": len(post_error),
        "mean_post_correct": (
            float(np.mean(post_correct)) if post_correct else np.nan
        ),
        "mean_post_error": float(np.mean(post_error)) if post_error else np.nan,
    }


def behavior_group_statistics(summary: pd.DataFrame) -> pd.DataFrame:
    """Run the planned subject-paired contrasts over the canonical summary.

    Tests Fast vs. Slow decision time and error count, plus all three pairwise
    trial-class contrasts for decision time and SPD, using
    :func:`~meg_tokens.behavior.math.inference.paired_subject_statistics` and a
    90% confidence interval on each paired difference.
    """
    class_pairs = (
        ("easy", "ambiguous"),
        ("easy", "misleading"),
        ("ambiguous", "misleading"),
    )
    contrasts = [
        {
            "analysis": "decision_time",
            "contrast": "fast_vs_slow",
            "view": "primary",
            "unit": "ms",
            "label_a": "Fast",
            "label_b": "Slow",
            "column_a": "mean_fast_dt_ms",
            "column_b": "mean_slow_dt_ms",
        },
        {
            "analysis": "error_count",
            "contrast": "fast_vs_slow",
            "view": "primary",
            "unit": "trials",
            "label_a": "Fast",
            "label_b": "Slow",
            "column_a": "n_fast_error_trials",
            "column_b": "n_slow_error_trials",
        },
    ]
    for first, second in class_pairs:
        contrasts.append({
            "analysis": "decision_time",
            "contrast": f"{first}_vs_{second}",
            "view": "primary",
            "unit": "ms",
            "label_a": first.capitalize(),
            "label_b": second.capitalize(),
            "column_a": f"mean_{first}_dt_ms",
            "column_b": f"mean_{second}_dt_ms",
        })
        contrasts.append({
            "analysis": "spd",
            "contrast": f"{first}_vs_{second}",
            "view": "primary",
            "unit": "probability",
            "label_a": first.capitalize(),
            "label_b": second.capitalize(),
            "column_a": f"mean_{first}_spd",
            "column_b": f"mean_{second}_spd",
        })

    require_columns(
        summary,
        [
            column
            for contrast in contrasts
            for column in (contrast["column_a"], contrast["column_b"])
        ],
    )
    rows = []
    for contrast in contrasts:
        values_a = pd.to_numeric(summary[contrast["column_a"]], errors="coerce")
        values_b = pd.to_numeric(summary[contrast["column_b"]], errors="coerce")
        result = paired_subject_statistics(values_a, values_b)
        differences = (values_a - values_b).replace([np.inf, -np.inf], np.nan).dropna()
        statistics = one_sample_statistics(differences)
        low, high = confidence_interval(
            statistics["mean"], statistics["sem"], statistics["df"], coverage=0.90
        )
        rows.append({
            **contrast, **result,
            "ci_low": low, "ci_high": high, "coverage": 0.90,
        })
    return pd.DataFrame(rows)
