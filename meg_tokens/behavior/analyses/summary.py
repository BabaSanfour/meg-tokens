"""Assemble the canonical subject-level behavioral summary."""

from __future__ import annotations

import numpy as np
import pandas as pd

from meg_tokens.behavior.analyses.performance import (
    analyze_post_error_slowing,
    analyze_trial_classes,
    compare_correct_error,
    compare_fast_slow,
)
from meg_tokens.behavior.schema import validate_trial_features
from meg_tokens.behavior.trials import (
    CLASS_NAMES,
    TASK_CONDITIONS,
    finite_values,
    require_columns,
    task_trials,
)


def _summarize_spd(features: pd.DataFrame) -> dict:
    """Summarize finite chosen-target SPD overall and by trial class."""
    trials = task_trials(features)
    require_columns(trials, ["trial_class", "spd"])
    values = finite_values(trials["spd"])
    classes = {}
    for trial_class, name in CLASS_NAMES.items():
        class_values = finite_values(
            trials.loc[trials["trial_class"] == trial_class, "spd"]
        )
        classes[name] = {
            "n_trials": len(class_values),
            "mean_spd": float(class_values.mean()) if class_values.size else float("nan"),
        }
    return {
        "n_trials": len(values),
        "mean_spd": float(values.mean()) if values.size else float("nan"),
        "classes": classes,
    }


def summarize_behavior(features: pd.DataFrame) -> pd.DataFrame:
    """Assemble the canonical one-row-per-subject behavioral summary.

    ``motor_baseline_ms`` is validated as finite on every row and constant
    within each ``choice_side``, and reported as the mean over
    ``primary_analysis_eligible`` trials (``NaN`` if none). ``n_fast_trials``
    and ``n_slow_trials`` count all started rows in those conditions;
    ``n_fast_dt_trials`` and ``n_slow_dt_trials`` count finite decision times
    among eligible task trials. Accuracy uses eligible trials with finite
    decision time and defined correctness. Negative decision times stay
    included and are counted separately as anticipations.
    """
    validate_trial_features(features)
    if features.empty:
        raise ValueError("trial-feature table must contain at least one trial")
    if features["subject"].isna().any():
        raise ValueError("subject must not be missing")
    condition_values = features["condition"].astype(str).str.lower()
    declared_conditions = {
        "rt",
        *[condition.lower() for condition in TASK_CONDITIONS],
    }
    unknown_conditions = sorted(set(condition_values) - declared_conditions)
    if unknown_conditions:
        raise ValueError(f"unknown behavioral conditions: {unknown_conditions}")

    rows = []
    for subject, subject_features in features.groupby("subject", sort=True):
        subject_features = subject_features.copy()
        condition = subject_features["condition"].astype(str).str.lower()
        started = subject_features["is_started"].astype("boolean")
        rt_trials = subject_features.loc[started & (condition == "rt")]
        fast_trials = subject_features.loc[started & (condition == "fast")]
        slow_trials = subject_features.loc[started & (condition == "slow")]

        baseline = pd.to_numeric(
            subject_features["motor_baseline_ms"], errors="raise"
        ).to_numpy(dtype=float)
        # Motor baseline is per response side and must be finite on every row
        # and constant within each side.
        if not np.isfinite(baseline).all():
            raise ValueError(
                f"subject {subject!r} must have a finite motor baseline on every trial"
            )
        sides = pd.to_numeric(subject_features["choice_side"], errors="coerce")
        for side, side_baselines in pd.Series(baseline).groupby(sides.to_numpy()):
            if side_baselines.nunique() != 1:
                raise ValueError(
                    f"subject {subject!r} has more than one motor baseline for "
                    f"response side {int(side)!r}"
                )
        # Mean over eligible task trials: the effective latency removed from
        # this subject's decision times.
        eligible = subject_features["primary_analysis_eligible"].astype(bool).to_numpy()
        reported_baseline = (
            float(np.mean(baseline[eligible])) if eligible.any() else float("nan")
        )

        speed = compare_fast_slow(subject_features)
        accuracy = compare_correct_error(subject_features)
        fast_accuracy = compare_correct_error(subject_features, condition="Fast")
        slow_accuracy = compare_correct_error(subject_features, condition="Slow")
        classes = analyze_trial_classes(subject_features)
        spd = _summarize_spd(subject_features)
        post_error = analyze_post_error_slowing(subject_features)

        rows.append({
            "subject": subject,
            "motor_baseline_ms": reported_baseline,
            "n_rt_trials": len(rt_trials),
            "n_rt_baseline_trials": len(finite_values(rt_trials["rawRT"])),
            "n_fast_trials": len(fast_trials),
            "n_slow_trials": len(slow_trials),
            "n_never_started_trials": int((~started).sum()),
            "n_fast_dt_trials": speed["n_fast"],
            "n_slow_dt_trials": speed["n_slow"],
            "n_fast_dt_anticipations": speed["n_fast_anticipations"],
            "n_slow_dt_anticipations": speed["n_slow_anticipations"],
            "mean_fast_dt_ms": speed["mean_fast"],
            "mean_slow_dt_ms": speed["mean_slow"],
            "n_correct_trials": accuracy["n_correct"],
            "n_error_trials": accuracy["n_error"],
            "percent_correct": accuracy["percent_correct"],
            "n_fast_correct_trials": fast_accuracy["n_correct"],
            "n_fast_error_trials": fast_accuracy["n_error"],
            "fast_percent_correct": fast_accuracy["percent_correct"],
            "fast_percent_error": 100.0 - fast_accuracy["percent_correct"],
            "n_slow_correct_trials": slow_accuracy["n_correct"],
            "n_slow_error_trials": slow_accuracy["n_error"],
            "slow_percent_correct": slow_accuracy["percent_correct"],
            "slow_percent_error": 100.0 - slow_accuracy["percent_correct"],
            "mean_correct_dt_ms": accuracy["mean_correct"],
            "mean_error_dt_ms": accuracy["mean_error"],
            **{
                f"n_{name}_trials": classes["counts"][name]
                for name in CLASS_NAMES.values()
            },
            **{
                f"mean_{name}_dt_ms": classes["means"][name]
                for name in CLASS_NAMES.values()
            },
            "n_spd": spd["n_trials"],
            "mean_spd": spd["mean_spd"],
            **{
                f"n_{name}_spd": spd["classes"][name]["n_trials"]
                for name in CLASS_NAMES.values()
            },
            **{
                f"mean_{name}_spd": spd["classes"][name]["mean_spd"]
                for name in CLASS_NAMES.values()
            },
            "n_post_correct_trials": post_error["n_post_correct"],
            "n_post_error_trials": post_error["n_post_error"],
            "mean_post_correct_dt_ms": post_error["mean_post_correct"],
            "mean_post_error_dt_ms": post_error["mean_post_error"],
        })
    return pd.DataFrame(rows)
