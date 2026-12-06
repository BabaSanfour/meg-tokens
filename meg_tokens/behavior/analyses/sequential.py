"""Trial-to-trial post-error slowing and choice-history analyses."""

from __future__ import annotations

import numpy as np
import pandas as pd

from meg_tokens.behavior.math.inference import (
    one_sample_statistics,
    paired_subject_statistics,
)
from meg_tokens.behavior.schema import validate_boolean_values
from meg_tokens.behavior.trials import (
    TASK_CONDITIONS,
    require_columns,
)


def _ordered_task_runs(features: pd.DataFrame) -> pd.DataFrame:
    """Attach adjacent previous/next trial values within contiguous task runs.

    Neighbours are linked only when ``run_trial_index`` differs by 1 within
    started Fast/Slow trials of the same subject, condition, and run.
    """
    require_columns(
        features,
        [
            "subject",
            "condition",
            "run",
            "run_trial_index",
            "dt_ms",
            "isCorrect",
            "choice_side",
            "trial_class",
            "is_started",
        ],
    )
    validate_boolean_values(
        features["isCorrect"],
        field="isCorrect",
        optional=True,
    )
    validate_boolean_values(features["is_started"], field="is_started")
    condition = features["condition"].astype(str).str.lower()
    trials = features.loc[
        condition.isin({name.lower() for name in TASK_CONDITIONS})
        & features["is_started"].astype("boolean")
    ].copy()
    trials["condition"] = condition.loc[trials.index]
    trials["is_correct"] = trials["isCorrect"].astype("boolean")
    dt = pd.to_numeric(trials["dt_ms"], errors="coerce")
    trials["dt"] = dt.where(np.isfinite(dt))
    trials["side"] = pd.to_numeric(trials["choice_side"], errors="raise")
    invalid_sides = trials["side"].notna() & ~trials["side"].isin({1, 2})
    if invalid_sides.any():
        raise ValueError("choice_side must contain only 1, 2, or missing values")
    run_trial_index = pd.to_numeric(trials["run_trial_index"], errors="raise")
    if (
        run_trial_index.isna().any()
        or not np.isfinite(run_trial_index).all()
        or (run_trial_index % 1 != 0).any()
    ):
        raise ValueError("run_trial_index must contain finite integers")
    trials["run_trial_index"] = run_trial_index.astype(int)
    adjacency_key = ["subject", "condition", "run", "run_trial_index"]
    if trials.duplicated(adjacency_key).any():
        raise ValueError("run_trial_index must be unique within each task run")
    trials = trials.sort_values(["subject", "condition", "run", "run_trial_index"])

    grouped = trials.groupby(["subject", "condition", "run"], sort=False)
    position = trials["run_trial_index"].astype(float)
    for name, shift in (("previous", 1), ("next", -1)):
        adjacent = grouped.shift(shift)
        gap = position - grouped["run_trial_index"].shift(shift).astype(float)
        contiguous = gap.abs() == 1
        trials[f"{name}_dt"] = adjacent["dt"].where(contiguous)
        trials[f"{name}_is_correct"] = adjacent["is_correct"].where(contiguous)
        trials[f"{name}_side"] = adjacent["side"].where(contiguous)
        trials[f"{name}_trial_class"] = adjacent["trial_class"].where(contiguous)
    return trials


def robust_post_error_slowing(features: pd.DataFrame) -> pd.DataFrame:
    """Compute local-pair and classical post-error slowing by subject.

    ``robust_pes_ms`` is ``DT(error + 1) - DT(error - 1)`` over contiguous
    triplets, decomposed against each subject's selection mean into
    ``pre_error_minus_baseline_ms`` and ``post_error_minus_baseline_ms``.
    ``classical_pes_ms`` is mean post-error minus mean post-correct DT over
    trials whose immediately preceding contiguous trial has a finite DT and
    known correctness.
    """
    trials = _ordered_task_runs(features)
    is_error = trials["is_correct"] == False  # noqa: E712 - keeps NaN out of the mask
    rows = []
    for subject, subject_trials in trials.groupby("subject", sort=True):
        subject_errors = is_error.loc[subject_trials.index]
        for name in ("all", *[item.lower() for item in TASK_CONDITIONS]):
            selection = (
                pd.Series(True, index=subject_trials.index)
                if name == "all"
                else subject_trials["condition"] == name
            )
            errors = subject_trials.loc[selection & subject_errors]
            paired = errors.loc[errors["previous_dt"].notna() & errors["next_dt"].notna()]
            differences = (paired["next_dt"] - paired["previous_dt"]).to_numpy(dtype=float)

            following = subject_trials.loc[selection & subject_trials["previous_dt"].notna()]
            post_error = following.loc[following["previous_is_correct"] == False]  # noqa: E712
            post_correct = following.loc[following["previous_is_correct"] == True]  # noqa: E712
            # The subject's own typical trial in this selection, which is what
            # makes the pre/post split interpretable as two separate effects.
            baseline_dt = subject_trials.loc[selection, "dt"]
            baseline = (
                float(baseline_dt.mean()) if baseline_dt.notna().any() else float("nan")
            )
            rows.append(
                {
                    "subject": subject,
                    "condition": name,
                    "n_error_pairs": int(differences.size),
                    "mean_baseline_dt_ms": baseline,
                    "pre_error_minus_baseline_ms": (
                        float(paired["previous_dt"].mean() - baseline)
                        if len(paired) else float("nan")
                    ),
                    "post_error_minus_baseline_ms": (
                        float(paired["next_dt"].mean() - baseline)
                        if len(paired) else float("nan")
                    ),
                    "robust_pes_ms": (
                        float(np.mean(differences)) if differences.size else float("nan")
                    ),
                    "mean_pre_error_dt_ms": (
                        float(paired["previous_dt"].mean()) if len(paired) else float("nan")
                    ),
                    "mean_post_error_dt_ms": (
                        float(paired["next_dt"].mean()) if len(paired) else float("nan")
                    ),
                    "n_post_error_trials": int(post_error["dt"].notna().sum()),
                    "n_post_correct_trials": int(post_correct["dt"].notna().sum()),
                    "classical_pes_ms": (
                        float(post_error["dt"].mean() - post_correct["dt"].mean())
                        if post_error["dt"].notna().any() and post_correct["dt"].notna().any()
                        else float("nan")
                    ),
                }
            )
    return pd.DataFrame(rows)


def post_error_statistics(subject_table: pd.DataFrame) -> pd.DataFrame:
    """Run group tests on post-error slowing measures and robust/classical agreement."""
    require_columns(
        subject_table,
        ["subject", "condition", "robust_pes_ms", "classical_pes_ms"],
    )
    rows = []
    # The two baseline-relative components are tested on the same footing as
    # the composite: `robust_pes_ms` is their difference, so citing only the
    # composite reports pre-error speeding as if it were post-error slowing.
    measures = (
        "robust_pes_ms",
        "classical_pes_ms",
        "post_error_minus_baseline_ms",
        "pre_error_minus_baseline_ms",
    )
    for measure in (m for m in measures if m in subject_table.columns):
        for condition, group in subject_table.groupby("condition", sort=True):
            rows.append(
                {
                    "analysis": "post_error_slowing",
                    "measure": measure,
                    "condition": condition,
                    "test": "one_sample_vs_zero",
                    **one_sample_statistics(group[measure]),
                }
            )
        wide = subject_table.pivot(index="subject", columns="condition", values=measure)
        if "fast" in wide.columns and "slow" in wide.columns:
            rows.append(
                {
                    "analysis": "post_error_slowing",
                    "measure": measure,
                    "condition": "fast_vs_slow",
                    "test": "paired_t_test",
                    **paired_subject_statistics(wide["fast"], wide["slow"]),
                }
            )

    # Descriptive agreement between robust and classical post-error slowing.
    for condition, group in subject_table.groupby("condition", sort=True):
        robust = pd.to_numeric(group["robust_pes_ms"], errors="coerce")
        classical = pd.to_numeric(group["classical_pes_ms"], errors="coerce")
        complete = robust.notna() & classical.notna()
        robust, classical = robust[complete], classical[complete]
        rows.append(
            {
                "analysis": "post_error_slowing",
                "measure": "robust_vs_classical_agreement",
                "condition": condition,
                "test": "descriptive",
                "n_subjects": int(complete.sum()),
                # A measure that does not vary has no correlation to report.
                "pearson_r": (
                    float(robust.corr(classical))
                    if complete.sum() > 2
                    and robust.nunique() > 1 and classical.nunique() > 1
                    else float("nan")
                ),
                "robust_positive": int((robust > 0).sum()),
                "classical_positive": int((classical > 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def choice_history(features: pd.DataFrame) -> pd.DataFrame:
    """Summarize win-stay, lose-stay/shift, and lag-1 side autocorrelation.

    Uses contiguous started trials with valid current and previous choice sides
    within the same subject, condition, and run. Side autocorrelation encodes
    target 1 as ``+1`` and target 2 as ``-1`` and requires at least three
    linked trials with variation in both vectors.
    """
    trials = _ordered_task_runs(features)
    rows = []
    for subject, subject_trials in trials.groupby("subject", sort=True):
        for name in ("all", *[item.lower() for item in TASK_CONDITIONS]):
            selected = (
                subject_trials
                if name == "all"
                else subject_trials.loc[subject_trials["condition"] == name]
            )
            linked = selected.loc[
                selected["previous_side"].notna() & selected["side"].notna()
            ]
            if linked.empty:
                continue
            repeated = (linked["side"] == linked["previous_side"]).astype(float)
            after_correct = linked["previous_is_correct"] == True  # noqa: E712
            after_error = linked["previous_is_correct"] == False  # noqa: E712
            side_now = np.where(linked["side"].to_numpy(dtype=float) == 1, 1.0, -1.0)
            side_previous = np.where(
                linked["previous_side"].to_numpy(dtype=float) == 1, 1.0, -1.0
            )
            autocorrelation = (
                float(np.corrcoef(side_now, side_previous)[0, 1])
                if side_now.size > 2 and np.std(side_now) > 0 and np.std(side_previous) > 0
                else float("nan")
            )
            row = {
                "subject": subject,
                "condition": name,
                "n_linked_trials": int(len(linked)),
                "win_stay": (
                    float(repeated[after_correct].mean()) if after_correct.any() else float("nan")
                ),
                "lose_stay": (
                    float(repeated[after_error].mean()) if after_error.any() else float("nan")
                ),
                "side_autocorrelation_lag1": autocorrelation,
            }
            row["lose_shift"] = (
                1.0 - row["lose_stay"] if np.isfinite(row["lose_stay"]) else float("nan")
            )
            rows.append(row)
    return pd.DataFrame(rows)


def choice_history_statistics(subject_table: pd.DataFrame) -> pd.DataFrame:
    """Run group tests on win-stay vs. lose-stay and lag-1 side autocorrelation.

    For each available condition, returns a paired ``win_stay`` versus
    ``lose_stay`` test and a one-sample test of ``side_autocorrelation_lag1``
    against zero.
    """
    require_columns(
        subject_table,
        [
            "condition",
            "win_stay",
            "lose_stay",
            "side_autocorrelation_lag1",
        ],
    )
    rows = []
    for condition, group in subject_table.groupby("condition", sort=True):
        rows.append(
            {
                "analysis": "choice_history",
                "measure": "win_stay_vs_lose_stay",
                "condition": condition,
                "test": "paired_t_test",
                "label_a": "win_stay",
                "label_b": "lose_stay",
                **paired_subject_statistics(
                    group["win_stay"],
                    group["lose_stay"],
                ),
            }
        )
        rows.append(
            {
                "analysis": "choice_history",
                "measure": "side_autocorrelation_lag1",
                "condition": condition,
                "test": "one_sample_vs_zero",
                **one_sample_statistics(group["side_autocorrelation_lag1"]),
            }
        )
    return pd.DataFrame(rows)
