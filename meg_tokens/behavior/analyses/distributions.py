"""Distributional analyses of decision time and success probability."""

from __future__ import annotations

from itertools import combinations
from typing import Final, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from meg_tokens.behavior.math.inference import (
    confidence_interval,
    one_sample_statistics,
    paired_subject_statistics,
)
from meg_tokens.behavior.trials import (
    classified_trials,
    finite_values,
    task_trials,
)
from meg_tokens.core.constants import (
    CLASS_NAMES,
    CONDITION_KEYS,
    TASK_CONDITION_KEYS,
    TASK_CONDITIONS,
    TRIAL_CLASSES,
)


DEFAULT_QUANTILES: Final[tuple[float, ...]] = (0.1, 0.25, 0.5, 0.75, 0.9)
DEFAULT_SPD_THRESHOLDS: Final[tuple[float, ...]] = tuple(
    round(value, 2) for value in np.arange(0.0, 1.0001, 0.05)
)

# Minimum finite trials required to report skewness and excess kurtosis.
MIN_TRIALS_FOR_SHAPE: Final[int] = 20


def distribution_summary(
    values: Sequence[float],
    *,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> dict[str, float]:
    """Summarize finite observations with moments, quantiles, and shape stats."""
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    summary: dict[str, float] = {
        "n_trials": int(array.size),
        "mean": float(np.mean(array)) if array.size else float("nan"),
        "sd": float(np.std(array, ddof=1)) if array.size > 1 else float("nan"),
        "min": float(np.min(array)) if array.size else float("nan"),
        "max": float(np.max(array)) if array.size else float("nan"),
    }
    for quantile in quantiles:
        summary[f"q{int(round(quantile * 100)):02d}"] = (
            float(np.quantile(array, quantile)) if array.size else float("nan")
        )
    has_shape = array.size >= MIN_TRIALS_FOR_SHAPE
    summary["skewness"] = float(stats.skew(array, bias=False)) if has_shape else float("nan")
    summary["kurtosis"] = float(stats.kurtosis(array, bias=False)) if has_shape else float("nan")
    return summary


def decision_time_distributions(
    features: pd.DataFrame,
    *,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
) -> pd.DataFrame:
    """Compute subject-level decision-time distributions by task stratum.

    Strata are overall, each task condition, each trial class, and each
    condition-by-class cell.
    """
    trials = task_trials(features)
    rows = []
    for subject, subject_trials in trials.groupby("subject", sort=True):
        condition = subject_trials["condition"]
        strata: list[tuple[str, str, pd.Series]] = [
            ("overall", "all_task_trials", pd.Series(True, index=subject_trials.index))
        ]
        for name in TASK_CONDITIONS:
            strata.append(("condition", CONDITION_KEYS[name], condition == name))
        for code, name in CLASS_NAMES.items():
            strata.append(("class", name, subject_trials["trial_class"] == code))
        for name in TASK_CONDITIONS:
            key = CONDITION_KEYS[name]
            for code, class_name in CLASS_NAMES.items():
                strata.append(
                    (
                        "condition_class",
                        f"{key}_{class_name}",
                        (condition == name) & (subject_trials["trial_class"] == code),
                    )
                )
        for stratum_type, stratum, selection in strata:
            values = finite_values(subject_trials.loc[selection, "dt_ms"])
            rows.append(
                {
                    "subject": subject,
                    "stratum_type": stratum_type,
                    "stratum": stratum,
                    **distribution_summary(values, quantiles=quantiles),
                }
            )
    return pd.DataFrame(rows)


def decision_time_distribution_statistics(
    subject_distributions: pd.DataFrame,
    *,
    metrics: Sequence[str] = ("q10", "q50", "q90", "skewness"),
) -> pd.DataFrame:
    """Run paired subject contrasts on decision-time distribution metrics."""
    available = [metric for metric in metrics if metric in subject_distributions.columns]
    if not available:
        return pd.DataFrame()
    wide = subject_distributions.pivot(index="subject", columns="stratum", values=available)
    contrasts = [
        *(("class", first, second) for first, second in combinations(TRIAL_CLASSES, 2)),
        ("condition", *TASK_CONDITION_KEYS),
    ]
    rows = []
    for stratum_type, first, second in contrasts:
        for metric in available:
            if (metric, first) not in wide.columns or (metric, second) not in wide.columns:
                continue
            pair = wide[[(metric, first), (metric, second)]].copy()
            pair.columns = ["a", "b"]
            rows.append(
                {
                    "analysis": "decision_time_distribution",
                    "metric": metric,
                    "stratum_type": stratum_type,
                    "contrast": f"{first}_vs_{second}",
                    "label_a": first,
                    "label_b": second,
                    **paired_subject_statistics(pair["a"], pair["b"]),
                }
            )
    return pd.DataFrame(rows)


def spd_cumulative_distributions(
    features: pd.DataFrame,
    *,
    thresholds: Sequence[float] = DEFAULT_SPD_THRESHOLDS,
) -> pd.DataFrame:
    """Compute empirical cumulative SPD curves by declared trial class."""
    trials = classified_trials(features)
    rows = []
    column = "spd"
    for code, class_name in CLASS_NAMES.items():
        selected = trials.loc[trials["trial_class"] == code]
        pooled = finite_values(selected[column])
        per_subject = {
            subject: finite_values(group[column])
            for subject, group in selected.groupby("subject", sort=True)
        }
        for threshold in thresholds:
            proportions = [
                float(np.mean(values <= threshold))
                for values in per_subject.values()
                if values.size
            ]
            array = np.asarray(proportions, dtype=float)
            rows.append(
                {
                    "analysis": "spd_cumulative_distribution",
                    "trial_class": code,
                    "trial_class_name": class_name,
                    "threshold": float(threshold),
                    "n_trials": int(pooled.size),
                    "n_subjects": int(array.size),
                    "pooled_proportion": (
                        float(np.mean(pooled <= threshold)) if pooled.size else float("nan")
                    ),
                    "mean_subject_proportion": (
                        float(np.mean(array)) if array.size else float("nan")
                    ),
                    "sem_subject_proportion": (
                        float(np.std(array, ddof=1) / np.sqrt(array.size))
                        if array.size > 1
                        else float("nan")
                    ),
                }
            )
    return pd.DataFrame(rows)


GEOMETRY_CONTRASTS: Final[tuple[tuple[str, str, str], ...]] = (
    ("condition", *TASK_CONDITION_KEYS),
    *(("class", first, second) for first, second in combinations(TRIAL_CLASSES, 2)),
)


def decision_time_geometry(
    features: pd.DataFrame,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    min_trials: int = MIN_TRIALS_FOR_SHAPE,
) -> pd.DataFrame:
    """Compare paired decision-time distributions per subject for delay vs. stretch.

    Differences are ``a - b`` and ratios are ``b / a`` across
    :data:`GEOMETRY_CONTRASTS`. ``stretch_factor`` is the least-squares slope of
    side ``b``'s quantiles on side ``a``'s through the origin.
    """
    trials = task_trials(features)
    probabilities = tuple(float(value) for value in quantiles)
    labels = [f"q{int(round(value * 100)):02d}" for value in probabilities]

    rows = []
    for subject, subject_trials in trials.groupby("subject", sort=True):
        condition = subject_trials["condition"]
        class_name = subject_trials["trial_class_name"]
        samples: dict[tuple[str, str], np.ndarray] = {
            ("condition", CONDITION_KEYS[name]): finite_values(
                subject_trials.loc[condition == name, "dt_ms"]
            )
            for name in TASK_CONDITIONS
        }
        for label in TRIAL_CLASSES:
            samples[("class", label)] = finite_values(
                subject_trials.loc[class_name == label, "dt_ms"]
            )
        for stratum_type, label_a, label_b in GEOMETRY_CONTRASTS:
            values_a = samples.get((stratum_type, label_a), np.array([]))
            values_b = samples.get((stratum_type, label_b), np.array([]))
            row = {
                "subject": subject,
                "stratum_type": stratum_type,
                "contrast": f"{label_a}_vs_{label_b}",
                "label_a": label_a,
                "label_b": label_b,
                "n_a": int(values_a.size),
                "n_b": int(values_b.size),
            }
            if values_a.size < min_trials or values_b.size < min_trials:
                rows.append(row)
                continue

            quantiles_a = np.quantile(values_a, probabilities)
            quantiles_b = np.quantile(values_b, probabilities)
            for label, first, second in zip(labels, quantiles_a, quantiles_b):
                row[f"delta_{label}_ms"] = float(first - second)
                row[f"log_ratio_{label}"] = (
                    float(np.log(second / first)) if first > 0 and second > 0 else np.nan
                )

            mean_a, mean_b = float(values_a.mean()), float(values_b.mean())
            sd_a = float(values_a.std(ddof=1))
            sd_b = float(values_b.std(ddof=1))
            factor = mean_b / mean_a if mean_a > 0 else np.nan
            row.update(
                {
                    "mean_a_ms": mean_a,
                    "mean_b_ms": mean_b,
                    "sd_a_ms": sd_a,
                    "sd_b_ms": sd_b,
                    "cv_a": sd_a / mean_a if mean_a > 0 else np.nan,
                    "cv_b": sd_b / mean_b if mean_b > 0 else np.nan,
                    # A delay shifts the mean and leaves the spread alone.
                    "sd_b_delay_predicted_ms": sd_a,
                    "cv_b_delay_predicted": sd_a / mean_b if mean_b > 0 else np.nan,
                    # A stretch scales both, so the CV is unchanged.
                    "sd_b_stretch_predicted_ms": sd_a * factor,
                    "cv_b_stretch_predicted": sd_a / mean_a if mean_a > 0 else np.nan,
                    "mean_factor": factor,
                    "stretch_factor": (
                        float(np.dot(quantiles_a, quantiles_b) / np.dot(quantiles_a, quantiles_a))
                        if np.dot(quantiles_a, quantiles_a) > 0
                        else np.nan
                    ),
                    "ks_p_raw": float(stats.ks_2samp(values_a, values_b).pvalue),
                }
            )
            median_a, median_b = float(np.median(values_a)), float(np.median(values_b))
            row["ks_p_median_subtracted"] = float(
                stats.ks_2samp(values_a - median_a, values_b - median_b).pvalue
            )
            row["ks_p_median_divided"] = (
                float(stats.ks_2samp(values_a / median_a, values_b / median_b).pvalue)
                if median_a > 0 and median_b > 0
                else np.nan
            )
            rows.append(row)
    return pd.DataFrame(rows)


def decision_time_geometry_statistics(
    geometry: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Group tests contrasting fixed delay, proportional stretch, and shape change."""
    rows: list[dict] = []
    if geometry.empty:
        return pd.DataFrame(rows)

    for (stratum_type, contrast), group in geometry.groupby(
        ["stratum_type", "contrast"], sort=True
    ):
        common = {
            "analysis": "decision_time_geometry",
            "stratum_type": stratum_type,
            "contrast": contrast,
        }

        def _add(term: str, values, *, coverage: float = 0.95, null: float = 0.0):
            statistics = one_sample_statistics(np.asarray(values, dtype=float) - null)
            low, high = confidence_interval(
                statistics["mean"], statistics["sem"], statistics["df"], coverage=coverage
            )
            rows.append(
                {
                    **common,
                    "term": term,
                    "test": "one_sample_vs_zero" if not null else "one_sample_vs_null",
                    "estimate": statistics["mean"] + null,
                    "ci_low": low + null,
                    "ci_high": high + null,
                    "coverage": coverage,
                    **{key: statistics[key] for key in ("n_subjects", "t", "p", "df", "cohens_dz")},
                }
            )

        # A delay predicts a constant difference across the ladder; a stretch
        # predicts a constant ratio. Each row is evidence *against* one model.
        if {"delta_q90_ms", "delta_q10_ms"}.issubset(group.columns):
            _add("fixed_delay_q90_minus_q10_ms", group["delta_q90_ms"] - group["delta_q10_ms"])
        if {"log_ratio_q90", "log_ratio_q10"}.issubset(group.columns):
            _add(
                "proportional_stretch_log_ratio_q90_minus_q10",
                group["log_ratio_q90"] - group["log_ratio_q10"],
            )

        for measure in ("sd", "cv"):
            observed = f"{measure}_b_ms" if measure == "sd" else "cv_b"
            for model in ("delay", "stretch"):
                predicted = (
                    f"sd_b_{model}_predicted_ms" if measure == "sd" else f"cv_b_{model}_predicted"
                )
                if {observed, predicted}.issubset(group.columns):
                    _add(
                        f"{measure}_observed_minus_{model}_predicted",
                        group[observed] - group[predicted],
                    )

        if "stretch_factor" in group.columns:
            _add("stretch_factor", group["stretch_factor"], null=1.0)

        for column, label in (
            ("ks_p_raw", "raw"),
            ("ks_p_median_subtracted", "median_subtracted"),
            ("ks_p_median_divided", "median_divided"),
        ):
            if column not in group.columns:
                continue
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            if not len(values):
                continue
            rows.append(
                {
                    **common,
                    "term": "ks_subjects_differing",
                    "test": "count",
                    "normalization": label,
                    "n_subjects": int(len(values)),
                    "estimate": float((values < alpha).sum()),
                    "n_expected_by_chance": float(alpha * len(values)),
                    "alpha": alpha,
                }
            )
    return pd.DataFrame(rows)
