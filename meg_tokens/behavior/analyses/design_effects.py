"""Design, session, and lapse analyses."""

from __future__ import annotations

from typing import Callable, Final

import numpy as np
import pandas as pd
from scipy import stats

from meg_tokens.behavior.math.inference import (
    confidence_interval,
    one_sample_statistics,
    paired_subject_statistics,
    repeated_measures_anova,
)
from meg_tokens.behavior.schema import validate_boolean_values
from meg_tokens.behavior.trials import (
    CHANCE_ACCURACY,
    CLASS_NAMES,
    classified_trials,
    LAPSE_OUTCOMES,
    OUTCOME_LABELS,
    TASK_CONDITIONS,
    finite_values,
    lapse_trials,
    require_columns,
    subject_condition_groups,
    task_trials,
)


# Side 1 is the right target (0 deg), side 2 the left.
SIDE_NAMES: Final[dict[int, str]] = {1: "right", 2: "left"}

# Scaled MAD cutoff for flagging extreme decision times (reported, not dropped).
DEFAULT_MAD_THRESHOLD: Final[float] = 5.0


def condition_class_cells(features: pd.DataFrame) -> pd.DataFrame:
    """Summarize decision time and accuracy for every condition-by-class cell."""
    trials = classified_trials(features)
    require_columns(trials, ["condition", "trial_class", "dt_ms", "isCorrect"])
    validate_boolean_values(
        trials["isCorrect"],
        field="isCorrect",
        optional=True,
    )
    condition = trials["condition"].astype(str).str.lower()
    correct = trials["isCorrect"].astype("boolean")
    rows = []
    for subject, subject_trials in trials.groupby("subject", sort=True):
        subject_condition = condition.loc[subject_trials.index]
        subject_correct = correct.loc[subject_trials.index]
        for name in TASK_CONDITIONS:
            for code, class_name in CLASS_NAMES.items():
                selection = (subject_condition == name.lower()) & (
                    subject_trials["trial_class"] == code
                )
                cell = subject_trials.loc[selection]
                accuracy_values = subject_correct.loc[selection].dropna()
                dt_values = finite_values(cell["dt_ms"])
                rows.append(
                    {
                        "subject": subject,
                        "condition": name.lower(),
                        "trial_class": code,
                        "trial_class_name": class_name,
                        "n_trials": int(len(cell)),
                        "mean_dt_ms": (
                            float(np.mean(dt_values)) if dt_values.size else float("nan")
                        ),
                        "accuracy": (
                            float(accuracy_values.astype(float).mean())
                            if len(accuracy_values)
                            else float("nan")
                        ),
                    }
                )
    return pd.DataFrame(rows)


def condition_class_statistics(cells: pd.DataFrame) -> pd.DataFrame:
    """Run within-subject condition-by-class ANOVAs on DT, log DT, and accuracy.

    Reports uncorrected ``F`` and ``p`` alongside Greenhouse--Geisser
    ``gg_epsilon`` and ``p_gg`` from ``repeated_measures_anova``.
    """
    factor_names = {
        "factor1": "condition",
        "factor2": "trial_class",
        "factor1xfactor2": "condition_x_trial_class",
    }
    rows = []
    for measure in ("mean_dt_ms", "log_mean_dt_ms", "accuracy"):
        source = "mean_dt_ms" if measure == "log_mean_dt_ms" else measure
        wide = cells.pivot_table(
            index="subject",
            columns=["condition", "trial_class"],
            values=source,
            sort=True,
        )
        if measure == "log_mean_dt_ms":
            wide = np.log(wide.where(wide > 0))
        ordered = [
            (name.lower(), code)
            for name in TASK_CONDITIONS
            for code in CLASS_NAMES
        ]
        missing = [column for column in ordered if column not in wide.columns]
        if missing:
            continue
        matrix = wide[ordered].to_numpy(dtype=float)
        for effect in repeated_measures_anova(matrix, (len(TASK_CONDITIONS), len(CLASS_NAMES))):
            rows.append(
                {
                    "analysis": "condition_by_class",
                    "measure": measure,
                    "effect": factor_names[effect["effect"]],
                    "n_subjects": effect["n_subjects"],
                    "df_effect": effect["df_effect"],
                    "df_error": effect["df_error"],
                    "F": effect["F"],
                    "p": effect["p"],
                    "partial_eta_squared": effect["partial_eta_squared"],
                    "gg_epsilon": effect["gg_epsilon"],
                    "p_gg": effect["p_gg"],
                }
            )
    return pd.DataFrame(rows)


def choice_side_summary(features: pd.DataFrame) -> pd.DataFrame:
    """Summarize response-side and correct-side balance within each subject."""
    trials = task_trials(features)
    require_columns(trials, ["choice_side", "correct_side", "dt_ms", "isCorrect"])
    validate_boolean_values(
        trials["isCorrect"],
        field="isCorrect",
        optional=True,
    )
    correct = trials["isCorrect"].astype("boolean")
    rows = []
    for subject, name, selected in subject_condition_groups(trials, skip_empty=True):
        sides = pd.to_numeric(selected["choice_side"], errors="coerce")
        correct_sides = pd.to_numeric(selected["correct_side"], errors="coerce")
        row = {
            "subject": subject,
            "condition": name,
            "n_trials": int(len(selected)),
        }
        for side, side_name in SIDE_NAMES.items():
            side_selection = sides == side
            side_trials = selected.loc[side_selection]
            dt_values = finite_values(side_trials["dt_ms"])
            accuracy_values = correct.loc[side_trials.index].dropna().astype(float)
            row[f"proportion_{side_name}_choices"] = float(side_selection.mean())
            row[f"proportion_{side_name}_correct_side"] = float(
                (correct_sides == side).mean()
            )
            row[f"mean_{side_name}_dt_ms"] = (
                float(np.mean(dt_values)) if dt_values.size else float("nan")
            )
            row[f"accuracy_{side_name}"] = (
                float(accuracy_values.mean()) if len(accuracy_values) else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def choice_side_statistics(summary: pd.DataFrame) -> pd.DataFrame:
    """Run subject-paired left-minus-right tests for choice proportion, DT, and accuracy."""
    rows = []
    for condition, group in summary.groupby("condition", sort=True):
        rows.append(
            {
                "analysis": "choice_side",
                "measure": "choice_proportion",
                "condition": condition,
                "test": "paired_t_test",
                "label_a": "left",
                "label_b": "right",
                **paired_subject_statistics(
                    group["proportion_left_choices"],
                    group["proportion_right_choices"],
                ),
            }
        )
        for measure, column_a, column_b in (
            ("decision_time", "mean_left_dt_ms", "mean_right_dt_ms"),
            ("accuracy", "accuracy_left", "accuracy_right"),
        ):
            rows.append(
                {
                    "analysis": "choice_side",
                    "measure": measure,
                    "condition": condition,
                    "test": "paired_t_test",
                    "label_a": "left",
                    "label_b": "right",
                    **paired_subject_statistics(
                        group[column_a],
                        group[column_b],
                    ),
                }
            )
    return pd.DataFrame(rows)


def _session_block_order(trials: pd.DataFrame) -> pd.Series:
    """Rank each subject's task blocks chronologically using ``initial_time_ms``."""
    keys = trials[["subject", "condition", "run"]]
    first_index = (
        trials.assign(_key=list(map(tuple, keys.to_numpy())))
        .groupby("_key")["initial_time_ms"]
        .min()
    )
    ranks = {}
    for subject in trials["subject"].unique():
        subject_keys = [key for key in first_index.index if key[0] == subject]
        for position, key in enumerate(
            sorted(subject_keys, key=lambda item: first_index[item]), start=1
        ):
            ranks[key] = position
    return pd.Series(
        [ranks[key] for key in map(tuple, keys.to_numpy())],
        index=trials.index,
        dtype=float,
    )


def _contrast_row(
    values: pd.Series,
    *,
    term: str,
    measure: str,
    trial_class_name: str,
    test: str,
    coverage: float = 0.95,
    report: Callable[[float], float] = float,
) -> dict:
    """Run one-sample test and interval, mapping estimate and bounds via ``report``."""
    statistics = one_sample_statistics(values)
    low, high = confidence_interval(
        statistics["mean"], statistics["sem"], statistics["df"], coverage=coverage
    )
    return {
        "analysis": "condition_class_contrasts",
        "term": term,
        "measure": measure,
        "trial_class_name": trial_class_name,
        "test": test,
        "n_subjects": statistics["n_subjects"],
        "estimate": report(statistics["mean"]),
        "ci_low": report(low),
        "ci_high": report(high),
        "coverage": coverage,
        "t": statistics["t"],
        "p": statistics["p"],
        "df": statistics["df"],
        "cohens_dz": statistics["cohens_dz"],
    }


def condition_class_contrasts(cells: pd.DataFrame) -> pd.DataFrame:
    """Compute planned per-class stretch, additive, and accuracy contrasts.

    Reports per-class Slow/Fast geometric stretch factors and additive ms
    differences, the easy-minus-misleading additive interaction (90% CI),
    Slow-minus-Fast accuracy per class, pooled pairwise class accuracy
    differences, and pooled per-class accuracy against chance (0.5).
    """
    require_columns(
        cells, ["subject", "condition", "trial_class_name", "mean_dt_ms", "accuracy"]
    )
    rows: list[dict] = []
    dt_wide = cells.pivot_table(
        index="subject", columns=["condition", "trial_class_name"], values="mean_dt_ms"
    )
    additive: dict[str, pd.Series] = {}
    for class_name in CLASS_NAMES.values():
        if ("slow", class_name) not in dt_wide or ("fast", class_name) not in dt_wide:
            continue
        slow = dt_wide[("slow", class_name)]
        fast = dt_wide[("fast", class_name)]

        ratio = (slow / fast).replace([np.inf, -np.inf], np.nan)
        log_ratio = np.log(ratio.loc[ratio > 0].dropna())
        rows.append(
            _contrast_row(
                log_ratio,
                term="stretch_factor",
                measure="mean_dt_ms",
                trial_class_name=class_name,
                test="one_sample_log_ratio",
                report=lambda value: float(np.exp(value)),
            )
        )

        difference = (slow - fast).dropna()
        additive[class_name] = difference
        rows.append(
            _contrast_row(
                difference,
                term="additive_difference_ms",
                measure="mean_dt_ms",
                trial_class_name=class_name,
                test="one_sample_vs_zero",
            )
        )

    if "easy" in additive and "misleading" in additive:
        # The additive interaction the millisecond-scale ANOVA tests, reduced
        # to the single contrast that carries it: the two classes furthest
        # apart in accuracy. Bounding this is the positive form of the claim
        # that condition scales rather than shifts.
        rows.append(
            _contrast_row(
                (additive["easy"] - additive["misleading"]).dropna(),
                term="additive_interaction_ms",
                measure="mean_dt_ms",
                trial_class_name="easy_vs_misleading",
                test="one_sample_vs_zero",
                coverage=0.90,
            )
        )

    condition_accuracy = cells.pivot_table(
        index="subject", columns=["condition", "trial_class_name"], values="accuracy"
    )
    for class_name in CLASS_NAMES.values():
        if ("slow", class_name) not in condition_accuracy or ("fast", class_name) not in condition_accuracy:
            continue
        rows.append(
            _contrast_row(
                (condition_accuracy[("slow", class_name)] - condition_accuracy[("fast", class_name)]).dropna(),
                term="accuracy_slow_minus_fast",
                measure="accuracy",
                trial_class_name=class_name,
                test="one_sample_vs_zero",
            )
        )

    accuracy_wide = cells.pivot_table(
        index="subject", columns="trial_class_name", values="accuracy"
    )
    for first, second in (("easy", "ambiguous"), ("easy", "misleading"), ("ambiguous", "misleading")):
        if first not in accuracy_wide or second not in accuracy_wide:
            continue
        rows.append(
            _contrast_row(
                (accuracy_wide[first] - accuracy_wide[second]).dropna(),
                term="accuracy_class_difference",
                measure="accuracy",
                trial_class_name=f"{first}_vs_{second}",
                test="one_sample_vs_zero",
            )
        )
    for class_name in CLASS_NAMES.values():
        if class_name not in accuracy_wide:
            continue
        values = accuracy_wide[class_name].dropna()
        rows.append(
            _contrast_row(
                values - CHANCE_ACCURACY,
                term="accuracy_vs_chance",
                measure="accuracy",
                trial_class_name=class_name,
                test="one_sample_vs_chance",
                report=lambda value: value + CHANCE_ACCURACY,
            )
        )
    return pd.DataFrame(rows)


DECILE_COUNT: Final[int] = 10


def within_block_decile_profile(features: pd.DataFrame) -> pd.DataFrame:
    """Profile observed and class-adjusted decision time across within-block deciles.

    Deciles are cut within each chronological block on ``run_trial_index``.
    Class adjustment removes each subject's per-class mean (including
    unclassified trials) and adds back the subject's grand mean.
    """
    trials = task_trials(features)
    require_columns(
        trials,
        ["dt_ms", "run_trial_index", "initial_time_ms", "condition", "run",
         "trial_class_name"],
    )
    trials = trials.assign(block_position=_session_block_order(trials))
    trials["dt_ms"] = pd.to_numeric(trials["dt_ms"], errors="coerce")
    trials = trials.loc[np.isfinite(trials["dt_ms"])].copy()
    trials["decile"] = trials.groupby(["subject", "block_position"])[
        "run_trial_index"
    ].transform(
        lambda values: pd.qcut(
            values.rank(method="first"), DECILE_COUNT, labels=False, duplicates="drop"
        )
    )
    trials = trials.loc[trials["decile"].notna()]
    trials["decile"] = trials["decile"].astype(int) + 1
    trials["class_name"] = trials["trial_class_name"].astype(str)
    trials["dt_class_adjusted_ms"] = (
        trials["dt_ms"]
        - trials.groupby(["subject", "class_name"])["dt_ms"].transform("mean")
        + trials.groupby("subject")["dt_ms"].transform("mean")
    )

    rows = []
    for subject, name, selected in subject_condition_groups(trials, skip_empty=True):
        for decile, cell in selected.groupby("decile", sort=True):
            classes = cell["class_name"]
            rows.append(
                {
                    "subject": subject,
                    "condition": name,
                    "decile": int(decile),
                    "n_trials": int(len(cell)),
                    "dt_ms": float(cell["dt_ms"].mean()),
                    "dt_class_adjusted_ms": float(cell["dt_class_adjusted_ms"].mean()),
                    **{
                        f"proportion_{class_name}": float(
                            (classes == class_name).mean()
                        )
                        for class_name in CLASS_NAMES.values()
                    },
                }
            )
    return pd.DataFrame(rows)


def condition_order_effects(features: pd.DataFrame) -> pd.DataFrame:
    """Summarize each subject's first chronological condition and Slow - Fast DT."""
    trials = task_trials(features)
    require_columns(trials, ["dt_ms", "condition", "initial_time_ms"])
    trials = trials.assign(block_position=_session_block_order(trials))
    condition = trials["condition"].astype(str).str.lower()
    rows = []
    for subject, subject_trials in trials.groupby("subject", sort=True):
        subject_condition = condition.loc[subject_trials.index]
        first_block = subject_trials.loc[
            subject_trials["block_position"] == subject_trials["block_position"].min()
        ]
        first_condition = str(first_block["condition"].iloc[0]).lower()
        means = {
            name: float(np.mean(finite_values(subject_trials.loc[subject_condition == name, "dt_ms"])))
            if (subject_condition == name).any()
            else float("nan")
            for name in (item.lower() for item in TASK_CONDITIONS)
        }
        rows.append(
            {
                "subject": subject,
                "first_condition": first_condition,
                "mean_fast_dt_ms": means.get("fast", float("nan")),
                "mean_slow_dt_ms": means.get("slow", float("nan")),
                "slow_minus_fast_dt_ms": means.get("slow", float("nan"))
                - means.get("fast", float("nan")),
            }
        )
    return pd.DataFrame(rows)


def condition_order_statistics(order_table: pd.DataFrame) -> pd.DataFrame:
    """Compare Fast-first and Slow-first groups with Welch and within-group tests.

    Returns Welch independent-samples tests for ``slow_minus_fast_dt_ms``,
    ``mean_fast_dt_ms``, and ``mean_slow_dt_ms``, plus a 90% Welch bound and
    within-group one-sample tests against zero for ``slow_minus_fast_dt_ms``.
    """
    rows = []
    for measure in ("slow_minus_fast_dt_ms", "mean_fast_dt_ms", "mean_slow_dt_ms"):
        groups = {
            str(name): pd.to_numeric(group[measure], errors="coerce").dropna().to_numpy()
            for name, group in order_table.groupby("first_condition", sort=True)
        }
        if len(groups) != 2:
            continue
        (label_a, values_a), (label_b, values_b) = sorted(groups.items())
        if len(values_a) < 2 or len(values_b) < 2:
            continue
        result = stats.ttest_ind(values_a, values_b, equal_var=False)
        rows.append(
            {
                "analysis": "condition_order",
                "measure": measure,
                "test": "welch_t_test",
                "label_a": f"first_{label_a}",
                "label_b": f"first_{label_b}",
                "n_a": int(values_a.size),
                "n_b": int(values_b.size),
                "mean_a": float(np.mean(values_a)),
                "mean_b": float(np.mean(values_b)),
                "mean_difference": float(np.mean(values_a) - np.mean(values_b)),
                "t": float(result.statistic),
                "p": float(result.pvalue),
                "df": float(getattr(result, "df", np.nan)),
            }
        )
        if measure != "slow_minus_fast_dt_ms":
            continue

        difference = float(np.mean(values_a) - np.mean(values_b))
        # Welch standard error from the samples themselves. Reconstructing it
        # from the t statistic fails exactly when the two groups match, which
        # is the case a bound is most wanted for.
        standard_error = float(
            np.sqrt(
                np.var(values_a, ddof=1) / values_a.size
                + np.var(values_b, ddof=1) / values_b.size
            )
        )
        low, high = confidence_interval(
            difference, standard_error, float(getattr(result, "df", np.nan)),
            coverage=0.90,
        )
        rows.append(
            {
                "analysis": "condition_order",
                "measure": measure,
                "test": "welch_bound",
                "label_a": f"first_{label_a}",
                "label_b": f"first_{label_b}",
                "n_a": int(values_a.size),
                "n_b": int(values_b.size),
                "mean_difference": difference,
                "ci_low": low,
                "ci_high": high,
                "coverage": 0.90,
                "df": float(getattr(result, "df", np.nan)),
            }
        )
        for label, values in ((label_a, values_a), (label_b, values_b)):
            statistics = one_sample_statistics(values)
            low, high = confidence_interval(
                statistics["mean"], statistics["sem"], statistics["df"], coverage=0.95
            )
            rows.append(
                {
                    "analysis": "condition_order",
                    "measure": measure,
                    "test": "one_sample_vs_zero",
                    "label_a": f"first_{label}",
                    "n_a": int(values.size),
                    "ci_low": low,
                    "ci_high": high,
                    "coverage": 0.95,
                    # How many subjects show the effect at all, which a mean
                    # and an interval do not convey on their own.
                    "n_positive": int(np.sum(values > 0)),
                    **statistics,
                }
            )
    return pd.DataFrame(rows)


def lapse_summary(features: pd.DataFrame) -> pd.DataFrame:
    """Summarize no-choice lapses among started task trials per subject and condition."""
    require_columns(features, ["nOutcome", "condition", "is_started", "has_choice"])
    lapses = lapse_trials(features)
    started = features.loc[
        features["condition"].astype(str).str.lower().isin(
            {name.lower() for name in TASK_CONDITIONS}
        )
        & features["is_started"].astype(bool)
    ]
    rows = []
    for subject, subject_started in started.groupby("subject", sort=True):
        subject_lapses = lapses.loc[lapses["subject"] == subject]
        condition = subject_started["condition"].astype(str).str.lower()
        for name in ("all", *[item.lower() for item in TASK_CONDITIONS]):
            selection = (
                pd.Series(True, index=subject_started.index)
                if name == "all"
                else condition == name
            )
            n_started = int(selection.sum())
            if not n_started:
                continue
            in_condition = (
                subject_lapses
                if name == "all"
                else subject_lapses.loc[
                    subject_lapses["condition"].astype(str).str.lower() == name
                ]
            )
            outcomes = pd.to_numeric(in_condition["nOutcome"], errors="coerce")
            row = {
                "subject": subject,
                "condition": name,
                "n_started_trials": n_started,
                "n_lapse_trials": int(len(in_condition)),
                "lapse_rate": float(len(in_condition)) / n_started,
            }
            for code in LAPSE_OUTCOMES:
                row[f"n_outcome_{code}_{OUTCOME_LABELS[code]}"] = int((outcomes == code).sum())
            row["n_lapse_other_outcomes"] = int(
                (~outcomes.isin(LAPSE_OUTCOMES)).sum()
            )
            rows.append(row)
    return pd.DataFrame(rows)


def extreme_decision_times(
    features: pd.DataFrame,
    *,
    mad_threshold: float = DEFAULT_MAD_THRESHOLD,
) -> pd.DataFrame:
    """Count extreme decision times per subject using a scaled-MAD cutoff.

    Scaled MAD is ``1.4826 * median(|DT - median(DT)|)``. When it is zero, no
    trial is flagged. Observations are counted only and never removed.
    """
    trials = task_trials(features)
    require_columns(trials, ["dt_ms"])
    counts = []
    for subject, subject_trials in trials.groupby("subject", sort=True):
        dt = pd.to_numeric(subject_trials["dt_ms"], errors="coerce")
        values = dt.dropna().to_numpy(dtype=float)
        if not values.size:
            continue
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median))) * 1.4826
        robust_z = (
            (values - median) / mad if mad > 0 else np.zeros_like(values)
        )
        is_extreme = np.abs(robust_z) > mad_threshold
        counts.append(
            {
                "subject": subject,
                "n_dt_trials": int(values.size),
                "median_dt_ms": median,
                "mad_dt_ms": mad,
                "n_extreme_dt": int(is_extreme.sum()),
                "n_extreme_slow": int((robust_z > mad_threshold).sum()),
                "n_extreme_fast": int((robust_z < -mad_threshold).sum()),
                "n_negative_dt": int((values < 0).sum()),
                "max_dt_ms": float(values.max()),
                "min_dt_ms": float(values.min()),
            }
        )
    return pd.DataFrame(counts)
