"""Continuous and time-resolved evidence analyses."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from itertools import combinations
from typing import Final

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    HessianInversionWarning,
    PerfectSeparationError,
    PerfectSeparationWarning,
)

from meg_tokens.behavior.math.evidence import FIRST_ORDER_TOKEN_LOG_LR
from meg_tokens.behavior.math.inference import (
    confidence_interval,
    departure_from_linearity,
    equivalence_bound,
    one_sample_statistics,
    paired_subject_statistics,
    repeated_measures_anova,
)
from meg_tokens.behavior.math.regression import firth_logistic
from meg_tokens.behavior.schema import (
    parse_token_directions,
    validate_boolean_values,
)
from meg_tokens.behavior.trials import (
    subject_condition_groups,
    task_trials,
)
from meg_tokens.core.constants import TASK_CONDITION_KEYS, TRIAL_CLASSES


DEFAULT_KERNEL_JUMPS: Final[int] = 8
DEFAULT_ACCURACY_BINS: Final[int] = 5

UNCLASSIFIED_CLASS: Final[str] = "unclassified"
POOLED_STRATUM: Final[str] = "all"
ACCURACY_STRATA: Final[tuple[str, ...]] = (
    POOLED_STRATUM,
    *TRIAL_CLASSES,
    UNCLASSIFIED_CLASS,
)
SPARSE_CELL_MIN_TRIALS: Final[int] = 5

EARLY_EVIDENCE_PREDICTOR: Final[str] = "sp_design_early"
DEFAULT_EVIDENCE_PREDICTORS: Final[dict[str, float]] = {
    "sp_design_early": 0.5,
    "sum_log_lr_design_early": 0.0,
}
FIRST_ORDER_CRITERION_RESPONSE: Final[str] = "chosen_sum_log_lr_first_order_at_decision"

INVALID_LOGIT_WARNINGS: Final[tuple[type[Warning], ...]] = (
    ConvergenceWarning,
    HessianInversionWarning,
    PerfectSeparationWarning,
)


def _distinct_levels(values, decimals: int = 12) -> int:
    """Count distinct finite values after rounding to ignore floating-point noise."""
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    return int(len(np.unique(np.round(array, decimals))))


def _one_sample_summary(values, *, null: float = 0.0, coverage: float = 0.95) -> dict:
    """Mean, t-interval on the measured scale, and one-sample test against ``null``."""
    statistics = one_sample_statistics(np.asarray(values, dtype=float) - null)
    low, high = confidence_interval(
        statistics["mean"], statistics["sem"], statistics["df"], coverage=coverage
    )
    return {
        "estimate": statistics["mean"] + null,
        "ci_low": low + null,
        "ci_high": high + null,
        "coverage": coverage,
        **{k: statistics[k] for k in ("n_subjects", "t", "p", "df", "cohens_dz")},
    }


def _decision_columns(trials: pd.DataFrame, **extra) -> pd.DataFrame:
    """Attach numeric ``_dt``, nullable-float ``_correct``, ``_class``, and extras."""
    validate_boolean_values(trials["isCorrect"], field="isCorrect", optional=True)
    return trials.assign(
        _dt=pd.to_numeric(trials["dt_ms"], errors="coerce"),
        _correct=trials["isCorrect"].astype("boolean").astype(float),
        _class=trials["trial_class_name"].astype(str),
        **extra,
    )


def reverse_correlation(
    features: pd.DataFrame,
    *,
    n_jumps: int = DEFAULT_KERNEL_JUMPS,
) -> pd.DataFrame:
    """Estimate Firth-logistic psychophysical kernels and signed token means.

    Each jump enters as ``+1`` (target 1), ``-1`` (target 2), or ``0`` if it
    occurred after commitment. ``mean_signed_direction`` averages visible token
    directions relative to the chosen target.
    """
    if n_jumps < 1:
        raise ValueError("n_jumps must be at least 1")
    trials = task_trials(features)
    jumps = [f"jump{index:02d}" for index in range(1, n_jumps + 1)]
    rows = []
    for subject, condition, selected in subject_condition_groups(trials):
        if selected.empty:
            continue
        predictors = np.zeros((len(selected), n_jumps), dtype=float)
        toward_choice = np.full((len(selected), n_jumps), np.nan)
        choices = np.zeros(len(selected), dtype=float)
        trial_rows = selected[
            ["token_directions", "decision_token_index", "choice_side"]
        ].itertuples(index=False, name=None)
        for row_index, (
            token_directions,
            decision_token_index,
            choice_side,
        ) in enumerate(trial_rows):
            directions = parse_token_directions(token_directions)
            seen_value = pd.to_numeric(decision_token_index, errors="raise")
            if pd.isna(seen_value):
                raise ValueError("decision_token_index must not be missing")
            seen = int(seen_value)
            choice = int(choice_side)
            if choice not in (1, 2):
                raise ValueError("choice_side must be 1 or 2")
            choices[row_index] = 1.0 if choice == 1 else 0.0
            for jump_index in range(min(n_jumps, len(directions), seen)):
                signed = 1.0 if directions[jump_index] == 1 else -1.0
                predictors[row_index, jump_index] = signed
                toward_choice[row_index, jump_index] = (
                    1.0 if directions[jump_index] == choice else -1.0
                )
        design = np.column_stack([np.ones(len(selected)), predictors])
        fit = None
        if (
            len(choices) > design.shape[1]
            and len(np.unique(choices)) == 2
            and np.linalg.matrix_rank(design) == design.shape[1]
        ):
            candidate = firth_logistic(design, choices)
            if candidate["converged"]:
                fit = candidate
        weights = dict(zip(["intercept", *jumps], fit["params"])) if fit is not None else {}
        for jump_index, jump in enumerate(jumps):
            column = toward_choice[:, jump_index]
            observed = column[np.isfinite(column)]
            rows.append(
                {
                    "subject": subject,
                    "condition": condition,
                    "jump": jump_index + 1,
                    "n_trials": int(len(selected)),
                    "n_trials_token_seen": int(observed.size),
                    "logistic_weight": weights.get(jump, float("nan")),
                    "mean_signed_direction": (
                        float(np.mean(observed)) if observed.size else float("nan")
                    ),
                    "converged": fit is not None,
                }
            )
    return pd.DataFrame(rows)


def reverse_correlation_statistics(kernels: pd.DataFrame) -> pd.DataFrame:
    """Run group tests on psychophysical kernels at each jump.

    Returns one-sample tests against zero, an ``all_jumps_vs_zero`` summary
    against the Bonferroni threshold ``0.05 / n_jumps``, and paired
    Fast-minus-Slow contrasts for ``logistic_weight`` and
    ``mean_signed_direction``.
    """
    rows = []
    n_jumps = int(kernels["jump"].nunique())
    threshold = 0.05 / n_jumps if n_jumps else float("nan")
    for metric in ("logistic_weight", "mean_signed_direction"):
        for (condition, jump), group in kernels.groupby(["condition", "jump"], sort=True):
            rows.append(
                {
                    "analysis": "reverse_correlation",
                    "metric": metric,
                    "condition": condition,
                    "jump": int(jump),
                    "test": "one_sample_vs_zero",
                    "n_jumps_tested": n_jumps,
                    "p_threshold": threshold,
                    **one_sample_statistics(group[metric]),
                }
            )
        for condition, group in kernels.groupby("condition", sort=True):
            per_jump = [
                one_sample_statistics(cell[metric])["p"]
                for _, cell in group.groupby("jump", sort=True)
            ]
            finite = [value for value in per_jump if np.isfinite(value)]
            rows.append(
                {
                    "analysis": "reverse_correlation",
                    "metric": metric,
                    "condition": condition,
                    "test": "all_jumps_vs_zero",
                    "n_jumps_tested": len(per_jump),
                    "p_threshold": threshold,
                    "n_jumps_significant": sum(value < threshold for value in finite),
                    "p": max(finite) if finite else float("nan"),
                }
            )
        for jump, group in kernels.groupby("jump", sort=True):
            wide = group.pivot(index="subject", columns="condition", values=metric)
            if "fast" not in wide.columns or "slow" not in wide.columns:
                continue
            differences = (wide["fast"] - wide["slow"]).dropna()
            paired = paired_subject_statistics(wide["fast"], wide["slow"])
            rows.append(
                {
                    "analysis": "reverse_correlation",
                    "metric": metric,
                    "condition": "fast_vs_slow",
                    "jump": int(jump),
                    "test": "paired_t_test",
                    "n_jumps_tested": n_jumps,
                    "p_threshold": threshold,
                    **paired,
                    **_one_sample_summary(differences),
                }
            )
    return pd.DataFrame(rows)


def conditional_accuracy_functions(
    features: pd.DataFrame,
    *,
    n_bins: int = DEFAULT_ACCURACY_BINS,
) -> pd.DataFrame:
    """Compute within-subject accuracy across decision-time quantile bins by class.

    Bins are cut per subject and condition on all eligible trials; pooled rows
    also report class-adjusted accuracy (per-subject class mean removed and
    subject grand mean restored).
    """
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    trials = task_trials(features)
    trials = _decision_columns(trials)
    trials = trials.loc[trials["_dt"].notna() & trials["_correct"].notna()].copy()
    # Computed once per subject across all trials, not per condition subset.
    trials["_adjusted"] = (
        trials["_correct"]
        - trials.groupby(["subject", "_class"])["_correct"].transform("mean")
        + trials.groupby("subject")["_correct"].transform("mean")
    )

    rows = []
    for subject, condition, selected in subject_condition_groups(trials):
        if selected.empty:
            continue
        try:
            bins = pd.qcut(selected["_dt"], n_bins, labels=False, duplicates="drop")
        except ValueError:  # fewer distinct values than requested bins
            continue
        for bin_index in sorted(set(bins.dropna().astype(int))):
            cell = selected.loc[bins == bin_index]
            for stratum in ACCURACY_STRATA:
                stratum_cell = (
                    cell if stratum == POOLED_STRATUM else cell.loc[cell["_class"] == stratum]
                )
                if stratum_cell.empty:
                    continue
                rows.append(
                    {
                        "subject": subject,
                        "condition": condition,
                        "dt_bin": int(bin_index) + 1,
                        "trial_class_name": stratum,
                        "n_trials": int(len(stratum_cell)),
                        "proportion_of_bin": float(len(stratum_cell) / len(cell)),
                        "mean_dt_ms": float(stratum_cell["_dt"].mean()),
                        "accuracy": float(stratum_cell["_correct"].mean()),
                        "accuracy_class_adjusted": (
                            float(stratum_cell["_adjusted"].mean())
                            if stratum == POOLED_STRATUM
                            else float("nan")
                        ),
                    }
                )
    return pd.DataFrame(rows)


def continuous_evidence_effects(
    features: pd.DataFrame,
    *,
    predictors: Mapping[str, float] = DEFAULT_EVIDENCE_PREDICTORS,
) -> pd.DataFrame:
    """Regress DT on early evidence strength and correctness on signed evidence."""
    trials = task_trials(features)
    rows = []
    for subject, condition, selected in subject_condition_groups(trials):
        if selected.empty:
            continue
        for predictor, centre in predictors.items():
            signed = pd.to_numeric(selected[predictor], errors="coerce").to_numpy(dtype=float)
            signed = signed - centre
            strength = np.abs(signed)
            dt = pd.to_numeric(selected["dt_ms"], errors="coerce").to_numpy(dtype=float)
            dt_valid = np.isfinite(strength) & np.isfinite(dt)
            dt_design = np.column_stack(
                [
                    np.ones(dt_valid.sum()),
                    strength[dt_valid],
                ]
            )
            dt_values = dt[dt_valid]
            dt_fit = (
                sm.OLS(dt_values, dt_design).fit()
                if len(dt_values) > dt_design.shape[1]
                and np.linalg.matrix_rank(dt_design) == dt_design.shape[1]
                else None
            )
            validate_boolean_values(
                selected["isCorrect"],
                field="isCorrect",
                optional=True,
            )
            correct = selected["isCorrect"].astype("boolean")
            accuracy_valid = correct.notna().to_numpy() & np.isfinite(signed)
            accuracy_design = np.column_stack(
                [
                    np.ones(accuracy_valid.sum()),
                    signed[accuracy_valid],
                ]
            )
            accuracy_values = correct[accuracy_valid].astype(float).to_numpy()
            accuracy_fit = None
            if (
                len(accuracy_values) > accuracy_design.shape[1]
                and len(np.unique(accuracy_values)) == 2
                and np.linalg.matrix_rank(accuracy_design) == accuracy_design.shape[1]
            ):
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        candidate = sm.Logit(
                            accuracy_values,
                            accuracy_design,
                        ).fit(disp=False)
                    invalid = any(
                        isinstance(item.message, INVALID_LOGIT_WARNINGS) for item in caught
                    )
                    if not invalid and candidate.mle_retvals.get("converged", False):
                        accuracy_fit = candidate
                except (np.linalg.LinAlgError, PerfectSeparationError):
                    pass
            rows.append(
                {
                    "subject": subject,
                    "condition": condition,
                    "predictor": predictor,
                    "n_strength_levels": _distinct_levels(strength),
                    "n_signed_levels": _distinct_levels(signed),
                    "n_dt_trials": len(dt_values),
                    "dt_intercept_ms": (
                        float(dt_fit.params[0]) if dt_fit is not None else float("nan")
                    ),
                    "dt_slope_ms_per_unit": (
                        float(dt_fit.params[1]) if dt_fit is not None else float("nan")
                    ),
                    "n_accuracy_trials": len(accuracy_values),
                    "accuracy_log_odds_per_unit": (
                        float(accuracy_fit.params[1]) if accuracy_fit is not None else float("nan")
                    ),
                    "converged": bool(dt_fit is not None and accuracy_fit is not None),
                }
            )
    return pd.DataFrame(rows)


def early_evidence_profile(features: pd.DataFrame) -> pd.DataFrame:
    """Summarize decision time and accuracy by early-evidence level and class."""
    trials = task_trials(features)
    trials = _decision_columns(
        trials,
        _level=pd.to_numeric(trials[EARLY_EVIDENCE_PREDICTOR], errors="coerce"),
        _log_odds=pd.to_numeric(trials["sum_log_lr_design_early"], errors="coerce"),
    )
    trials = trials.loc[
        trials["_dt"].notna() & trials["_correct"].notna() & trials["_level"].notna()
    ]

    rows = []
    for subject, condition, selected in subject_condition_groups(trials):
        if selected.empty:
            continue
        for level, cell in selected.groupby("_level", sort=True):
            for stratum in ACCURACY_STRATA:
                part = cell if stratum == POOLED_STRATUM else cell.loc[cell["_class"] == stratum]
                if part.empty:
                    continue
                rows.append(
                    {
                        "subject": subject,
                        "condition": condition,
                        "sp_design_early": float(level),
                        "sum_log_lr_design_early": float(part["_log_odds"].iloc[0]),
                        "trial_class_name": stratum,
                        "n_trials": int(len(part)),
                        "mean_dt_ms": float(part["_dt"].mean()),
                        "accuracy": float(part["_correct"].mean()),
                    }
                )
    return pd.DataFrame(rows)


_EARLY_EVIDENCE_MEASURES: Final[tuple[str, ...]] = ("mean_dt_ms", "accuracy")


def continuous_evidence_statistics(
    subject_fits: pd.DataFrame,
    profile: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Group tests on early-evidence slopes and level-by-class profiles.

    Tests fitted slopes against zero and Fast vs. Slow, and when ``profile`` is
    supplied adds level summaries, between-class contrasts and omnibus ANOVAs
    (including Greenhouse--Geisser ``gg_epsilon`` and ``p_gg``) at each level,
    and high-vs-low level contrasts within each class (cells with at least
    :data:`SPARSE_CELL_MIN_TRIALS` trials).
    """
    rows: list[dict] = []
    terms = {
        "dt_slope_ms_per_unit": "n_strength_levels",
        "accuracy_log_odds_per_unit": "n_signed_levels",
    }

    def level_count(group: pd.DataFrame, column: str) -> float:
        return float(group[column].max()) if column in group else float("nan")

    for (predictor, condition), group in subject_fits.groupby(
        ["predictor", "condition"], sort=True
    ):
        for term, level_column in terms.items():
            rows.append(
                {
                    "analysis": "continuous_evidence",
                    "predictor": predictor,
                    "term": term,
                    "condition": condition,
                    "test": "one_sample_vs_zero",
                    "n_predictor_levels": level_count(group, level_column),
                    **one_sample_statistics(group[term]),
                }
            )
    for predictor, group in subject_fits.groupby("predictor", sort=True):
        for term, level_column in terms.items():
            wide = group.pivot(index="subject", columns="condition", values=term)
            if "fast" not in wide.columns or "slow" not in wide.columns:
                continue
            rows.append(
                {
                    "analysis": "continuous_evidence",
                    "predictor": predictor,
                    "term": term,
                    "condition": "fast_vs_slow",
                    "test": "paired_t_test",
                    "n_predictor_levels": level_count(group, level_column),
                    **paired_subject_statistics(wide["fast"], wide["slow"]),
                }
            )

    if profile is None or profile.empty:
        return pd.DataFrame(rows)

    pooled = profile.loc[profile["condition"] == POOLED_STRATUM]
    levels = sorted(pooled["sp_design_early"].unique())
    testable = pooled.loc[pooled["n_trials"] >= SPARSE_CELL_MIN_TRIALS]

    for (level, stratum), group in pooled.groupby(
        ["sp_design_early", "trial_class_name"], sort=True
    ):
        for measure in _EARLY_EVIDENCE_MEASURES:
            rows.append(
                {
                    "analysis": "continuous_evidence",
                    "term": f"level_{measure}",
                    "measure": measure,
                    "condition": POOLED_STRATUM,
                    "sp_design_early": float(level),
                    "trial_class_name": stratum,
                    "test": "descriptive",
                    "mean_n_trials": float(group["n_trials"].mean()),
                    "estimate": float(group[measure].mean()),
                    "n_subjects": int(group[measure].notna().sum()),
                }
            )

    for level in levels:
        present = sorted(
            testable.loc[
                (testable["sp_design_early"] == level)
                & (testable["trial_class_name"] != POOLED_STRATUM),
                "trial_class_name",
            ].unique()
        )
        if len(present) < 2:
            continue
        for measure in _EARLY_EVIDENCE_MEASURES:
            subset = testable.loc[
                (testable["sp_design_early"] == level)
                & (testable["trial_class_name"].isin(present))
            ]
            wide = subset.pivot_table(index="subject", columns="trial_class_name", values=measure)
            wide = wide.reindex(columns=[s for s in present if s in wide.columns])
            wide = wide.dropna(axis=0, how="any")
            names = list(wide.columns)
            matrix = wide.to_numpy(dtype=float)
            if matrix.shape[0] < 2 or matrix.shape[1] < 2:
                continue
            for first, second in combinations(range(len(names)), 2):
                rows.append(
                    {
                        "analysis": "continuous_evidence",
                        "term": "class_contrast_at_level",
                        "measure": measure,
                        "condition": POOLED_STRATUM,
                        "sp_design_early": float(level),
                        "trial_class_name": f"{names[first]}_vs_{names[second]}",
                        "test": "paired_t_test",
                        **paired_subject_statistics(matrix[:, first], matrix[:, second]),
                    }
                )
            if matrix.shape[1] >= 3:
                effect = repeated_measures_anova(matrix, (matrix.shape[1],))[0]
                rows.append(
                    {
                        "analysis": "continuous_evidence",
                        "term": "class_omnibus_at_level",
                        "measure": measure,
                        "condition": POOLED_STRATUM,
                        "sp_design_early": float(level),
                        "trial_class_name": "+".join(names),
                        "test": "repeated_measures_anova",
                        "n_subjects": effect["n_subjects"],
                        "df_effect": effect["df_effect"],
                        "df_error": effect["df_error"],
                        "F": effect["F"],
                        "p": effect["p"],
                        "partial_eta_squared": effect["partial_eta_squared"],
                        "gg_epsilon": effect["gg_epsilon"],
                        "p_gg": effect["p_gg"],
                        "estimate": float(matrix.mean(axis=0).max() - matrix.mean(axis=0).min()),
                    }
                )

    for stratum, group in testable.groupby("trial_class_name", sort=True):
        stratum_levels = sorted(group["sp_design_early"].unique())
        if len(stratum_levels) < 2:
            continue
        low, high = stratum_levels[0], stratum_levels[-1]
        for measure in _EARLY_EVIDENCE_MEASURES:
            wide = group.pivot_table(index="subject", columns="sp_design_early", values=measure)
            if not {low, high}.issubset(wide.columns):
                continue
            paired = wide[[high, low]].dropna()
            if len(paired) < 2:
                continue
            rows.append(
                {
                    "analysis": "continuous_evidence",
                    "term": "evidence_contrast_within_class",
                    "measure": measure,
                    "condition": POOLED_STRATUM,
                    "trial_class_name": stratum,
                    "sp_design_early": float(high),
                    "sp_design_early_reference": float(low),
                    "test": "paired_t_test",
                    **paired_subject_statistics(paired[high], paired[low]),
                }
            )
    return pd.DataFrame(rows)


CRITERION_SCALES: Final[dict[str, str]] = {
    "first_order": FIRST_ORDER_CRITERION_RESPONSE,
    "exact_log_odds": "spd_log_odds",
}
CRITERION_TIME_BIN_S: Final[float] = 0.2
# Minimum subject coverage per bin for display vs. listwise nonlinearity tests.
DISPLAY_BIN_SUBJECT_FRACTION: Final[float] = 0.5
TEST_BIN_SUBJECT_FRACTION: Final[float] = 0.9


def _matched_criterion_trials(features: pd.DataFrame) -> pd.DataFrame:
    """Eligible post-first-token aligned trials with chosen-target first-order SumLogLR."""
    trials = task_trials(features)
    validate_boolean_values(trials["isCorrect"], field="isCorrect", optional=True)
    validate_boolean_values(
        trials["design_time_alignment_valid"],
        field="design_time_alignment_valid",
    )
    lead = pd.to_numeric(trials["token_lead_at_decision"], errors="coerce")
    correct = trials["isCorrect"].astype("boolean")
    sign = pd.Series(np.nan, index=trials.index, dtype=float)
    sign.loc[correct == True] = 1.0  # noqa: E712 - nullable Boolean comparison
    sign.loc[correct == False] = -1.0  # noqa: E712
    trials[FIRST_ORDER_CRITERION_RESPONSE] = lead * sign * FIRST_ORDER_TOKEN_LOG_LR
    post_first_token = (
        pd.to_numeric(trials["decision_token_index"], errors="coerce").gt(0).fillna(False)
    )
    aligned = trials["design_time_alignment_valid"].astype(bool)
    return trials.loc[post_first_token & aligned]


def criterion_scale_comparison(features: pd.DataFrame) -> pd.DataFrame:
    """Fit decision-time criterion slopes on first-order SumLogLR and exact log odds.

    Both scales are fitted by trial-level OLS against decision time in seconds
    on the same post-first-token eligible trials per subject and condition.
    """
    trials = _matched_criterion_trials(features)
    rows = []
    for scale, response in CRITERION_SCALES.items():
        for subject, condition, selected in subject_condition_groups(trials):
            x = pd.to_numeric(selected["dt_ms"], errors="coerce").to_numpy(dtype=float) / 1000.0
            y = pd.to_numeric(selected[response], errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(x) & np.isfinite(y)
            x = x[finite]
            y = y[finite]
            design = np.column_stack([np.ones_like(x), x])
            converged = len(y) > design.shape[1] and (
                np.linalg.matrix_rank(design) == design.shape[1]
            )
            fit = sm.OLS(y, design).fit() if converged else None
            rows.append(
                {
                    "subject": subject,
                    "condition": condition,
                    "predictor": "dt_ms",
                    "response": response,
                    "n_trials": len(y),
                    "intercept": (float(fit.params[0]) if fit is not None else float("nan")),
                    "slope": float(fit.params[1]) if fit is not None else float("nan"),
                    "slope_se": float(fit.bse[1]) if fit is not None else float("nan"),
                    "converged": fit is not None,
                    "scale": scale,
                }
            )
    return pd.DataFrame(rows)


def criterion_time_profile(features: pd.DataFrame) -> pd.DataFrame:
    """Bin the criterion by decision time in ``CRITERION_TIME_BIN_S`` steps on both scales."""
    trials = _matched_criterion_trials(features)
    seconds = pd.to_numeric(trials["dt_ms"], errors="coerce") / 1000.0
    trials = trials.assign(
        _bin=(np.floor(seconds / CRITERION_TIME_BIN_S) + 0.5) * CRITERION_TIME_BIN_S
    )
    rows = []
    for scale, response in CRITERION_SCALES.items():
        values = pd.to_numeric(trials[response], errors="coerce")
        frame = trials.assign(_value=values).dropna(subset=["_value", "_bin"])
        grouped = frame.groupby(["subject", "_bin"], sort=True)["_value"]
        for (subject, centre), series in grouped:
            rows.append(
                {
                    "subject": subject,
                    "scale": scale,
                    "time_bin_center_s": float(centre),
                    "n_trials": int(series.size),
                    "criterion": float(series.mean()),
                }
            )
    return pd.DataFrame(rows)


def criterion_scale_comparison_statistics(
    fits: pd.DataFrame,
    profile: pd.DataFrame,
) -> pd.DataFrame:
    """Group tests for per-scale criterion slopes, nonlinearity, and scale contrasts."""
    rows: list[dict] = []
    for scale in CRITERION_SCALES:
        scale_fits = fits.loc[fits["scale"] == scale]
        pooled = scale_fits.loc[scale_fits["condition"] == "all", "slope"]
        rows.append(
            {
                "analysis": "criterion_scale",
                "scale": scale,
                "term": "slope",
                "condition": "all",
                "test": "one_sample_vs_zero",
                **_one_sample_summary(pooled),
            }
        )

        wide = scale_fits.pivot_table(index="subject", columns="condition", values="slope")
        if set(TASK_CONDITION_KEYS).issubset(wide.columns):
            differences = (wide["fast"] - wide["slow"]).dropna()
            rows.append(
                {
                    "analysis": "criterion_scale",
                    "scale": scale,
                    "term": "fast_minus_slow",
                    "condition": "fast_vs_slow",
                    "test": "one_sample_vs_zero",
                    **_one_sample_summary(differences, coverage=0.90),
                    **equivalence_bound(differences),
                }
            )

        subset = profile.loc[profile["scale"] == scale]
        wide = subset.pivot_table(index="subject", columns="time_bin_center_s", values="criterion")
        threshold = int(np.ceil(TEST_BIN_SUBJECT_FRACTION * wide.shape[0]))
        complete = wide.loc[:, wide.notna().sum() >= threshold]
        complete = complete.dropna(axis=0, how="any")
        if complete.shape[0] >= 2 and complete.shape[1] >= 3:
            centres = complete.columns.to_numpy(dtype=float)
            matrix = complete.to_numpy(dtype=float)
            bend = departure_from_linearity(matrix, centres)
            rows.append(
                {
                    "analysis": "criterion_scale",
                    "scale": scale,
                    "term": "nonlinearity_omnibus",
                    "condition": "all",
                    "test": "hotelling_t2",
                    "n_bins": complete.shape[1],
                    **bend["omnibus"],
                }
            )
            rows.append(
                {
                    "analysis": "criterion_scale",
                    "scale": scale,
                    "term": "curvature_per_s_squared",
                    "condition": "all",
                    "test": "one_sample_vs_zero",
                    "n_bins": complete.shape[1],
                    **bend["curvature"],
                }
            )

    wide = fits.loc[fits["condition"] == "all"].pivot_table(
        index="subject", columns="scale", values="slope"
    )
    if set(CRITERION_SCALES).issubset(wide.columns):
        first, exact = wide["first_order"], wide["exact_log_odds"]
        paired = paired_subject_statistics(first, exact)
        rows.append(
            {
                "analysis": "criterion_scale",
                "scale": "first_order_vs_exact_log_odds",
                "term": "slope_difference",
                "condition": "all",
                "test": "paired_t_test",
                "estimate": paired["mean_difference"],
                **paired,
            }
        )
        both = pd.concat([first, exact], axis=1).dropna()
        if len(both) >= 3:
            r, p = stats.pearsonr(both["first_order"], both["exact_log_odds"])
            rows.append(
                {
                    "analysis": "criterion_scale",
                    "scale": "first_order_vs_exact_log_odds",
                    "term": "slope_correlation",
                    "condition": "all",
                    "test": "pearson",
                    "n_subjects": int(len(both)),
                    "estimate": float(r),
                    "p": float(p),
                }
            )
    return pd.DataFrame(rows)
