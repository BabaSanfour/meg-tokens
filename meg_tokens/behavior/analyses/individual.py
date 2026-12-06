"""Individual-differences profile and pairwise subject correlations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from scipy import stats

from meg_tokens.behavior.trials import (
    CLASS_NAMES,
    require_columns,
)


DEFAULT_PROFILE_MEASURES: Final[tuple[str, ...]] = (
    "mean_dt_ms",
    "percent_correct",
    "sat_adjustment_ms",
    "criterion_slope_log_odds_per_second",
    "criterion_slope_sum_log_lr_per_second",
    "accuracy_log_odds_per_unit",
    "lapse_rate",
)


def individual_profile(
    subject_summary: pd.DataFrame,
    *,
    criterion_scale: pd.DataFrame | None = None,
    evidence: pd.DataFrame | None = None,
    evidence_predictor: str = "sp_design_early",
    lapses: pd.DataFrame | None = None,
    neural_metrics: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble one individual-differences row per subject.

    ``mean_dt_ms`` is the equally weighted mean of Fast and Slow mean decision
    times and ``sat_adjustment_ms`` is Slow minus Fast. Optional inputs are
    left-joined on ``subject``. Both pooled criterion slopes
    (``spd_log_odds`` and ``chosen_sum_log_lr_first_order_at_decision``) are
    read from ``criterion_scale``.
    """
    require_columns(subject_summary, ["subject", "mean_fast_dt_ms", "mean_slow_dt_ms"])
    if subject_summary["subject"].duplicated().any():
        raise ValueError("subject_summary must contain one row per subject")
    profile = subject_summary[
        [
            column
            for column in (
                "subject",
                "percent_correct",
                "mean_fast_dt_ms",
                "mean_slow_dt_ms",
                "fast_percent_error",
                "slow_percent_error",
                "motor_baseline_ms",
                *[f"mean_{name}_dt_ms" for name in CLASS_NAMES.values()],
                *[f"mean_{name}_spd" for name in CLASS_NAMES.values()],
            )
            if column in subject_summary.columns
        ]
    ].copy()
    profile["mean_dt_ms"] = profile[["mean_fast_dt_ms", "mean_slow_dt_ms"]].mean(axis=1)
    profile["sat_adjustment_ms"] = profile["mean_slow_dt_ms"] - profile["mean_fast_dt_ms"]

    if criterion_scale is not None and len(criterion_scale):
        profile = _merge_condition_value(
            profile,
            _one_response(criterion_scale, "spd_log_odds"),
            "slope",
            "criterion_slope_log_odds_per_second",
        )
        profile = _merge_condition_value(
            profile,
            _one_response(
                criterion_scale,
                "chosen_sum_log_lr_first_order_at_decision",
            ),
            "slope",
            "criterion_slope_sum_log_lr_per_second",
        )
    if evidence is not None and len(evidence):
        require_columns(evidence, ["predictor"])
        selected = evidence.loc[evidence["predictor"] == evidence_predictor]
        profile = _merge_condition_value(
            profile, selected, "accuracy_log_odds_per_unit", "accuracy_log_odds_per_unit"
        )
        profile = _merge_condition_value(
            profile, selected, "dt_slope_ms_per_unit", "dt_slope_ms_per_unit"
        )
    if lapses is not None and len(lapses):
        profile = _merge_condition_value(profile, lapses, "lapse_rate", "lapse_rate")
    if neural_metrics is not None and len(neural_metrics):
        require_columns(neural_metrics, ["subject"])
        if neural_metrics["subject"].duplicated().any():
            raise ValueError("neural_metrics must contain one row per subject")
        profile = profile.merge(neural_metrics, on="subject", how="left")
    return profile


def _one_response(table: pd.DataFrame, response: str) -> pd.DataFrame:
    """Select rows matching one exact ``response`` scale."""
    require_columns(table, ["response"])
    return table.loc[table["response"] == response]


def _merge_condition_value(
    profile: pd.DataFrame,
    table: pd.DataFrame,
    source_column: str,
    target_column: str,
    *,
    condition: str = "all",
) -> pd.DataFrame:
    """Left-join one condition-specific column into ``profile`` by subject."""
    require_columns(profile, ["subject"])
    require_columns(table, ["subject", "condition", source_column])
    selected = table.loc[table["condition"] == condition, ["subject", source_column]]
    if selected["subject"].duplicated().any():
        raise ValueError(
            f"multiple {condition!r} rows per subject for {source_column!r}"
        )
    selected = selected.rename(columns={source_column: target_column})
    return profile.merge(selected, on="subject", how="left")


def individual_correlations(
    profile: pd.DataFrame,
    *,
    measures: Sequence[str] = DEFAULT_PROFILE_MEASURES,
) -> pd.DataFrame:
    """Compute pairwise Pearson and Spearman correlations across subjects."""
    available = [measure for measure in measures if measure in profile.columns]
    rows = []
    for index, first in enumerate(available):
        for second in available[index + 1 :]:
            pair = profile[[first, second]].apply(pd.to_numeric, errors="coerce").dropna()
            n_subjects = int(len(pair))
            if n_subjects < 3:
                continue
            values_a = pair[first].to_numpy(dtype=float)
            values_b = pair[second].to_numpy(dtype=float)
            if np.std(values_a) == 0 or np.std(values_b) == 0:
                continue
            pearson = stats.pearsonr(values_a, values_b)
            spearman = stats.spearmanr(values_a, values_b)
            rows.append(
                {
                    "analysis": "individual_differences",
                    "measure_a": first,
                    "measure_b": second,
                    "n_subjects": n_subjects,
                    "pearson_r": float(pearson.statistic),
                    "pearson_p": float(pearson.pvalue),
                    "spearman_rho": float(spearman.statistic),
                    "spearman_p": float(spearman.pvalue),
                    "df": float(n_subjects - 2),
                }
            )
    return pd.DataFrame(rows)
