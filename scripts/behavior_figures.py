"""Behavioural figures (Figure 1, Figures S1-S2) and cohort summary table (Table S1).

    Figure 1   task, behaviour and the commitment rule (behavior_figure1)
    Figure S1  behaviour: condition order, response side, time on task,
               decision-time percentiles, accuracy over decision time
    Figure S2  models against the data: held-out urgency contrast, residuals,
               evidence at commitment, criterion slopes, kernel, robustness,
               model and parameter recovery
    Table S1   cohort, one row per participant (SuppTable1_cohort.tsv/.md)

Usage::

    python scripts/behavior_figures.py <data_root> <predictive_dir> <out_dir>

``data_root`` holds ``derivatives/sub-group/beh`` (the group derivatives).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal, Mapping, Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.transforms import offset_copy

from meg_tokens.behavior.analyses.design_effects import session_block_order
from meg_tokens.behavior.analyses.evidence import DISPLAY_BIN_SUBJECT_FRACTION
from meg_tokens.behavior.math.inference import confidence_interval
from meg_tokens.core.constants import (
    BEHAVIOR_ANALYSIS_CONDITIONS,
    TASK_CONDITION_KEYS,
    URGENCY_MODEL,
)
from meg_tokens.io import DerivativeLayout
from meg_tokens.reports import style
from behavior_figure1 import (
    CLASS,
    CLASS_NAME,
    COND,
    COND_NAME,
    HELDOUT_SCORE,
    INK,
    LABEL_PT,
    LIGHT,
    LOGODDS_SUFFIX,
    MARK_PT,
    MODEL_ORDER,
    NATURE_MAX_HEIGHT_IN,
    NATURE_WIDTH_IN,
    PREDICTED,
    RULE_COLOR,
    RULE_NAME,
    RULES,
    VARIANT_NAME,
    BehaviorTableSet,
    build_figure1,
    legend_row,
    letter,
    mean_ci_half_width,
    model_name,
    paper_style,
    save,
    significance_marker,
)

URGENCY_SCALE = "urgency_scale"

_REFIT_LABELS = {
    "solver_20ms": "Solver 20 ms",
    "nondecision_below_zero": "Delay to −0.3 s",
    "expanded_bounds": "Limits doubled",
}

_PARAMETER_NAMES = {
    "drift_scale": "Drift scale",
    "leak_gain": "Evidence gain",
    "bound": "Threshold height",
    "collapse_rate": "Collapse rate",
    "urgency_scale": "Urgency scale s",
    "urgency_onset_s": "Urgency onset t0",
    "additive_scale": "Additive urgency scale",
    "filter_tau_s": "Filter time constant",
    "nondecision_s": "Non-decision time",
    "start_fraction": "Starting-point spread",
    "nondecision_spread_s": "Non-decision spread",
}


# --- Shared panel & contrast helpers --------------------------------------------


def within_subject_error(
    values: np.ndarray, *, kind: Literal["sem", "ci95"] = "ci95"
) -> np.ndarray:
    """Cousineau (1994) / Morey (2008) within-subject SEM or 95% CI half-width.

    Display only; never used to derive a reported inferential statistic.
    ``values`` has shape ``(n_subjects, n_conditions)`` and is NaN-tolerant.
    """
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array[:, None]
    n_conditions = array.shape[1]
    array = array[np.any(np.isfinite(array), axis=1)]
    if array.size == 0:
        return np.full(n_conditions, np.nan)
    normalized = array - np.nanmean(array, axis=1, keepdims=True) + np.nanmean(array)
    correction = np.sqrt(n_conditions / (n_conditions - 1)) if n_conditions > 1 else 1.0
    n_subjects = np.sum(~np.isnan(normalized), axis=0)
    sd = np.nanstd(normalized, axis=0, ddof=1) * correction
    sem = np.divide(sd, np.sqrt(n_subjects), out=np.full_like(sd, np.nan), where=n_subjects > 0)
    if kind == "sem":
        return sem
    return np.array(
        [confidence_interval(0.0, s, n - 1)[1] for s, n in zip(sem, n_subjects)], dtype=float
    )


def _subject_strip(
    ax, groups: Mapping[str, np.ndarray], colors: Mapping[str, str], ylabel: str
) -> None:
    """Jittered per-subject values per group with group mean and 95% t-CI."""
    ax.axhline(0.0, color=LIGHT, linewidth=0.6, zorder=0)
    labels = list(groups)
    for position, label in enumerate(labels):
        values = np.asarray(groups[label], dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            x = position + np.linspace(-0.08, 0.08, values.size)
            ax.scatter(x, values, color=colors.get(label, INK), s=9.0, alpha=0.7, zorder=2)
            mean, half = mean_ci_half_width(values)
            ax.errorbar(
                [position],
                [mean],
                yerr=[half] if np.isfinite(half) else None,
                color=INK,
                marker="o",
                markersize=3.5,
                elinewidth=0.9,
                capsize=0,
                zorder=3,
            )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)


def _group_line(
    ax, x: np.ndarray, subject_matrix: np.ndarray, color: str, linestyle: str = "-"
) -> None:
    """Group mean curve with a within-subject 95% CI band."""
    subject_matrix = np.asarray(subject_matrix, dtype=float)
    x = np.asarray(x, dtype=float)
    mean = np.nanmean(subject_matrix, axis=0)
    ax.plot(x, mean, color=color, linewidth=1.3, linestyle=linestyle, marker="o", markersize=3)
    if subject_matrix.shape[0] > 1:
        band = within_subject_error(subject_matrix, kind="ci95")
        ax.fill_between(x, mean - band, mean + band, color=color, alpha=0.18, linewidth=0)


def _pairwise_contrast(pairwise: pd.DataFrame, first: str, second: str) -> dict[str, float] | None:
    """Registered held-out pairwise contrast oriented ``first`` minus ``second``."""
    forward = (pairwise["model_a"] == first) & (pairwise["model_b"] == second)
    reverse = (pairwise["model_a"] == second) & (pairwise["model_b"] == first)
    rows = pairwise.loc[
        (forward | reverse)
        & (pairwise["condition"] == "all")
        & (pairwise["criterion"] == HELDOUT_SCORE)
    ]
    if rows.empty:
        return None
    row = rows.iloc[0]
    assert row["direction"] == "a_minus_b_positive_favors_model_a", row["direction"]
    sign = 1.0 if row["model_a"] == first else -1.0
    low = sign * float(row["ci95_low"])
    high = sign * float(row["ci95_high"])
    return {
        "p": float(row["p"]),
        "mean": sign * float(row["mean"]),
        "ci_low": min(low, high),
        "ci_high": max(low, high),
    }


def urgency_contrast_rows(
    stats_table: pd.DataFrame,
    model: str = URGENCY_MODEL,
) -> pd.DataFrame:
    """Fast-minus-Slow contrasts of one urgency model in ``ssmcomparisonstats``."""
    return stats_table.loc[
        (stats_table["analysis"] == "ssm_urgency_condition_contrast")
        & (stats_table["model"] == model)
    ]


def _ci_includes_zero(low: float, high: float) -> bool:
    """True when a 95% CI contains 0 or a bound is missing."""
    return bool(pd.isna(low) or pd.isna(high) or (low <= 0.0 <= high))


def _line(color: str, ls="-") -> dict:
    return {"color": color, "lw": 1.3, "ls": ls}


_DOT = {"color": INK, "marker": "o", "markersize": 3, "lw": 0}
_CONDITION_KEY = ("Condition", [({"color": COND[n], "lw": 1.4}, COND_NAME[n]) for n in COND])
_ADJUSTED_KEY = (
    "All trials",
    [(_line(INK), "Observed"), (_line(style.INK_MUTED, "--"), "Adjusted for trial class")],
)
_MODEL_KEY = (
    "Model predictions",
    [(_line(RULE_COLOR[s.removesuffix(LOGODDS_SUFFIX)], d), model_name(s)) for s, d in PREDICTED],
)


def _band(fig: Figure, n: int, top_mm: float, bottom_mm: float, left: float, right: float, **kw):
    """One row of ``n`` panels between two heights given in mm from the bottom."""
    height = fig.get_figheight() * 25.4
    return fig.add_gridspec(
        1, n, top=top_mm / height, bottom=bottom_mm / height, left=left, right=right, **kw
    )


def _seconds(value: float, _position: int = 0) -> str:
    label = f"{value / 1000.0:.1f}"
    return "0.0" if label == "-0.0" else label.replace("-", "−")


# --- Figure S1: behaviour -------------------------------------------------------

_SIDE_MEASURES = (
    (
        "choice_proportion",
        "proportion_left_choices",
        "proportion_right_choices",
        "Left − right choice proportion",
    ),
    ("decision_time", "mean_left_dt_ms", "mean_right_dt_ms", "Left − right decision time (s)"),
    ("accuracy", "accuracy_left", "accuracy_right", "Left − right accuracy"),
)
_CAF_STRATA = (
    ("easy", CLASS["easy"]),
    ("ambiguous", CLASS["ambiguous"]),
    ("misleading", CLASS["misleading"]),
    ("unclassified", style.INK_MUTED),
)


def _order_panel(ax, order: pd.DataFrame, order_stats: pd.DataFrame) -> None:
    """Slow - Fast decision time by starting condition, with registered tests."""
    groups = {
        first: order.loc[order["first_condition"] == first, "slow_minus_fast_dt_ms"].to_numpy(
            dtype=float
        )
        for first in TASK_CONDITION_KEYS
    }
    _subject_strip(
        ax,
        groups=groups,
        colors={"fast": style.INK_SECONDARY, "slow": style.INK_SECONDARY},
        ylabel="Slow − Fast decision time (s)",
    )
    ax.set_xticklabels(["Fast\nfirst", "Slow\nfirst"])
    ax.set_xlim(-0.45, 1.45)
    rows = order_stats.loc[order_stats["measure"] == "slow_minus_fast_dt_ms"]
    finite = np.concatenate([values[np.isfinite(values)] for values in groups.values()])
    low = float(finite.min())
    high = float(finite.max())
    span = high - low
    within = rows.loc[rows["test"] == "one_sample_vs_zero"].set_index("label_a")
    for position, first in enumerate(TASK_CONDITION_KEYS):
        key = f"first_{first}"
        if key in within.index:
            ax.text(
                position,
                high + 0.04 * span,
                significance_marker(within.loc[key, "p"]) or "n/a",
                ha="center",
                va="bottom",
                fontsize=MARK_PT,
                color=INK,
            )
    between = rows.loc[rows["test"] == "welch_t_test"]
    bracket_y = high + 0.20 * span
    if len(between):
        r = between.iloc[0]
        ax.plot(
            [0, 0, 1, 1],
            [bracket_y - 0.02 * span, bracket_y, bracket_y, bracket_y - 0.02 * span],
            color=INK,
            linewidth=0.8,
        )
        delta_s = r["mean_difference"] / 1000.0
        delta_label = f"Δ = {delta_s:+.3f} s {significance_marker(r['p'])}".replace("-", "−")
        ax.text(
            0.5,
            bracket_y + 0.01 * span,
            delta_label,
            ha="center",
            va="bottom",
            fontsize=MARK_PT,
            color=INK,
        )
    ax.set_ylim(low - 0.06 * span, bracket_y + 0.12 * span)
    ax.yaxis.set_major_locator(MultipleLocator(200))
    ax.yaxis.set_major_formatter(FuncFormatter(_seconds))


def _side_panel(
    ax,
    side: pd.DataFrame,
    side_stats: pd.DataFrame,
    measure: str,
    column_a: str,
    column_b: str,
    ylabel: str,
) -> None:
    """Per-subject left - right difference over all trials, Fast and Slow."""
    conditions = BEHAVIOR_ANALYSIS_CONDITIONS
    values = {
        condition: (
            side.loc[side["condition"] == condition, column_a]
            - side.loc[side["condition"] == condition, column_b]
        ).to_numpy(dtype=float)
        for condition in conditions
    }
    _subject_strip(
        ax,
        groups=values,
        colors={"all": INK, "fast": COND["fast"], "slow": COND["slow"]},
        ylabel=ylabel,
    )
    ax.set_xticklabels(["All", "Fast", "Slow"])
    ax.set_xlim(-0.5, 2.5)
    for position, condition in enumerate(conditions):
        row = side_stats.loc[
            (side_stats["measure"] == measure) & (side_stats["condition"] == condition)
        ]
        if len(row):
            ax.text(
                position,
                1.01,
                significance_marker(row.iloc[0]["p"]) or "n/a",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=MARK_PT,
                color=INK,
            )
    if measure == "decision_time":
        ax.yaxis.set_major_formatter(FuncFormatter(_seconds))


def _block_panel(ax, trials: pd.DataFrame) -> None:
    """Decision time over the four blocks of each condition."""
    trials = trials.copy()
    trials["block_position"] = session_block_order(trials)
    trials["nth_block"] = trials.groupby(["subject", "condition"])["block_position"].transform(
        lambda values: values.rank(method="dense")
    )
    for condition in TASK_CONDITION_KEYS:
        means = trials.loc[trials["condition"] == condition].pivot_table(
            index="subject",
            columns="nth_block",
            values="dt_ms",
            aggfunc="mean",
        )
        _group_line(
            ax, means.columns.to_numpy(dtype=float), means.to_numpy(dtype=float), COND[condition]
        )
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Block of each condition")
    ax.set_ylabel("Mean decision time (s)")
    ax.yaxis.set_major_formatter(FuncFormatter(_seconds))


def _decile_panel(ax, deciles: pd.DataFrame) -> None:
    """Decision time across each block in tenths, observed and class-adjusted."""
    pooled = deciles.loc[deciles["condition"] == "all"]
    for column, colour, linestyle in (
        ("dt_ms", INK, "-"),
        ("dt_class_adjusted_ms", style.INK_MUTED, "--"),
    ):
        means = pooled.pivot_table(index="subject", columns="decile", values=column, aggfunc="mean")
        _group_line(
            ax, means.columns.to_numpy(dtype=float), means.to_numpy(dtype=float), colour, linestyle
        )
    ax.set_xticks([1, 5, 10])
    ax.yaxis.set_major_locator(MultipleLocator(100))
    ax.yaxis.set_major_formatter(FuncFormatter(_seconds))
    ax.set_xlabel("Tenth of the block")
    ax.set_ylabel("Mean decision time (s)")


def quantile_panel(ax, tables: BehaviorTableSet) -> None:
    """Fast and Slow decision-time percentiles with paired Fast - Slow tests."""
    rows = tables.analysis("dtdistribution")
    rows = rows.loc[(rows["stratum_type"] == "condition") & rows["stratum"].isin(list(COND))]
    columns = ["q10", "q25", "q50", "q75", "q90"]
    levels = np.array([0.10, 0.25, 0.50, 0.75, 0.90])
    right = np.zeros(levels.size)
    for condition in COND:
        values = rows.loc[rows["stratum"] == condition, columns].to_numpy(dtype=float) / 1000.0
        stats = [mean_ci_half_width(values[:, j]) for j in range(levels.size)]
        mean = np.array([m for m, _ in stats])
        half = np.array([h for _, h in stats])
        right = np.maximum(right, mean + half)
        ax.plot(mean, levels, color=COND[condition], lw=1.1)
        ax.errorbar(
            mean,
            levels,
            xerr=half,
            fmt="o",
            color=COND[condition],
            ms=3.5,
            capsize=0,
            elinewidth=0.9,
        )
    tests = tables.analysis("dtdistributionstats")
    tests = tests.loc[
        (tests["stratum_type"] == "condition") & (tests["contrast"] == "fast_vs_slow")
    ]
    for metric, level, edge in zip(columns, levels, right):
        row = tests.loc[tests["metric"] == metric]
        if len(row):
            marker = significance_marker(float(row["p"].iloc[0]))
            ax.text(edge + 0.04, level, marker, ha="left", va="center", fontsize=7)
    ax.set_yticks(levels, ["10th", "25th", "50th", "75th", "90th"])
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(0.5, 2.4)
    ax.set_xticks([1, 1.5, 2], ["1.0", "1.5", "2.0"])
    ax.set_xlabel("Decision time (s)")
    ax.set_ylabel("Percentile")


def _subject_matrix(
    table: pd.DataFrame, *, x: str, values: str, order: Sequence, **filters: object
) -> np.ndarray:
    subset = table
    for name, value in filters.items():
        subset = subset.loc[subset[name] == value]
    pivoted = subset.pivot(index="subject", columns=x, values=values)
    return pivoted.reindex(columns=list(order)).to_numpy(dtype=float)


def _caf_x(functions: pd.DataFrame) -> tuple[list[int], np.ndarray]:
    pooled = functions.loc[
        (functions["condition"] == "all") & (functions["trial_class_name"] == "all")
    ]
    bins = sorted(int(value) for value in pooled["dt_bin"].unique())
    x_ms = (
        pooled.pivot_table(index="subject", columns="dt_bin", values="mean_dt_ms")
        .reindex(columns=bins)
        .mean(axis=0)
        .to_numpy(dtype=float)
    )
    return bins, x_ms


def caf_class_panel(ax, tables: BehaviorTableSet) -> None:
    """Accuracy against decision-time bin, by trial class."""
    functions = tables.analysis("conditionalaccuracy")
    bins, x_ms = _caf_x(functions)
    for stratum, colour in _CAF_STRATA:
        matrix = _subject_matrix(
            functions,
            x="dt_bin",
            values="accuracy",
            order=bins,
            condition="all",
            trial_class_name=stratum,
        )
        if np.isfinite(matrix).any():
            _group_line(ax, x_ms, matrix, colour)
    ax.axhline(0.5, color=LIGHT, linewidth=0.6)
    ax.set_ylim(-0.02, 1.06)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xticks([700, 1100, 1500, 1900])
    ax.xaxis.set_major_formatter(FuncFormatter(_seconds))
    ax.set_xlabel("Mean decision time of bin (s)")
    ax.set_ylabel("Accuracy")


def caf_pooled_panel(ax, tables: BehaviorTableSet) -> None:
    """Pooled accuracy against bin, observed and adjusted for trial class."""
    functions = tables.analysis("conditionalaccuracy")
    bins, x_ms = _caf_x(functions)
    for column, colour, linestyle in (
        ("accuracy", INK, "-"),
        ("accuracy_class_adjusted", style.INK_MUTED, "--"),
    ):
        matrix = _subject_matrix(
            functions,
            x="dt_bin",
            values=column,
            order=bins,
            condition="all",
            trial_class_name="all",
        )
        _group_line(ax, x_ms, matrix, colour, linestyle)
    ax.set_ylim(0.75, 0.92)
    ax.set_yticks([0.80, 0.85, 0.90])
    ax.set_xticks([700, 1100, 1500, 1900])
    ax.xaxis.set_major_formatter(FuncFormatter(_seconds))
    ax.set_xlabel("Mean decision time of bin (s)")
    ax.set_ylabel("Accuracy")


def build_supp_behaviour(tables: BehaviorTableSet) -> Figure:
    """S1, behaviour: condition order (a), response side (b-d), time on task
    (e, f), decision-time percentiles (g), accuracy over decision time (h, i)."""
    side = tables.analysis("choiceside")
    side_stats = tables.analysis("choicesidestats")
    with paper_style():
        fig = Figure(figsize=(NATURE_WIDTH_IN, NATURE_MAX_HEIGHT_IN))
        row1 = _band(fig, 4, 160, 122, 0.075, 0.99, width_ratios=(0.75, 1, 1, 1), wspace=0.55)
        row2 = _band(fig, 2, 106, 73, 0.075, 0.99, wspace=0.25)
        row3 = _band(fig, 3, 56, 24, 0.075, 0.99, wspace=0.45)
        ax_order = fig.add_subplot(row1[0, 0])
        ax_side = [fig.add_subplot(row1[0, i]) for i in range(1, 4)]
        ax_block = fig.add_subplot(row2[0, 0])
        ax_decile = fig.add_subplot(row2[0, 1])
        ax_pct, ax_caf, ax_pooled = (fig.add_subplot(row3[0, i]) for i in range(3))

        _order_panel(
            ax_order, tables.analysis("conditionorder"), tables.analysis("conditionorderstats")
        )
        for ax, (measure, column_a, column_b, ylabel) in zip(ax_side, _SIDE_MEASURES):
            _side_panel(ax, side, side_stats, measure, column_a, column_b, ylabel)
        _block_panel(ax_block, tables.trial_features())
        _decile_panel(ax_decile, tables.analysis("withinblockdecile"))
        caf_class_panel(ax_caf, tables)
        caf_pooled_panel(ax_pooled, tables)
        quantile_panel(ax_pct, tables)

        legend_row(
            fig,
            [
                (
                    "Trial class",
                    [({"color": c, "lw": 1.4}, CLASS_NAME[n]) for n, c in CLASS.items()]
                    + [({"color": style.INK_MUTED, "lw": 1.4}, "Unclassified")],
                ),
                _CONDITION_KEY,
            ],
            y=0.04,
        )
        legend_row(fig, [_ADJUSTED_KEY], y=0.012)
        all_axes = [ax_order, *ax_side, ax_block, ax_decile, ax_pct, ax_caf, ax_pooled]
        for ax, text in zip(all_axes, "abcdefghi"):
            letter(ax, text)
    return fig


# --- Figure S2: models ----------------------------------------------------------


def heldout_urgency_panel(ax, tables: BehaviorTableSet) -> None:
    """Multiplicative urgency minus filtered fixed threshold, held-out LL/trial."""
    pairwise = tables.analysis("ssmheldoutpairwise")
    tops = []
    for x, (suffix, marker, face) in enumerate((("", "o", INK), (LOGODDS_SUFFIX, "s", "white"))):
        c = _pairwise_contrast(pairwise, "urgency" + suffix, "filtered_fixed" + suffix)
        ax.errorbar(
            [x],
            [c["mean"]],
            yerr=[[c["mean"] - c["ci_low"]], [c["ci_high"] - c["mean"]]],
            fmt=marker,
            color=INK,
            markerfacecolor=face,
            ms=3.5,
            capsize=0,
            elinewidth=0.9,
        )
        ax.text(
            x,
            c["ci_high"] + 0.015,
            significance_marker(c["p"]),
            ha="center",
            va="bottom",
            fontsize=7,
        )
        tops.append(c["ci_high"])
    ax.axhline(0, color=LIGHT, lw=0.6, zorder=0)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, max(tops) * 1.3)
    ax.set_xticks([0, 1], ["Token\nlead", "Log\nodds"])
    ax.set_ylabel("Δ log-likelihood per trial")


def residual_panels(ax_correct, ax_error, tables: BehaviorTableSet) -> None:
    """Observed minus predicted decision-time percentiles, correct and error trials."""
    residuals = tables.analysis("ssmdistributioncheckstats")
    residuals = residuals.loc[
        (residuals["condition"] == "all") & (residuals["trial_class"] == "all")
    ]
    for ax, outcome in ((ax_correct, "correct"), (ax_error, "error")):
        ax.axhline(0, color=LIGHT, lw=0.6, zorder=0)
        for offset, (model, dashes) in zip((-0.12, 0.0, 0.12), PREDICTED):
            color = RULE_COLOR[model.removesuffix(LOGODDS_SUFFIX)]
            subset = residuals.loc[
                (residuals["model"] == model) & (residuals["outcome"] == outcome)
            ].sort_values("quantile")
            x = np.arange(len(subset)) + offset
            ax.plot(x, subset["mean_residual_s"], color=color, lw=1.1, ls=dashes, marker="o", ms=3)
            ax.vlines(x, subset["ci95_low"], subset["ci95_high"], color=color, lw=0.8)
        ax.set_xticks([0, 1, 2], ["10", "50", "90"])
        ax.set_xlim(-0.4, 2.4)
        ax.set_title(outcome.capitalize(), fontsize=6, loc="center")
    ax_error.tick_params(labelleft=False)
    ax_error.spines["left"].set_visible(False)
    ax_error.tick_params(axis="y", length=0)
    ax_correct.set_ylabel("Residual decision time (s)")
    left = ax_correct.get_position().x0
    right = ax_error.get_position().x1
    ax_correct.figure.text(
        (left + right) / 2,
        ax_correct.get_position().y0 - 0.032,
        "Decision-time percentile",
        ha="center",
        va="top",
        fontsize=7,
    )


def predictive_profile_panel(ax, profile: pd.DataFrame, scale: str, ylabel: str) -> None:
    """Observed and model-predicted evidence at commitment over decision time (A1)."""
    observed = profile.loc[(profile["source"] == "observed") & (profile["scale"] == scale)]
    n_subjects = observed["subject"].nunique()
    counts = observed.groupby("time_bin_center_s")["subject"].nunique()
    keep = counts[counts >= DISPLAY_BIN_SUBJECT_FRACTION * n_subjects].index
    for source, dashes in PREDICTED:
        rows = profile.loc[
            (profile["source"] == source)
            & (profile["scale"] == scale)
            & profile["time_bin_center_s"].isin(keep)
        ]
        line = rows.groupby("time_bin_center_s")["criterion"].mean()
        colour = RULE_COLOR[source.removesuffix(LOGODDS_SUFFIX)]
        ax.plot(line.index, line.to_numpy(), color=colour, lw=1.2, ls=dashes)
    data = observed.loc[observed["time_bin_center_s"].isin(keep)]
    stats = [(c, *mean_ci_half_width(g["criterion"])) for c, g in data.groupby("time_bin_center_s")]
    x, mean, half = map(np.array, zip(*stats))
    ax.errorbar(x, mean, yerr=half, fmt="o", color=INK, ms=3, capsize=0, elinewidth=0.8, zorder=5)
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Decision time (s)")
    ax.set_ylabel(ylabel)


def criterion_slope_panel(ax, tables: BehaviorTableSet) -> None:
    """Each participant's criterion slope on both scales, with the paired Δ bracket."""
    fits = tables.analysis("criterionscale")
    stats_table = tables.analysis("criterionscalestats")
    wide = fits.loc[fits["condition"] == "all"].pivot_table(
        index="subject", columns="scale", values="slope"
    )
    values_a = wide["first_order"].to_numpy(dtype=float)
    values_b = wide["exact_log_odds"].to_numpy(dtype=float)
    valid = np.isfinite(values_a) & np.isfinite(values_b)
    values_a = values_a[valid]
    values_b = values_b[valid]

    ax.axhline(0.0, color=LIGHT, linewidth=0.6, zorder=0)
    for a, b in zip(values_a, values_b):
        ax.plot([0, 1], [a, b], color=style.INK_MUTED, alpha=0.30, linewidth=0.8, zorder=1)
    ax.scatter(np.zeros_like(values_a), values_a, color=INK, s=9.0, zorder=2)
    ax.scatter(np.ones_like(values_b), values_b, color=style.INK_SECONDARY, s=9.0, zorder=2)
    if values_a.size:
        stacked = np.stack([values_a, values_b], axis=1)
        ax.errorbar(
            [0, 1],
            np.nanmean(stacked, axis=0),
            yerr=within_subject_error(stacked, kind="ci95"),
            color=INK,
            marker="o",
            markersize=3.5,
            linewidth=1.3,
            elinewidth=0.9,
            capsize=0,
            zorder=3,
        )
    ax.set_xlim(-0.35, 1.35)
    ax.set_xticks([0, 1], ["Token\nlead", "Log\nodds"])
    ax.set_ylabel("Slope at commitment (per s)")
    ax.set_ylim(-0.75, 1.35)
    ax.set_yticks([-0.6, -0.2, 0.2, 0.6, 1.0])
    difference = stats_table.loc[stats_table["term"] == "slope_difference"]
    if len(difference):
        d = difference.iloc[0]
        bracket_y = float(np.nanmax(np.concatenate([values_a, values_b]))) + 0.10
        ax.plot(
            [0, 0, 1, 1],
            [bracket_y - 0.04, bracket_y, bracket_y, bracket_y - 0.04],
            color=INK,
            linewidth=0.8,
        )
        ax.text(
            0.5,
            bracket_y + 0.03,
            f"Δ = {d['estimate']:+.2f} {significance_marker(d['p']) or 'n/a'}".replace("-", "−"),
            ha="center",
            va="bottom",
            fontsize=MARK_PT,
            color=INK,
        )


def predictive_kernel_panel(ax, kernel: pd.DataFrame) -> None:
    """Observed and model-predicted psychophysical kernel across the first 8 jumps."""
    rows = kernel.loc[kernel["condition"] == "all"]
    for source, dashes in PREDICTED:
        line = rows.loc[rows["source"] == source].groupby("jump")["logistic_weight"].mean()
        colour = RULE_COLOR[source.removesuffix(LOGODDS_SUFFIX)]
        ax.plot(line.index, line.to_numpy(), color=colour, lw=1.2, ls=dashes)
    observed = rows.loc[rows["source"] == "observed"]
    stats = [(j, *mean_ci_half_width(g["logistic_weight"])) for j, g in observed.groupby("jump")]
    x, mean, half = map(np.array, zip(*stats))
    ax.errorbar(x, mean, yerr=half, fmt="o", color=INK, ms=3, capsize=0, elinewidth=0.8, zorder=5)
    ax.set_xticks(range(1, 9))
    ax.set_ylim(0, None)
    ax.set_xlabel("Token jump")
    ax.set_ylabel("Weight (log odds)")
    ax.set_yticks([0, 1, 2, 3])


def kernel_difference_with_models(ax, tables: BehaviorTableSet, kernel: pd.DataFrame) -> None:
    """Fast - Slow kernel weight per jump with Bonferroni markers and model predictions (A1)."""
    stats = tables.analysis("reversecorrelationstats")
    rows = stats.loc[
        (stats["metric"] == "logistic_weight") & (stats["condition"] == "fast_vs_slow")
    ]
    rows = rows.sort_values("jump")
    jumps = rows["jump"].to_numpy(dtype=float)
    mean = rows["mean_difference"].to_numpy(dtype=float)
    low = rows["ci_low"].to_numpy(dtype=float)
    high = rows["ci_high"].to_numpy(dtype=float)
    for source, dashes in PREDICTED:
        model = kernel.loc[kernel["source"] == source]
        wide = model.pivot_table(
            index=["subject", "jump"], columns="condition", values="logistic_weight"
        )
        line = (wide["fast"] - wide["slow"]).groupby(level="jump").mean()
        colour = RULE_COLOR[source.removesuffix(LOGODDS_SUFFIX)]
        ax.plot(line.index, line.to_numpy(), color=colour, lw=1.2, ls=dashes)
    ax.axhline(0, color=LIGHT, lw=0.6, zorder=0)
    ax.errorbar(
        jumps,
        mean,
        yerr=[mean - low, high - mean],
        fmt="o",
        color=INK,
        ms=3,
        capsize=0,
        elinewidth=0.8,
        zorder=5,
    )
    threshold = float(rows["p_threshold"].iloc[0])
    for jump, p, top in zip(jumps, rows["p"].to_numpy(dtype=float), high):
        if np.isfinite(p) and p < threshold:
            ax.text(jump, top + 0.03, "*", ha="center", va="bottom", fontsize=7)
    span = float(np.nanmax(high) - np.nanmin(low))
    ax.set_ylim(float(np.nanmin(low)) - 0.05 * span, float(np.nanmax(high)) + 0.15 * span)
    ax.set_xticks(range(1, 9))
    ax.set_xlabel("Token jump")
    ax.set_ylabel("Fast − Slow weight (log odds)")


def robustness_vertical_panel(ax, tables: BehaviorTableSet) -> None:
    """Fast - Slow urgency scale of multiplicative urgency (token lead) across refits."""
    contrast = urgency_contrast_rows(tables.analysis("ssmcomparisonstats"))
    full_fit = contrast.loc[contrast["parameter"] == URGENCY_SCALE].iloc[0]
    robustness = tables.analysis("ssmrobustnessstats")
    grid = robustness.loc[
        (robustness["analysis"] == "ssm_robustness_parameter_contrast")
        & (robustness["model"] == URGENCY_MODEL)
        & (robustness["parameter"] == URGENCY_SCALE)
    ].set_index("configuration")
    order = [name for name in _REFIT_LABELS if name in grid.index]
    rows = [("Main fit", full_fit)] + [(_REFIT_LABELS[name], grid.loc[name]) for name in order]
    for x, (_, row) in enumerate(rows):
        mean = float(row["mean_difference"])
        low = float(row["ci95_low"])
        high = float(row["ci95_high"])
        ax.errorbar(
            [x],
            [mean],
            yerr=[[mean - low], [high - mean]],
            fmt="o",
            color=INK,
            ms=3.5,
            capsize=0,
            elinewidth=0.9,
        )
        ax.text(
            x,
            high + 0.01,
            significance_marker(float(row["p"])),
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.axhline(0, color=LIGHT, lw=0.6, zorder=0)
    ax.axvline(0.5, color=LIGHT, lw=0.6, zorder=0)
    ax.set_xticks(
        range(len(rows)),
        [label for label, _ in rows],
        fontsize=6,
        rotation=35,
        ha="right",
        rotation_mode="anchor",
    )
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_ylabel("Fast − Slow urgency scale (s)")


def recovery_confusion_panel(ax, tables: BehaviorTableSet) -> None:
    """Model recovery among all fourteen fitted models, as counts of datasets."""
    model_stats = tables.analysis("ssmmodelrecoverystats")
    model_stats = model_stats.loc[
        (model_stats["truth_subset"] == "all") & (model_stats["criterion"] == "bic")
    ]
    counts = model_stats.pivot_table(
        index="true_model", columns="selected_model", values="n_selected", aggfunc="sum"
    )
    rows = [m for m in MODEL_ORDER if m in counts.index]
    counts = counts.reindex(index=rows, columns=list(MODEL_ORDER)).fillna(0).astype(int)
    if counts.empty:
        ax.set_axis_off()
        return
    n = int(model_stats["n_repetitions"].max())
    values = counts.to_numpy(dtype=float)
    image = ax.imshow(values / n, cmap="Greys", vmin=0.0, vmax=1.0, aspect="auto")
    image.set_rasterized(True)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            if values[row, column] > 0:
                colour = style.SURFACE if values[row, column] / n > 0.5 else INK
                ax.text(
                    column,
                    row,
                    f"{values[row, column]:.0f}",
                    ha="center",
                    va="center",
                    fontsize=LABEL_PT,
                    color=colour,
                )
    for boundary in np.arange(1.5, 12, 2.0):
        ax.axhline(boundary, color=style.SURFACE, linewidth=1.5)
        ax.axvline(boundary, color=style.SURFACE, linewidth=1.5)
    n_pairs = len(RULES)
    variants = list(VARIANT_NAME.values())
    ax.set_yticks(
        range(len(MODEL_ORDER)), ["token lead", "log odds"] * n_pairs + variants, fontsize=LABEL_PT
    )
    transform = offset_copy(ax.get_yaxis_transform(), fig=ax.figure, x=-34.0, units="points")
    for k, rule in enumerate(RULES):
        ax.text(
            0,
            2 * k + 0.5,
            RULE_NAME[rule],
            transform=transform,
            ha="right",
            va="center",
            fontsize=LABEL_PT,
        )
    positions = [2 * k + 0.5 for k in range(n_pairs)] + [2 * n_pairs, 2 * n_pairs + 1]
    ax.set_xticks(
        positions, [RULE_NAME[r] for r in RULES] + variants, fontsize=LABEL_PT, rotation=90
    )
    ax.tick_params(length=0)


def parameter_recovery_grid_panel(ax, tables: BehaviorTableSet) -> None:
    """True-vs-recovered correlation per parameter; italic when 95% CI includes 0."""
    stats_table = tables.analysis("ssmparameterrecoverystats")
    stats_table = stats_table.loc[stats_table["truth_subset"] == "all"]
    grid = stats_table.pivot(index="true_model", columns="parameter", values="correlation")
    low = stats_table.pivot(index="true_model", columns="parameter", values="correlation_ci95_low")
    high = stats_table.pivot(
        index="true_model", columns="parameter", values="correlation_ci95_high"
    )
    rows = [m for m in MODEL_ORDER if m in grid.index]
    columns = [name for name in _PARAMETER_NAMES if name in grid.columns]
    grid = grid.reindex(index=rows, columns=columns)
    low = low.reindex(index=rows, columns=columns)
    high = high.reindex(index=rows, columns=columns)
    values = grid.to_numpy(dtype=float)
    clipped = np.clip(np.nan_to_num(values, nan=0.0), 0.0, 1.0)
    image = ax.imshow(clipped, cmap="Greys", vmin=0.0, vmax=1.0, aspect="auto")
    image.set_rasterized(True)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            r = values[row, column]
            if not np.isfinite(r):
                continue
            includes_zero = _ci_includes_zero(low.iat[row, column], high.iat[row, column])
            ax.text(
                column,
                row,
                f"{r:.2f}".replace("-", "−"),
                ha="center",
                va="center",
                fontsize=LABEL_PT,
                fontstyle="italic" if includes_zero else "normal",
                color=style.SURFACE if r > 0.5 else INK,
            )
    ax.set_yticks(range(len(rows)), [""] * len(rows))
    ax.set_xticks(
        range(len(columns)), [_PARAMETER_NAMES[c] for c in columns], fontsize=LABEL_PT, rotation=90
    )
    ax.tick_params(length=0)
    for boundary in np.arange(1.5, 12, 2.0):
        ax.axhline(boundary, color=style.SURFACE, linewidth=1.5)


def build_supp_models(tables: BehaviorTableSet, predictive: Path) -> Figure:
    """S2, models against the data: held-out urgency contrast (a), residual
    percentiles (b), evidence at commitment (c, d), criterion slopes (e),
    kernel and Fast - Slow difference (f, g), robustness (h), recovery (i, j)."""
    profile = pd.read_csv(predictive / "predictive_criterion_profile.tsv", sep="\t")
    kernel = pd.read_csv(predictive / "predictive_kernel.tsv", sep="\t")
    with paper_style():
        fig = Figure(figsize=(NATURE_WIDTH_IN, NATURE_MAX_HEIGHT_IN))
        height = fig.get_figheight() * 25.4
        grid = fig.add_gridspec(
            2,
            4,
            width_ratios=(0.5, 1.2, 1.0, 1.0),
            wspace=0.5,
            hspace=0.62,
            top=161 / height,
            bottom=93 / height,
            left=0.065,
            right=0.99,
        )
        row3 = _band(fig, 2, 71, 37, 0.235, 0.99, width_ratios=(14, 11), wspace=0.04)
        ax_a = fig.add_subplot(grid[0, 0])
        b_grid = grid[0, 1].subgridspec(1, 2, wspace=0.08)
        ax_b = fig.add_subplot(b_grid[0, 0])
        ax_b_error = fig.add_subplot(b_grid[0, 1], sharey=ax_b)
        ax_c = fig.add_subplot(grid[0, 2])
        ax_d = fig.add_subplot(grid[0, 3])
        ax_e, ax_f, ax_g, ax_h = (fig.add_subplot(grid[1, i]) for i in range(4))
        ax_i = fig.add_subplot(row3[0, 0])
        ax_j = fig.add_subplot(row3[0, 1])

        heldout_urgency_panel(ax_a, tables)
        residual_panels(ax_b, ax_b_error, tables)
        for ax in (ax_b, ax_c):
            ax.yaxis.set_major_locator(MultipleLocator(0.2))
        predictive_profile_panel(ax_c, profile, "first_order", "Token lead at commitment")
        predictive_profile_panel(ax_d, profile, "exact_log_odds", "Log odds at commitment")
        criterion_slope_panel(ax_e, tables)
        predictive_kernel_panel(ax_f, kernel)
        kernel_difference_with_models(ax_g, tables, kernel)
        robustness_vertical_panel(ax_h, tables)
        recovery_confusion_panel(ax_i, tables)
        parameter_recovery_grid_panel(ax_j, tables)

        box = ax_i.get_position()
        fig.text(
            0.012,
            (box.y0 + box.y1) / 2,
            "Simulated from",
            rotation=90,
            ha="left",
            va="center",
            fontsize=7,
        )
        indent = legend_row(fig, [(_MODEL_KEY[0], _MODEL_KEY[1][:2])], y=0.04)
        legend_row(
            fig, [("", _MODEL_KEY[1][2:]), ("Data", [(_DOT, "Observed")])], y=0.012, x=indent
        )
        for ax, text in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f, ax_g, ax_h, ax_j), "abcdefghj"):
            letter(ax, text)
        fig.text(
            0.008, ax_i.get_position().y1 + 0.022, "i", fontsize=7, fontweight="bold", va="bottom"
        )
    return fig


def write_supp_table(tables: BehaviorTableSet, out: Path) -> pd.DataFrame:
    """Supplementary Table 1: cohort composition and quality, one row per participant."""
    summary = tables.summary().sort_values("subject").set_index("subject")
    lapses = tables.analysis("lapses")
    lapses = lapses.loc[lapses["condition"] == "all"].set_index("subject")["n_lapse_trials"]
    extreme = tables.analysis("extremedt").set_index("subject")["n_extreme_dt"]
    dt_trials = summary["n_fast_dt_trials"] + summary["n_slow_dt_trials"]
    classified = summary[["n_easy_trials", "n_ambiguous_trials", "n_misleading_trials"]].sum(axis=1)
    table = pd.DataFrame(
        {
            "Fast trials": summary["n_fast_dt_trials"],
            "Slow trials": summary["n_slow_dt_trials"],
            "Easy": summary["n_easy_trials"],
            "Ambiguous": summary["n_ambiguous_trials"],
            "Misleading": summary["n_misleading_trials"],
            "Unclassified": dt_trials - classified,
            "Simple RT baseline (ms)": summary["motor_baseline_ms"].round(0),
            "Accuracy (%)": summary["percent_correct"].round(1),
            "Anticipations": summary["n_fast_dt_anticipations"]
            + summary["n_slow_dt_anticipations"],
            "Lapses": lapses.reindex(summary.index),
            "Extreme decision times": extreme.reindex(summary.index),
        }
    )
    table.index.name = "Participant"
    table.to_csv(out / "SuppTable1_cohort.tsv", sep="\t")
    group = pd.DataFrame({"Mean": table.mean().round(1), "Min": table.min(), "Max": table.max()}).T
    lines = [
        "| " + " | ".join(["Participant", *table.columns]) + " |",
        "|" + "---|" * (len(table.columns) + 1),
    ]
    for name, *values in table.itertuples(name=None):
        lines.append("| " + " | ".join([name, *(f"{v:g}" for v in values)]) + " |")
    for name, *values in group.itertuples(name=None):
        lines.append("| **" + name + "** | " + " | ".join(f"{v:g}" for v in values) + " |")
    (out / "SuppTable1_cohort.md").write_text("\n".join(lines) + "\n")
    return table


def main() -> None:
    data_root = Path(sys.argv[1])
    predictive = Path(sys.argv[2])
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    tables = BehaviorTableSet(layout=DerivativeLayout(data_root))
    save(build_figure1(tables, predictive), out, "Fig1_task_behaviour")
    save(build_supp_behaviour(tables), out, "FigS1_behaviour")
    save(build_supp_models(tables, predictive), out, "FigS2_models")
    write_supp_table(tables, out)


if __name__ == "__main__":
    main()
