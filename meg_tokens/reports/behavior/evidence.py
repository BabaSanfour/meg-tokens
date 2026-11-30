"""Evidence and criterion figures: F09-F12."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from meg_tokens.behavior.analyses.evidence import DISPLAY_BIN_SUBJECT_FRACTION
from meg_tokens.reports import style
from meg_tokens.reports.annotations import marker_or_missing
from meg_tokens.reports.behavior._tables import BehaviorTableSet
from meg_tokens.reports.panels import (
    group_line,
    paired_slope,
    within_subject_error,
)

_CAF_STRATA: tuple[tuple[str, str], ...] = (
    ("easy", style.CLASS_COLORS["easy"]),
    ("ambiguous", style.CLASS_COLORS["ambiguous"]),
    ("misleading", style.CLASS_COLORS["misleading"]),
    ("unclassified", style.INK_MUTED),
)


def _subject_matrix(
    table: pd.DataFrame, *, x: str, values: str, order: Sequence, **filters: object
) -> np.ndarray:
    """Subject-by-`x` matrix of `values`, over the rows `filters` selects.

    F10's bins, F11's evidence levels and F12's token jumps are the same shape
    of question -- one row per subject and x, reindexed onto a fixed x order so
    a cell no subject reached is NaN rather than absent. `pivot` rather than
    `pivot_table`: a duplicated subject-by-x row is a broken derivative and
    should raise here, not be silently averaged.
    """
    subset = table
    for name, value in filters.items():
        subset = subset.loc[subset[name] == value]
    wide = subset.pivot(index="subject", columns=x, values=values)
    return wide.reindex(columns=list(order)).to_numpy(dtype=float)


_CLASS_DISPLAY: dict[str, str] = {**style.CLASS_LABELS, "unclassified": "Unclassified"}


def _caf_x(functions: pd.DataFrame) -> tuple[list[int], np.ndarray]:
    """The CAF bins and one x per bin: the pooled bin's mean decision time.

    Each class has its own mean within a bin (they differ by ~30 ms), but
    offset x-grids would imply a precision the binning does not have.
    """
    pooled = functions.loc[(functions["condition"] == "all") & (functions["trial_class_name"] == "all")]
    bins = sorted(int(value) for value in pooled["dt_bin"].unique())
    x_ms = (
        pooled.pivot_table(index="subject", columns="dt_bin", values="mean_dt_ms")
        .reindex(columns=bins).mean(axis=0).to_numpy(dtype=float)
    )
    return bins, x_ms


def caf_class_panel(ax, tables: BehaviorTableSet) -> None:
    """Accuracy against decision-time bin, by trial class, with chance.

    Bins are within-subject decision-time quintiles cut on all of a subject's
    trials, so the four class series are read at the same times. The slopes
    are in `conditionalaccuracystats` and quoted in the text.
    """
    functions = tables.analysis("conditionalaccuracy")
    bins, x_ms = _caf_x(functions)
    for stratum, colour in _CAF_STRATA:
        matrix = _subject_matrix(functions, x="dt_bin", values="accuracy", order=bins,
                                 condition="all", trial_class_name=stratum)
        if not np.isfinite(matrix).any():
            continue
        group_line(ax, x=x_ms, subject_matrix=matrix, color=colour,
                   label=_CLASS_DISPLAY[stratum], error="within_ci95")
    ax.axhline(0.5, color=style.INK_MUTED, linewidth=0.6, linestyle=":")
    ax.set_ylim(-0.02, 1.06)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xticks([700, 1100, 1500, 1900])
    ax.set_xlabel("Mean decision time of bin (ms)")
    ax.set_ylabel("Accuracy")
    ax.legend(loc="center left", frameon=False, handlelength=1.3, handletextpad=0.4, labelspacing=0.3)


def caf_pooled_panel(ax, tables: BehaviorTableSet) -> None:
    """Pooled accuracy against bin, observed and adjusted for trial class.

    The adjustment removes each subject's mean accuracy for each class and
    adds back their grand mean, so the gap between the lines is composition.
    """
    functions = tables.analysis("conditionalaccuracy")
    bins, x_ms = _caf_x(functions)
    for column, label, colour, linestyle in (
        ("accuracy", "Observed", style.INK, "-"),
        ("accuracy_class_adjusted", "Adjusted for trial class", style.INK_MUTED, "--"),
    ):
        group_line(
            ax, x=x_ms,
            subject_matrix=_subject_matrix(functions, x="dt_bin", values=column, order=bins,
                                           condition="all", trial_class_name="all"),
            color=colour, label=label, error="within_ci95",
        )
        ax.get_lines()[-1].set_linestyle(linestyle)
    ax.set_ylim(0.75, 0.92)
    ax.set_yticks([0.80, 0.85, 0.90])
    ax.set_xticks([700, 1100, 1500, 1900])
    ax.set_xlabel("Mean decision time of bin (ms)")
    ax.set_ylabel("Accuracy")
    ax.legend(loc="lower left", frameon=False, handlelength=1.3, handletextpad=0.4, labelspacing=0.3)


def build_conditionalaccuracy_caf(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F10: the conditional accuracy function, by trial class (A) and pooled,
    observed against class-adjusted (B). The pooled decline is mostly which
    trials occupy each bin; within misleading trials accuracy rises with time.
    """
    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 2, width="double", panel_height_in=3.4)
        caf_class_panel(axes[0, 0], tables)
        caf_pooled_panel(axes[0, 1], tables)
        for index, letter in enumerate("AB"):
            style.panel_label(axes[0, index], letter)

    metadata = {
        "kind": "conditional_accuracy_function",
        "title": "Conditional accuracy function, by trial class",
        "columns_read": {
            "conditionalaccuracy": [
                "subject", "condition", "trial_class_name", "dt_bin",
                "mean_dt_ms", "accuracy", "accuracy_class_adjusted",
            ],
            "conditionalaccuracystats": [
                "term", "measure", "condition", "trial_class_name",
                "min_cell_trials", "estimate", "p", "equivalence_bound",
                "first_bin_proportion", "last_bin_proportion",
            ],
        },
        "statistics_source": (
            "conditionalaccuracystats[term=accuracy_slope_per_second, "
            "min_cell_trials=1]"
        ),
        "palette": {**style.CLASS_COLORS, "unclassified": style.INK_MUTED},
        "caveat": (
            "Bins are within-subject decision-time quintiles cut on all of a "
            "subject's trials, so the four class series are read at the same "
            "times and partition the pooled series exactly. The class "
            "gap between B's two lines is that composition: easy falls from "
            "43% to 10% of a bin between the fastest and slowest quintile "
            "while ambiguous rises from 8% to 34% "
            "(term=class_proportion_first_to_last). The class "
            "adjustment removes between-class composition only: evidence "
            "strength still varies inside a class, most of all inside "
            "'unclassified', so B's residual adjusted slope is an upper bound "
            "on any genuine accuracy-versus-time relation, not an estimate of "
            "one. 'unclassified' is drawn because it is load-bearing, not for "
            "completeness: it carries the whole within-class part of the "
            "first-to-last change, and without it the three designed classes "
            "sum to +0.038 (p = .0015), i.e. accuracy rising with decision "
            "time. See term=accuracy_change_decomposition. Slopes are "
            "quoted per second in the text; the per-quintile values are "
            "registered under term=accuracy_slope_per_bin."
        ),
    }
    return fig, metadata


# F11 draws the three classes the design names. `unclassified` is a residual
# category, and once the figure stopped needing it for the 0.81 comparison it
# had no result of its own to carry here. The analysis still computes it --
# `evidence_contrast_within_class` for `unclassified` is what F10 cites when
# it calls its class-adjusted residual an upper bound -- so nothing leaves the
# derivative, only the panels. F10 still draws all four, because there the
# pooled curve is a mixture that cannot be explained without it.
_EARLY_EVIDENCE_STRATA: tuple[tuple[str, str], ...] = tuple(
    entry for entry in _CAF_STRATA if entry[0] != "unclassified"
)
# Each class keeps the same slot inside every cluster, so a class missing from
# a level leaves a visible gap rather than shuffling its neighbours along --
# and the connectors between levels stay straight.
_CLUSTER_OFFSETS: dict[str, float] = {
    "easy": -0.16, "ambiguous": 0.0, "misleading": 0.16,
}

# The class pairs the drawn strata can form. `class_contrast_at_level` also
# holds pairs involving `unclassified`, which this figure does not draw, so
# the cluster marker has to select rather than take whatever row it finds.
_DRAWN_PAIRS: frozenset[str] = frozenset({
    "ambiguous_vs_easy", "ambiguous_vs_misleading", "easy_vs_misleading",
})


def _span(ax) -> float:
    """Height of the axis in data units, for offsetting a marker off a point."""
    low, high = ax.get_ylim()
    return high - low


def _level_cluster(profile: pd.DataFrame, level: float, measure: str):
    """Subject x class matrix at one evidence level, classes present only."""
    subset = profile.loc[
        (profile["condition"] == "all")
        & np.isclose(profile["sp_design_early"], level)
        & (profile["trial_class_name"] != "all")
    ]
    wide = subset.pivot_table(
        index="subject", columns="trial_class_name", values=measure
    )
    order = [name for name, _ in _EARLY_EVIDENCE_STRATA if name in wide.columns]
    if not order:
        return [], np.empty((0, 0))
    return order, wide[order].to_numpy(dtype=float)


def early_evidence_panel(ax, tables: BehaviorTableSet, measure: str) -> None:
    """Mean decision time (`mean_dt_ms`) or accuracy at each early-evidence
    level, clustered by trial class, with the registered class contrast at
    each level as a significance marker.

    Early evidence is the chance of winning after 3 tokens, which takes
    exactly four values (0.19, 0.39, 0.61, 0.81). Error bars are
    within-participant 95% CIs across the classes in a cluster; a cluster with
    one class carries none.
    """
    profile = tables.analysis("continuousevidenceprofile")
    stats_table = tables.analysis("continuousevidencestats")
    pooled = profile.loc[(profile["condition"] == "all") & (profile["trial_class_name"] == "all")]
    levels = sorted(float(level) for level in pooled["sp_design_early"].unique())
    x = np.arange(len(levels), dtype=float)
    ylabel, ylim, yticks = {
        "mean_dt_ms": ("Mean decision time (ms)", (720, 1560), [800, 1000, 1200, 1400]),
        "accuracy": ("Accuracy", (-0.05, 1.08), [0.0, 0.5, 1.0]),
    }[measure]
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    for stratum, colour in _EARLY_EVIDENCE_STRATA:
        matrix = _subject_matrix(profile, x="sp_design_early", values=measure, order=levels,
                                 condition="all", trial_class_name=stratum)
        present = np.isfinite(matrix).any(axis=0)
        if not present.any():
            continue
        means = np.nanmean(matrix, axis=0)
        ax.plot(x[present] + _CLUSTER_OFFSETS[stratum], means[present], color=colour,
                linewidth=1.0, alpha=0.45, zorder=1)
        ax.plot([], [], color=colour, marker="o", label=_CLASS_DISPLAY[stratum])
    for index, level in enumerate(levels):
        names, cluster = _level_cluster(profile, level, measure)
        if not names:
            continue
        means = np.nanmean(cluster, axis=0)
        complete = cluster[np.all(np.isfinite(cluster), axis=1)]
        band = (
            within_subject_error(complete, kind="ci95")
            if cluster.shape[1] > 1 and complete.shape[0] > 1
            else np.zeros(len(names))
        )
        for position, name in enumerate(names):
            ax.errorbar(index + _CLUSTER_OFFSETS[name], means[position], yerr=band[position],
                        color=dict(_EARLY_EVIDENCE_STRATA)[name], marker="o", markersize=5,
                        capsize=2, linewidth=1.2, zorder=3)
        rows = stats_table.loc[
            (stats_table["term"] == "class_contrast_at_level")
            & (stats_table["measure"] == measure)
            & np.isclose(stats_table["sp_design_early"], level)
            & stats_table["trial_class_name"].isin(_DRAWN_PAIRS)
        ]
        if len(rows) == 1:
            ax.text(index, np.nanmax(means + band) + 0.04 * _span(ax), marker_or_missing(rows.iloc[0]["p"]),
                    ha="center", va="bottom", fontsize=style.SIGNIFICANCE_PT, color=style.INK)
    if measure == "accuracy":
        ax.axhline(0.5, color=style.INK_MUTED, linewidth=0.6, linestyle=":")
    ax.set_xlim(-0.5, len(levels) - 0.5)
    ax.set_xticks(x, [f"{level:.2f}" for level in levels])
    ax.set_xlabel("Chance of winning after 3 tokens")
    ax.set_ylabel(ylabel)


def build_continuousevidence_effects(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F11: at the same early evidence, trial class still decides the trial.
    Mean decision time (A) and accuracy (B) at each of the four levels of the
    chance of winning after 3 tokens, by class."""
    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 2, width="double", panel_height_in=3.4)
        early_evidence_panel(axes[0, 0], tables, "mean_dt_ms")
        early_evidence_panel(axes[0, 1], tables, "accuracy")
        axes[0, 1].legend(loc="lower right", frameon=False)
        for index, letter in enumerate("AB"):
            style.panel_label(axes[0, index], letter)

    metadata = {
        "kind": "early_evidence_by_class",
        "title": "Early evidence by trial class",
        "columns_read": {
            "continuousevidenceprofile": [
                "subject", "condition", "trial_class_name", "sp_design_early",
                "n_trials", "mean_dt_ms", "accuracy",
            ],
            "continuousevidencestats": [
                "term", "measure", "trial_class_name", "sp_design_early",
                "mean_difference", "p", "partial_eta_squared",
                "equivalence_bound",
            ],
        },
        "statistics_source": (
            "continuousevidencestats[term in {class_omnibus_at_level, "
            "class_contrast_at_level, evidence_contrast_within_class}]"
        ),
        "palette": {**style.CLASS_COLORS, "unclassified": style.INK_MUTED},
        "includes_unclassified": True,
        "caveat": (
            "Early evidence is read after 3 of 15 tokens, which is where the "
            "classification rule first looks and where 71% of trials are still "
            "running. Three tokens admit four splits, so this predictor has "
            "exactly four levels and is not continuous; the per-unit "
            "coefficients in `continuousevidence` are two- and four-point "
            "contrasts, and carry `n_predictor_levels` saying so. Every level "
            "is drawn, including the 0-3 split at SP = 0.19 that holds only 12 "
            "trials (counts per level in `continuousevidenceprofile`). A and B are clustered by level rather than drawn as "
            "lines over it, because the claim is a comparison *within* a "
            "level -- the error bars are within-subject across the classes in "
            "that cluster, and the faint connectors carry the weaker "
            "across-level claim. A cluster holding one class makes no such "
            "comparison and carries no bar. "
            "`sum_log_lr_design_early` is exactly "
            "logit(sp_design_early) -- the exact posterior, not the "
            "first-order SumLogLR of Cisek et al. (2009); the two disagree in "
            "sign on this dataset."
        ),
    }
    return fig, metadata


def kernel_panel(ax, tables: BehaviorTableSet) -> None:
    """Weight of each of the first eight token jumps on the choice, All, Fast
    and Slow, with within-participant 95% CIs across jumps. Every weight's
    test against zero is in `reversecorrelationstats`."""
    kernels = tables.analysis("reversecorrelation")
    jumps = sorted(kernels["jump"].unique())
    x = np.array(jumps, dtype=float)
    for condition, colour in (("all", style.INK), ("fast", style.CONDITION_COLORS["fast"]),
                              ("slow", style.CONDITION_COLORS["slow"])):
        group_line(ax, x=x, subject_matrix=_subject_matrix(kernels, x="jump", values="logistic_weight",
                                                           order=jumps, condition=condition),
                   color=colour, label=style.CONDITION_LABELS[condition], error="within_ci95")
    ax.axhline(0, color=style.INK_MUTED, linewidth=0.6, zorder=0)
    ax.set_ylim(-0.2, 3.4)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xticks(jumps)
    ax.set_xlabel("Token jump")
    ax.set_ylabel("Weight on the choice\n(logistic)")
    ax.legend(loc="upper right", frameon=False, handlelength=1.3, handletextpad=0.4, labelspacing=0.3)


def kernel_difference_panel(ax, tables: BehaviorTableSet) -> None:
    """Fast - Slow weight per jump with its registered 95% CI; a marker over
    each jump whose p is below the Bonferroni threshold for the jumps tested."""
    kernel_stats = tables.analysis("reversecorrelationstats")
    differences = kernel_stats.loc[
        (kernel_stats["metric"] == "logistic_weight") & (kernel_stats["condition"] == "fast_vs_slow")
    ].sort_values("jump")
    jumps = differences["jump"].to_numpy(dtype=float)
    means = differences["mean_difference"].to_numpy(dtype=float)
    low = differences["ci_low"].to_numpy(dtype=float)
    high = differences["ci_high"].to_numpy(dtype=float)
    ax.axhline(0, color=style.INK_MUTED, linewidth=0.6, zorder=0)
    ax.errorbar(jumps, means, yerr=[means - low, high - means], color=style.INK, marker="o",
                markersize=4, linewidth=1.4, capsize=2)
    threshold = float(differences["p_threshold"].iloc[0]) if len(differences) else 0.05
    for jump, p_value, top in zip(jumps, differences["p"].to_numpy(dtype=float), high):
        if np.isfinite(p_value) and p_value < threshold:
            ax.text(jump, top + 0.04, "*", ha="center", va="bottom",
                    fontsize=style.SIGNIFICANCE_PT, color=style.INK)
    ax.set_ylim(-0.72, 1.25)
    ax.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax.set_xticks(jumps.astype(int))
    ax.set_xlabel("Token jump")
    ax.set_ylabel("Fast − Slow weight")


def build_reversecorrelation_kernel(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F12: the psychophysical kernel by token jump (A) and the Fast - Slow
    difference per jump (B). B marks the jumps below the Bonferroni threshold
    for the eight tested."""
    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 2, width="double", panel_height_in=3.4)
        kernel_panel(axes[0, 0], tables)
        kernel_difference_panel(axes[0, 1], tables)
        for index, letter in enumerate("AB"):
            style.panel_label(axes[0, index], letter)

    metadata = {
        "kind": "kernel_by_jump",
        "title": "Psychophysical kernel",
        "columns_read": {
            "reversecorrelation": ["subject", "condition", "jump", "logistic_weight"],
            "reversecorrelationstats": [
                "metric", "condition", "jump", "test", "mean_difference",
                "ci_low", "ci_high", "p", "p_threshold", "n_jumps_tested",
                "n_jumps_significant",
            ],
        },
        "statistics_source": "reversecorrelationstats[metric=logistic_weight]",
        "palette": dict(style.CONDITION_COLORS),
        "caveat": (
            "B's markers flag the jumps below the Bonferroni threshold for the "
            "eight jumps tested, not 0.05; at 0.05 jumps 1 and 5 would also be "
            "marked. "
            "Error bars are 95% intervals on the paired difference, taken from "
            "`reversecorrelationstats` -- the standard error of a difference is "
            "`sem_difference`, not the `sem_a`/`sem_b` of the two conditions. "
            "A subject whose logistic fit did not converge is reported as "
            "non-converged in `reversecorrelation` rather than drawn as a "
            "large arbitrary weight."
        ),
    }
    return fig, metadata


_SCALE_LABELS: dict[str, str] = {
    "first_order": "Token lead at\ncommitment (SumLogLR)",
    "exact_log_odds": "Chance of winning at\ncommitment (log odds)",
}


def _profile_matrix(profile: pd.DataFrame, scale: str):
    """Subject × time-bin matrix for one scale, on the bins the analysis tests.

    Display rule: any bin held by at least half the cohort. The omnibus test
    uses a stricter rule (see `TEST_BIN_SUBJECT_FRACTION`) because a
    repeated-measures ANOVA is listwise; the drawn range is therefore wider
    than the tested one.
    """
    wide = profile.loc[profile["scale"] == scale].pivot_table(
        index="subject", columns="time_bin_center_s", values="criterion"
    )
    threshold = int(np.ceil(DISPLAY_BIN_SUBJECT_FRACTION * wide.shape[0]))
    wide = wide.loc[:, wide.notna().sum() >= threshold]
    return wide.columns.to_numpy(dtype=float), wide.to_numpy(dtype=float)


def criterion_profile_panel(ax, tables: BehaviorTableSet, scale: str) -> None:
    """Evidence at commitment against decision time on one scale: observed bin
    means (within-subject 95% CI) and the mean of the per-subject trial-level
    fits (dashed). The slope tests and Fast - Slow bounds are in
    `criterionscalestats` and are quoted in the text.

    Black is the observed series and dark grey the derived one: the condition
    and model palettes both mean something else here.
    """
    fits = tables.analysis("criterionscale")
    centres, matrix = _profile_matrix(tables.analysis("criterionscaleprofile"), scale)
    group_line(ax, x=centres, subject_matrix=matrix, color=style.INK, label="Observed", error="within_ci95")
    # The group mean of the per-subject trial-level fits, not a fit to the
    # binned means, which would weight a sparse late bin like a dense early one.
    scale_fits = fits.loc[(fits["scale"] == scale) & (fits["condition"] == "all")]
    intercept = float(np.nanmean(scale_fits["intercept"]))
    slope = float(np.nanmean(scale_fits["slope"]))
    ax.plot(centres, intercept + slope * centres, color=style.INK_SECONDARY, linewidth=1.6,
            linestyle="--", label="Mean of participant fits")
    ax.set_xlabel("Decision time (s)")
    ax.set_ylabel(_SCALE_LABELS[scale])
    # Limits just outside the drawn CI band, so no band is clipped.
    if scale == "first_order":
        ax.set_ylim(0.15, 1.25)
        ax.set_yticks([0.2, 0.6, 1.0])
    else:
        ax.set_ylim(0.15, 4.95)
        ax.set_yticks([1, 2, 3, 4])
    ax.set_xticks([1, 2, 3])


def criterion_legend(fig, ax) -> None:
    """One legend for the two criterion panels, under the figure: inside a
    panel it covers the late, wide confidence band."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)


def criterion_slope_panel(ax, tables: BehaviorTableSet) -> None:
    """Each participant's criterion slope on the two scales, with the paired
    difference as a Δ bracket. The between-scale correlation is quoted in the
    text."""
    fits = tables.analysis("criterionscale")
    stats_table = tables.analysis("criterionscalestats")
    wide = fits.loc[fits["condition"] == "all"].pivot_table(index="subject", columns="scale", values="slope")
    values_a = wide["first_order"].to_numpy(dtype=float)
    values_b = wide["exact_log_odds"].to_numpy(dtype=float)
    paired_slope(
        ax, values_a=values_a, values_b=values_b,
        label_a="Token lead", label_b="Chance of\nwinning",
        color_a=style.INK, color_b=style.INK_SECONDARY,
        ylabel="Criterion slope (per s)", reference=0.0,
    )
    ax.set_ylim(-0.75, 1.35)
    ax.set_yticks([-0.6, -0.2, 0.2, 0.6, 1.0])
    # Drawn inline rather than via significance_bracket, which scales y by
    # 0.98/1.02 and so misplaces itself on an axis crossing zero.
    difference = stats_table.loc[stats_table["term"] == "slope_difference"]
    if len(difference):
        d = difference.iloc[0]
        top = float(np.nanmax(np.concatenate([values_a, values_b])))
        bracket_y = top + 0.10
        ax.plot([0, 0, 1, 1], [bracket_y - 0.04, bracket_y, bracket_y, bracket_y - 0.04],
                color=style.INK, linewidth=0.8)
        ax.text(0.5, bracket_y + 0.03, f"Δ = {d['estimate']:+.2f} {marker_or_missing(d['p'])}",
                ha="center", va="bottom", fontsize=style.SIGNIFICANCE_PT, color=style.INK)


def build_criterionscale_comparison(
    tables: BehaviorTableSet,
) -> tuple[Figure, dict[str, Any]]:
    """F09: the evidence criterion against decision time, on both scales.

    A and B are the same trials and the same subjects; only the definition of
    "evidence at commitment" differs, so the reversal between them is due to
    the scale. C shows it within subjects.
    """
    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 3, width="double", panel_height_in=3.4)
        criterion_profile_panel(axes[0, 0], tables, "first_order")
        criterion_profile_panel(axes[0, 1], tables, "exact_log_odds")
        criterion_slope_panel(axes[0, 2], tables)
        criterion_legend(fig, axes[0, 0])
        for index, letter in enumerate("ABC"):
            style.panel_label(axes[0, index], letter)

    metadata = {
        "kind": "criterion_scale_comparison",
        "title": "Evidence criterion vs. decision time, on two evidence scales",
        "columns_read": {
            "criterionscale": ["subject", "condition", "scale", "intercept", "slope"],
            "criterionscaleprofile": ["subject", "scale", "time_bin_center_s", "criterion"],
            "criterionscalestats": ["term", "estimate", "p"],
        },
        "statistics_source": "criterionscalestats",
        "caveat": (
            "Both panels are the same trials: every trial whose token log "
            "aligns with the design, with a post-first-token commitment, the "
            "only trials on which either scale is defined. The exact posterior is read off a grid "
            "that coarsens late in a trial, so part of B's positive slope is "
            "discretization; neither scale identifies the sign on its own."
        ),
    }
    return fig, metadata
