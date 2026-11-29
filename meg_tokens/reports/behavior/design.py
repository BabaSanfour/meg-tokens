"""Design-effects figures: F01-F05."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator
from matplotlib.transforms import ScaledTranslation

from meg_tokens.behavior.analyses.design_effects import _session_block_order
from meg_tokens.reports import style
from meg_tokens.reports.annotations import (
    annotate_anova, marker_or_missing,
)
from meg_tokens.reports.behavior._tables import BehaviorTableSet
from meg_tokens.reports.panels import group_line, subject_strip, within_subject_error


def build_summary_cohort(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F01: cohort composition and data quality (supplementary). Counts have a
    meaningful zero, so bars are correct here -- one of the few figures in the
    set where they are.

    Five panels sharing one subject axis, labelled once on the left. Panel E
    absorbs what used to be a separate QC figure: it asked the same question
    of the same rows (how much of each subject\'s data is suspect), and its
    own content was thin -- 22 of 32 subjects have at most one flagged trial.
    Merging it removes a figure and puts the quality counts beside the trial
    counts they should be judged against. The
    earlier version drew the subject list three times at fontsize 5, plotted
    each condition's total and its DT-usable subset as overlapping bars (they
    differ by 13 trials in 16,337, so the overlap conveyed nothing), and put
    motor baseline and accuracy on a shared twinned x-axis in two different
    scopes' colours.
    """
    summary = tables.summary()
    lapses = tables.analysis("lapses")
    extremedt = tables.analysis("extremedt")

    with style.apply_publication_style():
        fig, axes = style.figure_grid(
            1, 6, width="double", panel_height_in=5.4,
            width_ratios=[1.05, 1.05, 0.85, 0.85, 0.85, 0.30],
        )
        for index in range(5):
            style.panel_label(axes[0, index], "ABCDE"[index])

        subjects = summary.sort_values("subject")["subject"].tolist()
        y_positions = np.arange(len(subjects))
        ordered = summary.set_index("subject").loc[subjects]
        dt_trials = (ordered["n_fast_dt_trials"] + ordered["n_slow_dt_trials"]).to_numpy(dtype=float)

        # A -- trials by condition, stacked so the bar length is the subject's
        # total and the split is still readable.
        ax_a = axes[0, 0]
        left = np.zeros(len(subjects))
        for condition in style.CONDITION_ORDER:
            values = ordered[f"n_{condition}_dt_trials"].to_numpy(dtype=float)
            ax_a.barh(
                y_positions, values, left=left, height=0.72,
                color=style.CONDITION_COLORS[condition], label=condition,
            )
            left += values
        ax_a.set_xlabel("Trials")

        # B -- the same totals split by difficulty. Unclassified is drawn, not
        # dropped: it is 43% of trials, and omitting it made B's bars look
        # comparable to A's while covering little more than half the data.
        ax_b = axes[0, 1]
        left = np.zeros(len(subjects))
        for trial_class in style.CLASS_ORDER:
            values = ordered[f"n_{trial_class}_trials"].to_numpy(dtype=float)
            ax_b.barh(
                y_positions, values, left=left, height=0.72,
                color=style.CLASS_COLORS[trial_class], label=trial_class,
            )
            left += values
        class_totals = left.copy()
        ax_b.barh(
            y_positions, dt_trials - class_totals, left=class_totals, height=0.72,
            color=style.SUBJECT_LINE, label="unclassified",
        )
        ax_b.set_xlabel("Trials")

        # C, D -- one quantity per axis, in ink. The previous twinned x-axis
        # implied a relationship between two unrelated per-subject measures,
        # and borrowed the model palette for an accuracy series.
        for index, (column, label, precision) in enumerate(
            (
                ("motor_baseline_ms", "Baseline (ms)", 0),
                ("percent_correct", "Accuracy (%)", 1),
            ),
            start=2,
        ):
            ax = axes[0, index]
            values = ordered[column].to_numpy(dtype=float)
            centre = float(np.nanmean(values))
            # Bars anchored at the cohort mean, not at zero. Neither quantity
            # has a meaningful zero -- from zero every accuracy bar would be
            # ~90% of full length and the spread would vanish, and a bar on a
            # truncated axis misreads as a proportion. Anchored at the mean
            # the zero point is real, the length is the deviation, and the
            # bar end still lands on the subject's value on an absolute axis.
            ax.barh(
                y_positions, values - centre, left=centre, height=0.72,
                color=style.INK_SECONDARY,
            )
            ax.axvline(centre, color=style.INK, linewidth=0.8)
            ax.text(
                centre, 1.0, f"mean {centre:.{precision}f}", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=style.ANNOTATION_PT, color=style.INK_SECONDARY,
            )
            # Smaller than the rc default: at this panel width the two labels
            # run into each other at 16pt.
            ax.set_xlabel(label)
            if column == "motor_baseline_ms":
                # Two well-separated anchors; the automatic 400/480/560
                # sequence merged into what looked like one long number.
                ax.set_xticks([400, 550])
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3))

        # E -- flagged trials, on a broken x-axis. One subject contributes 27
        # of the 59 extremes; on a single 0-27 scale every other subject's
        # one-to-three trials collapse against the axis. The break sits at
        # 11/25 rather than 5/20 because the second-largest total is 10, and
        # a 5-20 break would have stranded it in the gap.
        flags = (
            lapses.loc[lapses["condition"] == "all"]
            .set_index("subject")
            .reindex(subjects)
        )
        extreme = extremedt.set_index("subject").reindex(subjects)
        # The two halves are their own grid columns rather than a subgridspec
        # carved out of one: adding axes after the fact leaves
        # constrained_layout unaware of them and it collapses the legend into
        # the panels.
        ax_lo, ax_hi = axes[0, 4], axes[0, 5]

        series = (
            (extreme["n_extreme_dt"], style.QC_LABELS["extreme_dt"],
             dict(color=style.QC_COLORS["extreme_dt"])),
            (flags["n_lapse_trials"], style.QC_LABELS["lapse"],
             dict(color=style.QC_COLORS["lapse"])),
            (extreme["n_negative_dt"], style.QC_LABELS["anticipation"],
             dict(color=style.QC_COLORS["anticipation"])),
        )
        for ax in (ax_lo, ax_hi):
            left = np.zeros(len(subjects))
            for values, label, kwargs in series:
                counts = values.to_numpy(dtype=float)
                bars = ax.barh(y_positions, counts, left=left, height=0.72,
                               label=label if ax is ax_lo else None, **kwargs)
                # A zero-width bar still draws its edge, which put a black
                # tick at the end of every lapse segment for the 28 subjects
                # with no anticipation -- a mark for a count of nothing.
                for patch, count in zip(bars.patches, counts):
                    if count == 0:
                        patch.set_linewidth(0)
                left += counts
        ax_lo.set_xlim(0, 11)
        ax_lo.set_xticks([0, 5, 10])
        ax_hi.set_xlim(25, float(left.max()) + 1)
        ax_hi.set_xticks([27])
        ax_lo.spines["right"].set_visible(False)
        ax_hi.spines["left"].set_visible(False)
        ax_hi.tick_params(left=False)
        ax_lo.set_xlabel("Flagged", loc="left")

        # Break marks straddling the two facing spines. A fixed-size marker
        # keeps their physical angle identical even though the two axes have
        # very different widths; line segments in transAxes coordinates made
        # the mark on the narrow right half visibly steeper.
        break_marker = [(-1, -0.45), (1, 0.45)]
        # Pull the two marks four points into the inter-axis gap and keep them
        # compact, leaving only the smallest clean separation between them.
        for ax, x, shift_pt in ((ax_lo, 1.0, 4.0), (ax_hi, 0.0, -4.0)):
            break_transform = ax.transAxes + ScaledTranslation(
                shift_pt / 72.0, 0.0, fig.dpi_scale_trans
            )
            ax.plot(
                [x], [0.0], marker=break_marker, markersize=10,
                linestyle="none", transform=break_transform,
                color=style.INK, markeredgewidth=1.0,
                clip_on=False, zorder=5,
            )

        for index, ax in enumerate(
            [axes[0, 0], axes[0, 1], axes[0, 2], axes[0, 3], ax_lo, ax_hi]
        ):
            ax.set_ylim(-0.8, len(subjects) - 0.2)
            ax.set_yticks(y_positions)
            # Subject labels once, on the leftmost panel only.
            ax.set_yticklabels(subjects if index == 0 else [], fontsize=style.DENSE_PT)
        # One figure-level key in five columns and exactly two rows. Matplotlib
        # fills down columns, which gives the requested vertical pairs:
        # fast/slow, easy/ambiguous, misleading/unclassified,
        # anticipation/lapse, then extreme DT alone at the far right.
        handles_by_label = {}
        for legend_ax in (axes[0, 0], axes[0, 1], ax_lo):
            panel_handles, panel_labels = legend_ax.get_legend_handles_labels()
            handles_by_label.update(zip(panel_labels, panel_handles))
        column_major_order = [
            "fast", "slow", "easy", "ambiguous",
            "misleading", "unclassified",
            style.QC_LABELS["anticipation"], style.QC_LABELS["lapse"],
            style.QC_LABELS["extreme_dt"],
        ]
        fig.legend(
            [handles_by_label[label] for label in column_major_order],
            column_major_order,
            loc="outside lower center", ncol=5,
            frameon=False, handlelength=1.2,
            columnspacing=1.4, handletextpad=0.45,
        )

        # Retention belongs in the caveat, not the title: spelled out here the
        # suptitle is wider than the figure and clips at both ends.
        retained = 100.0 * dt_trials.sum() / float(
            (ordered["n_fast_trials"] + ordered["n_slow_trials"]).sum()
        )
        fig.suptitle(
            f"Cohort overview ({len(subjects)} subjects, "
            f"{int(dt_trials.sum()):,} task trials)"
        )

    metadata = {
        "kind": "cohort_overview",
        "title": "Dataset overview",
        "columns_read": {
            "summary": [
                "subject", "motor_baseline_ms", "n_fast_trials", "n_slow_trials",
                "n_fast_dt_trials", "n_slow_dt_trials", "n_never_started_trials",
                "n_easy_trials", "n_ambiguous_trials", "n_misleading_trials", "percent_correct",
            ],
            # Panel E's quality census.
            "lapses": ["subject", "condition", "n_lapse_trials"],
            "extremedt": ["subject", "n_extreme_dt", "n_negative_dt"],
        },
        "statistics_source": "none (descriptive)",
        "n_extreme": int(extreme["n_extreme_dt"].sum()),
        "n_lapse": int(flags["n_lapse_trials"].sum()),
        "n_negative_dt": int(extreme["n_negative_dt"].sum()),
        "caveat": (
            "Nothing is removed on the basis of panel E. Every extreme "
            "decision time is slow-side; there are no fast-side extremes, and "
            "none of the negative decision times reaches the 5 MAD threshold."
        ),
        "dt_retention_percent": round(retained, 2),
        "unclassified_percent": round(
            100.0 * float(dt_trials.sum() - class_totals.sum()) / float(dt_trials.sum()), 1
        ),
        "palette": {**style.CLASS_COLORS, "unclassified": style.SUBJECT_LINE,
                    **style.QC_COLORS},
    }
    return fig, metadata


# F02-F04 and F19 share these panel functions, so the separate figures (for
# slides) and the combined one (for written reports) always match. The panels
# carry data, axes, legends and significance markers only; slopes, intervals
# and bounds are quoted in the text or caption.

_SIDE_MEASURES = (
    ("choice_proportion", "proportion_left_choices", "proportion_right_choices",
     "Left − right choice proportion"),
    ("decision_time", "mean_left_dt_ms", "mean_right_dt_ms", "Left − right decision time (ms)"),
    ("accuracy", "accuracy_left", "accuracy_right", "Left − right accuracy"),
)


def _order_panel(ax, order: pd.DataFrame, order_stats: pd.DataFrame) -> None:
    """Slow - Fast decision time by starting condition, with the tests.

    The order groups are not conditions, so they are drawn in neutral ink
    rather than the condition hues.
    """
    groups = {
        first: order.loc[order["first_condition"] == first, "slow_minus_fast_dt_ms"].to_numpy(dtype=float)
        for first in ("fast", "slow")
    }
    subject_strip(
        ax, groups=groups,
        colors={"fast": style.INK_SECONDARY, "slow": style.INK_SECONDARY},
        reference=0.0, ylabel="Slow − Fast decision time (ms)",
    )
    ax.set_xticklabels(["Fast\nfirst", "Slow\nfirst"])
    ax.set_xlim(-0.45, 1.45)
    rows = order_stats.loc[order_stats["measure"] == "slow_minus_fast_dt_ms"]
    finite = np.concatenate([values[np.isfinite(values)] for values in groups.values()])
    low, high = float(finite.min()), float(finite.max())
    span = high - low
    within = rows.loc[rows["test"] == "one_sample_vs_zero"].set_index("label_a")
    for position, first in enumerate(("fast", "slow")):
        key = f"first_{first}"
        if key in within.index:
            ax.text(
                position, high + 0.04 * span, marker_or_missing(within.loc[key, "p"]),
                ha="center", va="bottom", fontsize=style.SIGNIFICANCE_PT, color=style.INK,
            )
    between = rows.loc[rows["test"] == "welch_t_test"]
    bracket = high + 0.20 * span
    if len(between):
        r = between.iloc[0]
        ax.plot(
            [0, 0, 1, 1], [bracket - 0.02 * span, bracket, bracket, bracket - 0.02 * span],
            color=style.INK, linewidth=0.8,
        )
        ax.text(
            0.5, bracket + 0.01 * span,
            f"Δ = {abs(r['mean_difference']):.0f} ms {marker_or_missing(r['p'])}",
            ha="center", va="bottom", fontsize=style.SIGNIFICANCE_PT, color=style.INK,
        )
    ax.set_ylim(low - 0.06 * span, bracket + 0.12 * span)
    ax.yaxis.set_major_locator(MultipleLocator(200))


def _side_panel(ax, side: pd.DataFrame, side_stats: pd.DataFrame, measure: str,
                column_a: str, column_b: str, ylabel: str) -> None:
    """Per-subject left - right difference over all trials, Fast and Slow.

    Left - right, not left and right: the two choice proportions sum to one,
    and the paired difference is what every test uses.
    """
    conditions = ("all", "fast", "slow")
    values = {}
    for condition in conditions:
        subset = side.loc[side["condition"] == condition]
        values[condition] = (subset[column_a] - subset[column_b]).to_numpy(dtype=float)
    subject_strip(
        ax, groups=values,
        colors={"all": style.INK, "fast": style.CONDITION_COLORS["fast"], "slow": style.CONDITION_COLORS["slow"]},
        reference=0.0, ylabel=ylabel,
    )
    ax.set_xticklabels(["All", "Fast", "Slow"])
    ax.set_xlim(-0.5, 2.5)
    for position, condition in enumerate(conditions):
        row = side_stats.loc[(side_stats["measure"] == measure) & (side_stats["condition"] == condition)]
        if len(row):
            ax.text(
                position, 1.01, marker_or_missing(row.iloc[0]["p"]),
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=style.ANNOTATION_PT, color=style.INK,
            )


def _block_panel(ax, trials: pd.DataFrame) -> None:
    """Decision time over the four blocks of each condition.

    Every subject runs four Fast and four Slow blocks, so indexing by the n-th
    block of each condition keeps all 32 subjects at every point.
    """
    trials = trials.copy()
    trials["block_position"] = _session_block_order(trials)
    trials["nth_block"] = trials.groupby(["subject", "condition"])["block_position"].transform(
        lambda values: values.rank(method="dense")
    )
    for condition, label in (("fast", "Fast"), ("slow", "Slow")):
        means = trials.loc[trials["condition"] == condition].pivot_table(
            index="subject", columns="nth_block", values="dt_ms", aggfunc="mean",
        )
        group_line(
            ax, x=means.columns.to_numpy(dtype=float), subject_matrix=means.to_numpy(dtype=float),
            color=style.CONDITION_COLORS[condition], label=label, error="within_ci95",
        )
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Block of each condition")
    ax.set_ylabel("Mean decision time (ms)")
    ax.legend(loc="lower left", frameon=False)


def _decile_panel(ax, deciles: pd.DataFrame) -> None:
    """Decision time across each block in tenths, observed and class-adjusted.

    Trial class is not spread evenly through a block, so part of the profile is
    the schedule. The class-adjusted line removes each subject's per-class mean
    and adds back their grand mean (`withinblockdecile`).
    """
    pooled = deciles.loc[deciles["condition"] == "all"]
    for column, colour, label, linestyle in (
        ("dt_ms", style.INK, "Observed", "-"),
        ("dt_class_adjusted_ms", style.INK_MUTED, "Adjusted for trial class", "--"),
    ):
        means = pooled.pivot_table(index="subject", columns="decile", values=column, aggfunc="mean")
        group_line(
            ax, x=means.columns.to_numpy(dtype=float), subject_matrix=means.to_numpy(dtype=float),
            color=colour, label=label, error="within_ci95",
        )
        ax.get_lines()[-1].set_linestyle(linestyle)
    ax.set_xticks([1, 5, 10])
    ax.yaxis.set_major_locator(MultipleLocator(100))
    ax.set_xlabel("Tenth of the block")
    ax.set_ylabel("Mean decision time (ms)")
    ax.legend(loc="upper left", frameon=False)


def build_conditionorder_balance(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F02: the Slow-Fast effect split by which condition a subject started on.

    The within-group tests are what the design needs: the effect must hold in
    both order groups. The between-group Welch test is kept as a bracket, but
    at n = 15 vs 17 its 90% interval (in `conditionorderstats`) is as wide as
    the whole Slow-Fast effect, so its null is not read as balance.
    """
    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 1, width=3.0, panel_height_in=3.8)
        _order_panel(axes[0, 0], tables.analysis("conditionorder"), tables.analysis("conditionorderstats"))
    order_stats = tables.analysis("conditionorderstats")
    within_rows = order_stats.loc[
        (order_stats["measure"] == "slow_minus_fast_dt_ms") & (order_stats["test"] == "one_sample_vs_zero")
    ]
    within = {
        str(r["label_a"]).removeprefix("first_"): {"mean": float(r["mean"]), "p": float(r["p"])}
        for _, r in within_rows.iterrows()
    }

    metadata = {
        "kind": "between_subject_balance_check",
        "title": "First-block counterbalancing",
        "columns_read": {
            "conditionorder": ["subject", "first_condition", "slow_minus_fast_dt_ms"],
            "conditionorderstats": ["measure", "label_a", "label_b", "n_a", "n_b", "mean_a", "mean_b", "t", "p", "df"],
        },
        "statistics_source": "conditionorderstats",
        "within_group_vs_zero": within,
        "caveat": (
            "Between-group comparison is underpowered (n = 15 vs 17): it excludes "
            "only order effects larger than ~116 ms, comparable to the Slow-Fast "
            "effect itself. Read the within-group tests, not the between-group null."
        ),
    }
    return fig, metadata


def build_choiceside_asymmetry(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F03: left-minus-right asymmetry in choice, decision time, and accuracy."""
    side = tables.analysis("choiceside")
    side_stats = tables.analysis("choicesidestats")
    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 3, width="double", panel_height_in=3.4)
        for index, (measure, column_a, column_b, ylabel) in enumerate(_SIDE_MEASURES):
            _side_panel(axes[0, index], side, side_stats, measure, column_a, column_b, ylabel)
            style.panel_label(axes[0, index], "ABC"[index])

    metadata = {
        "kind": "asymmetry_difference",
        "title": "Left/right choice, DT, and accuracy asymmetry",
        "columns_read": {
            "choiceside": [
                "subject", "condition", "proportion_left_choices", "proportion_right_choices",
                "mean_left_dt_ms", "mean_right_dt_ms", "accuracy_left", "accuracy_right",
            ],
            "choicesidestats": ["measure", "condition", "mean_difference", "t", "p", "df", "cohens_dz"],
        },
        "statistics_source": "choicesidestats",
        "caveat": (
            "Choice proportion left and right are complements, so only the "
            "difference is informative; the left-minus-right form is plotted "
            "for all three measures so the panels read the same way."
        ),
    }
    return fig, metadata


def build_timeontask_drift(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F04: session (block-order) and within-block drift.

    A and B show group means with within-subject 95% CI rather than subject
    traces: the traces spanned ~500-2300 ms and buried both the trend and the
    band. The per-subject slopes and their Fast - Slow intervals are in
    `timeontaskstats` and are quoted in the text, not drawn.
    """
    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 2, width="double", panel_height_in=3.4)
        _block_panel(axes[0, 0], tables.trial_features())
        _decile_panel(axes[0, 1], tables.analysis("withinblockdecile"))
        for index, letter in enumerate("AB"):
            style.panel_label(axes[0, index], letter)

    metadata = {
        "kind": "trend_and_coefficient",
        "title": "Session and within-block drift",
        "columns_read": {
            # `run` and `initial_time_ms` are read transitively, by
            # `run` and `initial_time_ms` are read transitively, by
            # `_session_block_order`.
            "trialfeatures": [
                "subject", "condition", "run", "run_trial_index",
                "initial_time_ms", "dt_ms",
            ],
            "timeontaskstats": [
                "term", "condition", "mean", "mean_difference", "t", "p", "df", "cohens_dz",
            ],
            "withinblockdecile": [
                "subject", "condition", "decile", "dt_ms", "dt_class_adjusted_ms",
            ],
        },
        "statistics_source": "timeontaskstats",
    }
    return fig, metadata


def build_designchecks_summary(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F19: F02-F04 in one figure for written reports.

    Condition order (A), left - right choice proportion, decision time and
    accuracy (B-D), decision time over the blocks of each condition (E) and
    across each block (F), drawn by the same panel functions as F02-F04.
    """
    side = tables.analysis("choiceside")
    side_stats = tables.analysis("choicesidestats")
    with style.apply_publication_style():
        fig = Figure(figsize=(8.6, 6.4), layout="constrained")
        top, bottom = fig.subfigures(2, 1, hspace=0.04)
        ax_order, *ax_side = top.subplots(1, 4, gridspec_kw={"width_ratios": (0.75, 1, 1, 1)})
        ax_block, ax_decile = bottom.subplots(1, 2)
        _order_panel(ax_order, tables.analysis("conditionorder"), tables.analysis("conditionorderstats"))
        for ax, (measure, column_a, column_b, ylabel) in zip(ax_side, _SIDE_MEASURES):
            _side_panel(ax, side, side_stats, measure, column_a, column_b, ylabel)
        _block_panel(ax_block, tables.trial_features())
        _decile_panel(ax_decile, tables.analysis("withinblockdecile"))
        for ax, letter in zip([ax_order, *ax_side, ax_block, ax_decile], "ABCDEF"):
            style.panel_label(ax, letter)

    metadata = {
        "kind": "design_checks_summary",
        "title": "Condition order, response side and time on task",
        "columns_read": {
            "conditionorder": ["subject", "first_condition", "slow_minus_fast_dt_ms"],
            "conditionorderstats": ["measure", "test", "label_a", "mean_difference", "p"],
            "choiceside": [
                "subject", "condition", "proportion_left_choices", "proportion_right_choices",
                "mean_left_dt_ms", "mean_right_dt_ms", "accuracy_left", "accuracy_right",
            ],
            "choicesidestats": ["measure", "condition", "p"],
            "trialfeatures": ["subject", "condition", "run", "run_trial_index", "initial_time_ms", "dt_ms"],
            "withinblockdecile": ["subject", "condition", "decile", "dt_ms", "dt_class_adjusted_ms"],
        },
        "statistics_source": "conditionorderstats, choicesidestats",
    }
    return fig, metadata


def _additive_bound_text(contrasts: pd.DataFrame) -> str | None:
    """'[-54, +36] ms' for the easy-vs-misleading additive interaction."""
    row = contrasts.loc[contrasts["term"] == "additive_interaction_ms"]
    if not len(row):
        return None
    r = row.iloc[0]
    if not (np.isfinite(r["ci_low"]) and np.isfinite(r["ci_high"])):
        return None
    return f"[{r['ci_low']:+.0f}, {r['ci_high']:+.0f}] ms"


def build_conditionclass_anova(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F05: decision time and accuracy across condition x difficulty.

    The title states what was measured, not what was found: an earlier version
    read 'no interaction on either measure', which asserted absence from
    p > .05. The interaction is reported on the log scale, where it asks the
    question the condition effect actually poses -- whether Fast/Slow scales
    every difficulty by the same factor -- and the per-class factors are drawn
    on panel A so the positive form of that claim is visible.
    """
    cells = tables.analysis("conditionclass")
    cell_stats = tables.analysis("conditionclassstats")
    # Stretch factors and the additive-interaction bound are read from
    # `conditionclasscontrasts`, not derived here: they are the numbers the
    # write-up argues from, so the figure renders them rather than defining
    # them.
    contrasts = tables.analysis("conditionclasscontrasts")

    stretch = contrasts.loc[contrasts["term"] == "stretch_factor"].set_index(
        "trial_class_name"
    )
    factors = [
        float(stretch.loc[class_name, "estimate"])
        if class_name in stretch.index
        else float("nan")
        for class_name in style.CLASS_ORDER
    ]

    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 2, width="double", panel_height_in=3.6)
        # Decision time is annotated from the log-scale ANOVA even though the
        # axis stays in milliseconds: the panel is read in ms, but the effect
        # being tested is multiplicative.
        panels = (
            ("mean_dt_ms", "log_mean_dt_ms", "Decision time (ms)"),
            ("accuracy", "accuracy", "Accuracy"),
        )
        for index, (measure, stat_measure, ylabel) in enumerate(panels):
            ax = axes[0, index]
            style.panel_label(ax, "AB"[index])
            # Group means with within-subject 95% CI bands, no subject traces.
            # The paired design removes between-subject spread, so the traces
            # showed variability the test does not use -- and they forced a
            # y-range four times wider than the effect, which hid both the
            # condition gap and the band itself.
            plotted_low, plotted_high = [], []
            for condition in style.CONDITION_ORDER:
                subject_matrix = cells.loc[cells["condition"] == condition].pivot(
                    index="subject", columns="trial_class_name", values=measure
                )[list(style.CLASS_ORDER)].to_numpy(dtype=float)
                group_line(
                    ax, x=np.arange(3), subject_matrix=subject_matrix,
                    color=style.CONDITION_COLORS[condition], label=condition,
                    error="within_ci95",
                )
                mean = np.nanmean(subject_matrix, axis=0)
                band = within_subject_error(subject_matrix, kind="ci95")
                plotted_low.append(np.nanmin(mean - band))
                plotted_high.append(np.nanmax(mean + band))
            if measure == "accuracy":
                ax.axhline(0.5, color=style.INK_MUTED, linewidth=0.7, linestyle="--")
                # x in axes fraction, y in data units, so the label tracks the
                # 0.5 line rather than a fixed height in the panel.
                ax.text(
                    0.01, 0.515, "chance", transform=ax.get_yaxis_transform(),
                    ha="left", va="bottom", fontsize=style.ANNOTATION_PT, color=style.INK_SECONDARY,
                )
            ax.set_xticks(np.arange(3))
            ax.set_xticklabels(style.CLASS_ORDER)
            # Category axes carry no data between the ticks, so the padding is
            # dead space. Keep only enough that the end markers clear the
            # spines -- narrowing the range also spreads the tick labels
            # further apart in pixels, which is what stops them colliding.
            ax.set_xlim(-0.15, 2.15)
            ax.set_ylabel(ylabel)
            # Limits track what is actually drawn -- the mean +- CI band, not
            # every subject cell -- plus a small buffer, so nothing touches a
            # spine and no empty canvas is left above or below.
            low, high = float(min(plotted_low)), float(max(plotted_high))
            if measure == "accuracy":
                ax.set_ylim(low - 0.03, high + 0.03)
                ax.set_yticks([0.4, 0.6, 0.8, 1.0])
            else:
                # Rounded outward to a 25 ms grid (currently 936-1547 ms
                # plotted -> 925-1550), then 75 ms of extra floor to hold the
                # stretch-factor row: without it the label lands on the Fast
                # easy point, which sits near the bottom of this range.
                ax.set_ylim(
                    np.floor(low / 25.0) * 25.0 - 75.0,
                    np.ceil(high / 25.0) * 25.0,
                )
                ax.set_yticks([1000, 1250, 1500])
            rows = cell_stats.loc[cell_stats["measure"] == stat_measure]
            if index == 0:
                # The log-scale interaction is null, and the figure's claim is
                # that condition *scales* rather than shifts -- so the
                # interaction line carries the bound on the leftover additive
                # effect instead of an 'n.s.' that reports only a failure to
                # reject. Accuracy's nulls in B keep the marker: their
                # partial eta squared already conveys the magnitude, and no
                # millisecond bound applies to a proportion.
                annotate_anova(
                    ax, rows, loc="lower right", y=0.16,
                    bounds={"condition_x_trial_class": _additive_bound_text(contrasts)},
                )
            else:
                annotate_anova(ax, rows, loc="lower left")

        if len(factors) == len(style.CLASS_ORDER) and np.all(np.isfinite(factors)):
            # One factor per category, sitting under its own x position -- a
            # single run of numbers left the reader to guess the mapping.
            ax_a = axes[0, 0]
            # Three decimals, not two. The factors span 1.117-1.126, and the
            # claim being made is that they are indistinguishable -- but at two
            # decimals easy rounds to 1.13 while the other two round to 1.12,
            # so a 0.009 spread reads as a visible step. The rounding boundary
            # made the figure argue against its own result.
            for position, value in enumerate(factors):
                ax_a.text(
                    position, 0.015, f"{value:.3f}",
                    transform=ax_a.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=style.ANNOTATION_PT, color=style.INK_SECONDARY,
                )
            # Label sits on its own line above the row: at this x-range there
            # is no room beside the first category without overprinting it.
            ax_a.text(
                0.02, 0.075, "Slow ÷ Fast", transform=ax_a.transAxes,
                ha="left", va="bottom", fontsize=style.ANNOTATION_PT, color=style.INK_SECONDARY,
            )

        # fontsize matches F06, F07, F08. Placement does not: those three use
        # "lower right", which here is exactly where misleading accuracy
        # lands (~0.37). Upper right is the corner that is actually empty for
        # this data shape, which is the rule those figures were following.
        axes[0, 1].legend(loc="upper right")
        fig.suptitle("Decision time and accuracy by condition and difficulty")
        # Trim the default outer margins; the panels carry their own padding.
        engine = fig.get_layout_engine()
        if engine is not None:
            engine.set(w_pad=0.01, h_pad=0.01, wspace=0.02, hspace=0.02)

    metadata = {
        "kind": "factorial_interaction",
        "title": "Condition x difficulty",
        "columns_read": {
            "conditionclass": ["subject", "condition", "trial_class_name", "mean_dt_ms", "accuracy"],
            # `annotate_anova` renders the effect size and marker only; F, df
            # and n stay in the derivative and the sidecar's statistics source.
            "conditionclassstats": ["measure", "effect", "partial_eta_squared", "p"],
            "conditionclasscontrasts": ["term", "trial_class_name", "estimate", "ci_low", "ci_high"],
        },
        "statistics_source": "conditionclassstats",
        "stretch_factors": {
            class_name: factor for class_name, factor in zip(style.CLASS_ORDER, factors)
        },
        "palette": dict(style.CONDITION_COLORS),
    }
    return fig, metadata
