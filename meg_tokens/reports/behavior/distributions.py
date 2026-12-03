"""Decision-time and SPD distribution figures: F06, F07, F08."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats as scipy_stats
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from meg_tokens.reports import style
from meg_tokens.reports.annotations import marker_or_missing, stat_from_row
from meg_tokens.reports.behavior._tables import BehaviorTableSet
from meg_tokens.reports.panels import quantile_function, raincloud

_QUANTILE_PROBABILITIES = (0.10, 0.25, 0.50, 0.75, 0.90)
_QUANTILE_COLUMNS = ("q10", "q25", "q50", "q75", "q90")


def _condition_rows(tables: BehaviorTableSet):
    dtdistribution = tables.analysis("dtdistribution")
    return dtdistribution.loc[
        (dtdistribution["stratum_type"] == "condition")
        & (dtdistribution["stratum"].isin(style.CONDITION_ORDER))
    ]


def _aligned_quantiles(rows, order, labels) -> dict[str, np.ndarray]:
    """Quantile matrices per stratum, rows aligned on the participants present
    in every stratum (the within-participant interval needs paired rows)."""
    frames = {name: rows.loc[rows["stratum"] == name].set_index("subject")[list(_QUANTILE_COLUMNS)] for name in order}
    common = sorted(set.intersection(*(set(frame.index) for frame in frames.values())))
    return {labels[name]: frames[name].loc[common].to_numpy(dtype=float) for name in order}


def _class_rows(tables: BehaviorTableSet):
    dtdistribution = tables.analysis("dtdistribution")
    return dtdistribution.loc[
        (dtdistribution["stratum_type"] == "class")
        & (dtdistribution["stratum"].isin(style.CLASS_ORDER))
    ]


def _bracket(ax, x_a: float, x_b: float, y: float, height: float, text: str) -> None:
    """A Δ bracket between two categories: the line, then 'Δ = value marker'."""
    ax.plot([x_a, x_a, x_b, x_b], [y - height, y, y, y - height], color=style.INK, linewidth=0.8)
    ax.text((x_a + x_b) / 2, y + 0.3 * height, text, ha="center", va="bottom",
            fontsize=style.SIGNIFICANCE_PT, color=style.INK)


def condition_quantile_panel(ax, tables: BehaviorTableSet) -> None:
    """Fast and Slow decision-time quantiles (vincentized), with the q10, q50
    and q90 contrasts marked beside the quantile they test.

    The finding is that the gap between the curves widens with the quantile.
    The coefficient-of-variation comparison that separates a stretch from a
    fixed delay is in `dtgeometry` and is quoted in the text.
    """
    rows = _condition_rows(tables)
    stats_rows = tables.analysis("dtdistributionstats")
    contrast_stats = stats_rows.loc[
        (stats_rows["stratum_type"] == "condition") & (stats_rows["contrast"] == "fast_vs_slow")
    ]
    subject_quantiles = _aligned_quantiles(rows, style.CONDITION_ORDER, style.CONDITION_LABELS)
    colors = {style.CONDITION_LABELS[c]: style.CONDITION_COLORS[c] for c in style.CONDITION_ORDER}
    # A little past 2000 ms so the q90 marker stays inside the panel.
    display_range = (500, 2200)
    right_ends = quantile_function(ax, probabilities=_QUANTILE_PROBABILITIES,
                                   subject_quantiles=subject_quantiles, colors=colors)
    for probability, metric in (0.10, "q10"), (0.50, "q50"), (0.90, "q90"):
        row = contrast_stats.loc[contrast_stats["metric"] == metric]
        if not len(row):
            continue
        column = _QUANTILE_COLUMNS.index(metric)
        # Just past the end of the rightmost bar, so the marker never sits on it.
        x_right = max(ends[column] for ends in right_ends.values())
        ax.text(x_right + 30, probability,
                marker_or_missing(stat_from_row(row.iloc[0], label=metric).p),
                ha="left", va="center", fontsize=style.ANNOTATION_PT, color=style.INK)
    ax.set_xlim(*display_range)
    ax.set_xticks([500, 1000, 1500, 2000])
    ax.set_xlabel("Decision time (ms)")
    ax.legend(loc="lower right", frameon=False)


def condition_means_panel(ax, tables: BehaviorTableSet) -> None:
    """Participant mean decision time in Fast and Slow, with the paired contrast.

    Connectors in light grey go the group direction (Slow slower); dark grey
    ones are participants who go the other way.
    """
    rows = _condition_rows(tables)
    groupstats = tables.group_statistics()
    fast = rows.loc[rows["stratum"] == "fast"].set_index("subject")["mean"]
    slow = rows.loc[rows["stratum"] == "slow"].set_index("subject")["mean"]
    index = fast.index.intersection(slow.index)
    fast_values, slow_values = fast.loc[index].to_numpy(dtype=float), slow.loc[index].to_numpy(dtype=float)
    raincloud(
        ax, groups={"Fast": fast_values, "Slow": slow_values},
        colors={"Fast": style.CONDITION_COLORS["fast"], "Slow": style.CONDITION_COLORS["slow"]},
        ylabel="Participant mean decision time (ms)",
        increase_color=style.SUBJECT_LINE, decrease_color=style.INK_SECONDARY,
    )
    contrast = groupstats.loc[
        (groupstats["analysis"] == "decision_time") & (groupstats["contrast"] == "fast_vs_slow")
    ]
    if len(contrast) and fast_values.size:
        result = stat_from_row(contrast.iloc[0], label="mean")
        top = float(max(fast_values.max(), slow_values.max()))
        span = top - float(min(fast_values.min(), slow_values.min()))
        bracket_y = top + 0.08 * span
        # The stored contrast is Fast minus Slow; the bracket reads right minus
        # left (Slow - Fast), as in F07, with a Unicode minus.
        value = f"{-result.mean:+.0f}".replace("-", "−")
        _bracket(ax, 0, 1, bracket_y, 0.02 * span, f"Δ = {value} ms {marker_or_missing(result.p)}")
        ax.set_ylim(top=bracket_y + 0.14 * span)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))


def class_means_panel(ax, tables: BehaviorTableSet) -> None:
    """Participant mean decision time by trial class, with the three paired
    contrasts on those means as brackets (`groupstats`, analysis
    decision_time, primary view).

    Every bracket reads right-hand class minus left-hand class in the panel
    order Easy, Ambiguous, Misleading, so its sign says which is slower. The
    stored rows are first-named minus second-named, so the sign is flipped
    here; nothing is recomputed.
    """
    rows = _class_rows(tables)
    groupstats = tables.group_statistics()
    contrasts = groupstats.loc[
        (groupstats["analysis"] == "decision_time") & (groupstats["view"] == "primary")
    ].set_index("contrast")
    # One row per participant, the same participants in every class, so the
    # lines raincloud draws join each participant's own means.
    wide = rows.pivot_table(index="subject", columns="stratum", values="mean")
    wide = wide[list(style.CLASS_ORDER)].dropna().sort_index()
    means = {style.CLASS_LABELS[name]: wide[name].to_numpy(dtype=float) for name in style.CLASS_ORDER}
    raincloud(
        ax, groups=means,
        colors={style.CLASS_LABELS[name]: style.CLASS_COLORS[name] for name in style.CLASS_ORDER},
        ylabel="Participant mean decision time (ms)",
        increase_color=style.SUBJECT_LINE, decrease_color=style.INK_SECONDARY,
    )
    for label in ax.get_xticklabels():
        label.set_rotation(20)
        label.set_ha("right")
    top = float(max(values.max() for values in means.values()))
    span = top - float(min(values.min() for values in means.values()))
    pairs = (("easy", "ambiguous"), ("ambiguous", "misleading"), ("easy", "misleading"))
    for offset, (left, right) in enumerate(pairs):
        key = f"{left}_vs_{right}"
        if key not in contrasts.index:
            continue
        row = contrasts.loc[key]
        right_minus_left = -float(row["mean_difference"])
        value = f"{right_minus_left:+.0f}".replace("-", "−")
        _bracket(ax, style.CLASS_ORDER.index(left), style.CLASS_ORDER.index(right),
                 top + (0.08 + 0.13 * offset) * span, 0.02 * span,
                 f"Δ = {value} ms {marker_or_missing(row['p'])}")
    ax.set_ylim(top=top + (0.08 + 0.13 * len(pairs)) * span)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))


def class_quantile_panel(ax, tables: BehaviorTableSet) -> None:
    """Decision-time quantiles (vincentized) for each trial class, with the
    misleading-versus-ambiguous contrast at q10, q50 and q90 marked beside the
    percentile it tests (`dtdistributionstats`)."""
    rows = _class_rows(tables)
    subject_quantiles = _aligned_quantiles(rows, style.CLASS_ORDER, style.CLASS_LABELS)
    right_ends = quantile_function(
        ax, probabilities=_QUANTILE_PROBABILITIES, subject_quantiles=subject_quantiles,
        colors={style.CLASS_LABELS[name]: style.CLASS_COLORS[name] for name in style.CLASS_ORDER},
    )
    stats_rows = tables.analysis("dtdistributionstats")
    contrast_stats = stats_rows.loc[
        (stats_rows["stratum_type"] == "class") & (stats_rows["contrast"] == "ambiguous_vs_misleading")
    ]
    for probability, metric in (0.10, "q10"), (0.50, "q50"), (0.90, "q90"):
        row = contrast_stats.loc[contrast_stats["metric"] == metric]
        if not len(row):
            continue
        column = _QUANTILE_COLUMNS.index(metric)
        x_right = max(right_ends[style.CLASS_LABELS[name]][column] for name in ("ambiguous", "misleading"))
        ax.text(x_right + 30, probability, marker_or_missing(stat_from_row(row.iloc[0], label=metric).p),
                ha="left", va="center", fontsize=style.ANNOTATION_PT, color=style.INK)
    # Past 2000 ms so the q90 whiskers and marker clear the edge.
    ax.set_xlim(500, 2350)
    ax.set_xticks([500, 1000, 1500, 2000])
    ax.set_xlabel("Decision time (ms)")
    ax.legend(loc="lower right", frameon=False, handlelength=1.3, handletextpad=0.4, labelspacing=0.3)


def spd_cumulative_panel(ax, tables: BehaviorTableSet, *, linestyle_legend: bool = True) -> None:
    """Cumulative distribution of success probability at decision, by class.

    Solid lines are the mean over participants (band: 95% CI), dashed lines all
    trials pooled. The class contrasts are in `groupstats` (analysis 'spd') and
    are quoted in the text. Without `linestyle_legend` the legend keys the
    classes only, and the caption says what solid and dashed mean.
    """
    spd = tables.analysis("spdcumulative")
    for name in style.CLASS_ORDER:
        rows = spd.loc[spd["trial_class_name"] == name].sort_values("threshold")
        color = style.CLASS_COLORS[name]
        ax.plot(rows["threshold"], rows["mean_subject_proportion"], color=color, linewidth=1.6,
                label=style.CLASS_LABELS[name])
        # 95% CI across participants, the interval used in every figure.
        half_width = rows["sem_subject_proportion"] * scipy_stats.t.ppf(
            0.975, (rows["n_subjects"] - 1).clip(lower=1))
        ax.fill_between(
            rows["threshold"],
            rows["mean_subject_proportion"] - half_width,
            rows["mean_subject_proportion"] + half_width,
            color=color, alpha=0.20, linewidth=0,
        )
        ax.plot(rows["threshold"], rows["pooled_proportion"], color=color, linewidth=0.9,
                linestyle="--", alpha=0.7)
    # Below 0.2 every class is flat at zero.
    ax.set_xlim(0.2, 1)
    ax.set_ylim(0, 1.06)
    ax.set_xticks([0.2, 0.6, 1.0])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xlabel("Success probability at decision")
    ax.set_ylabel("Cumulative proportion\nof trials")
    class_handles, _ = ax.get_legend_handles_labels()
    if not linestyle_legend:
        ax.legend(handles=class_handles, loc="upper left", frameon=False)
        return
    style_handles = [
        Line2D([0], [0], color=style.INK_MUTED, linewidth=1.6, linestyle="-", label="Mean over participants"),
        Line2D([0], [0], color=style.INK_MUTED, linewidth=0.9, linestyle="--", label="All trials pooled"),
    ]
    ax.legend(handles=class_handles + style_handles, loc="upper left", frameon=False)


def build_dtdistribution_condition(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F06: Fast vs. Slow decision time: quantiles (A) and participant means (B)."""
    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 2, width="double", width_ratios=[2.7, 1.3], panel_height_in=4.6)
        condition_quantile_panel(axes[0, 0], tables)
        condition_means_panel(axes[0, 1], tables)
        for index, letter in enumerate("AB"):
            style.panel_label(axes[0, index], letter)

    metadata = {
        "kind": "condition_distribution",
        "title": "Decision time, Fast vs. Slow",
        "columns_read": {
            "dtdistribution": ["subject", "stratum_type", "stratum", "mean", "q10", "q25", "q50", "q75", "q90"],
            "dtdistributionstats": ["stratum_type", "contrast", "metric", "mean_a", "mean_b", "t", "p", "df", "cohens_dz"],
            "groupstats": ["analysis", "contrast", "mean_a", "mean_b", "t", "p", "df", "cohens_dz"],
        },
        "statistics_source": "dtdistributionstats[stratum_type=condition,contrast=fast_vs_slow] + groupstats[analysis=decision_time]; dtgeometry quoted in the text",
        "palette": dict(style.CONDITION_COLORS),
    }
    return fig, metadata


def build_dtdistribution_class(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F07: decision time by trial class: participant means (A) and quantiles (B)."""
    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 2, width="double", panel_height_in=3.8)
        class_means_panel(axes[0, 0], tables)
        class_quantile_panel(axes[0, 1], tables)
        for index, letter in enumerate("AB"):
            style.panel_label(axes[0, index], letter)

    metadata = {
        "kind": "class_distribution",
        "title": "Decision time by trial class",
        "columns_read": {
            "dtdistribution": ["subject", "stratum_type", "stratum", "mean", "q10", "q25", "q50", "q75", "q90"],
            "dtdistributionstats": ["stratum_type", "contrast", "metric", "mean_a", "mean_b", "t", "p", "df", "cohens_dz"],
            "groupstats": ["analysis", "view", "contrast", "mean_difference", "p"],
        },
        "statistics_source": "groupstats[analysis=decision_time, view=primary] for A; dtdistributionstats[stratum_type=class] for B",
        "palette": dict(style.CLASS_COLORS),
        "excludes": "unclassified",
    }
    return fig, metadata


def build_spdcumulative_class(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F08: success probability at decision, cumulative by class, on every
    timed trial."""
    with style.apply_publication_style():
        fig, axes = style.figure_grid(1, 1, width=5.7, panel_height_in=3.8)
        spd_cumulative_panel(axes[0, 0], tables)

    metadata = {
        "kind": "cumulative_distribution",
        "title": "Success probability at decision, cumulative by class",
        "columns_read": {
            "spdcumulative": [
                "trial_class_name", "threshold", "n_trials", "n_subjects",
                "pooled_proportion", "mean_subject_proportion", "sem_subject_proportion",
            ],
        },
        "statistics_source": "groupstats[analysis=spd] (quoted in the text)",
        "palette": dict(style.CLASS_COLORS),
        "multiplicity_correction": "none",
    }
    return fig, metadata
