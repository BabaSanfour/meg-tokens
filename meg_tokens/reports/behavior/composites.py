"""Report composites F20 and F21: the Section 2 figures for written reports.

Each panel is drawn by the same function as in the separate figure it comes
from (F05-F09), so the slide and report versions always match. Panels carry
data, axes, legends, panel letters and significance markers only; the
statistics they leave out are quoted in the text.
"""

from __future__ import annotations

from typing import Any

from matplotlib.figure import Figure

from meg_tokens.reports import style
from meg_tokens.reports.behavior._tables import BehaviorTableSet
from meg_tokens.reports.behavior.design import _condition_class_panel
from meg_tokens.reports.behavior.distributions import (
    class_means_panel,
    class_quantile_panel,
    condition_quantile_panel,
    spd_cumulative_panel,
)
from meg_tokens.reports.behavior.evidence import criterion_legend, criterion_profile_panel, criterion_slope_panel


def build_timing_summary(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F20: decision time and accuracy by condition and trial class.

    A, B: Fast and Slow means across trial classes (F05). C: Fast and Slow
    quantiles (F06 A). D: participant means by trial class (F07 A). E: trial
    class quantiles (F07 B).
    """
    cells = tables.analysis("conditionclass")
    with style.apply_publication_style():
        fig = Figure(figsize=(8.6, 6.6), layout="constrained")
        top, bottom = fig.subfigures(2, 1, hspace=0.04)
        ax_dt, ax_acc, ax_quant = top.subplots(1, 3, gridspec_kw={"width_ratios": (1, 1, 1.25)})
        ax_class, ax_class_quant = bottom.subplots(1, 2, gridspec_kw={"width_ratios": (1, 1.25)})
        _condition_class_panel(ax_dt, cells, "mean_dt_ms", "Decision time (ms)")
        _condition_class_panel(ax_acc, cells, "accuracy", "Accuracy")
        ax_acc.legend(loc="upper right", frameon=False)
        condition_quantile_panel(ax_quant, tables)
        class_means_panel(ax_class, tables)
        class_quantile_panel(ax_class_quant, tables)
        for ax, letter in zip((ax_dt, ax_acc, ax_quant, ax_class, ax_class_quant), "ABCDE"):
            style.panel_label(ax, letter)

    metadata = {
        "kind": "timing_summary",
        "title": "Decision time and accuracy by condition and trial class",
        "columns_read": {
            "conditionclass": ["subject", "condition", "trial_class_name", "mean_dt_ms", "accuracy"],
            "dtdistribution": ["subject", "stratum_type", "stratum", "mean", "q10", "q25", "q50", "q75", "q90"],
            "dtdistributionstats": ["stratum_type", "contrast", "metric", "mean_a", "mean_b", "t", "p", "df"],
        },
        "statistics_source": "dtdistributionstats; conditionclassstats and conditionclasscontrasts quoted in the text",
    }
    return fig, metadata


def build_commitment_summary(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F21: success probability at decision by class (F08), and the evidence
    criterion against decision time on the first-order and exact-posterior
    scales with each participant's slope on both (F09)."""
    with style.apply_publication_style():
        fig = Figure(figsize=(8.6, 3.8), layout="constrained")
        axes = fig.subplots(1, 4, gridspec_kw={"width_ratios": (1.15, 1, 1, 1)})
        spd_cumulative_panel(axes[0], tables, linestyle_legend=False)
        criterion_profile_panel(axes[1], tables, "first_order")
        criterion_profile_panel(axes[2], tables, "exact_log_odds")
        criterion_slope_panel(axes[3], tables)
        criterion_legend(fig, axes[1])
        for ax, letter in zip(axes, "ABCD"):
            style.panel_label(ax, letter)

    metadata = {
        "kind": "commitment_summary",
        "title": "Success probability and evidence at commitment",
        "columns_read": {
            "spdcumulative": ["trial_class_name", "threshold", "pooled_proportion",
                              "mean_subject_proportion", "sem_subject_proportion"],
            "criterionscale": ["subject", "condition", "scale", "intercept", "slope"],
            "criterionscaleprofile": ["subject", "scale", "time_bin_center_s", "criterion"],
            "criterionscalestats": ["term", "estimate", "p"],
        },
        "statistics_source": "criterionscalestats; groupstats[analysis=spd] quoted in the text",
    }
    return fig, metadata
