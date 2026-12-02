"""Report composites F20, F21, F23 and F24: the Section 2-4 figures for written reports.

Each panel is drawn by the same function as in the separate figure it comes
from (F05-F14, F22), so the slide and report versions always match. Panels carry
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
    class_quantile_panel,
    condition_quantile_panel,
    spd_cumulative_panel,
)
from meg_tokens.reports.behavior.evidence import (
    caf_class_panel,
    caf_pooled_panel,
    criterion_legend,
    criterion_profile_panel,
    criterion_slope_panel,
    early_evidence_panel,
    kernel_difference_panel,
    kernel_panel,
)
from meg_tokens.reports.behavior.modeling import (
    REPORT_RULE_NAMES,
    REPORT_RULE_TICKS,
    heldout_by_evidence_panel,
    logodds_minus_lead_panel,
    urgency_condition_panel,
    urgency_minus_filtered_panel,
)


def build_timing_summary(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F20: decision time and accuracy by condition and trial class.

    A, B: Fast and Slow means across trial classes (F05). C: Fast and Slow
    quantiles (F06 A). D: trial class quantiles (F07 B). The participant means
    by class (F07 A) repeat A and are left to the separate figure.
    """
    cells = tables.analysis("conditionclass")
    with style.apply_publication_style():
        fig = Figure(figsize=(10.0, 2.8), layout="constrained")
        ax_dt, ax_acc, ax_quant, ax_class_quant = fig.subplots(1, 4)
        _condition_class_panel(ax_dt, cells, "mean_dt_ms", "Decision time (ms)")
        _condition_class_panel(ax_acc, cells, "accuracy", "Accuracy")
        ax_acc.legend(loc="upper right", frameon=False)
        condition_quantile_panel(ax_quant, tables)
        class_quantile_panel(ax_class_quant, tables)
        for ax, letter in zip((ax_dt, ax_acc, ax_quant, ax_class_quant), "ABCD"):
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
        fig = Figure(figsize=(8.6, 3.1), layout="constrained")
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


def build_evidenceuse_summary(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F23: how evidence is used, for written reports (F10-F12 in one figure).

    A: accuracy against decision-time bin by trial class (F10 A). B: pooled
    accuracy, observed and adjusted for trial class (F10 B). C, D: mean
    decision time and accuracy by the chance of winning after 3 tokens, by
    class (F11). E: weight of each of the first eight token jumps on the
    choice, All, Fast and Slow (F12 A). F: Fast - Slow weight per jump (F12 B).
    """
    with style.apply_publication_style():
        fig = Figure(figsize=(10.0, 5.0), layout="constrained")
        top, bottom = fig.subfigures(2, 1, hspace=0.03)
        ax_a, ax_b, ax_c = top.subplots(1, 3)
        ax_d, ax_e, ax_f = bottom.subplots(1, 3)
        caf_class_panel(ax_a, tables)
        caf_pooled_panel(ax_b, tables)
        early_evidence_panel(ax_c, tables, "mean_dt_ms")
        early_evidence_panel(ax_d, tables, "accuracy")
        ax_d.legend(loc="lower right", frameon=False, handlelength=1.0, handletextpad=0.4, labelspacing=0.3)
        kernel_panel(ax_e, tables)
        kernel_difference_panel(ax_f, tables)
        for ax, letter in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f), "ABCDEF"):
            style.panel_label(ax, letter)

    metadata = {
        "kind": "evidence_use_summary",
        "title": "Conditional accuracy, early evidence and the psychophysical kernel",
        "columns_read": {
            "conditionalaccuracy": ["subject", "condition", "trial_class_name", "dt_bin",
                                    "mean_dt_ms", "accuracy", "accuracy_class_adjusted"],
            "continuousevidenceprofile": ["subject", "condition", "trial_class_name",
                                          "sp_design_early", "mean_dt_ms", "accuracy"],
            "continuousevidencestats": ["term", "measure", "trial_class_name", "sp_design_early", "p"],
            "reversecorrelation": ["subject", "condition", "jump", "logistic_weight"],
            "reversecorrelationstats": ["metric", "condition", "jump", "mean_difference",
                                        "ci_low", "ci_high", "p", "p_threshold"],
        },
        "statistics_source": (
            "continuousevidencestats[term=class_contrast_at_level] (C, D markers); "
            "reversecorrelationstats[metric=logistic_weight, condition=fast_vs_slow] (F); "
            "conditionalaccuracystats quoted in the text"
        ),
    }
    return fig, metadata


def build_ssmcomparison_summary(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F24: the model section of written reports in one figure.

    A: held-out fit of the six rules on each evidence input (F22 A).
    B: log odds minus token lead per rule (F22 B). C: multiplicative urgency
    minus the fixed threshold on filtered evidence, on each input (F22 C).
    D-F: urgency scale, urgency onset and drift scale of multiplicative
    urgency, Fast against Slow (F14 B, C, A). Model recovery is in F25.
    Model names are the report's (`REPORT_RULE_TICKS`), so the caption needs
    no label key.
    """
    with style.apply_publication_style():
        fig = Figure(figsize=(style.WIDTH_DOUBLE_IN, 7.4), layout="constrained")
        top, middle, bottom = fig.subfigures(3, 1, hspace=0.03, height_ratios=(1.0, 0.72, 0.95))
        ax_a = top.subplots(1, 1)
        ax_b, ax_c = middle.subplots(1, 2, gridspec_kw={"width_ratios": (1.35, 1.0)})
        ax_d, ax_e, ax_f = bottom.subplots(1, 3)
        heldout_by_evidence_panel(ax_a, tables, labels=REPORT_RULE_TICKS)
        logodds_minus_lead_panel(ax_b, tables, labels=REPORT_RULE_NAMES)
        urgency_minus_filtered_panel(ax_c, tables)
        urgency_condition_panel(ax_d, tables, "urgency_scale", ylabel="Urgency scale s (s)")
        urgency_condition_panel(ax_e, tables, "urgency_onset_s", ylabel="Urgency onset t0 (s)")
        urgency_condition_panel(ax_f, tables, "drift_scale")
        for ax, letter in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f), "ABCDEF"):
            style.panel_label(ax, letter)

    metadata = {
        "kind": "model_summary",
        "title": "Sequential-sampling models: comparison and the Fast/Slow contrast",
        "columns_read": {
            "ssmheldoutstats": ["model", "condition", "criterion", "mean", "ci95_low", "ci95_high"],
            "ssmheldoutpairwise": ["model_a", "model_b", "condition", "criterion", "mean",
                                   "ci95_low", "ci95_high", "p", "direction"],
            "ssmcomparison": ["subject", "condition", "model", "converged", "urgency_scale",
                              "urgency_onset_s", "drift_scale"],
            "ssmcomparisonstats": ["analysis", "parameter", "mean_difference", "p", "equivalence_bound"],
        },
        "statistics_source": (
            "ssmheldoutstats (A), ssmheldoutpairwise (B, C), "
            "ssmcomparisonstats[analysis=ssm_urgency_condition_contrast] (D-F)"
        ),
    }
    return fig, metadata
