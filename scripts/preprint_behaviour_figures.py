"""Behaviour figures of the Study 1 preprint: main Figure 1 and the supplement.

Figure 1 and Figure S4 are drawn in Nature style by ``preprint_main_figures``;
S1-S3 and S5-S7 reuse the report's figure builders. Model predictions and the
urgency time course come from ``scripts/ssm_predictive_checks.py``.

    Figure 1   task, behaviour and the commitment rule
    Figure S1  cohort (report F01)
    Figure S2  design checks (report F19)
    Figure S3  accuracy over time, evidence at commitment, kernel by condition
    Figure S4  model predictions against the data, percentiles, urgency scale
    Figure S5  fixed chance of winning against urgency, residuals, robustness
    Figure S6  model and parameter recovery
    Figure S7  post-error slowing (a) and choice history (b)

Usage::

    python scripts/preprint_behaviour_figures.py <data_root> <predictive_dir> <out_dir>

``data_root`` holds ``derivatives/sub-group/beh`` (the group derivatives).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from meg_tokens.behavior.tables import read_trial_features
from meg_tokens.io import DerivativeLayout
from meg_tokens.reports import style
from meg_tokens.reports.behavior import design, sequential
from meg_tokens.reports.behavior._tables import BehaviorTableSet
from meg_tokens.reports.behavior.evidence import (
    caf_class_panel,
    caf_pooled_panel,
    criterion_slope_panel,
    kernel_difference_panel,
    kernel_panel,
)
from preprint_main_figures import build_figure1, build_supp_predictions, save

from meg_tokens.reports.behavior.modeling import (
    REPORT_RULE_NAMES,
    distribution_residual_panel,
    parameter_recovery_grid_panel,
    recovery_confusion_panel,
    robustness_contrast_panel,
    urgency_minus_filtered_panel,
)

# Models drawn over the data in the predictive panels: the winning rule, the
# summed-evidence rule with a falling threshold, the DDM, and the rule that
# commits at a fixed chance of winning.
PREDICTIVE = (
    ("urgency", "Multiplicative urgency"),
    ("collapsing", "Collapsing threshold"),
    ("ddm", "DDM"),
    ("filtered_fixed_logodds", "Fixed chance of winning"),
)


def _model_line(model: str):
    color = style.MODEL_COLORS[model]
    dashes = style.EVIDENCE_LINESTYLES["logodds" if model.endswith(style.LOGODDS_SUFFIX) else "lead"]
    return color, dashes


RULES = ("urgency", "urgency_free_tau", "additive_urgency", "collapsing", "filtered_fixed", "ddm")


# --- Supplementary --------------------------------------------------------------


def build_supp_evidence(tables: BehaviorTableSet, predictive: Path) -> Figure:
    """S3: accuracy over decision time, evidence-at-commitment slopes, and the
    kernel in Fast and Slow with the models' Fast - Slow difference."""
    kernel = pd.read_csv(predictive / "predictive_kernel.tsv", sep="\t")
    with style.apply_publication_style():
        fig = Figure(figsize=(style.WIDTH_DOUBLE_IN, 5.4), layout="constrained")
        top, bottom = fig.subfigures(2, 1, hspace=0.04)
        ax_a, ax_b, ax_c = top.subplots(1, 3)
        caf_class_panel(ax_a, tables)
        caf_pooled_panel(ax_b, tables)
        criterion_slope_panel(ax_c, tables)
        for ax in (ax_a, ax_b):
            ax.set_xlabel("Mean decision time\nof bin (ms)")
        ax_d, ax_e, ax_f = bottom.subplots(1, 3)
        kernel_panel(ax_d, tables)
        kernel_difference_panel(ax_e, tables)
        # Fast - Slow weight per jump, data and models (A1), mean over participants.
        for source in ("observed", *(m for m, _ in PREDICTIVE)):
            rows = kernel.loc[kernel["source"] == source]
            wide = rows.pivot_table(index=["subject", "jump"], columns="condition", values="logistic_weight")
            difference = (wide["fast"] - wide["slow"]).groupby(level="jump").mean()
            if source == "observed":
                ax_f.plot(difference.index, difference.to_numpy(), color=style.OBSERVED, linewidth=2.0,
                          marker="o", markersize=3, label="Observed")
            else:
                color, dashes = _model_line(source)
                ax_f.plot(difference.index, difference.to_numpy(), color=color, linewidth=1.2,
                          linestyle=dashes, marker="o", markersize=2.5, label=dict(PREDICTIVE)[source])
        ax_f.axhline(0, color=style.INK_MUTED, linewidth=0.6)
        ax_f.set_xlabel("Token jump")
        ax_f.set_ylabel("Fast − Slow weight")
        ax_f.set_xticks(range(1, 9))
        ax_f.set_ylim(-0.75, None)
        ax_f.legend(frameon=False, fontsize=6, ncol=2, loc="lower left", columnspacing=0.8)
        for ax, letter in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f), "ABCDEF"):
            style.panel_label(ax, letter)
    return fig


def build_supp_models(tables: BehaviorTableSet) -> Figure:
    """S5: fixed chance of winning against urgency, the log-odds residuals and
    the robustness of the urgency-scale contrast."""
    with style.apply_publication_style():
        fig = Figure(figsize=(style.WIDTH_DOUBLE_IN, 3.4), layout="constrained")
        ax_a, ax_b, ax_c = fig.subplots(1, 3, gridspec_kw={"width_ratios": (0.9, 1.2, 1.0)})
        urgency_minus_filtered_panel(ax_a, tables)
        distribution_residual_panel(ax_b, tables, "logodds")
        robustness_contrast_panel(ax_c, tables)
        title = ax_a.get_title()
        ax_a.set_title("")
        ax_a.set_title(title, fontsize=6.5)
        ax_c.set_xlabel("Fast − Slow\nurgency scale s (s)")
        ax_c.set_xticks([-0.3, -0.2, -0.1, 0.0])
        ax_c.tick_params(axis="x", labelsize=6.5)
        handles = [Line2D([], [], color=style.MODEL_COLORS[r], linewidth=1.2, label=REPORT_RULE_NAMES[r])
                   for r in RULES]
        handles += [Line2D([], [], color=style.INK, linewidth=1.2, marker="o", markersize=3, label="Correct"),
                    Line2D([], [], color=style.INK, linewidth=1.2, linestyle=(0, (2.0, 1.4)), marker="o",
                           markersize=3, markerfacecolor=style.SURFACE, label="Error")]
        fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=6)
        for ax, letter in zip((ax_a, ax_b, ax_c), "ABC"):
            style.panel_label(ax, letter)
    return fig


def build_supp_recovery(tables: BehaviorTableSet) -> Figure:
    with style.apply_publication_style():
        fig = Figure(figsize=(style.WIDTH_DOUBLE_IN, 8.0), layout="constrained")
        ax_a, ax_b = fig.subplots(2, 1, gridspec_kw={"height_ratios": (1.0, 1.1)})
        recovery_confusion_panel(ax_a, tables)
        parameter_recovery_grid_panel(ax_b, tables)
        for ax, letter in zip((ax_a, ax_b), "AB"):
            style.panel_label(ax, letter)
    return fig


def _save(fig: Figure, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)


def main() -> None:
    data_root, predictive, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    tables = BehaviorTableSet(layout=DerivativeLayout(data_root))
    features = read_trial_features(
        data_root / "derivatives" / "sub-group" / "beh" / "sub-group_task-tokens_desc-trialfeatures_beh.tsv"
    )
    save(build_figure1(tables, features, predictive), out, "Fig1_task_behaviour")
    _save(design.build_summary_cohort(tables)[0], out, "FigS1_cohort")
    _save(design.build_designchecks_summary(tables)[0], out, "FigS2_design_checks")
    _save(build_supp_evidence(tables, predictive), out, "FigS3_evidence_use")
    save(build_supp_predictions(tables, predictive), out, "FigS4_model_predictions")
    _save(build_supp_models(tables), out, "FigS5_model_checks")
    _save(build_supp_recovery(tables), out, "FigS6_recovery")
    _save(sequential.build_posterror_slowing(tables)[0], out, "FigS7a_posterror")
    _save(sequential.build_choicehistory_effects(tables)[0], out, "FigS7b_choicehistory")


if __name__ == "__main__":
    main()
