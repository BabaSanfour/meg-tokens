"""Behaviour figures of the Study 1 preprint: main Figure 1 and the supplement.

Figure 1 and Figure S4 are drawn in Nature style by ``preprint_main_figures``;
S1-S3 and S5-S7 reuse the report's figure builders, built at Nature sizes
(``nature_report_style``) and finished with lowercase letters and no title. Model predictions and the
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
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter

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
from preprint_main_figures import RULE_COLOR, build_figure1, build_supp_predictions, save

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


# Nature final artwork, as in Figure 1: 183 mm wide, at most 170 mm tall,
# Arial, text 5-7 pt, bold lowercase panel letters, no figure title.
_NATURE_WIDTH_IN = 183 / 25.4
_NATURE_MAX_HEIGHT_IN = 170 / 25.4
_NATURE_RC = {
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.5,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "axes.titleweight": "normal",
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3,
}
_NATURE_SIZES = {"WIDTH_DOUBLE_IN": _NATURE_WIDTH_IN, "SIGNIFICANCE_PT": 7.0, "ANNOTATION_PT": 6.0,
                 "DENSE_PT": 5.5, "PANEL_LETTER_PT": 7.0}


@contextmanager
def nature_report_style():
    """Build a report figure at Nature sizes: the report builders read their
    rc block and size constants from ``meg_tokens.reports.style`` when they
    run, so those are swapped for the duration of the build and restored."""
    saved_rc = style._PUBLICATION_RC
    saved = {name: getattr(style, name) for name in _NATURE_SIZES}
    saved_colors = dict(style.MODEL_COLORS)
    style._PUBLICATION_RC = {**saved_rc, **_NATURE_RC}
    for name, value in _NATURE_SIZES.items():
        setattr(style, name, value)
    # Figure 1's rule colours (a log-odds model takes its rule's colour).
    for model in list(style.MODEL_COLORS):
        base = model.removesuffix(style.LOGODDS_SUFFIX)
        if base in RULE_COLOR:
            style.MODEL_COLORS[model] = RULE_COLOR[base]
    try:
        with plt.rc_context(style._PUBLICATION_RC):
            yield
    finally:
        style._PUBLICATION_RC = saved_rc
        for name, value in saved.items():
            setattr(style, name, value)
        style.MODEL_COLORS.clear()
        style.MODEL_COLORS.update(saved_colors)


def _seconds(value: float, _position: int) -> str:
    return f"{value / 1000:g}"


def _nature_finish(fig: Figure) -> Figure:
    """Lowercase panel letters, text between 5 and 7 pt, no figure title,
    time axes in seconds, short axis labels on one line, 183 mm wide
    and at most 170 mm tall."""
    if fig._suptitle is not None:
        fig._suptitle.set_text("")
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            label = axis.get_label_text()
            # Times in seconds, as in Figure 1; the simple-RT baseline stays in
            # ms because the panel quotes its mean in ms.
            if "(ms)" in label and not label.lower().startswith("baseline"):
                axis.set_major_formatter(FuncFormatter(_seconds))
                label = label.replace("(ms)", "(s)")
            if "\n" in label and len(label) <= 42:
                label = " ".join(part.strip() for part in label.split("\n"))
            axis.set_label_text(label)
    for text in fig.findobj(Text):
        label = text.get_text()
        if len(label) == 1 and label.isalpha() and label.isupper() and text.get_fontweight() in ("bold", 700):
            text.set_text(label.lower())
            text.set_fontsize(7)
        text.set_fontsize(min(7.0, max(5.0, float(text.get_fontsize()))))
    width, height = fig.get_size_inches()
    fig.set_size_inches(_NATURE_WIDTH_IN, min(_NATURE_MAX_HEIGHT_IN, height * _NATURE_WIDTH_IN / width))
    return fig


def _save(fig: Figure, out: Path, name: str) -> None:
    fig = _nature_finish(fig)
    with nature_report_style():
        fig.savefig(out / f"{name}.pdf")
        fig.savefig(out / f"{name}.png", dpi=220)


def main() -> None:
    data_root, predictive, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    tables = BehaviorTableSet(layout=DerivativeLayout(data_root))
    features = read_trial_features(
        data_root / "derivatives" / "sub-group" / "beh" / "sub-group_task-tokens_desc-trialfeatures_beh.tsv"
    )
    save(build_figure1(tables, features, predictive), out, "Fig1_task_behaviour")
    save(build_supp_predictions(tables, predictive), out, "FigS4_model_predictions")
    with nature_report_style():
        report_figures = {
            "FigS1_cohort": design.build_summary_cohort(tables)[0],
            "FigS2_design_checks": design.build_designchecks_summary(tables)[0],
            "FigS3_evidence_use": build_supp_evidence(tables, predictive),
            "FigS5_model_checks": build_supp_models(tables),
            "FigS6_recovery": build_supp_recovery(tables),
            "FigS7a_posterror": sequential.build_posterror_slowing(tables)[0],
            "FigS7b_choicehistory": sequential.build_choicehistory_effects(tables)[0],
        }
    for name, fig in report_figures.items():
        _save(fig, out, name)


if __name__ == "__main__":
    main()
