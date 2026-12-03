"""Behaviour figures of the Study 1 preprint: main Figure 1 and the supplement.

Figure 1 is drawn by ``preprint_main_figures``. The supplementary figures
place the report's panels and Figure 1's panels on fixed grids in Figure 1's
style (``paper_style`` inside ``nature_report_style``), with Figure 1's legend
rows, lowercase letters and times in seconds. Model predictions and the
urgency time course come from ``scripts/ssm_predictive_checks.py``.

    Figure 1   task, behaviour and the commitment rule
    Figure S1  behaviour: condition order, response side, time on task,
               accuracy over decision time, decision-time percentiles
    Figure S2  models against the data: evidence at commitment, kernel,
               held-out comparison, residuals, robustness, recovery
    Table S1   cohort, one row per participant (SuppTable1_cohort.tsv/.md)

Post-error slowing and choice history (report F09, F10) are left out until
the MEG stage decides whether the paper uses those trial categories.

Usage::

    python scripts/preprint_behaviour_figures.py <data_root> <predictive_dir> <out_dir>

``data_root`` holds ``derivatives/sub-group/beh`` (the group derivatives).
"""

from __future__ import annotations

import re
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MultipleLocator

from meg_tokens.behavior.tables import read_trial_features
from meg_tokens.io import DerivativeLayout
from meg_tokens.reports import style
from meg_tokens.reports.annotations import significance_marker
from meg_tokens.reports.behavior import design
from meg_tokens.reports.behavior._tables import BehaviorTableSet
from meg_tokens.reports.behavior.evidence import (
    caf_class_panel,
    caf_pooled_panel,
    criterion_slope_panel,
)
from preprint_main_figures import (
    CLASS,
    CLASS_NAME,
    COND,
    COND_NAME,
    INK,
    LIGHT,
    NATURE_MAX_HEIGHT_IN,
    NATURE_WIDTH_IN,
    PREDICTED,
    RULE_COLOR,
    RULE_NAME,
    build_figure1,
    harmonize_text,
    legend_row,
    letter,
    paper_style,
    predictive_kernel_panel,
    predictive_profile_panel,
    quantile_panel,
    save,
)

from meg_tokens.reports.behavior.modeling import (
    parameter_recovery_grid_panel,
    recovery_confusion_panel,
    URGENCY_SCALE,
    _pairwise_contrast,
    report_model_name,
    urgency_contrast_rows,
)

RULES = ("urgency", "urgency_free_tau", "additive_urgency", "collapsing", "filtered_fixed", "ddm")


# --- Supplementary --------------------------------------------------------------

def _figure1_marks(fig: Figure) -> None:
    """Restyle the report's panels to Figure 1's marks: error bars without
    caps and at most 0.9 wide, data lines at most 1.3 wide, markers at most
    3.5, participant dots small, bands at 0.18 opacity, and reference lines
    (zero, chance) light grey, solid, 0.6 wide. Heatmaps are left as drawn."""
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection

    for ax in fig.axes:
        if ax.images:
            continue
        for line in ax.lines:
            marker = line.get_marker()
            if marker in ("_", "|"):  # error-bar caps
                line.set_visible(False)
                continue
            xs, ys = line.get_xdata(), line.get_ydata()
            spans_axis = line.get_transform() is not ax.transData or (
                len(xs) == 2 and marker in ("None", "", None) and (xs[0] == xs[1] or ys[0] == ys[1])
            )
            reference = spans_axis and line.get_color() in (style.INK_MUTED, "#9a9992", LIGHT)
            if reference:
                line.set(color=LIGHT, linewidth=0.6, linestyle="-")
                continue
            line.set_linewidth(min(line.get_linewidth(), 1.3))
            if marker not in ("None", "", None):
                line.set_markersize(min(line.get_markersize(), 3.5))
        for collection in ax.collections:
            if isinstance(collection, PathCollection):
                collection.set_sizes([min(float(s), 9.0) for s in collection.get_sizes()])
            elif isinstance(collection, LineCollection):
                collection.set_linewidth([min(float(w), 0.9) for w in collection.get_linewidth()])
            elif isinstance(collection, PolyCollection):
                collection.set_alpha(0.18)


def _drop_legend(*axes) -> None:
    for ax in axes:
        if ax.get_legend() is not None:
            ax.get_legend().remove()


def _line(color: str, ls="-", marker=None, filled: bool = True) -> dict:
    sample = {"color": color, "lw": 1.3, "ls": ls}
    if marker:
        sample.update(marker=marker, markersize=3, markerfacecolor=color if filled else "white")
    return sample


_DOT = {"color": INK, "marker": "o", "markersize": 3, "lw": 0}
_CONDITION_KEY = ("Condition", [({"color": COND[n], "lw": 1.4}, COND_NAME[n]) for n in COND])
# Model names: Figure 1's names everywhere (``RULE_NAME``), with the evidence
# signal as a suffix where both versions appear.
_VARIANT_NAME = {"ddm_variability": "DDM with variability", "urgency_variability": "Urgency with variability"}
_RULE_ORDER = ("urgency", "urgency_free_tau", "additive_urgency", "collapsing", "filtered_fixed", "ddm")


def _model_name(model: str) -> str:
    if model in _VARIANT_NAME:
        return _VARIANT_NAME[model]
    rule = model.removesuffix(style.LOGODDS_SUFFIX)
    return f"{RULE_NAME[rule]}, {'log odds' if model != rule else 'token lead'}"


def _grouped_model_axis(ax, axis: str, offset_pt: float = 34.0) -> None:
    """Label the 14 models of a recovery heatmap with Figure 1's names: on y,
    each rule's name once beside its pair of rows, with "token lead" and "log
    odds" as the row labels; on x, one rotated rule name per pair of columns
    (token lead left, log odds right). The two variability models keep their
    own label. Assumes the report's model order (rule pairs, then variants)."""
    from matplotlib.transforms import offset_copy

    n_pairs = len(_RULE_ORDER)
    variants = list(_VARIANT_NAME.values())
    # The report draws the models in this order; check it before relabelling.
    order = [m for r in _RULE_ORDER for m in (r, r + style.LOGODDS_SUFFIX)] + list(_VARIANT_NAME)
    drawn = [t.get_text() for t in (ax.get_yticklabels() if axis == "y" else ax.get_xticklabels())]
    assert drawn == [report_model_name(m) for m in order], drawn
    if axis == "y":
        labels = ["token lead", "log odds"] * n_pairs + variants
        ax.set_yticks(range(len(labels)), labels, fontsize=6)
        transform = offset_copy(ax.get_yaxis_transform(), fig=ax.figure, x=-offset_pt, units="points")
        for k, rule in enumerate(_RULE_ORDER):
            ax.text(0, 2 * k + 0.5, RULE_NAME[rule], transform=transform, ha="right", va="center", fontsize=6)
    else:
        positions = [2 * k + 0.5 for k in range(n_pairs)] + [2 * n_pairs, 2 * n_pairs + 1]
        labels = [RULE_NAME[r] for r in _RULE_ORDER] + variants
        ax.set_xticks(positions, labels, fontsize=6, rotation=90)


_MODEL_KEY = ("Model predictions", [(_line(RULE_COLOR[s.removesuffix("_logodds")], d), _model_name(s))
                                    for s, _, d in PREDICTED])


def kernel_difference_with_models(ax, tables: BehaviorTableSet, kernel: pd.DataFrame) -> None:
    """Fast - Slow kernel weight per jump: the registered observed difference
    with its 95% CI and a marker where p is below the Bonferroni threshold
    for the 8 jumps, and the mean Fast - Slow difference each model's
    simulated choices produce (A1)."""
    stats = tables.analysis("reversecorrelationstats")
    rows = stats.loc[(stats["metric"] == "logistic_weight") & (stats["condition"] == "fast_vs_slow")]
    rows = rows.sort_values("jump")
    jumps = rows["jump"].to_numpy(dtype=float)
    mean = rows["mean_difference"].to_numpy(dtype=float)
    low, high = rows["ci_low"].to_numpy(dtype=float), rows["ci_high"].to_numpy(dtype=float)
    for source, _, dashes in PREDICTED:
        model = kernel.loc[kernel["source"] == source]
        wide = model.pivot_table(index=["subject", "jump"], columns="condition", values="logistic_weight")
        line = (wide["fast"] - wide["slow"]).groupby(level="jump").mean()
        ax.plot(line.index, line.to_numpy(), color=RULE_COLOR[source.removesuffix("_logodds")], lw=1.2, ls=dashes)
    ax.axhline(0, color=LIGHT, lw=0.6, zorder=0)
    ax.errorbar(jumps, mean, yerr=[mean - low, high - mean], fmt="o", color=INK, ms=3, capsize=0,
                elinewidth=0.8, zorder=5)
    threshold = float(rows["p_threshold"].iloc[0])
    for jump, p, top in zip(jumps, rows["p"].to_numpy(dtype=float), high):
        if np.isfinite(p) and p < threshold:
            ax.text(jump, top + 0.03, "*", ha="center", va="bottom", fontsize=7)
    span = float(np.nanmax(high) - np.nanmin(low))
    ax.set_ylim(float(np.nanmin(low)) - 0.05 * span, float(np.nanmax(high)) + 0.15 * span)
    ax.set_xticks(range(1, 9))
    ax.set_xlabel("Token jump")
    ax.set_ylabel("Fast − Slow weight (log odds)")


def _band(fig: Figure, n: int, top_mm: float, bottom_mm: float, left: float, right: float, **kw):
    """One row of ``n`` panels between two heights given in mm from the
    bottom of the figure."""
    height = fig.get_figheight() * 25.4
    return fig.add_gridspec(1, n, top=top_mm / height, bottom=bottom_mm / height, left=left, right=right, **kw)


_ADJUSTED_KEY = ("All trials", [(_line(INK), "Observed"), (_line(style.INK_MUTED, "--"), "Adjusted for trial class")])


def build_supp_behaviour(tables: BehaviorTableSet) -> Figure:
    """S1, behaviour. a: condition order; b-d: left - right choice
    proportion, decision time and accuracy; e, f: decision time over the
    blocks of each condition and across each block; g: decision-time
    percentiles, Fast and Slow; h, i: accuracy over decision time, by class
    and pooled. Panels are lettered in the order the Results cite them
    (``RESULTS_STORY_2026-12-03.md`` in the hub)."""
    side = tables.analysis("choiceside")
    side_stats = tables.analysis("choicesidestats")
    with nature_report_style(), paper_style():
        fig = Figure(figsize=(NATURE_WIDTH_IN, NATURE_MAX_HEIGHT_IN))
        row1 = _band(fig, 4, 160, 122, 0.075, 0.99, width_ratios=(0.75, 1, 1, 1), wspace=0.55)
        row2 = _band(fig, 2, 106, 73, 0.075, 0.99, wspace=0.25)
        row3 = _band(fig, 3, 56, 24, 0.075, 0.99, wspace=0.45)
        ax_order = fig.add_subplot(row1[0, 0])
        ax_side = [fig.add_subplot(row1[0, i]) for i in range(1, 4)]
        ax_block, ax_decile = fig.add_subplot(row2[0, 0]), fig.add_subplot(row2[0, 1])
        ax_pct, ax_caf, ax_pooled = (fig.add_subplot(row3[0, i]) for i in range(3))
        design._order_panel(ax_order, tables.analysis("conditionorder"), tables.analysis("conditionorderstats"))
        # The report prints |Δ|; the paper shows its sign (Fast first minus Slow first).
        order_stats = tables.analysis("conditionorderstats")
        welch = order_stats.loc[(order_stats["measure"] == "slow_minus_fast_dt_ms")
                                & (order_stats["test"] == "welch_t_test")].iloc[0]
        for text in ax_order.texts:
            if text.get_text().startswith("Δ ="):
                text.set_text(f"Δ = {welch['mean_difference'] / 1000:+.3f} s {significance_marker(welch['p'])}"
                              .replace("-", "−"))
        for ax, (measure, column_a, column_b, ylabel) in zip(ax_side, design._SIDE_MEASURES):
            design._side_panel(ax, side, side_stats, measure, column_a, column_b, ylabel)
        design._block_panel(ax_block, tables.trial_features())
        design._decile_panel(ax_decile, tables.analysis("withinblockdecile"))
        caf_class_panel(ax_caf, tables)
        caf_pooled_panel(ax_pooled, tables)
        quantile_panel(ax_pct, tables)
        ax_pct.set_title("")
        _drop_legend(ax_block, ax_decile, ax_caf, ax_pooled)
        legend_row(fig, [
            ("Trial class", [({"color": c, "lw": 1.4}, CLASS_NAME[n]) for n, c in CLASS.items()]
             + [({"color": style.SUBJECT_LINE, "lw": 1.4}, "Unclassified")]),
            _CONDITION_KEY,
        ], y=0.04)
        legend_row(fig, [_ADJUSTED_KEY], y=0.012)
        axes = [ax_order, *ax_side, ax_block, ax_decile, ax_pct, ax_caf, ax_pooled]
        for ax, text in zip(axes, "abcdefghi"):
            letter(ax, text)
        _figure1_marks(fig)
    return fig


def heldout_urgency_panel(ax, tables: BehaviorTableSet) -> None:
    """Multiplicative urgency minus the fixed threshold on filtered evidence,
    held-out log-likelihood per trial, on each evidence signal (token lead:
    dot, log odds: open square, as in Figure 1h), with the registered 95% CI
    and test."""
    pairwise = tables.analysis("ssmheldoutpairwise")
    tops = []
    for x, (suffix, marker, face) in enumerate((("", "o", INK), (style.LOGODDS_SUFFIX, "s", "white"))):
        c = _pairwise_contrast(pairwise, "urgency" + suffix, "filtered_fixed" + suffix)
        ax.errorbar([x], [c["mean"]], yerr=[[c["mean"] - c["ci_low"]], [c["ci_high"] - c["mean"]]], fmt=marker,
                    color=INK, markerfacecolor=face, ms=4, capsize=0, elinewidth=0.9)
        ax.text(x, c["ci_high"] + 0.015, significance_marker(c["p"]), ha="center", va="bottom", fontsize=7)
        tops.append(c["ci_high"])
    ax.axhline(0, color=LIGHT, lw=0.6, zorder=0)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, max(tops) * 1.3)
    ax.set_xticks([0, 1], ["Token\nlead", "Log\nodds"])
    # Δ = multiplicative urgency minus the filtered fixed threshold (caption).
    ax.set_ylabel("Δ log-likelihood per trial")


def residual_panels(ax_correct, ax_error, tables: BehaviorTableSet) -> None:
    """Observed minus predicted decision time at the 10th, 50th and 90th
    percentiles, correct trials (left axes) and error trials (right axes),
    for the models drawn in c-g; mean and 95% CI over participants
    (``ssmdistributioncheckstats``)."""
    checks = tables.analysis("ssmdistributioncheckstats")
    checks = checks.loc[(checks["condition"] == "all") & (checks["trial_class"] == "all")]
    for ax, outcome in ((ax_correct, "correct"), (ax_error, "error")):
        ax.axhline(0, color=LIGHT, lw=0.6, zorder=0)
        for offset, (model, _, dashes) in zip((-0.12, 0.0, 0.12), PREDICTED):
            color = RULE_COLOR[model.removesuffix("_logodds")]
            subset = checks.loc[(checks["model"] == model) & (checks["outcome"] == outcome)].sort_values("quantile")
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
    # One x label centred under both axes.
    left, right = ax_correct.get_position().x0, ax_error.get_position().x1
    ax_correct.figure.text((left + right) / 2, ax_correct.get_position().y0 - 0.032, "Decision-time percentile",
                           ha="center", va="top", fontsize=7)


def robustness_vertical_panel(ax, tables: BehaviorTableSet) -> None:
    """Fast - Slow urgency scale of multiplicative urgency (token lead) in the
    main fit and each robustness refit, registered 95% CIs and tests; the
    main fit is left of the dotted line."""
    contrast = urgency_contrast_rows(tables.analysis("ssmcomparisonstats"))
    main = contrast.loc[contrast["parameter"] == URGENCY_SCALE].iloc[0]
    robustness = tables.analysis("ssmrobustnessstats")
    grid = robustness.loc[(robustness["analysis"] == "ssm_robustness_parameter_contrast")
                          & (robustness["parameter"] == URGENCY_SCALE)].set_index("configuration")
    order = [name for name in _REFIT_LABELS if name in grid.index]
    rows = [("Main fit", main)] + [(_REFIT_LABELS[name], grid.loc[name]) for name in order]
    for x, (_, row) in enumerate(rows):
        mean, low, high = float(row["mean_difference"]), float(row["ci95_low"]), float(row["ci95_high"])
        ax.errorbar([x], [mean], yerr=[[mean - low], [high - mean]], fmt="o", color=INK, ms=3.5, capsize=0,
                    elinewidth=0.9)
        ax.text(x, high + 0.01, significance_marker(float(row["p"])), ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color=LIGHT, lw=0.6, zorder=0)
    ax.axvline(0.5, color=LIGHT, lw=0.6, ls=":", zorder=0)
    ax.set_xticks(range(len(rows)), [label for label, _ in rows], fontsize=6, rotation=35, ha="right",
                  rotation_mode="anchor")
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_ylabel("Fast − Slow urgency scale (s)")


_REFIT_LABELS = {
    "baseline": "Same settings",
    "solver_20ms": "Solver 20 ms",
    "nondecision_below_zero": "Delay to −0.3 s",
    "expanded_bounds": "Limits doubled",
}


def build_supp_models(tables: BehaviorTableSet, predictive: Path) -> Figure:
    """S2, the tests the commitment rule must pass, in the order the Results
    cite them (``RESULTS_STORY_2026-12-03.md`` in the hub). a: multiplicative
    urgency against the fixed threshold on filtered evidence, held out; b:
    residual decision-time percentiles; c, d: evidence held at commitment
    over decision time, token lead and log odds, data and models (A1); e:
    each participant's slope on both scales; f: the kernel; g: its Fast -
    Slow difference; h: the Fast - Slow urgency-scale contrast under the
    refits; i: model recovery; j: parameter recovery."""
    profile = pd.read_csv(predictive / "predictive_criterion_profile.tsv", sep="\t")
    kernel = pd.read_csv(predictive / "predictive_kernel.tsv", sep="\t")
    with nature_report_style(), paper_style():
        fig = Figure(figsize=(NATURE_WIDTH_IN, NATURE_MAX_HEIGHT_IN))
        height = fig.get_figheight() * 25.4
        grid = fig.add_gridspec(2, 4, width_ratios=(0.5, 1.2, 1.0, 1.0), wspace=0.5, hspace=0.62,
                                top=161 / height, bottom=93 / height, left=0.065, right=0.99)
        row3 = _band(fig, 2, 71, 37, 0.235, 0.99, width_ratios=(14, 11), wspace=0.04)
        ax_a = fig.add_subplot(grid[0, 0])
        b_grid = grid[0, 1].subgridspec(1, 2, wspace=0.08)
        ax_b = fig.add_subplot(b_grid[0, 0])
        ax_b_error = fig.add_subplot(b_grid[0, 1], sharey=ax_b)
        ax_c, ax_d = fig.add_subplot(grid[0, 2]), fig.add_subplot(grid[0, 3])
        ax_e, ax_f, ax_g, ax_h = (fig.add_subplot(grid[1, i]) for i in range(4))
        ax_i, ax_j = fig.add_subplot(row3[0, 0]), fig.add_subplot(row3[0, 1])
        heldout_urgency_panel(ax_a, tables)
        residual_panels(ax_b, ax_b_error, tables)
        for ax in (ax_b, ax_c):  # one-decimal steps, as in the other panels
            ax.yaxis.set_major_locator(MultipleLocator(0.2))
        predictive_profile_panel(ax_c, profile, "first_order", "Token lead at commitment", "")
        predictive_profile_panel(ax_d, profile, "exact_log_odds", "Log odds at commitment", "")
        criterion_slope_panel(ax_e, tables)
        ax_e.set_xlim(-0.35, 1.35)
        ax_e.set_xticks([0, 1], ["Token\nlead", "Log\nodds"])
        ax_e.set_ylabel("Slope at commitment (per s)")
        predictive_kernel_panel(ax_f, kernel)
        ax_f.set_title("")
        ax_f.set_ylabel("Weight (log odds)")
        kernel_difference_with_models(ax_g, tables, kernel)
        ax_g.set_ylabel("Fast − Slow weight (log odds)")
        robustness_vertical_panel(ax_h, tables)
        recovery_confusion_panel(ax_i, tables)
        parameter_recovery_grid_panel(ax_j, tables)
        _grouped_model_axis(ax_i, "y")
        _grouped_model_axis(ax_i, "x")
        ax_i.set_ylabel("")
        box = ax_i.get_position()
        fig.text(0.012, (box.y0 + box.y1) / 2, "Simulated from", rotation=90, ha="left", va="center", fontsize=7)
        ax_j.set_yticks(ax_j.get_yticks(), [""] * len(ax_j.get_yticks()))
        ax_j.set_xticks(ax_j.get_xticks(), [t.get_text() for t in ax_j.get_xticklabels()], fontsize=6,
                        rotation=90)
        ax_i.set_xlabel("")
        ax_j.set_xlabel("")
        indent = legend_row(fig, [(_MODEL_KEY[0], _MODEL_KEY[1][:2])], y=0.04)
        legend_row(fig, [("", _MODEL_KEY[1][2:]), ("Data", [(_DOT, "Observed")])], y=0.012, x=indent)
        for ax, text in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f, ax_g, ax_h, ax_j), "abcdefghj"):
            letter(ax, text)
        # i sits at the figure's left edge: its model names extend past the axes.
        fig.text(0.008, ax_i.get_position().y1 + 0.022, "i", fontsize=7, fontweight="bold", va="bottom")
        _figure1_marks(fig)
    return fig


def write_supp_table(tables: BehaviorTableSet, out: Path) -> pd.DataFrame:
    """Supplementary Table 1, one row per participant (the content of the
    report's cohort figure F01), with the group mean and range."""
    summary = tables.summary().sort_values("subject").set_index("subject")
    lapses = tables.analysis("lapses")
    lapses = lapses.loc[lapses["condition"] == "all"].set_index("subject")["n_lapse_trials"]
    extreme = tables.analysis("extremedt").set_index("subject")["n_extreme_dt"]
    dt_trials = summary["n_fast_dt_trials"] + summary["n_slow_dt_trials"]
    classified = summary[["n_easy_trials", "n_ambiguous_trials", "n_misleading_trials"]].sum(axis=1)
    table = pd.DataFrame({
        "Fast trials": summary["n_fast_dt_trials"],
        "Slow trials": summary["n_slow_dt_trials"],
        "Easy": summary["n_easy_trials"],
        "Ambiguous": summary["n_ambiguous_trials"],
        "Misleading": summary["n_misleading_trials"],
        "Unclassified": dt_trials - classified,
        "Simple RT baseline (ms)": summary["motor_baseline_ms"].round(0),
        "Accuracy (%)": summary["percent_correct"].round(1),
        "Anticipations": summary["n_fast_dt_anticipations"] + summary["n_slow_dt_anticipations"],
        "Lapses": lapses.reindex(summary.index),
        "Extreme decision times": extreme.reindex(summary.index),
    })
    table.index.name = "Participant"
    table.to_csv(out / "SuppTable1_cohort.tsv", sep="\t")
    group = pd.DataFrame({"Mean": table.mean().round(1), "Min": table.min(), "Max": table.max()}).T
    lines = ["| " + " | ".join(["Participant", *table.columns]) + " |",
             "|" + "---|" * (len(table.columns) + 1)]
    for name, row in table.iterrows():
        lines.append("| " + " | ".join([name, *(f"{v:g}" for v in row)]) + " |")
    for name, row in group.iterrows():
        lines.append("| **" + name + "** | " + " | ".join(f"{v:g}" for v in row) + " |")
    (out / "SuppTable1_cohort.md").write_text("\n".join(lines) + "\n")
    return table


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
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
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


_MS_VALUE = re.compile(r"([+\-\u2212]?)(\d+(?:\.\d+)?) ms\b")


def _ms_text_to_seconds(text: Text) -> None:
    """Rewrite every "<value> ms" in ``text`` as seconds ("43 ms" -> "0.043 s"),
    so an in-panel difference reads in the same unit as its rescaled axis."""
    label = text.get_text()
    if " ms" in label:
        text.set_text(_MS_VALUE.sub(
            lambda m: f"{m.group(1)}{float(m.group(2)) / 1000:.3f} s", label))


def _nature_finish(fig: Figure) -> Figure:
    """Lowercase panel letters, text between 5 and 7 pt, no figure title,
    time axes in seconds, short axis labels on one line, 183 mm wide
    and at most 170 mm tall."""
    if fig._suptitle is not None:
        fig._suptitle.set_text("")
    for ax in fig.axes:
        rescaled = False
        for axis in (ax.xaxis, ax.yaxis):
            label = axis.get_label_text()
            # Times in seconds, as in Figure 1; the simple-RT baseline stays in
            # ms because the panel quotes its mean in ms.
            if "(ms)" in label and not label.lower().startswith("baseline"):
                axis.set_major_formatter(FuncFormatter(_seconds))
                label = label.replace("(ms)", "(s)")
                rescaled = True
            if "\n" in label and len(label) <= 42:
                label = " ".join(part.strip() for part in label.split("\n"))
            axis.set_label_text(label)
        if rescaled:
            # In-panel differences (brackets, titles) follow the axis unit.
            for text in [*ax.texts, ax.title, ax._left_title, ax._right_title]:
                _ms_text_to_seconds(text)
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
    harmonize_text(fig)
    with nature_report_style(), paper_style():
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
    _save(build_supp_behaviour(tables), out, "FigS1_behaviour")
    _save(build_supp_models(tables, predictive), out, "FigS2_models")
    write_supp_table(tables, out)


if __name__ == "__main__":
    main()
