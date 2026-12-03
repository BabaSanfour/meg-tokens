"""Sequential-sampling model figures: F13-F15."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from meg_tokens.behavior.analyses.sequential_sampling import (
    SOLVER_STEP_S,
    heldout_pairwise_subject_differences,
    near_upper_bound,
)
from meg_tokens.reports import style
from meg_tokens.reports.annotations import (
    is_significant,
    marker_or_missing,
)
from meg_tokens.reports.behavior._tables import BehaviorTableSet
from meg_tokens.reports.panels import (
    forest,
    group_line,
    paired_slope,
    subject_strip,
)

# The fixed-bound integrator every candidate is scored against.
BASELINE_MODEL = "ddm"
HELDOUT_SCORE = "heldout_log_likelihood_per_trial"
URGENCY_SCALE = "urgency_scale"
# Registered configuration keys are identifiers; panels get prose.
_ROBUSTNESS_LABELS = {
    "baseline": "baseline",
    "expanded_bounds": "wider bounds",
    "solver_20ms": "solver 20 ms",
    "nondecision_below_zero": "delay down to −0.3 s",
}
_URGENCY_PARAMETERS = ("drift_scale", "urgency_scale", "urgency_onset_s", "nondecision_s")
# Column names are identifiers; axes get the quantity, its unit, and -- for
# nondecision_s -- the fact that what is fitted is the residual after motor
# correction, without which a few milliseconds looks like an error.
_PARAMETER_LABELS = {
    "drift_scale": "Drift scale",
    "urgency_scale": "Criterion scale (s)",
    "urgency_onset_s": "Urgency onset (s)",
    "nondecision_s": "Non-decision (ms)",
    "bound": "Bound",
    "collapse_rate": "Collapse rate",
    "additive_scale": "Additive scale",
}
# Display-only unit conversions, applied to the plotted values and to the
# annotated effect and bound together so a panel never mixes units.
#
# Non-decision time is fitted in seconds but lives at a few milliseconds, so in
# seconds every number spends three characters on leading zeros: the panel is
# one column of a seven-column 180 mm figure, about 1 in, and `|Δ| < 0.00226`
# at 9 pt is wider than the axes. In milliseconds the same statistic is
# `|Δ| < 2.3` and the y ticks read 0/5/10 instead of 0.000/0.005/0.010.
_PARAMETER_DISPLAY_SCALE = {"nondecision_s": 1000.0}


def _compact_effect(value: float) -> str:
    """Format an effect for a ~1 in panel title: short, but never bare.

    ``%.2g`` is short enough but strips a trailing zero, so -1.04 prints as
    "-1" and sits next to a bound printed as "2.3" -- an apparent difference in
    precision that is only a formatting artefact. Fixing the decimals by
    magnitude keeps both at the same visible resolution.
    """
    if not np.isfinite(value):
        return "n/a"
    magnitude = abs(value)
    if magnitude >= 10:
        return f"{value:.0f}"
    if magnitude >= 1:
        return f"{value:.1f}"
    return f"{value:.2g}"
# One word each, for axis ticks; style.MODEL_LABELS carries the full names.
_SHORT_MODEL_LABELS = {
    "urgency": "Urgency",
    "collapsing": "Collapsing",
    "filtered_fixed": "Filtered",
    "urgency_free_tau": "Urgency (free filter)",
    "additive_urgency": "Additive",
    "ddm": "Fixed threshold",
    "urgency_variability": "Urgency (variability)",
    "ddm_variability": "Fixed threshold (variability)",
    "urgency_logodds": "Urgency (log odds)",
    "urgency_free_tau_logodds": "Urgency (free filter, log odds)",
    "filtered_fixed_logodds": "Filtered (log odds)",
    "collapsing_logodds": "Collapsing (log odds)",
    "additive_urgency_logodds": "Additive (log odds)",
    "ddm_logodds": "Fixed threshold (log odds)",
}

# Tick labels for panels that set the candidates side by side: two short lines,
# so seven of them fit across a full-width panel without slanting.
_TICK_MODEL_LABELS = {
    "urgency": "Urgency",
    "urgency_free_tau": "Urgency,\nfree filter",
    "urgency_variability": "Urgency,\nvariability",
    "filtered_fixed": "Filtered",
    "collapsing": "Collapsing",
    "additive_urgency": "Additive",
    "ddm": "Fixed\nthreshold",
    "ddm_variability": "Fixed thr.,\nvariability",
    "urgency_logodds": "Urgency,\nlog odds",
    "urgency_free_tau_logodds": "Urg. free filt.,\nlog odds",
    "filtered_fixed_logodds": "Filtered,\nlog odds",
    "collapsing_logodds": "Collapsing,\nlog odds",
    "additive_urgency_logodds": "Additive,\nlog odds",
    "ddm_logodds": "Fixed thr.,\nlog odds",
}

# Panel F of F13 draws the held-out contrasts between neighbouring accounts,
# not all 21 candidate pairs: each pair isolates one model difference (time
# dependence, its form, the fitted filter, trial variability). The full set is
# in `ssmheldoutpairwise`; 21 rows at this width cannot be read.
_F13_CANDIDATE_PAIRS: tuple[tuple[str, str], ...] = (
    ("urgency", "collapsing"),
    ("additive_urgency", "collapsing"),
    ("urgency", "additive_urgency"),
    ("urgency_free_tau", "urgency"),
    ("urgency_free_tau", "additive_urgency"),
    ("urgency_variability", "urgency"),
    ("urgency", "filtered_fixed"),
)


def _pairwise_contrast(
    pairwise: pd.DataFrame, first: str, second: str
) -> dict[str, Any] | None:
    """A registered held-out pairwise contrast, oriented `first` minus `second`.

    The derivative stores each pair alphabetically, so half the rows are
    stored the other way round. Reading one raw and assuming its sign is how a
    figure ends up claiming the loser won; this flips `mean` and the interval
    together and swaps the two subject counts. Nothing is recomputed -- it is
    a relabelling of one registered row, done in one place so the flip is
    visible.
    """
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
    low, high = sign * float(row["ci95_low"]), sign * float(row["ci95_high"])
    return {
        "p": float(row["p"]),
        "mean": sign * float(row["mean"]),
        # Flipping an interval reverses its ends, so re-sort rather than
        # trusting the stored order.
        "ci_low": min(low, high),
        "ci_high": max(low, high),
    }


def _slant_model_ticks(ax: Axes) -> None:
    """Keep model tick labels upright and centred under their column.

    The labels are the two-line `_TICK_MODEL_LABELS`, which fit side by side
    across a full-width panel. Every label stays present -- the palette must
    never be the only thing identifying a model, since four of the model hues
    fail the contrast floor on white and carry a text-label relief rule
    (`reports.style`).
    """
    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_horizontalalignment("center")


def build_ssmcomparison_model(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F13: the mechanistic model comparison -- what the models do, and which wins.

    Six panels in two rows. The top row is the *mechanism*: what each model
    claims the commitment policy is, and whether the winner reproduces the
    data in absolute terms. The bottom row is the *adjudication*: which model
    the data prefer, in sample and out.

    The criterion time course -- the visual definition of the contrast being
    adjudicated -- sits in the same figure as the adjudication, so the
    mechanism is drawn beside the result that rests on it.

    Panel notes that are results, not layout:

    - **D shows every candidate against the fixed threshold, not urgency
      alone.** A collapsing threshold also beats the fixed threshold
      decisively and mimics a declining behavioural criterion just as urgency
      gating does; a two-model panel would award urgency a race it had not
      run. `ddm` is not missing from D -- it *is* the zero line, since every
      delta is measured against it, so the axis label names it rather than
      giving it a column of zeros.
    - **F races the candidates against each other**, out of sample, where an
      extra free parameter earns nothing for free. Only pairs of neighbouring
      candidates are drawn (`_F13_CANDIDATE_PAIRS`): the candidate-versus-`ddm`
      pairs are already in D and E, and the pairwise means are exactly
      additive, so they carry no more independent numbers than there are
      candidates.
    - **F is neutral in colour.** A paired difference is not either model's
      quantity, and colouring by the first model would imply that colour
      meant "winner". Colour identifies a model in A, C, D and E, never in
      F.
    - **B uses the class palette, not the model palette.** Class and model are
      disjoint colour scopes (`reports.style`), so B carries its own legend
      and the shared model legend never applies to it.
    - **C is a residual view, not an overlay of predicted densities.** An
      overlay cannot answer the question: the predictions are very nearly
      superimposed at this panel width, so it would argue that all models fit
      the marginal distribution about equally well. Differencing against the
      observation shows that they do not (the fixed threshold's misses at the
      90th correct percentile and the fast errors are quoted in
      docs/behavior.md, F13). The observation is the zero line, so it has no
      legend entry.

    Repeated `criterion`/`observed_density_*` fields in `ssmtimecourse` are
    de-duplicated before subject-balanced averaging; a naive groupby would
    weight them by the number of trial classes.
    """
    fits = tables.analysis("ssmcomparison")
    stats_table = tables.analysis("ssmcomparisonstats")
    courses = tables.analysis("ssmtimecourse")
    heldout = tables.analysis("ssmheldout")
    heldout_stats = tables.analysis("ssmheldoutstats")
    pairwise = tables.analysis("ssmheldoutpairwise")
    checks = tables.analysis("ssmdistributioncheckstats")

    converged = fits.loc[fits["converged"].astype(bool) & (fits["condition"] == "all")]
    # F13 compares the rules on the token lead; the log-odds versions are F22.
    candidates = [
        model for model in style.MODEL_ORDER
        if model != BASELINE_MODEL and model in set(converged["model"])
        and style.model_evidence(model) == "lead"
    ]
    delta_bic = converged.pivot(index="subject", columns="model", values="delta_bic")
    comparison = stats_table.loc[
        (stats_table["analysis"] == "ssm_mechanistic_model_comparison")
        & (stats_table["criterion"] == "bic")
        & (stats_table["condition"] == "all")
    ].set_index("model")

    pooled = courses.loc[courses["condition"] == "all"].copy()
    # Subjects' fits end at different horizons, so past some time the group
    # mean is an average over a shrinking, self-selected subset -- 32 subjects
    # contribute at 3 s, 14 at 5 s, 2 at 8 s. Drawn untrimmed, the panels' most
    # striking feature (curves fanning apart) is mostly subjects dropping out,
    # and the fixed bound acquires steps it cannot have.
    per_time = pooled.drop_duplicates(["subject", "model", "time_s"]).groupby(
        "time_s"
    )["subject"].nunique()
    common_horizon = (
        float(per_time[per_time == per_time.max()].index.max()) if len(per_time) else 0.0
    )
    pooled = pooled.loc[pooled["time_s"] <= common_horizon]
    model_colors = style.MODEL_COLORS
    model_labels = style.MODEL_LABELS
    models = [
        model for model in style.MODEL_ORDER
        if model in set(fits["model"]) and style.model_evidence(model) == "lead"
    ]

    def subject_matrix(rows: pd.DataFrame, value: str) -> tuple[np.ndarray, np.ndarray]:
        """Return a subject x time matrix after explicit within-subject dedup."""
        if rows.empty:
            return np.array([]), np.empty((0, 0))
        grouped = rows.groupby(["subject", "time_s"], as_index=False)[value].mean()
        wide = grouped.pivot(
            index="subject", columns="time_s", values=value
        ).sort_index(axis=1)
        return wide.columns.to_numpy(dtype=float), wide.to_numpy(dtype=float)

    def all_trial_class(rows: pd.DataFrame) -> pd.DataFrame:
        """Select the derivative's explicit all-class rows."""
        if "trial_class" not in rows:
            return rows
        return rows.loc[rows["trial_class"].astype(str) == "all"]

    with style.apply_publication_style():
        # Four rows: the mechanism (A-C), then the two rankings against the
        # fixed threshold (D, E) and the candidate contrasts (F), each at full
        # width so seven candidates and their labels fit.
        fig = plt.figure(figsize=(style.WIDTH_DOUBLE_IN, 10.6))
        grid = fig.add_gridspec(4, 3, height_ratios=[1.0, 1.0, 1.0, 1.05])
        ax_a = fig.add_subplot(grid[0, 0])
        ax_b = fig.add_subplot(grid[0, 1])
        ax_c = fig.add_subplot(grid[0, 2])
        ax_d = fig.add_subplot(grid[1, :])
        ax_e = fig.add_subplot(grid[2, :])
        ax_f = fig.add_subplot(grid[3, :])
        for ax, label in zip((ax_a, ax_b, ax_c, ax_d, ax_e, ax_f), "ABCDEF"):
            style.panel_label(ax, label)

        criterion_rows = pooled.drop_duplicates(
            ["subject", "condition", "model", "time_s"]
        )

        # --- A: the criterion each model claims ------------------------------
        for model in models:
            rows = criterion_rows.loc[criterion_rows["model"] == model]
            x, matrix = subject_matrix(rows, "criterion")
            if x.size:
                group_line(
                    ax_a, x=x, subject_matrix=matrix, color=model_colors[model],
                    label=model_labels[model], error="within_ci95", marker=None,
                )
        ax_a.set(xlabel="Time (s)", ylabel="Criterion")

        # --- B: where commitment happens, by difficulty ----------------------
        urgency = pooled.loc[pooled["model"] == "urgency"]
        for trial_class, colour in style.CLASS_COLORS.items():
            rows = urgency.loc[urgency["trial_class"] == trial_class]
            x, matrix = subject_matrix(rows, "mean_decision_variable")
            if x.size:
                group_line(
                    ax_b, x=x, subject_matrix=matrix, color=colour,
                    label=trial_class, error="within_ci95", marker=None,
                )
        criterion = (
            criterion_rows.loc[criterion_rows["model"] == "urgency"]
            .groupby("time_s")["criterion"].mean().sort_index()
        )
        if len(criterion):
            ax_b.plot(
                criterion.index, criterion.to_numpy(), color=style.INK,
                linestyle="--", linewidth=0.9, label="criterion",
            )
        ax_b.set(xlabel="Time (s)", ylabel="Decision variable")
        # Upper right: the criterion falls from the top-left corner and the
        # class trajectories rise into the lower right, so the top right is
        # the only corner no series occupies.
        # The panel is a third of the width, so the key is set small and the
        # axis is extended upward to give it room above the trajectories.
        bottom, top = ax_b.get_ylim()
        ax_b.set_ylim(bottom, top + 0.35 * (top - bottom))
        ax_b.legend(loc="upper right", framealpha=0.85,
                    fontsize=style.DENSE_PT, handlelength=1.2)

        # --- C: absolute fit, as observed-minus-predicted residuals ----------
        #
        # An overlay of the predicted decision-time densities on the observed
        # one cannot answer the question this panel is here to answer: at this
        # panel width the predictions are very nearly superimposed, so it would
        # argue "all models fit the marginal distribution about equally well"
        # -- which is false. Differencing against the observation is what
        # makes the fixed threshold's failures visible.
        #
        # Every value is read from `ssmdistributioncheckstats`, including the
        # intervals; nothing here is refitted from the densities.
        residuals = checks.loc[
            (checks["condition"] == "all") & (checks["trial_class"] == "all")
        ]
        quantiles = sorted(residuals["quantile"].astype(float).unique())
        # Correct and error share the x positions and differ only by line
        # style: splitting the axis as well would encode the same distinction
        # twice. Sharing the x also puts a model's two outcomes at the
        # same percentile side by side, which is the comparison the panel is
        # for -- a model can track the correct distribution and still miss the
        # errors badly, and that is exactly the fixed threshold's failure.
        ax_c.axhline(0, color=style.INK_MUTED, linewidth=0.6, zorder=0)
        for model in models:
            rows = residuals.loc[residuals["model"] == model]
            for outcome, dash in (("correct", None), ("error", (1.5, 1.2))):
                subset = rows.loc[rows["outcome"] == outcome].copy()
                if subset.empty:
                    continue
                subset = subset.sort_values("quantile")
                x = subset["quantile"].astype(float) * 100.0
                line, = ax_c.plot(
                    x, subset["mean_residual_s"],
                    color=model_colors[model], linewidth=1.4,
                    marker="o", markersize=3.5,
                    label=model_labels[model] if outcome == "correct" else None,
                )
                if dash is not None:
                    line.set_dashes(dash)
                ax_c.fill_between(
                    x, subset["ci95_low"], subset["ci95_high"],
                    color=model_colors[model], alpha=0.12, linewidth=0,
                )
        ax_c.set_xticks([q * 100 for q in quantiles])
        # Four round ticks over the drawn range. The default locator put six on
        # a panel a third of the figure wide, which is more numbers than the
        # panel is making an argument about.
        ax_c.set_yticks([-0.3, 0.0, 0.3, 0.6])
        ax_c.set(xlabel="Percentile", ylabel="Observed − predicted (s)")
        ax_c.set_xlim(
            min(quantiles) * 100 - 8, max(quantiles) * 100 + 8
        )
        # Solid/dashed is the only thing separating the two outcomes now, so it
        # needs a key. Neutral proxies: the distinction is outcome, not model,
        # and colouring them would claim one of the model hues for it.
        outcome_handles = [
            Line2D([], [], color=style.INK_SECONDARY, linewidth=1.4, label="correct"),
            Line2D([], [], color=style.INK_SECONDARY, linewidth=1.4,
                   dashes=(1.5, 1.2), label="error"),
        ]
        # Lower left is the one corner no residual reaches.
        ax_c.legend(
            handles=outcome_handles, loc="lower left",
            framealpha=0.85, handlelength=1.6, fontsize=style.DENSE_PT,
        )

        # --- D: in-sample BIC against the fixed threshold --------------------
        subject_strip(
            ax_d,
            groups={
                _TICK_MODEL_LABELS[model]: delta_bic[model].to_numpy(dtype=float)
                for model in candidates
            },
            colors={
                _TICK_MODEL_LABELS[model]: style.MODEL_COLORS[model]
                for model in candidates
            },
            estimates={
                _TICK_MODEL_LABELS[model]: (
                    float(comparison.loc[model, "mean"]),
                    float(comparison.loc[model, "ci95_low"]),
                    float(comparison.loc[model, "ci95_high"]),
                )
                for model in candidates
                if model in comparison.index
            },
            reference=0.0,
            ylabel="ΔBIC vs fixed threshold",
            spread=0.22,
        )
        ax_d.set_xlabel("")
        ax_d.set_xlim(-0.55, len(candidates) - 0.45)
        _slant_model_ticks(ax_d)
        ax_d.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 4, 5, 10]))
        bottom, top = ax_d.get_ylim()
        ax_d.set_ylim(bottom, top + 0.14 * (top - bottom))
        for position, model in enumerate(candidates):
            if model in comparison.index and is_significant(comparison.loc[model, "p"]):
                ax_d.text(
                    position, top, marker_or_missing(comparison.loc[model, "p"]),
                    ha="center", va="bottom",
                    fontsize=style.SIGNIFICANCE_PT, color=style.INK,
                )

        # --- E: held-out prediction against the fixed threshold --------------
        differences = heldout_pairwise_subject_differences(heldout)
        estimates = {}
        for model in candidates:
            rows = heldout_stats.loc[
                (heldout_stats["condition"] == "all")
                & (heldout_stats["model"] == model)
            ]
            if len(rows):
                row = rows.iloc[0]
                estimates[_TICK_MODEL_LABELS[model]] = (
                    float(row["mean"]), float(row["ci95_low"]), float(row["ci95_high"])
                )
        subject_strip(
            ax_e,
            groups={
                _TICK_MODEL_LABELS[model]: differences.loc[
                    (differences["model_a"] == model)
                    & (differences["model_b"] == BASELINE_MODEL),
                    "difference",
                ].to_numpy(dtype=float)
                for model in candidates
            },
            colors={
                _TICK_MODEL_LABELS[model]: model_colors[model]
                for model in candidates
            },
            estimates=estimates,
            reference=0.0,
            ylabel="Δ held-out LL / trial",
            spread=0.22,
        )
        ax_e.set_xlabel("")
        ax_e.set_xlim(-0.55, len(candidates) - 0.45)
        _slant_model_ticks(ax_e)

        # --- F: the candidates against each other, out of sample -------------
        candidate_pairs = [
            pair for pair in _F13_CANDIDATE_PAIRS
            if pair[0] in candidates and pair[1] in candidates
        ]
        per_subject = differences
        drawn = [
            (pair, contrast)
            for pair in candidate_pairs
            if (contrast := _pairwise_contrast(pairwise, *pair)) is not None
        ]
        ax_f.axvline(0, color=style.INK_MUTED, linewidth=0.6, zorder=0)
        for row_index, ((first, second), contrast) in enumerate(drawn):
            forward = per_subject.loc[
                (per_subject["model_a"] == first) & (per_subject["model_b"] == second),
                "difference",
            ].to_numpy(dtype=float)
            reverse = -per_subject.loc[
                (per_subject["model_a"] == second) & (per_subject["model_b"] == first),
                "difference",
            ].to_numpy(dtype=float)
            values = forward if forward.size else reverse
            values = values[np.isfinite(values)]
            ax_f.scatter(
                values,
                row_index + np.linspace(-0.16, 0.16, values.size),
                color=style.INK_SECONDARY, s=10, alpha=0.5, zorder=2,
            )
            # The interval is the registered one, never refitted from the dots.
            ax_f.errorbar(
                [contrast["mean"]], [row_index],
                xerr=[[contrast["mean"] - contrast["ci_low"]],
                      [contrast["ci_high"] - contrast["mean"]]],
                color=style.INK, marker="o", markersize=4, capsize=2.5, zorder=3,
            )
        ax_f.set_yticks(
            range(len(drawn)),
            [f"{_SHORT_MODEL_LABELS[first]} − {_SHORT_MODEL_LABELS[second]}"
             for (first, second), _ in drawn],
        )
        ax_f.tick_params(axis="y", length=0)
        ax_f.set_ylim(len(drawn) - 0.5, -0.5)
        ax_f.set_xlabel("Δ held-out LL / trial")
        ax_f.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))

        # One model legend for the whole figure. A and C carried identical
        # four-model legends when these were two figures; the duplicate spent
        # panel area restating the palette.
        # C labels each model once (the correct-outcome series); the error
        # series are the same colours dashed, so they must not double the
        # legend. There is no 'Observed' entry any more -- the observation
        # is the zero line.
        handles, labels = ax_c.get_legend_handles_labels()
        if handles:
            # Two columns: the eight model names are long, and three columns
            # run off the figure's edges at this type size.
            fig.legend(
                handles, labels, loc="outside lower center",
                ncol=2, frameon=False,
            )
        fig.suptitle("Model comparison: mechanism and adjudication")

    return fig, {
        "kind": "mechanistic_model_comparison",
        "title": "Model comparison: mechanism and adjudication",
        "columns_read": {
            "ssmcomparison": ["subject", "condition", "model", "delta_bic", "converged"],
            "ssmcomparisonstats": [
                "analysis", "model", "condition", "criterion", "mean",
                "ci95_low", "ci95_high", "p",
            ],
            "ssmtimecourse": [
                "subject", "condition", "model", "trial_class", "time_s",
                "criterion", "mean_decision_variable",
            ],
            "ssmdistributioncheckstats": [
                "analysis", "condition", "model", "trial_class", "outcome",
                "quantile", "mean_residual_s", "ci95_low", "ci95_high",
                "n_subjects",
            ],
            "ssmheldout": [
                "subject", "condition", "model", "fold", HELDOUT_SCORE, "n_test",
            ],
            "ssmheldoutstats": [
                "analysis", "model", "condition", "criterion", "n_subjects",
                "mean", "ci95_low", "ci95_high", "t", "p", "cohens_dz",
            ],
            "ssmheldoutpairwise": [
                "analysis", "model_a", "model_b", "condition", "mean",
                "ci95_low", "ci95_high", "p",
            ],
        },
        "statistics_source": (
            "ssmdistributioncheckstats for C; "
            "ssmcomparisonstats[analysis=ssm_mechanistic_model_comparison] for D; "
            "ssmheldoutstats for E; ssmheldoutpairwise for F. Intervals are "
            "registered, never refitted from the dots or the curves."
        ),
        "time_horizon_s": common_horizon,
        "palette": {model: style.MODEL_COLORS[model] for model in models},
        "deduplication": "subject-balanced; explicit trial_class=all rows only",
        "uncertainty": (
            "within-subject 95% CI bands for A-B; registered 95% CIs for C-F"
        ),
        "models": models,
        "caveat": (
            "Read D-F as model *selection*, not measurement. Whether the models "
            "can be told apart at this design's sample size is read from the "
            "recovery study (F15), which simulates each subject's own trials. "
            "Additive urgency adds a linearly growing urgency to the filtered "
            "evidence (a linearly falling threshold); multiplicative urgency "
            "divides the threshold by it (a hyperbolic fall), so their contrast "
            "is additive against multiplicative urgency. Panels A and B are "
            "trimmed to "
            f"{common_horizon:.3g} s, the last time every subject's fit "
            "contributes; past it the group mean is over a shrinking, "
            "self-selected subset. C is an absolute-fit check and does not "
            "depend on the model set being complete, which is what makes it "
            "a stronger argument than D. D is in sample; E and F are not."
        ),
    }


def build_ssmcomparison_urgency(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F14: what does the speed instruction change about urgency?

    Five panels. **A-D are the four urgency-model parameters**, Fast against
    Slow, one narrow paired panel each. **E interrogates the one that moves**:
    its contrast under each robustness refit, which answers the censoring
    objection A-D raise.

    These were two figures, and the criterion-scale panel was in both -- the
    same parameter, the same contrast, drawn twice across the battery. Merged,
    the parameter that carries the effect sits beside the three that do not,
    which is the actual argument: the speed instruction acts on urgency growth
    *rather than* on when urgency starts or on motor delay.

    Panel notes that are results, not layout:

    - **The figure argues from two nulls**, so each null carries the smallest
      effect it excludes rather than a bare p. "n.s." asserts nothing; "within
      0.114 s of zero" does. The bound is read from
      `equivalence_bound` on the registered contrast -- the figure derives no
      inferential quantity of its own.
    - **Lower criterion scale means faster-rising urgency.** It is threshold
      over urgency slope, so B's Fast mean sitting *below* Slow is the effect
      and not its opposite.
    - **Ringed points are censored, not estimated** -- the optimizer left them
      within 1% of the parameter's upper bound -- and pairs touching one are
      dashed. A pair censored at both ends otherwise draws a flat line that
      reads as a measured "no change" the fit never claimed.
    - **E is the censoring defence.** When censoring is asymmetric in the
      direction of the effect, the refit with wider bounds, where no cell is
      censored, is the one that matters: it is coloured.
    """
    stats_table = tables.analysis("ssmcomparisonstats")
    boundary = tables.analysis("ssmboundaryaudit")
    robustness = tables.analysis("ssmrobustnessstats")

    contrast_rows = urgency_contrast_rows(stats_table).set_index("parameter")

    with style.apply_publication_style():
        fig = plt.figure(figsize=(style.WIDTH_DOUBLE_IN, 2.75))
        # Four narrow parameter panels over a wider pair. The paired panels
        # hold two x positions each and need no width; the refit forest needs
        # room for its row labels, so it takes three columns of the lower row.
        # One row. Four narrow paired panels and one wider forest: six panels
        # across 180 mm gave each ~1.1 in, at which the Fast/Slow tick labels
        # collide into one word, so the effect size and the refits share a
        # panel instead of taking one each.
        # Explicit ratios rather than equal columns: A-D each carry a two-line
        # effect annotation about as wide as the axes, while the forest's long
        # row labels are right-aligned against its axis and leave slack on its
        # left. Moving that slack to the paired panels costs the forest
        # nothing it was using.
        grid = fig.add_gridspec(1, 5, width_ratios=[1.15, 1.15, 1.15, 1.15, 2.55])
        parameter_axes = [fig.add_subplot(grid[0, column]) for column in range(4)]
        ax_robust = fig.add_subplot(grid[0, 4])

        for index, (ax, parameter) in enumerate(zip(parameter_axes, _URGENCY_PARAMETERS)):
            style.panel_label(ax, "ABCD"[index])
            urgency_condition_panel(ax, tables, parameter)

        # --- E: the effect size, and the refits that defend it ---------------
        #
        # These were two panels showing the same contrast: the production fit
        # with its interval, and the same contrast under the refits whose
        # baseline is a near-duplicate of it. As one forest the production fit
        # is simply the top row, which also puts it next to the robustness
        # baseline so the reader can see they are different runs agreeing
        # rather than one number quoted twice.
        style.panel_label(ax_robust, "E")
        scale_row = contrast_rows.loc[URGENCY_SCALE]
        contrast_grid = robustness.loc[
            (robustness["analysis"] == "ssm_robustness_parameter_contrast")
            & (robustness["parameter"] == URGENCY_SCALE)
        ].copy()
        order = ["baseline"] + [
            name for name in contrast_grid["configuration"] if name != "baseline"
        ]
        contrast_grid["order"] = contrast_grid["configuration"].map(
            {name: index for index, name in enumerate(order)}
        )
        contrast_grid = contrast_grid.sort_values("order", ascending=False)

        # forest() inverts the y axis, so index 0 is the top row: the
        # production fit goes first.
        labels = ["production fit"] + [
            _ROBUSTNESS_LABELS.get(name, name)
            for name in contrast_grid["configuration"]
        ]
        centres = [float(scale_row["mean_difference"])] + list(contrast_grid["mean_difference"])
        lows = [float(scale_row["ci95_low"])] + list(contrast_grid["ci95_low"])
        highs = [float(scale_row["ci95_high"])] + list(contrast_grid["ci95_high"])
        # Colour marks the refit with no censored cell -- the one that answers
        # the censoring objection. The production fit is ink: it is the result,
        # not a sensitivity check.
        colors = [style.INK] + [
            style.CONDITION_COLORS["fast"] if count == 0 else style.INK
            for count in contrast_grid["n_cells_near_upper_bound"]
        ]
        forest(
            ax_robust,
            labels=labels,
            centres=np.asarray(centres, dtype=float),
            lows=np.asarray(lows, dtype=float),
            highs=np.asarray(highs, dtype=float),
            colors=colors,
            reference=0.0,
        )
        # A rule between the result and the checks on it.
        ax_robust.axhline(
            0.5, color=style.INK_MUTED, linewidth=0.6,
            linestyle=":", zorder=0,
        )
        ax_robust.set_xlabel("Δ criterion scale (s)")
        ax_robust.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))

        fig.suptitle("Urgency parameters, Fast vs. Slow")

    counts = boundary.loc[boundary["model"] == "urgency"].set_index("condition")
    column = f"{URGENCY_SCALE}_near_upper"
    return fig, {
        "kind": "paired_condition_contrast_grid",
        "title": "Urgency parameters, Fast vs. Slow",
        "columns_read": {
            "ssmcomparison": [
                "subject", "condition", "model", "converged", *_URGENCY_PARAMETERS,
            ],
            "ssmcomparisonstats": [
                "analysis", "parameter", "mean_difference", "sem_difference",
                "ci95_low", "ci95_high", "equivalence_bound", "t", "p", "df",
                "cohens_dz",
            ],
            "ssmboundaryaudit": ["model", "condition", f"{URGENCY_SCALE}_near_upper"],
            "ssmrobustnessstats": [
                "analysis", "configuration", "parameter", "mean_difference",
                "ci95_low", "ci95_high", "n_cells_near_upper_bound",
            ],
        },
        "statistics_source": (
            "ssmcomparisonstats[analysis=ssm_urgency_condition_contrast] for A-D, "
            "intervals and equivalence bounds registered; "
            "ssmrobustnessstats[analysis=ssm_robustness_parameter_contrast] for E"
        ),
        "palette": {
            condition: style.CONDITION_COLORS[condition]
            for condition in ("fast", "slow")
        },
        "censored_cells": {
            condition: int(counts.loc[condition, column])
            for condition in ("fast", "slow")
            if column in counts and condition in counts.index
        },
        "caveat": (
            "criterion scale is threshold / urgency slope: smaller means "
            "faster-rising urgency, so a negative Fast-minus-Slow difference "
            "means urgency grows FASTER in Fast blocks. Ringed points are "
            "censored, not estimated, and pairs touching one are dashed. E "
            "answers the objection that raises: the refit with wider bounds "
            "has no censored cell, so its contrast shows whether censoring "
            "attenuates the effect or creates it. E's baseline is the "
            "robustness grid's own refit rather than the production fit in "
            "A-D. How well each parameter recovers is read from F15; these "
            "are group contrasts, not per-subject measurements. The "
            "non-decision panel is the residual after motor correction, which "
            "is why it sits at a few milliseconds."
        ),
    }


def _selection_matrix(ax: Axes, model_stats: pd.DataFrame, evidence: str) -> None:
    """Model recovery for the models of one evidence input, in percent.

    Rows are the simulated models of `evidence`; columns are the fitted models
    of the same input plus one column for every model of the other input
    together, so each row still sums to 100 and a dataset taken for the other
    evidence input is counted rather than dropped.
    """
    other = "logodds" if evidence == "lead" else "lead"
    other_label = "Any log-odds\nmodel" if other == "logodds" else "Any lead\nmodel"
    confusion = model_stats.pivot_table(
        index="true_model", columns="selected_model", values="selection_rate", aggfunc="sum",
    )
    rows = [name for name in style.MODEL_ORDER
            if name in confusion.index and style.model_evidence(name) == evidence]
    if not rows:
        ax.set_axis_off()
        return
    same = [name for name in style.MODEL_ORDER if style.model_evidence(name) == evidence]
    others = [name for name in confusion.columns if style.model_evidence(name) == other]
    matrix = confusion.reindex(index=rows, columns=same).fillna(0.0)
    matrix[other_label] = confusion.reindex(index=rows, columns=others).fillna(0.0).sum(axis=1)
    values = matrix.to_numpy(dtype=float)
    image = ax.imshow(values, cmap="Greys", vmin=0.0, vmax=1.0, aspect="auto")
    columns = [_TICK_MODEL_LABELS.get(name, name) for name in same] + [other_label]
    ax.set_xticks(range(len(columns)), columns, fontsize=style.DENSE_PT)
    ax.set_yticks(range(len(rows)), [_SHORT_MODEL_LABELS.get(name, name) for name in rows],
                  fontsize=style.DENSE_PT)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            rate = float(values[row, column])
            if rate > 0:
                ax.text(column, row, f"{100 * rate:.0f}", ha="center", va="center",
                        fontsize=style.DENSE_PT, color=style.SURFACE if rate > 0.5 else style.INK)
    ax.set(xlabel="Selected (% of datasets)", ylabel="Simulated")
    image.set_rasterized(True)


_EVIDENCE_RULES: tuple[str, ...] = (
    "urgency", "urgency_free_tau", "additive_urgency", "collapsing", "filtered_fixed", "ddm",
)


# Report names for the six rules (report Section 4), one per model, so a
# report figure needs no caption key mapping panel labels to the text. The
# slide figures keep the shorter `_TICK_MODEL_LABELS`.
REPORT_RULE_TICKS: dict[str, str] = {
    "urgency": "Multiplicative\nurgency",
    "urgency_free_tau": "Urgency with\nfitted filter",
    "additive_urgency": "Additive\nurgency",
    "collapsing": "Collapsing\nthreshold",
    "filtered_fixed": "Fixed threshold\non filtered evidence",
    "ddm": "DDM",
}
REPORT_RULE_NAMES: dict[str, str] = {
    rule: label.replace("\n", " ") for rule, label in REPORT_RULE_TICKS.items()
}


def _heldout_versus_ddm(tables: BehaviorTableSet) -> pd.DataFrame:
    heldout = tables.analysis("ssmheldoutstats")
    return heldout.loc[
        (heldout["condition"] == "all") & (heldout["criterion"] == HELDOUT_SCORE)
    ].set_index("model")


def heldout_by_evidence_panel(
    ax: Axes, tables: BehaviorTableSet, labels: dict[str, str] | None = None,
) -> None:
    """Held-out log-likelihood per trial against the token-lead DDM, each
    rule on both inputs (filled circle: token lead; open square: log odds)."""
    labels = labels or _TICK_MODEL_LABELS
    versus_ddm = _heldout_versus_ddm(tables)
    for index, rule in enumerate(_EVIDENCE_RULES):
        for offset, model in ((-0.16, rule), (0.16, rule + style.LOGODDS_SUFFIX)):
            evidence = style.model_evidence(model)
            if model == BASELINE_MODEL:
                mean, low, high = 0.0, np.nan, np.nan
            elif model in versus_ddm.index:
                row = versus_ddm.loc[model]
                mean, low, high = float(row["mean"]), float(row["ci95_low"]), float(row["ci95_high"])
            else:
                continue
            ax.errorbar(
                index + offset, mean,
                yerr=None if not np.isfinite(low) else [[mean - low], [high - mean]],
                fmt=style.EVIDENCE_MARKERS[evidence], color=style.MODEL_COLORS[rule],
                markerfacecolor=style.MODEL_COLORS[rule] if evidence == "lead" else style.SURFACE,
                markersize=6, capsize=2, linewidth=1.2,
            )
    ax.axhline(0.0, color=style.INK_MUTED, linewidth=0.8, zorder=0)
    ax.set_xticks(range(len(_EVIDENCE_RULES)), [labels[r] for r in _EVIDENCE_RULES],
                  fontsize=style.DENSE_PT)
    ax.set_ylabel("Held-out log-likelihood per trial\nminus DDM (token lead)"
                  if labels is REPORT_RULE_TICKS else
                  "Held-out log-likelihood per trial\nminus fixed threshold (lead)")
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", linestyle="none", color=style.INK, label="Token lead"),
            Line2D([0], [0], marker="s", linestyle="none", color=style.INK,
                   markerfacecolor=style.SURFACE, label="Log odds of winning"),
        ],
        loc="lower left", frameon=False, fontsize=style.DENSE_PT,
    )


def _contrast_forest(ax: Axes, rows: list[tuple[str, dict[str, Any]]]) -> None:
    """Paired held-out contrasts, top to bottom in the order given, with the
    registered test marker to the right of each row."""
    if not rows:
        ax.set_axis_off()
        return
    forest(
        ax,
        labels=[label for label, _ in rows],
        centres=np.array([c["mean"] for _, c in rows]),
        lows=np.array([c["ci_low"] for _, c in rows]),
        highs=np.array([c["ci_high"] for _, c in rows]),
        reference=0.0,
    )
    for position, (_, contrast) in enumerate(rows):
        ax.text(1.01, position, marker_or_missing(contrast["p"]), transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=style.ANNOTATION_PT, color=style.INK)
    ax.tick_params(axis="y", labelsize=style.DENSE_PT)


def logodds_minus_lead_panel(
    ax: Axes, tables: BehaviorTableSet, labels: dict[str, str] | None = None,
) -> None:
    """Each rule's log-odds version minus its token-lead version, held out."""
    labels = labels or _SHORT_MODEL_LABELS
    pairwise = tables.analysis("ssmheldoutpairwise")
    rows = []
    for rule in _EVIDENCE_RULES:
        contrast = _pairwise_contrast(pairwise, rule + style.LOGODDS_SUFFIX, rule)
        if contrast is not None:
            rows.append((labels[rule], contrast))
    _contrast_forest(ax, rows)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.set_xlabel("Log odds minus token lead\n(held-out log-likelihood per trial)")


def urgency_minus_filtered_panel(ax: Axes, tables: BehaviorTableSet) -> None:
    """Multiplicative urgency against a fixed threshold on filtered evidence,
    on each input; on the log odds this is urgency against committing at a
    fixed chance of winning."""
    pairwise = tables.analysis("ssmheldoutpairwise")
    rows = []
    for evidence, label in (("", "Token lead"), (style.LOGODDS_SUFFIX, "Log odds")):
        contrast = _pairwise_contrast(pairwise, "urgency" + evidence, "filtered_fixed" + evidence)
        if contrast is not None:
            rows.append((label, contrast))
    _contrast_forest(ax, rows)
    ax.set_title("Multiplicative urgency minus\nfixed threshold on filtered evidence",
                 fontsize=style.DENSE_PT, fontweight="normal", color=style.INK)
    ax.set_xlabel("Held-out log-likelihood\nper trial")
    # Top-to-bottom order, as forest() draws it.
    ax.set_ylim(len(rows) - 0.4, -0.6)


def _falls_with_time(model: str) -> bool:
    rule = model.removesuffix(style.LOGODDS_SUFFIX)
    return "urgency" in rule or rule == "collapsing"


# Each question asked of a selected model, against the model that simulated
# the data: does it get the threshold's course (fixed or falling), the
# evidence input, the rule (whatever the input)?
_RECOVERY_QUESTIONS: tuple[tuple[str, Callable[[str, str], bool]], ...] = (
    ("Fixed or\nfalling threshold", lambda true, chosen: _falls_with_time(true) == _falls_with_time(chosen)),
    ("Evidence\ninput", lambda true, chosen: style.model_evidence(true) == style.model_evidence(chosen)),
    ("Rule", lambda true, chosen: true.removesuffix(style.LOGODDS_SUFFIX)
     == chosen.removesuffix(style.LOGODDS_SUFFIX)),
)


def recovery_by_question(model_stats: pd.DataFrame) -> pd.DataFrame:
    """Datasets (of those simulated from each model) in which the BIC-selected
    model answers each question as the simulating model does.

    Reads the registered confusion counts (`n_selected` of `n_repetitions`);
    nothing is refitted. Rows are the twelve rule x input models.
    """
    rows = []
    for rule in _EVIDENCE_RULES:
        for model in (rule, rule + style.LOGODDS_SUFFIX):
            cells = model_stats.loc[model_stats["true_model"] == model]
            if cells.empty:
                continue
            record = {"true_model": model, "n_repetitions": int(cells["n_repetitions"].iloc[0])}
            for question, agrees in _RECOVERY_QUESTIONS:
                hit = cells["selected_model"].map(lambda chosen, t=model: agrees(t, chosen))
                record[question] = int(cells.loc[hit, "n_selected"].sum())
            rows.append(record)
    return pd.DataFrame(rows)


def urgency_condition_panel(
    ax: Axes, tables: BehaviorTableSet, parameter: str, ylabel: str | None = None,
) -> None:
    """One multiplicative-urgency parameter, Fast against Slow, one line per
    participant; ringed points sit within 1% of the parameter's upper limit
    and pairs touching one are dashed. The title gives the Fast - Slow mean
    and its registered test (or, when not significant, the registered bound)."""
    fits = tables.analysis("ssmcomparison")
    stats_table = tables.analysis("ssmcomparisonstats")
    urgency = fits.loc[(fits["model"] == "urgency") & fits["converged"].astype(bool)]
    contrast_rows = urgency_contrast_rows(stats_table).set_index("parameter")
    marked = urgency.assign(censored=near_upper_bound(urgency, parameter))
    by_condition = {
        condition: marked.loc[marked["condition"] == condition].set_index("subject")
        for condition in ("fast", "slow")
    }
    index = by_condition["fast"].index.intersection(by_condition["slow"].index)
    scale = _PARAMETER_DISPLAY_SCALE.get(parameter, 1.0)
    values = {c: f.loc[index, parameter].to_numpy(dtype=float) * scale for c, f in by_condition.items()}
    censored = {c: f.loc[index, "censored"].to_numpy(dtype=bool) for c, f in by_condition.items()}
    paired_slope(
        ax,
        values_a=values["fast"], values_b=values["slow"],
        label_a="Fast", label_b="Slow",
        color_a=style.CONDITION_COLORS["fast"],
        color_b=style.CONDITION_COLORS["slow"],
        ylabel=ylabel or _PARAMETER_LABELS[parameter],
        dashed_mask=censored["fast"] | censored["slow"],
    )
    finite = np.isfinite(values["fast"]) & np.isfinite(values["slow"])
    for x, condition in ((0.0, "fast"), (1.0, "slow")):
        pinned = values[condition][finite & censored[condition]]
        ax.scatter(np.full(pinned.shape, x), pinned, facecolors="none", edgecolors=style.INK,
                   linewidths=1.0, s=44, zorder=4)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
    if parameter not in contrast_rows.index:
        return
    row = contrast_rows.loc[parameter]
    mean = float(row["mean_difference"]) * scale
    marker = marker_or_missing(row["p"])
    if not is_significant(row["p"]):
        bound = float(row.get("equivalence_bound", np.nan)) * scale
        if np.isfinite(bound):
            marker = f"|Δ| < {_compact_effect(bound)}"
    sign = "+" if mean >= 0 else "−"
    ax.set_title(f"Δ = {sign}{_compact_effect(abs(mean))}\n{marker}",
                 fontsize=style.DENSE_PT, fontweight="normal", color=style.INK, linespacing=1.25)


def build_ssmcomparison_evidence(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F22: the same six rules driven by the token lead or by the log odds of winning.

    A: held-out log-likelihood per trial against the lead fixed-threshold
    integrator, each rule on both inputs (circle: token lead; square: log
    odds). B: each rule's log-odds version minus its lead version. C: urgency
    gating against a fixed threshold on filtered evidence, on each input; on
    the log odds this is the contrast between urgency and committing at a
    fixed chance of winning. D: model recovery for the log-odds models.
    Intervals are the registered 95% CIs; markers are the registered tests.
    """
    model_stats = tables.analysis("ssmmodelrecoverystats")
    model_stats = model_stats.loc[
        (model_stats["truth_subset"] == "all") & (model_stats["criterion"] == "bic")
    ]

    with style.apply_publication_style():
        fig = Figure(figsize=(style.WIDTH_DOUBLE_IN, 9.2), layout="constrained")
        top, middle, bottom = fig.subfigures(3, 1, hspace=0.04, height_ratios=(1.0, 0.8, 1.15))
        ax_a = top.subplots(1, 1)
        ax_b, ax_c = middle.subplots(1, 2, gridspec_kw={"width_ratios": (1.3, 1.0)})
        ax_d = bottom.subplots(1, 1)
        heldout_by_evidence_panel(ax_a, tables)
        logodds_minus_lead_panel(ax_b, tables)
        urgency_minus_filtered_panel(ax_c, tables)
        _selection_matrix(ax_d, model_stats, "logodds")
        for ax, letter in zip((ax_a, ax_b, ax_c, ax_d), "ABCD"):
            style.panel_label(ax, letter)

    metadata = {
        "kind": "evidence_input_comparison",
        "title": "Token lead against log odds of winning as the evidence input",
        "columns_read": {
            "ssmheldoutstats": ["model", "condition", "criterion", "mean", "ci95_low", "ci95_high"],
            "ssmheldoutpairwise": ["model_a", "model_b", "condition", "criterion", "mean",
                                   "ci95_low", "ci95_high", "p"],
            "ssmmodelrecoverystats": ["truth_subset", "criterion", "true_model", "selected_model",
                                      "selection_rate"],
        },
        "statistics_source": "ssmheldoutstats (A), ssmheldoutpairwise (B, C), ssmmodelrecoverystats (D)",
    }
    return fig, metadata


def build_ssmrecovery_identifiability(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F15: can this design recover its own parameters and tell its models apart?

    Panel notes that are results, not layout:

    - **A is the contested pair**: `urgency_scale` and `urgency_onset_s`
      recovered against their true values.
    - **B is the whole grid**, so the failures are visible rather than
      omitted (the write-up, docs/behavior.md F13, names them).
    - **D relates B's time parameters to the solver.** Recovery tracks how far
      a parameter's true spread exceeds the solver's own time discretisation;
      a quantity cannot be estimated below the resolution of the solver that
      generated it.
    - **C is model selection**, in percent of each simulated model's
      datasets.

    Truths are drawn from the accepted fits, so `boundary_rate` is high: a
    subject whose `urgency_scale` sits at its 2.0 upper limit supplies a truth
    at that limit, and refitting it lands there again. The sidecar carries the
    rate per model.

    B lists every model x parameter pair (more than 30 rows), so it takes the
    right column of the top two rows; C, the 8 x 8 selection matrix, takes the
    full width below.
    """
    parameter = tables.analysis("ssmparameterrecovery")
    parameter_stats = tables.analysis("ssmparameterrecoverystats")
    parameter_stats = parameter_stats.loc[parameter_stats["truth_subset"] == "all"]
    model_stats = tables.analysis("ssmmodelrecoverystats")
    model_stats = model_stats.loc[
        (model_stats["truth_subset"] == "all") & (model_stats["criterion"] == "bic")
    ]
    # F15 is the token-lead models; the log-odds versions' recovery is F22.
    lead_truth = parameter_stats["true_model"].map(style.model_evidence) == "lead"
    parameter_stats = parameter_stats.loc[lead_truth]
    parameter = parameter.loc[parameter["true_model"].map(style.model_evidence) == "lead"]

    with style.apply_publication_style():
        fig = plt.figure(figsize=(style.WIDTH_DOUBLE_IN, 11.0))
        layout = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.5],
                                  height_ratios=[1.0, 1.0, 1.45])
        ax_a = fig.add_subplot(layout[0, 0])
        ax_d = fig.add_subplot(layout[1, 0])
        ax_b = fig.add_subplot(layout[0:2, 1])
        ax_c = fig.add_subplot(layout[2, :])
        for ax, letter in zip((ax_a, ax_b, ax_c, ax_d), "ABCD"):
            style.panel_label(ax, letter)

        # --- A: the two parameters whose identifiability was contested ------
        contested = ("urgency_scale", "urgency_onset_s")
        markers = {"urgency_scale": "o", "urgency_onset_s": "s"}
        limits = []
        for name in contested:
            rows = parameter.loc[
                (parameter["true_model"] == "urgency")
                & (parameter["parameter"] == name)
            ]
            if rows.empty:
                continue
            true = rows["true_value"].to_numpy(dtype=float)
            estimated = rows["estimated_value"].to_numpy(dtype=float)
            limits.extend([true, estimated])
            ax_a.scatter(
                true, estimated, s=26, marker=markers[name],
                facecolors="none", edgecolors=style.INK, linewidths=1.0,
                label=_PARAMETER_LABELS.get(name, name),
            )
        if limits:
            flat = np.concatenate(limits)
            flat = flat[np.isfinite(flat)]
            span = (float(np.min(flat)), float(np.max(flat)))
            ax_a.plot(span, span, color=style.INK_MUTED, linewidth=0.9, zorder=0)
        ax_a.set(xlabel="True value", ylabel="Recovered value")
        # Upper left is empty (the points lie along the identity line); the
        # small key fits there in a narrow panel.
        ax_a.legend(loc="upper left", framealpha=0.85, fontsize=style.DENSE_PT,
                    handletextpad=0.3, borderaxespad=0.3)

        # --- B: every model x parameter, with its interval ------------------
        grid = parameter_stats.dropna(subset=["correlation"]).copy()
        grid["label"] = (
            grid["true_model"].map(_SHORT_MODEL_LABELS).fillna(grid["true_model"])
            + " · " + grid["parameter"]
        )
        grid = grid.sort_values("correlation")
        if len(grid):
            forest(
                ax_b,
                labels=grid["label"].tolist(),
                centres=grid["correlation"].to_numpy(dtype=float),
                lows=grid["correlation_ci95_low"].to_numpy(dtype=float),
                highs=grid["correlation_ci95_high"].to_numpy(dtype=float),
                reference=0.0,
            )
            ax_b.tick_params(axis="y", labelsize=style.DENSE_PT)
        ax_b.set_xlabel("Recovery r")

        # --- C: model selection, true against selected ----------------------
        _selection_matrix(ax_c, model_stats, "lead")

        # --- D: why the non-decision rows in B fail -------------------------
        spans = (
            parameter.groupby(["true_model", "parameter"])["true_value"]
            .agg(lambda values: float(np.nanmax(values) - np.nanmin(values)))
            .rename("spread")
            .reset_index()
        )
        merged = parameter_stats.merge(spans, on=["true_model", "parameter"])
        merged = merged.dropna(subset=["correlation", "spread"])
        # Only parameters in seconds can be compared with the solver step.
        merged = merged.loc[
            (merged["spread"] > 0) & merged["parameter"].astype(str).str.endswith("_s")
        ]
        if len(merged):
            ratio = merged["spread"].to_numpy(dtype=float) / SOLVER_STEP_S
            ax_d.scatter(
                ratio, merged["correlation"].to_numpy(dtype=float),
                s=26, facecolors="none", edgecolors=style.INK, linewidths=1.0,
            )
            ax_d.set_xscale("log")
            ax_d.set_xlim(right=float(np.max(ratio)) * 3.0)
            ax_d.axvline(1.0, color=style.INK_MUTED, linewidth=0.9, zorder=0)
            ax_d.axhline(0.0, color=style.INK_MUTED, linewidth=0.9, zorder=0)
        ax_d.set(
            xlabel="True spread ÷ solver step", ylabel="Recovery correlation",
        )

        fig.suptitle("Parameter and model recovery, in the fitted region")

    boundary = (
        parameter_stats.groupby("true_model")["boundary_rate"].first().round(2).to_dict()
        if "boundary_rate" in parameter_stats else {}
    )
    metadata = {
        "kind": "recovery_identifiability",
        "title": "Parameter and model recovery, in the fitted region",
        "columns_read": {
            "ssmparameterrecovery": ["true_model", "parameter", "true_value", "estimated_value"],
            "ssmparameterrecoverystats": [
                "truth_subset", "true_model", "parameter", "correlation",
                "correlation_ci95_low", "correlation_ci95_high", "boundary_rate",
            ],
            "ssmmodelrecoverystats": [
                "truth_subset", "criterion", "true_model", "selected_model", "selection_rate",
            ],
        },
        "statistics_source": (
            "ssmparameterrecoverystats for A, B and D; ssmmodelrecoverystats "
            "for C. D's spread ratio is a descriptive summary of the persisted "
            "true values against SOLVER_STEP_S."
        ),
        "uncertainty": "registered 95% CIs on the recovery correlations in B",
        "solver_step_s": SOLVER_STEP_S,
        "boundary_rate": boundary,
        "caveat": (
            "Truths are the accepted per-subject fits, each simulated on that "
            "subject's own trials and token sequences, so this answers whether "
            "the models are separable *where the data live*. Truths that sit "
            "at a nested limit (a variability, collapse or additive term at 0) "
            "make a model identical to its simpler parent; recovery is "
            "reported with and without them. D compares each time parameter's "
            "true spread with the solver step: a spread under one step is "
            "finer than the discretisation that generated the data."
        ),
    }
    return fig, metadata


# --- Report supplement figures (F25, F26) -----------------------------------
#
# The written report names models in prose ("multiplicative urgency with the
# token lead"), so these figures use the same names and need no caption key.

_REPORT_MODEL_ORDER: tuple[str, ...] = tuple(
    model for rule in _EVIDENCE_RULES for model in (rule, rule + style.LOGODDS_SUFFIX)
) + ("ddm_variability", "urgency_variability")

_REPORT_VARIANT_NAMES: dict[str, str] = {
    "ddm_variability": "DDM with variability",
    "urgency_variability": "Urgency with variability",
}

# Parameter columns of the recovery grid, in the order the report introduces
# them, with the report's names.
_REPORT_PARAMETER_NAMES: dict[str, str] = {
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

_REPORT_ROBUSTNESS_LABELS: dict[str, str] = {
    "baseline": "Refit, same settings",
    "solver_20ms": "Solver step 20 ms",
    "nondecision_below_zero": "Non-decision time\ndown to −0.3 s",
    "expanded_bounds": "Upper limits doubled",
}


def report_model_name(model: str) -> str:
    """The report's name for one of the fourteen fitted models."""
    if model in _REPORT_VARIANT_NAMES:
        return _REPORT_VARIANT_NAMES[model]
    rule = model.removesuffix(style.LOGODDS_SUFFIX)
    evidence = "log odds" if style.model_evidence(model) == "logodds" else "token lead"
    return f"{REPORT_RULE_NAMES[rule]}, {evidence}"


def _bic_recovery(tables: BehaviorTableSet) -> pd.DataFrame:
    stats_table = tables.analysis("ssmmodelrecoverystats")
    return stats_table.loc[
        (stats_table["truth_subset"] == "all") & (stats_table["criterion"] == "bic")
    ]


def recovery_counts(model_stats: pd.DataFrame) -> pd.DataFrame:
    """Datasets simulated from each model (rows) in which BIC selects each
    model (columns), as registered counts, in the report's model order."""
    counts = model_stats.pivot_table(
        index="true_model", columns="selected_model", values="n_selected", aggfunc="sum",
    )
    rows = [model for model in _REPORT_MODEL_ORDER if model in counts.index]
    return counts.reindex(index=rows, columns=list(_REPORT_MODEL_ORDER)).fillna(0).astype(int)


def recovery_confusion_panel(ax: Axes, tables: BehaviorTableSet) -> None:
    """Model recovery among all fourteen fitted models, as counts of datasets."""
    model_stats = _bic_recovery(tables)
    counts = recovery_counts(model_stats)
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
                ax.text(column, row, f"{values[row, column]:.0f}", ha="center", va="center",
                        fontsize=style.DENSE_PT,
                        color=style.SURFACE if values[row, column] / n > 0.5 else style.INK)
    ax.set_yticks(range(len(counts.index)), [report_model_name(m) for m in counts.index],
                  fontsize=style.DENSE_PT)
    ax.set_xticks(range(len(counts.columns)), [report_model_name(m) for m in counts.columns],
                  fontsize=style.DENSE_PT, rotation=90)
    ax.tick_params(length=0)
    # White rules between rules: each pair of rows is one rule on both inputs.
    for boundary in np.arange(1.5, 12, 2.0):
        ax.axhline(boundary, color=style.SURFACE, linewidth=1.5)
        ax.axvline(boundary, color=style.SURFACE, linewidth=1.5)
    ax.set_xlabel(f"Selected by BIC (datasets, of {n})")
    ax.set_ylabel("Simulated from")


def parameter_recovery_grid_panel(ax: Axes, tables: BehaviorTableSet) -> None:
    """Correlation between true and recovered values for every parameter of
    every model; blank where a model has no such parameter. Values whose
    registered 95% CI includes zero are printed in italics."""
    stats_table = tables.analysis("ssmparameterrecoverystats")
    stats_table = stats_table.loc[stats_table["truth_subset"] == "all"]
    grid = stats_table.pivot(index="true_model", columns="parameter", values="correlation")
    low = stats_table.pivot(index="true_model", columns="parameter", values="correlation_ci95_low")
    high = stats_table.pivot(index="true_model", columns="parameter", values="correlation_ci95_high")
    rows = [model for model in _REPORT_MODEL_ORDER if model in grid.index]
    columns = [name for name in _REPORT_PARAMETER_NAMES if name in grid.columns]
    grid = grid.reindex(index=rows, columns=columns)
    low = low.reindex(index=rows, columns=columns)
    high = high.reindex(index=rows, columns=columns)
    values = grid.to_numpy(dtype=float)
    image = ax.imshow(np.clip(np.nan_to_num(values, nan=0.0), 0.0, 1.0), cmap="Greys",
                      vmin=0.0, vmax=1.0, aspect="auto")
    image.set_rasterized(True)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            r = values[row, column]
            if not np.isfinite(r):
                continue
            ax.text(column, row, f"{r:.2f}".replace("-", "−"), ha="center", va="center",
                    fontsize=style.DENSE_PT,
                    fontstyle="italic" if _ci_includes_zero(low.iat[row, column], high.iat[row, column])
                    else "normal",
                    color=style.SURFACE if r > 0.5 else style.INK)
    ax.set_yticks(range(len(rows)), [report_model_name(m) for m in rows], fontsize=style.DENSE_PT)
    ax.set_xticks(range(len(columns)), [_REPORT_PARAMETER_NAMES[c] for c in columns],
                  fontsize=style.DENSE_PT, rotation=90)
    ax.tick_params(length=0)
    for boundary in np.arange(1.5, 12, 2.0):
        ax.axhline(boundary, color=style.SURFACE, linewidth=1.5)
    ax.set_xlabel("Correlation between true and recovered values")


def urgency_contrast_rows(stats_table: pd.DataFrame, model: str = "urgency") -> pd.DataFrame:
    """The Fast-minus-Slow parameter contrasts of one multiplicative-urgency
    model in ``ssmcomparisonstats``.

    The table holds them for ``urgency`` and ``urgency_logodds``, named in
    ``model``; tables written before the log-odds rows were added leave
    ``model`` empty on these rows, and those rows are ``urgency``.
    """
    rows = stats_table.loc[stats_table["analysis"] == "ssm_urgency_condition_contrast"]
    names = rows["model"].fillna("urgency") if "model" in rows else pd.Series("urgency", index=rows.index)
    return rows.loc[names.astype(str).replace("", "urgency") == model]


def _ci_includes_zero(low: float, high: float) -> bool:
    """True when a 95% CI contains 0 or a bound is missing (shown in italics)."""
    return bool(pd.isna(low) or pd.isna(high) or (low <= 0.0 <= high))


def build_ssmrecovery_summary(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F25: model and parameter recovery of all fourteen models, report names.

    A: datasets simulated from each model (rows) by the model BIC selects
    (columns), counts. B: recovery correlation for every parameter of every
    model; italic where the registered 95% CI includes zero.
    """
    with style.apply_publication_style():
        fig = Figure(figsize=(style.WIDTH_DOUBLE_IN, 9.0), layout="constrained")
        ax_a, ax_b = fig.subplots(2, 1, height_ratios=(1.25, 1.0))
        recovery_confusion_panel(ax_a, tables)
        parameter_recovery_grid_panel(ax_b, tables)
        for ax, letter in zip((ax_a, ax_b), "AB"):
            style.panel_label(ax, letter)

    metadata = {
        "kind": "recovery_summary",
        "title": "Model and parameter recovery",
        "columns_read": {
            "ssmmodelrecoverystats": ["truth_subset", "criterion", "true_model", "selected_model",
                                      "n_selected", "n_repetitions"],
            "ssmparameterrecoverystats": ["truth_subset", "true_model", "parameter", "correlation",
                                          "correlation_ci95_low"],
        },
        "statistics_source": "ssmmodelrecoverystats (A), ssmparameterrecoverystats (B)",
    }
    return fig, metadata


def distribution_residual_panel(ax: Axes, tables: BehaviorTableSet, evidence: str) -> None:
    """Observed minus predicted decision time at the 10th, 50th and 90th
    percentiles, correct (solid) and error (dashed) trials, the six rules on
    one evidence input; mean and 95% CI over participants, fits to all trials."""
    checks = tables.analysis("ssmdistributioncheckstats")
    checks = checks.loc[(checks["condition"] == "all") & (checks["trial_class"] == "all")]
    ax.axhline(0.0, color=style.INK_MUTED, linewidth=0.6, zorder=0)
    suffix = style.LOGODDS_SUFFIX if evidence == "logodds" else ""
    for offset, rule in zip(np.linspace(-2.5, 2.5, len(_EVIDENCE_RULES)), _EVIDENCE_RULES):
        rows = checks.loc[checks["model"] == rule + suffix]
        for outcome, dashes in (("correct", None), ("error", (2.0, 1.4))):
            subset = rows.loc[rows["outcome"] == outcome].sort_values("quantile")
            if subset.empty:
                continue
            x = subset["quantile"].astype(float).to_numpy() * 100.0 + offset
            y = subset["mean_residual_s"].to_numpy(dtype=float)
            line, = ax.plot(x, y, color=style.MODEL_COLORS[rule], linewidth=1.2, marker="o",
                            markersize=3, markerfacecolor=style.MODEL_COLORS[rule]
                            if outcome == "correct" else style.SURFACE)
            if dashes is not None:
                line.set_dashes(dashes)
            ax.vlines(x, subset["ci95_low"], subset["ci95_high"],
                      color=style.MODEL_COLORS[rule], linewidth=0.8)
    ax.set_xticks([10, 50, 90], ["10th", "50th", "90th"])
    ax.set_xlim(0, 100)
    ax.set(xlabel="Percentile of decision time",
           ylabel="Observed − predicted\ndecision time (s)")
    ax.set_title("Token lead" if evidence == "lead" else "Log odds of winning",
                 fontsize=style.DENSE_PT, fontweight="normal", color=style.INK)


def robustness_contrast_panel(ax: Axes, tables: BehaviorTableSet) -> None:
    """Fast - Slow urgency scale of multiplicative urgency (token lead) in the
    main fit and in each robustness refit, with the registered 95% CIs."""
    stats_table = tables.analysis("ssmcomparisonstats")
    robustness = tables.analysis("ssmrobustnessstats")
    contrast = urgency_contrast_rows(stats_table)
    main = contrast.loc[contrast["parameter"] == URGENCY_SCALE].iloc[0]
    grid = robustness.loc[
        (robustness["analysis"] == "ssm_robustness_parameter_contrast")
        & (robustness["parameter"] == URGENCY_SCALE)
    ].set_index("configuration")
    order = [name for name in _REPORT_ROBUSTNESS_LABELS if name in grid.index]
    labels = ["Main fit"] + [_REPORT_ROBUSTNESS_LABELS[name] for name in order]
    centres = [float(main["mean_difference"])] + [float(grid.loc[n, "mean_difference"]) for n in order]
    lows = [float(main["ci95_low"])] + [float(grid.loc[n, "ci95_low"]) for n in order]
    highs = [float(main["ci95_high"])] + [float(grid.loc[n, "ci95_high"]) for n in order]
    forest(ax, labels=labels, centres=np.asarray(centres), lows=np.asarray(lows),
           highs=np.asarray(highs), reference=0.0)
    ps = [float(main["p"])] + [float(grid.loc[n, "p"]) for n in order]
    for position, p in enumerate(ps):
        ax.text(1.01, position, marker_or_missing(p), transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=style.ANNOTATION_PT, color=style.INK)
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.axhline(0.5, color=style.INK_MUTED, linewidth=0.6, linestyle=":", zorder=0)
    ax.tick_params(axis="y", labelsize=style.DENSE_PT)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.set_xlabel("Fast − Slow urgency scale s (s)")


def build_ssmfitchecks_summary(tables: BehaviorTableSet) -> tuple[Figure, dict[str, Any]]:
    """F26: how well the fitted models reproduce decision times, and the
    Fast/Slow urgency-scale contrast under each robustness refit.

    A, B: observed minus predicted decision time at three percentiles, correct
    and error trials, for the six rules on the token lead (A) and on the log
    odds (B). C: the robustness of the Fast - Slow urgency-scale contrast.
    """
    with style.apply_publication_style():
        fig = Figure(figsize=(style.WIDTH_DOUBLE_IN, 5.6), layout="constrained")
        top, bottom = fig.subfigures(2, 1, hspace=0.04, height_ratios=(1.25, 1.0))
        ax_a, ax_b = top.subplots(1, 2, sharey=True)
        ax_c, ax_key = bottom.subplots(1, 2, gridspec_kw={"width_ratios": (1.2, 1.0)})
        distribution_residual_panel(ax_a, tables, "lead")
        distribution_residual_panel(ax_b, tables, "logodds")
        ax_b.set_ylabel("")
        robustness_contrast_panel(ax_c, tables)
        ax_key.set_axis_off()
        handles = [
            Line2D([0], [0], color=style.MODEL_COLORS[rule], linewidth=1.4, label=REPORT_RULE_NAMES[rule])
            for rule in _EVIDENCE_RULES
        ] + [
            Line2D([0], [0], color=style.INK, linewidth=1.2, marker="o", markersize=3,
                   label="Correct trials"),
            Line2D([0], [0], color=style.INK, linewidth=1.2, marker="o", markersize=3,
                   markerfacecolor=style.SURFACE, dashes=(2.0, 1.4), label="Error trials"),
        ]
        ax_key.legend(handles=handles, loc="center left", frameon=False, fontsize=style.DENSE_PT)
        for ax, letter in zip((ax_a, ax_b, ax_c), "ABC"):
            style.panel_label(ax, letter)

    metadata = {
        "kind": "model_fit_checks",
        "title": "Fit to decision times and robustness of the Fast/Slow contrast",
        "columns_read": {
            "ssmdistributioncheckstats": ["condition", "model", "trial_class", "outcome", "quantile",
                                          "mean_residual_s", "ci95_low", "ci95_high"],
            "ssmcomparisonstats": ["analysis", "parameter", "mean_difference", "ci95_low",
                                   "ci95_high", "p"],
            "ssmrobustnessstats": ["analysis", "configuration", "parameter", "mean_difference",
                                   "ci95_low", "ci95_high", "p"],
        },
        "statistics_source": (
            "ssmdistributioncheckstats (A, B); ssmcomparisonstats and "
            "ssmrobustnessstats[analysis=ssm_robustness_parameter_contrast] (C)"
        ),
    }
    return fig, metadata
