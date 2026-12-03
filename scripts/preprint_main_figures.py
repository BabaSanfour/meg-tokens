"""Main behaviour figures of the Study 1 preprint (Figures 1 and 2), paper style.

Layout and type follow the lab's PCA-trajectory paper: lowercase panel letters,
short grey panel titles, few panels per row, and the colour key gathered in a
legend column under spaced capital headings instead of legends inside panels.
Colours are the poster codes (``rules/oral_deck_design_rules.md``): trial
classes green / blue / orange, Fast red, Slow purple, urgency green, additive
urgency teal, falling (collapsing) threshold brown, fixed thresholds grey or
black. Panels carry no statistics or comments; those go in the captions.

The task schematic redraws the token board of the Cisek-lab talk and the
example-trial profile of the 2022 preprint (Figure 1A-B).
"""

from __future__ import annotations

import re

from contextlib import contextmanager
from math import comb, log
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from meg_tokens.behavior.analyses.sequential_sampling.models import PARAMETER_RANGES
from meg_tokens.reports import style
from meg_tokens.reports.behavior._tables import BehaviorTableSet
from meg_tokens.reports.annotations import significance_marker
from meg_tokens.reports.behavior.modeling import _heldout_versus_ddm

# --- style ----------------------------------------------------------------------

INK, GREY, LIGHT = "#0b0b0b", "#6b6a66", "#bdbcb6"
CLASS = {"easy": "#1baf7a", "ambiguous": "#2a78d6", "misleading": "#eb6834"}
CLASS_NAME = {"easy": "Easy", "ambiguous": "Ambiguous", "misleading": "Misleading"}
COND = {"fast": "#e34948", "slow": "#4a3aa7"}
COND_NAME = {"fast": "Fast", "slow": "Slow"}
# Figure 2 colours: only the three models drawn over the data keep a colour
# (urgency green, falling threshold brown as on the poster, fixed chance of
# winning blue), so none clashes with Fast red and Slow violet; the DDM is
# black and the other rules grey.
MODEL = {"urgency": "#008a17", "urgency_free_tau": GREY, "additive_urgency": GREY, "collapsing": "#7a5c3e",
         "filtered_fixed": "#257de0", "ddm": INK}
RULE_NAME = {
    "urgency": "Multiplicative urgency",
    "urgency_free_tau": "Urgency, free filter",
    "additive_urgency": "Additive urgency",
    "collapsing": "Collapsing threshold",
    "filtered_fixed": "Filtered, fixed threshold",
    "ddm": "DDM",
}
# Model predictions drawn over the data in Figure 2 c-e.
PREDICTED = (
    ("urgency", "Multiplicative urgency", "-"),
    ("collapsing", "Collapsing threshold", "-"),
    ("filtered_fixed_logodds", "Fixed chance of winning", (0, (3, 1.5))),
)

WIDTH_IN = 7.09  # 180 mm, double column

# The report's publication style (font, sizes, bold capital letters, no tick
# marks), with the PCA-paper layout cues on top: short grey panel titles at
# the left, and our own fixed grid instead of constrained layout.
# Nature final-artwork rules (research-figure-guide.nature.com, checked
# 2026-12-02): 183 mm wide (double column), at most 170 mm tall, Helvetica or
# Arial, all text 5-7 pt, bold lowercase panel letters. The rest is the
# report's style (no tick marks, open top and right spines, report colours)
# with the PCA-paper cues (grey panel titles, legend on one line).
NATURE_WIDTH_IN = 183 / 25.4
NATURE_MAX_HEIGHT_IN = 170 / 25.4

_RC = {
    **style._PUBLICATION_RC,
    "figure.constrained_layout.use": False,
    "savefig.bbox": "standard",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.5,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "axes.titlelocation": "left",
    "axes.titlecolor": GREY,
    "axes.titleweight": "normal",
    "axes.titlepad": 5,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3,
}


@contextmanager
def paper_style():
    with plt.rc_context(_RC):
        yield


def save(fig: Figure, out: Path, name: str) -> None:
    """Save inside the paper style: tick labels are drawn at save time and
    would otherwise fall back to the default font."""
    with paper_style():
        fig.savefig(out / f"{name}.pdf")
        fig.savefig(out / f"{name}.png", dpi=220)


def letter(ax, text: str, top_ax=None) -> None:
    """Nature panel letter: 7 pt bold lowercase, outside the top-left corner
    of ``ax`` (at the height of ``top_ax`` when given)."""
    anchor = top_ax if top_ax is not None else ax
    x0 = ax.get_position().x0
    y1 = anchor.get_position().y1
    ax.figure.text(x0 - 0.06, y1 + 0.022, text.lower(), fontsize=7, fontweight="bold", va="bottom", ha="left")


def legend_column(ax, blocks) -> None:
    """The colour key, PCA-paper style: spaced capital headings, short line or
    marker samples. ``blocks`` is a list of (heading, [(sample, label), ...])
    where ``sample`` is a dict of Line2D keyword arguments."""
    ax.axis("off")
    height_in = ax.get_position().height * ax.figure.get_figheight()
    heading_step, entry_step, gap = 0.20 / height_in, 0.165 / height_in, 0.14 / height_in
    y = 1.0
    for heading, entries in blocks:
        ax.text(0.0, y, " ".join(heading.upper()), transform=ax.transAxes, fontsize=6, color=GREY,
                va="top")
        y -= heading_step
        for sample, label in entries:
            xs = [0.065] if sample.get("lw", 1) == 0 else [0.0, 0.13]
            ax.add_line(Line2D(xs, [y - 0.02] * len(xs), transform=ax.transAxes, clip_on=False, **sample))
            ax.text(0.18, y - 0.02, label, transform=ax.transAxes, fontsize=6.5, va="center")
            y -= entry_step
        y -= gap


def _ci(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return float(np.mean(values)), np.nan
    return float(values.mean()), 1.96 * float(values.std(ddof=1)) / np.sqrt(values.size)


def p_win(target: int, other: int) -> float:
    """Chance that ``target`` ends with at least 8 of the 15 tokens."""
    remaining, need = 15 - target - other, max(0, 8 - target)
    if need > remaining:
        return 0.0
    return sum(comb(remaining, k) for k in range(need, remaining + 1)) / 2**remaining


# --- Figure 1 -------------------------------------------------------------------

# Illustrative sequence, 1 = token to the left target (the correct one here).
EXAMPLE = [1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0]
PRESS_TOKENS = 7          # the press comes after the 7th jump ...
PRESS_S = 1.50            # ... at 1.5 s
SIMPLE_RT_S = 0.45        # close to the cohort's mean simple reaction time


def bracket(ax, x0: float, x1: float, y: float, p: float, tick: float) -> None:
    """Significance bracket from x0 to x1 at height y (data units)."""
    ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick], color=INK, lw=0.6, clip_on=False)
    ax.text((x0 + x1) / 2, y + 0.2 * tick, significance_marker(p), ha="center", va="bottom", fontsize=6.5)


CLASS_PAIRS = (("easy", "ambiguous"), ("ambiguous", "misleading"), ("easy", "misleading"))


def class_pair_tests(tables: BehaviorTableSet, analysis: str) -> dict[tuple[str, str], pd.Series]:
    """The report's paired class contrasts (groupstats; Fast and Slow pooled):
    per pair, the class means (participant means averaged) and p."""
    rows = tables.analysis("groupstats")
    rows = rows.loc[rows["analysis"] == analysis].set_index("contrast")
    return {pair: rows.loc[f"{pair[0]}_vs_{pair[1]}"] for pair in CLASS_PAIRS}


def spd_panel(ax, tables: BehaviorTableSet) -> None:
    spd = tables.analysis("spdcumulative")
    for name in CLASS:
        rows = spd.loc[spd["trial_class_name"] == name].sort_values("threshold")
        x = rows["threshold"].to_numpy(dtype=float)
        mean = rows["mean_subject_proportion"].to_numpy(dtype=float)
        half = 1.96 * rows["sem_subject_proportion"].to_numpy(dtype=float)
        ax.fill_between(x, mean - half, mean + half, color=CLASS[name], alpha=0.18, lw=0, step="post")
        ax.step(x, mean, where="post", color=CLASS[name], lw=1.3)
    ax.set_xlim(0.2, 1.0)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])
    ax.set_xlabel("Chance of winning at commitment")
    ax.set_ylabel("Cumulative proportion of trials")
    ax.set_title("At commitment")


def class_condition_panel(ax, tables: BehaviorTableSet, measure: str, ylabel: str, title: str) -> None:
    """Participant means by class, Fast and Slow (mean and 95% CI over
    participants); the corner gives the report's two-way repeated-measures
    ANOVA (condition, class, their interaction)."""
    cells = tables.analysis("conditionclass")
    scale = 1e-3 if measure == "mean_dt_ms" else 1.0
    rng = np.random.default_rng(0)
    for offset, condition in ((-0.14, "fast"), (0.14, "slow")):
        values = [scale * cells.loc[(cells["condition"] == condition) & (cells["trial_class_name"] == name),
                                    measure].to_numpy(dtype=float) for name in CLASS]
        for j, v in enumerate(values):
            ax.scatter(j + offset + rng.uniform(-0.05, 0.05, v.size), v, s=2.5, color=COND[condition],
                       alpha=0.3, linewidths=0, zorder=1)
        stats = [_ci(v) for v in values]
        x = np.arange(3) + offset
        mean = np.array([m for m, _ in stats])
        half = np.array([h for _, h in stats])
        ax.plot(x, mean, color=COND[condition], lw=1.1, zorder=3)
        ax.errorbar(x, mean, yerr=half, fmt="o", color=COND[condition], ms=3.5, capsize=0, elinewidth=0.9,
                    markeredgecolor="white", markeredgewidth=0.4, zorder=4)
    anova = tables.analysis("conditionclassstats")
    anova = anova.loc[anova["measure"] == measure].set_index("effect")["p"]
    lines = [f"{name} {significance_marker(float(anova[effect]))}" for name, effect in
             (("Condition", "condition"), ("Class", "trial_class"), ("Interaction", "condition_x_trial_class"))]
    corner = (0.03, 0.99, "top") if measure == "mean_dt_ms" else (0.03, 0.02, "bottom")
    ax.text(corner[0], corner[1], "\n".join(lines), transform=ax.transAxes, ha="left", va=corner[2],
            fontsize=6, color=INK, linespacing=1.3)
    ax.set_xticks(range(3), ["Easy", "Ambig.", "Mislead."])
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if measure == "accuracy":
        ax.axhline(0.5, color=LIGHT, lw=0.6, zorder=0)
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])
    else:
        ax.set_ylim(0.4, 2.9)
        ax.set_yticks([0.5, 1, 1.5, 2, 2.5], ["0.5", "1.0", "1.5", "2.0", "2.5"])


def quantile_panel(ax, tables: BehaviorTableSet) -> None:
    """Fast and Slow decision-time percentiles (participant quantiles, mean and
    95% CI over participants), with the report's paired Fast - Slow tests at
    the 10th, 50th and 90th percentiles."""
    rows = tables.analysis("dtdistribution")
    rows = rows.loc[(rows["stratum_type"] == "condition") & rows["stratum"].isin(list(COND))]
    columns = ["q10", "q25", "q50", "q75", "q90"]
    levels = np.array([0.10, 0.25, 0.50, 0.75, 0.90])
    right = np.zeros(levels.size)
    for condition in COND:
        values = rows.loc[rows["stratum"] == condition, columns].to_numpy(dtype=float) * 1e-3
        stats = [_ci(values[:, j]) for j in range(levels.size)]
        mean = np.array([m for m, _ in stats])
        half = np.array([h for _, h in stats])
        right = np.maximum(right, mean + half)
        ax.plot(mean, levels, color=COND[condition], lw=1.1)
        ax.errorbar(mean, levels, xerr=half, fmt="o", color=COND[condition], ms=3.5, capsize=0, elinewidth=0.9)
    tests = tables.analysis("dtdistributionstats")
    tests = tests.loc[(tests["stratum_type"] == "condition") & (tests["contrast"] == "fast_vs_slow")]
    for metric, level, edge in zip(columns, levels, right):
        row = tests.loc[tests["metric"] == metric]
        if len(row):
            ax.text(edge + 0.04, level, significance_marker(float(row["p"].iloc[0])), ha="left", va="center",
                    fontsize=7)
    ax.set_yticks(levels, ["10th", "25th", "50th", "75th", "90th"])
    ax.set_ylim(0.0, 1.0)
    ax.set_xlim(0.5, 2.4)
    ax.set_xticks([1, 1.5, 2], ["1.0", "1.5", "2.0"])
    ax.set_xlabel("Decision time (s)")
    ax.set_ylabel("Percentile")
    ax.set_title("Distribution")


# Class contrasts drawn at each state after 3 tokens (the two classes present
# there; unclassified trials are not drawn).
STATE_CONTRASTS = {0.387: "ambiguous_vs_misleading", 0.613: "ambiguous_vs_easy"}


def early_state_panel(ax, tables: BehaviorTableSet, measure: str, ylabel: str, title: str) -> None:
    """Trials in the same state after 3 tokens, by class (mean and 95% CI over
    participants), with the report's paired class contrast at each shared
    state."""
    profile = tables.analysis("continuousevidenceprofile")
    profile = profile.loc[profile["condition"] == "all"]
    scale = 1e-3 if measure == "mean_dt_ms" else 1.0
    offsets = {"easy": -0.012, "ambiguous": 0.0, "misleading": 0.012}
    tops: dict[float, float] = {}
    for name in CLASS:
        rows = profile.loc[profile["trial_class_name"] == name]
        levels = sorted(rows["sp_design_early"].unique())
        stats = [_ci(scale * rows.loc[rows["sp_design_early"] == level, measure]) for level in levels]
        x = np.array(levels, dtype=float) + offsets[name]
        mean = np.array([m for m, _ in stats])
        half = np.array([h for _, h in stats])
        for level, top in zip(levels, mean + np.nan_to_num(half)):
            tops[round(float(level), 3)] = max(tops.get(round(float(level), 3), -np.inf), top)
        ax.plot(x, mean, color=CLASS[name], lw=0.9, alpha=0.6)
        ax.errorbar(x, mean, yerr=half, fmt="o", color=CLASS[name], ms=3.5, capsize=0, elinewidth=0.9)
    tests = tables.analysis("continuousevidencestats")
    tests = tests.loc[(tests["term"] == "class_contrast_at_level") & (tests["measure"] == measure)]
    span = 0.06 * (1.05 if measure == "accuracy" else 1.2)
    for level, contrast in STATE_CONTRASTS.items():
        row = tests.loc[(tests["trial_class_name"] == contrast) & (tests["sp_design_early"].round(3) == level)]
        if len(row):
            ax.text(level, tops[level] + span, significance_marker(float(row["p"].iloc[0])), ha="center",
                    va="bottom", fontsize=7)
    # The four states after 3 tokens, labelled by how many of the 3 went to the
    # correct target (chance of winning 0.19, 0.39, 0.61, 0.81).
    ticks = [p_win(k, 3 - k) for k in range(4)]
    ax.set_xticks(ticks, ["0", "1", "2", "3"])
    ax.set_xlabel("First 3 tokens to the correct target")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if measure == "accuracy":
        ax.axhline(0.5, color=LIGHT, lw=0.6, zorder=0)
        ax.set_ylim(-0.03, 1.15)
        ax.set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])
    else:
        ax.set_ylim(0.6, 2.1)
        ax.set_yticks([1, 1.5, 2], ["1.0", "1.5", "2.0"])


def legend_row(fig: Figure, blocks, y: float = 0.012) -> None:
    """The colour key on one line at the foot of the figure: spaced capital
    headings in grey, each followed by its samples."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    renderer = FigureCanvasAgg(fig).get_renderer()
    width_px = fig.get_figwidth() * fig.dpi
    x = 0.09
    for heading, entries in blocks:
        text = fig.text(x, y, " ".join(heading.upper()), fontsize=6, color=GREY, va="center")
        x += text.get_window_extent(renderer).width / width_px + 0.02
        for sample, label in entries:
            xs = [x + 0.011] if sample.get("lw", 1) == 0 else [x, x + 0.025]
            fig.add_artist(Line2D(xs, [y, y], transform=fig.transFigure, **sample))
            text = fig.text(x + 0.031, y, label, fontsize=7, va="center")
            x += 0.031 + text.get_window_extent(renderer).width / width_px + 0.016
        x += 0.02


# Example sequences of the talk's trial-class slide (oral deck,
# task_gifs3.py): +1 is a jump to the correct (right) target. The first 3 jumps
# give 2, 1 and 0 tokens to the correct target, as in Easy, Ambiguous and
# Misleading trials.
SLIDE_EXAMPLES = {
    "easy": [+1, +1, -1, +1, +1, +1, -1, +1, +1, +1, +1, +1],
    "ambiguous": [+1, -1, -1, +1, -1, +1, +1, -1, +1, +1, +1, +1],
    "misleading": [-1, -1, -1, -1, +1, +1, +1, +1, +1, +1, +1, +1],
}


FEEDBACK = {"correct": "#3a9a3a", "incorrect": "#c62828"}


def _draw_display(ax, cx: float, cy: float, n_left: int, n_right: int, seed: int,
                  rings: dict[str, tuple[float, str]] | None = None, dot: float = 3.5) -> None:
    """Talk-slide display centred at (cx, cy): left target, central circle,
    right target, with the tokens as scattered dots (those still to jump sit
    in the centre). ``rings`` gives a (line width, colour) per side."""
    rings = rings or {}
    rng = np.random.default_rng(seed)
    for side, x, n in (("left", cx - 2.45, n_left), ("centre", cx, 15 - n_left - n_right),
                       ("right", cx + 2.45, n_right)):
        lw, colour = rings.get(side, (0.8, INK))
        ax.add_patch(Circle((x, cy), 1.0, fill=False, lw=lw, color=colour))
        placed: list[tuple[float, float]] = []
        while len(placed) < n:
            angle, radius = rng.uniform(0, 2 * np.pi), 0.72 * np.sqrt(rng.uniform())
            point = (x + radius * np.cos(angle), cy + radius * np.sin(angle))
            if all((point[0] - a) ** 2 + (point[1] - b) ** 2 > 0.07 for a, b in placed):
                placed.append(point)
        if placed:
            xs, ys = zip(*placed)
            ax.scatter(xs, ys, s=dot, color=INK, linewidths=0)


def task_panel(ax) -> None:
    """The task as in the 2022 preprint (Figure 1A): one trial top to bottom
    (go cue, after 3 tokens, the press with the right target chosen), then the
    two endings: the remaining tokens give the right target the majority
    (correct, green feedback ring) or the left one (incorrect, red ring)."""
    ax.set_xlim(-7.7, 7.7)
    ax.set_ylim(-12.2, 1.3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    for i, (k, label) in enumerate(((0, "Go cue"), (3, "3 tokens"), (PRESS_TOKENS, "Press"))):
        right = sum(EXAMPLE[:k])  # the panel-b sequence, mirrored: 1 = right target
        _draw_display(ax, 0.0, -2.55 * i, k - right, right, seed=3 + i)
        ax.text(-3.8, -2.55 * i, label, ha="right", va="center", fontsize=6, color=GREY)
    ax.text(0.0, -6.75, "Right target chosen", ha="center", va="center", fontsize=6.5, style="italic")
    right = sum(EXAMPLE[:PRESS_TOKENS])
    left = PRESS_TOKENS - right
    for cx, label, n_left, n_right, key in ((-3.85, "Correct", left + 4, right + 4, "correct"),
                                            (3.85, "Incorrect", left + 6, right + 2, "incorrect")):
        ax.annotate("", xy=(cx * 0.8, -8.45), xytext=(cx * 0.25, -7.35),
                    arrowprops={"arrowstyle": "-|>", "color": GREY, "lw": 0.7, "mutation_scale": 6})
        _draw_display(ax, cx, -9.75, n_left, n_right, seed=9 + int(cx > 0),
                      rings={"right": (1.8, FEEDBACK[key])})
        ax.text(cx, -11.1, label, ha="center", va="top", fontsize=6.5, style="italic")


def class_overlay_panel(axes_top, ax) -> None:
    """The three trial classes as in the 2022 preprint (Figure 1C): the chance
    that the correct target wins over the first 12 jumps of the talk slide's
    example sequences, overlaid; above, each display after 5 jumps (thick
    ring on the correct target, the right one)."""
    for i, (ax_top, name) in enumerate(zip(axes_top, CLASS)):
        seq = SLIDE_EXAMPLES[name]
        right = sum(1 for s in seq[:5] if s > 0)
        ax_top.set_xlim(-3.7, 3.7)
        ax_top.set_ylim(-1.15, 1.15)
        ax_top.set_aspect("equal", adjustable="datalim")
        ax_top.axis("off")
        _draw_display(ax_top, 0.0, 0.0, 5 - right, right, seed=11 + i, rings={"right": (1.6, INK)}, dot=3.0)
        ax_top.set_title(CLASS_NAME[name], color=CLASS[name], loc="center", fontsize=6, fontweight="bold",
                         pad=2)
        correct = np.concatenate([[0], np.cumsum([s > 0 for s in seq])])
        chance = [p_win(int(c), k - int(c)) for k, c in enumerate(correct)]
        times = np.arange(len(chance)) * 0.2
        ax.step(np.append(times, times[-1] + 0.2), np.append(chance, chance[-1]), where="post",
                color=CLASS[name], lw=1.2)
    ax.axhline(0.5, color=LIGHT, lw=0.6, zorder=0)
    ax.set_xlim(0, 2.6)
    ax.set_xticks([0, 1, 2])
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Chance the correct target wins")


def class_condition_bars(ax, tables: BehaviorTableSet, measure: str, ylabel: str) -> None:
    """Participant means by class, Fast and Slow side by side (bar: mean over
    participants; line: 95% CI); a bracket over each pair gives the paired
    Slow - Fast test in that class (conditionclasscontrasts: the additive
    difference for decision time, the accuracy difference for accuracy).
    Class-pair tests go in the caption."""
    cells = tables.analysis("conditionclass")
    scale = 1e-3 if measure == "mean_dt_ms" else 1.0
    tops = np.zeros(3)
    for offset, condition in ((-0.2, "fast"), (0.2, "slow")):
        stats = [_ci(scale * cells.loc[(cells["condition"] == condition) & (cells["trial_class_name"] == name),
                                       measure]) for name in CLASS]
        x = np.arange(3) + offset
        mean = np.array([m for m, _ in stats])
        half = np.array([h for _, h in stats])
        tops = np.maximum(tops, mean + half)
        ax.bar(x, mean, width=0.38, color=COND[condition], lw=0)
        ax.errorbar(x, mean, yerr=half, fmt="none", ecolor=INK, elinewidth=0.8, capsize=0)
    term, tick, gap = (("additive_difference_ms", 0.06, 0.1) if measure == "mean_dt_ms"
                       else ("accuracy_slow_minus_fast", 0.03, 0.05))
    tests = tables.analysis("conditionclasscontrasts")
    tests = tests.loc[(tests["term"] == term) & (tests["measure"] == measure)].set_index("trial_class_name")
    for j, name in enumerate(CLASS):
        bracket(ax, j - 0.2, j + 0.2, tops[j] + gap, float(tests.loc[name, "p"]), tick)
    if measure == "mean_dt_ms":
        ax.set_ylim(0, 2.0)
        ax.set_yticks([0, 1, 2], ["0.0", "1.0", "2.0"])
    else:
        ax.set_ylim(0, 1.2)
        ax.set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])
    ax.set_xticks(range(3), ["Easy", "Ambig.", "Mislead."])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylabel(ylabel)


def example_profile_panel(ax) -> None:
    """One trial as on the talk slide (after the 2022 preprint, Figure 1B):
    chance that the chosen (left) target wins; tokens every 200 ms until the
    press (diamond), then the Fast and Slow tails. The grey band is the mean
    simple reaction time; its left edge is the estimated commitment (dot), and
    decision time runs from the go cue to it."""
    def chance(k):
        left = sum(EXAMPLE[:k])
        return p_win(left, k - left)

    commit = PRESS_S - SIMPLE_RT_S
    ax.axvspan(commit, PRESS_S, color="#e6e5e1", lw=0, zorder=0)
    times = [0.2 * k for k in range(PRESS_TOKENS + 1)] + [PRESS_S]
    values = [chance(k) for k in range(PRESS_TOKENS + 1)] + [chance(PRESS_TOKENS)]
    ax.step(times, values, where="post", color=INK, lw=1.3)
    for name, step in (("fast", 0.02), ("slow", 0.17)):
        tail_t = [PRESS_S + step * i for i in range(1, 15 - PRESS_TOKENS + 1)]
        tail_v = [chance(PRESS_TOKENS + i) for i in range(1, 15 - PRESS_TOKENS + 1)]
        ax.step([PRESS_S] + tail_t + [tail_t[-1] + 0.15], [values[-1]] + tail_v + [tail_v[-1]],
                where="post", color=COND[name], lw=1.2)
    ax.text(PRESS_S + 0.02, 1.05, "Fast", color=COND["fast"], ha="right", va="bottom", fontsize=6.5,
            fontweight="bold")
    ax.text(2.75, 1.05, "Slow", color=COND["slow"], ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    seen = int(np.floor(commit / 0.2 + 1e-9))
    sp = chance(seen)
    ax.plot([0, commit], [sp, sp], color=GREY, lw=0.7, ls=(0, (3, 2)))
    ax.plot(commit, sp, "o", color=INK, ms=4, zorder=4)
    ax.plot(PRESS_S, chance(PRESS_TOKENS), "D", color=INK, ms=3.5, zorder=4)
    ax.text(commit - 0.05, sp + 0.04, "commitment", ha="right", va="bottom", fontsize=6)
    ax.text(PRESS_S + 0.06, chance(PRESS_TOKENS) - 0.06, "press", ha="left", va="top", fontsize=6)
    ax.annotate("", xy=(commit, 0.2), xytext=(0.0, 0.2),
                arrowprops={"arrowstyle": "<|-|>", "color": GREY, "lw": 0.7, "mutation_scale": 5})
    ax.text(commit / 2, 0.24, "decision time", ha="center", va="bottom", fontsize=5.5, color=GREY)
    ax.text((commit + PRESS_S) / 2, 0.06, "simple\nRT", ha="center", va="bottom", fontsize=5.5, color=GREY)
    ax.axhline(0.5, color=LIGHT, lw=0.6, zorder=0)
    ax.set_xlim(0, 3.2)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Chance the chosen target wins")
    ax.set_title("One trial")


# Figure 1 rule colours, clear of the class and condition colours: the
# urgency family in teal (dark: multiplicative, mid: free filter, light:
# additive), collapsing threshold brown (falling threshold, poster), fixed
# threshold ochre, DDM grey (fixed bound, poster).
FIG1_RULE = {"urgency": "#00666e", "urgency_free_tau": "#2f9ca4", "additive_urgency": "#7cc4c9",
             "collapsing": "#8c5a2b", "filtered_fixed": "#c99a06", "ddm": "#6b6a66"}


def build_figure1(tables: BehaviorTableSet, features: pd.DataFrame, predictive: Path) -> Figure:
    """Three rows. Task: the preprint's a-c. Behaviour: chance of winning at
    commitment (d), decision time over accuracy by class and condition (e),
    the same first 3 tokens (f). Commitment rule: three rules on one trial
    (g), held-out model comparison on the token lead (h), urgency over time in
    Fast and Slow (i). No panel titles."""
    del features  # panel c draws the slide's example sequences
    course = pd.read_csv(predictive / "urgency_time_course.tsv", sep="\t")
    fits = tables.analysis("ssmcomparison")
    with paper_style():
        fig = Figure(figsize=(NATURE_WIDTH_IN, NATURE_MAX_HEIGHT_IN))
        # One grid of three equal columns for every row, so b, e and h share a
        # left edge, and c, f and i. Panel a is a drawing and is left out of
        # the grid: it fills the space to the left of b.
        grid = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.42, left=0.075, right=0.99, top=0.955, bottom=0.125)
        ax_b = fig.add_subplot(grid[0, 1])
        example_profile_panel(ax_b)
        c_grid = grid[0, 2].subgridspec(2, 3, height_ratios=(0.5, 1.0), hspace=0.3, wspace=0.12)
        axes_top = [fig.add_subplot(c_grid[0, i]) for i in range(3)]
        ax_c = fig.add_subplot(c_grid[1, :])
        class_overlay_panel(axes_top, ax_c)
        slot = grid[0, 0].get_position(fig)
        ax_a = fig.add_axes((0.005, slot.y0, ax_b.get_position().x0 - 0.075, slot.height))
        task_panel(ax_a)

        ax_d = fig.add_subplot(grid[1, 0])
        spd_panel(ax_d, tables)
        e_grid = grid[1, 1].subgridspec(2, 1, hspace=0.12)
        ax_e1, ax_e2 = fig.add_subplot(e_grid[0]), fig.add_subplot(e_grid[1])
        class_condition_bars(ax_e1, tables, "mean_dt_ms", "Decision time (s)")
        class_condition_bars(ax_e2, tables, "accuracy", "Accuracy")
        ax_e1.tick_params(labelbottom=False)
        f_grid = grid[1, 2].subgridspec(2, 1, hspace=0.12)
        ax_f1, ax_f2 = fig.add_subplot(f_grid[0]), fig.add_subplot(f_grid[1])
        early_state_panel(ax_f1, tables, "mean_dt_ms", "Decision time (s)", "")
        early_state_panel(ax_f2, tables, "accuracy", "Accuracy", "")
        ax_f1.set_xlabel("")
        ax_f1.tick_params(labelbottom=False)
        ax_f1.set_ylim(0.6, 1.75)
        ax_f1.set_yticks([1, 1.5], ["1.0", "1.5"])
        ax_f2.set_yticks([0, 1], ["0.0", "1.0"])

        g_grid = grid[2, 0].subgridspec(4, 2, hspace=0.75, wspace=0.12)
        axes_g = [[fig.add_subplot(g_grid[r + 1, c]) for c in range(2)] for r in range(3)]
        left_box, right_box, top_box = (g_grid[0, 0].get_position(fig), g_grid[0, 1].get_position(fig),
                                        g_grid[0, 0].get_position(fig))
        centre = (left_box.x0 + right_box.x1) / 2
        ax_g_input = fig.add_axes((centre - left_box.width / 2, top_box.y0, left_box.width, top_box.height))
        rules_grid_panel(ax_g_input, axes_g, fits, FIG1_RULE)
        ax_h = fig.add_subplot(grid[2, 1])
        heldout_panel(ax_h, tables, colours=FIG1_RULE, logodds=True, inline_names=True)
        ax_h.set_xlabel("Held-out log-likelihood per trial\nminus the DDM")
        ax_i = fig.add_subplot(grid[2, 2])
        urgency_course_panel(ax_i, course, _a2_tests(predictive), individuals=False)
        for ax in (ax_b, ax_c, ax_d, ax_e1, ax_e2, ax_f1, ax_f2, ax_h, ax_i):
            ax.set_title("")
        legend_row(fig, [
            ("Trial class", [({"color": CLASS[n], "lw": 1.4}, CLASS_NAME[n]) for n in CLASS]),
            ("Condition", [({"color": COND[n], "lw": 4}, COND_NAME[n]) for n in COND]),
        ], y=0.035)
        legend_row(fig, [
            ("Model input", [({"color": INK, "marker": "o", "markersize": 4, "lw": 0}, "Token lead"),
                                 ({"color": INK, "marker": "s", "markersize": 4, "lw": 0,
                                   "markerfacecolor": "white"}, "Log odds of winning")]),
        ], y=0.012)
        fig.text(0.008, ax_b.get_position().y1 + 0.022, "a", fontsize=7, fontweight="bold", va="bottom")
        letter(ax_c, "c", top_ax=ax_b)
        letter(ax_b, "b")
        letter(axes_g[0][0], "g", top_ax=ax_g_input)
        for ax, text in zip((ax_d, ax_e1, ax_f1, ax_h, ax_i), "defhi"):
            letter(ax, text)
    return fig


# --- Figure 2 -------------------------------------------------------------------

RULES = ("urgency", "urgency_free_tau", "additive_urgency", "collapsing", "filtered_fixed", "ddm")


def _log_odds(k: int) -> float:
    correct = sum(EXAMPLE[:k])
    p = p_win(correct, k - correct)
    if p in (0.0, 1.0):
        return float(np.sign(p - 0.5) * log(255))
    return float(np.clip(log(p / (1 - p)), -log(255), log(255)))


def example_rules_panels(axes, fits: pd.DataFrame, colours: dict[str, str] | None = None,
                         logodds_strip: bool = False, fixed: bool = False) -> None:
    """Token lead of the example trial (and, with ``logodds_strip``, its log
    odds of winning) and the rules run on the token lead with the median
    fitted parameters, noise left out. Each rule is drawn in its own form:
    DDM and collapsing threshold integrate the token lead to a fixed or
    falling threshold; the fixed threshold (``fixed``) compares the 200-ms
    filtered token lead with a fixed threshold; multiplicative urgency
    multiplies the filtered token lead by a growing urgency and compares it
    with a fixed threshold."""
    colours = colours or MODEL
    ax_ev, *ax_rules = axes
    dt = 0.002
    time = np.arange(0, 3.0, dt)
    jump = np.minimum(np.floor(time / 0.2 + 1e-9).astype(int), 15)
    lead_after = np.concatenate([[0], np.cumsum([1 if s else -1 for s in EXAMPLE])])
    evidence = lead_after[jump].astype(float)
    ax_ev.step(time, evidence, where="post", color=INK, lw=1.2)
    ax_ev.axhline(0, color=LIGHT, lw=0.6, zorder=0)
    ax_ev.set_ylabel("Token lead")
    ax_ev.set_yticks([0, 3, 6])
    ax_ev.set_title("One trial, three rules")
    if logodds_strip:
        # Both inputs on one strip (same range on this trial), labelled inside.
        log_odds = np.array([_log_odds(int(k)) for k in jump])
        ax_ev.step(time, log_odds, where="post", color=GREY, lw=1.0)
        ax_ev.set_ylabel("")
        ax_ev.set_yticks([0, 6])
        ax_ev.set_ylim(-0.5, 6.5)
        ax_ev.text(0.0, 1.06, "Token lead", transform=ax_ev.transAxes, fontsize=6, color=INK, va="bottom")
        ax_ev.text(0.3, 1.06, "Log odds of winning", transform=ax_ev.transAxes, fontsize=6, color=GREY,
                   va="bottom")

    medians = fits.loc[fits["condition"].eq("all") & fits["converged"].astype(bool)].groupby("model").median(
        numeric_only=True)

    def integrate(rate):
        x = np.zeros_like(time)
        for i in range(1, time.size):
            x[i] = x[i - 1] + dt * rate(i - 1, x[i - 1])
        return x

    p = medians.loc["ddm"]
    ddm = integrate(lambda i, x: p.drift_scale * evidence[i]) / p.bound
    p = medians.loc["collapsing"]
    collapsing = integrate(lambda i, x: p.drift_scale * evidence[i]) / p.bound
    collapsing_threshold = 1.0 / (1.0 + p.collapse_rate * time)
    p = medians.loc["filtered_fixed"]
    fixed_dv = integrate(lambda i, x: (p.drift_scale * evidence[i] - x) / 0.2) / p.bound
    p = medians.loc["urgency"]
    filtered = integrate(lambda i, x: (p.drift_scale * evidence[i] - x) / 0.2)
    gated = filtered * (time + p.urgency_onset_s) / p.urgency_scale
    rows = (
        ("ddm", "DDM: summed token lead", ddm, np.ones_like(time)),
        ("collapsing", "Collapsing threshold: summed token lead", collapsing, collapsing_threshold),
        *((("filtered_fixed", "Fixed threshold: filtered token lead", fixed_dv, np.ones_like(time)),)
          if fixed else ()),
        ("urgency", "Urgency: filtered token lead × urgency", gated, np.ones_like(time)),
    )
    for ax, (name, title, dv, threshold) in zip(ax_rules, rows):
        cross = np.flatnonzero(dv >= threshold)
        stop = cross[0] if cross.size else time.size - 1
        ax.plot(time, threshold, color=GREY, lw=0.8, ls=(0, (3, 2)))
        ax.plot(time[: stop + 1], dv[: stop + 1], color=colours[name], lw=1.3)
        if cross.size:
            ax.plot(time[stop], dv[stop], "o", color=colours[name], ms=3.5)
        ax.set_ylim(0, 1.25)
        ax.set_yticks([0, 1])
        ax.text(0.0, 1.04, title, transform=ax.transAxes, fontsize=6, color=colours[name], va="bottom")
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    if logodds_strip:
        fig = ax_rules[0].figure
        top_box, bottom_box = ax_rules[0].get_position(), ax_rules[-1].get_position()
        fig.text(top_box.x0 - 0.045, (top_box.y1 + bottom_box.y0) / 2, "Decision variable", rotation=90,
                 ha="center", va="center", fontsize=7)
    else:
        ax_rules[1].set_ylabel("Decision variable")
    ax_rules[-1].set_xlabel("Time since go cue (s)")
    ax_rules[-1].set_xlim(0, 3)
    ax_rules[-1].set_xticks([0, 1, 2, 3])


# Rules drawn in panel g of Figure 1, by column: integrate-or-filter rules
# without urgency on the left, the three urgency rules on the right.
GRID_RULES = (("ddm", "urgency"), ("collapsing", "urgency_free_tau"), ("filtered_fixed", "additive_urgency"))


def rules_grid_panel(ax_inputs, axes, fits: pd.DataFrame, colours: dict[str, str]) -> None:
    """The example trial's two inputs (token lead, log odds of winning) and
    the six rules run on its token lead with each rule's median fitted
    parameters (condition "all"), noise left out, in the forms of
    ``models.py``. Integrators sum the token lead; the others low-pass filter
    it (200 ms; the free-filter rule with its fitted time constant). Each
    decision variable is drawn against its threshold, both divided by the
    starting threshold; the two multiplicative-urgency rules are drawn as the
    filtered evidence times the urgency (t + t0)/s against 1."""
    dt = 0.002
    time = np.arange(0, 3.0, dt)
    jump = np.minimum(np.floor(time / 0.2 + 1e-9).astype(int), 15)
    lead_after = np.concatenate([[0], np.cumsum([1 if s else -1 for s in EXAMPLE])])
    evidence = lead_after[jump].astype(float)
    log_odds = np.array([_log_odds(int(k)) for k in jump])
    # Top: one input plot, as wide as a rule plot and centred over the two
    # columns: the token lead (the input all six rules use here) and the log
    # odds of winning (the input of their log-odds versions), labelled at
    # their right ends.
    ax_in = ax_inputs
    ax_in.step(time, evidence, where="post", color=INK, lw=1.1)
    ax_in.step(time, log_odds, where="post", color=GREY, lw=1.0)
    ax_in.axhline(0, color=LIGHT, lw=0.6, zorder=0)
    ax_in.set_ylim(-0.5, 6.5)
    ax_in.set_yticks([0, 6])
    ax_in.set_xlim(0, 3)
    ax_in.set_xticks([0, 1, 2])
    ax_in.tick_params(labelbottom=False)
    ax_in.text(1.03, evidence[-1], "Token lead", transform=ax_in.get_yaxis_transform(), fontsize=6, color=INK,
               va="center", ha="left")
    ax_in.text(1.03, log_odds[-1] + 1.2, "Log odds of winning", transform=ax_in.get_yaxis_transform(),
               fontsize=6, color=GREY, va="center", ha="left")

    medians = fits.loc[fits["condition"].eq("all") & fits["converged"].astype(bool)].groupby("model").median(
        numeric_only=True)

    def integrate(rate):
        x = np.zeros_like(time)
        for i in range(1, time.size):
            x[i] = x[i - 1] + dt * rate(i - 1, x[i - 1])
        return x

    def filtered(p, tau=0.2):
        return integrate(lambda i, x: (p.drift_scale * evidence[i] - x) / tau)

    flat = np.ones_like(time)
    p = medians.loc["ddm"]
    curves = {"ddm": (integrate(lambda i, x: p.drift_scale * evidence[i]) / p.bound, flat)}
    p = medians.loc["collapsing"]
    curves["collapsing"] = (integrate(lambda i, x: p.drift_scale * evidence[i]) / p.bound,
                            1.0 / (1.0 + p.collapse_rate * time))
    p = medians.loc["filtered_fixed"]
    curves["filtered_fixed"] = (filtered(p) / p.bound, flat)
    p = medians.loc["urgency"]
    curves["urgency"] = (filtered(p) * np.maximum(time + p.urgency_onset_s, 0.2) / p.urgency_scale, flat)
    p = medians.loc["urgency_free_tau"]
    leak = integrate(lambda i, x: p.leak_gain * evidence[i] - x / p.filter_tau_s)
    curves["urgency_free_tau"] = (leak * np.maximum(time + p.urgency_onset_s, 0.2) / p.urgency_scale, flat)
    p = medians.loc["additive_urgency"]
    curves["additive_urgency"] = (filtered(p) / p.bound,
                                  np.maximum(p.bound - p.additive_scale * time, 0.01) / p.bound)
    short = {"ddm": "DDM", "collapsing": "Collapsing threshold", "filtered_fixed": "Filtered, fixed threshold",
             "urgency": "Multiplicative urgency", "urgency_free_tau": "Urgency, free filter",
             "additive_urgency": "Additive urgency"}
    for r, row in enumerate(GRID_RULES):
        for c, name in enumerate(row):
            ax = axes[r][c]
            dv, threshold = curves[name]
            cross = np.flatnonzero(dv >= threshold)
            stop = cross[0] if cross.size else time.size - 1
            ax.plot(time, threshold, color=GREY, lw=0.7, ls=(0, (3, 2)))
            ax.plot(time[: stop + 1], dv[: stop + 1], color=colours[name], lw=1.2)
            if cross.size:
                ax.plot(time[stop], dv[stop], "o", color=colours[name], ms=3)
            ax.set_xlim(0, 3)
            ax.set_ylim(0, 1.3)
            ax.set_yticks([0, 1])
            ax.set_xticks([0, 1, 2])
            ax.text(0.0, 1.05, short[name], transform=ax.transAxes, fontsize=6, color=colours[name], va="bottom")
            if c:
                ax.tick_params(labelleft=False)
            if r < len(GRID_RULES) - 1:
                ax.tick_params(labelbottom=False)
    fig = ax_inputs.figure
    top_box, bottom_box = axes[0][0].get_position(), axes[-1][0].get_position()
    fig.text(top_box.x0 - 0.04, (top_box.y1 + bottom_box.y0) / 2, "Decision variable", rotation=90,
             ha="center", va="center", fontsize=7)
    right_box = axes[-1][1].get_position()
    fig.text((bottom_box.x0 + right_box.x1) / 2, bottom_box.y0 - 0.032, "Time (s)", ha="center",
             va="top", fontsize=7)


def heldout_panel(ax, tables: BehaviorTableSet, colours: dict[str, str] | None = None,
                  logodds: bool = True, inline_names: bool = False) -> None:
    colours = colours or MODEL
    versus = _heldout_versus_ddm(tables)
    inputs = ((-0.14, "", True), (0.14, "_logodds", False)) if logodds else ((0.0, "", True),)
    for row, rule in enumerate(RULES):
        for dy, suffix, filled in inputs:
            model = rule + suffix
            if model == "ddm":
                mean, low, high = 0.0, np.nan, np.nan
            elif model in versus.index:
                mean, low, high = (float(versus.loc[model, c]) for c in ("mean", "ci95_low", "ci95_high"))
            else:
                continue
            colour = colours[rule]
            if np.isfinite(low):
                ax.plot([low, high], [row + dy] * 2, color=colour, lw=1.0)
            ax.plot(mean, row + dy, "o" if filled else "s", color=colour, ms=4,
                    markerfacecolor=colour if filled else "white", markeredgewidth=1.0)
    ax.axvline(0, color=LIGHT, lw=0.6, zorder=0)
    if inline_names:
        # Names above each row inside the plot, so the axes box keeps the
        # column width shared with the panels above it.
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        for row, rule in enumerate(RULES):
            ax.text(0.01, row - 0.47, RULE_NAME[rule].replace("\n", " "), transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=6, color=INK, zorder=4,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})
    else:
        ax.set_yticks(range(len(RULES)), [RULE_NAME[r] for r in RULES])
    ax.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3])
    ax.set_ylim(len(RULES) - 0.5, -0.85)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Held-out log-likelihood per trial, minus the DDM")
    ax.set_title("Model comparison")


def predictive_profile_panel(ax, profile: pd.DataFrame, scale: str, ylabel: str, title: str) -> None:
    observed = profile.loc[(profile["source"] == "observed") & (profile["scale"] == scale)]
    n_subjects = observed["subject"].nunique()
    counts = observed.groupby("time_bin_center_s")["subject"].nunique()
    keep = counts[counts >= n_subjects / 2].index
    for source, _, dashes in PREDICTED:
        rows = profile.loc[(profile["source"] == source) & (profile["scale"] == scale)
                           & profile["time_bin_center_s"].isin(keep)]
        line = rows.groupby("time_bin_center_s")["criterion"].mean()
        ax.plot(line.index, line.to_numpy(), color=MODEL[source.removesuffix("_logodds")], lw=1.2, ls=dashes)
    data = observed.loc[observed["time_bin_center_s"].isin(keep)]
    stats = [(c, *_ci(g["criterion"])) for c, g in data.groupby("time_bin_center_s")]
    x, mean, half = map(np.array, zip(*stats))
    ax.errorbar(x, mean, yerr=half, fmt="o", color=INK, ms=3, capsize=0, elinewidth=0.8, zorder=5)
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Decision time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def predictive_kernel_panel(ax, kernel: pd.DataFrame) -> None:
    rows = kernel.loc[kernel["condition"] == "all"]
    for source, _, dashes in PREDICTED:
        line = rows.loc[rows["source"] == source].groupby("jump")["logistic_weight"].mean()
        ax.plot(line.index, line.to_numpy(), color=MODEL[source.removesuffix("_logodds")], lw=1.2, ls=dashes)
    stats = [(j, *_ci(g["logistic_weight"])) for j, g in rows.loc[rows["source"] == "observed"].groupby("jump")]
    x, mean, half = map(np.array, zip(*stats))
    ax.errorbar(x, mean, yerr=half, fmt="o", color=INK, ms=3, capsize=0, elinewidth=0.8, zorder=5)
    ax.set_xticks(range(1, 9))
    ax.set_ylim(0, None)
    ax.set_xlabel("Token jump")
    ax.set_ylabel("Weight on the choice (log odds)")
    ax.set_yticks([0, 1, 2, 3])
    ax.set_title("Psychophysical kernel")


def _a2_tests(predictive: Path) -> dict[float, float]:
    """A2 paired Fast - Slow urgency tests at 0, 1 and 2 s, as written by
    scripts/ssm_predictive_checks.py in summary.txt."""
    tests: dict[float, float] = {}
    for line in (predictive / "summary.txt").read_text().splitlines():
        match = re.match(r"\s*t=([\d.]+): .*Fast-Slow .* p=([\d.e+-]+)", line)
        if match:
            tests[float(match.group(1))] = float(match.group(2))
    return tests


def urgency_course_panel(ax, course: pd.DataFrame, tests: dict[float, float], individuals: bool = True) -> None:
    """Urgency (t + t0)/s of multiplicative urgency from each participant's
    Fast and Slow fits (thin lines) and their means (thick); stars give the
    paired Fast - Slow test at 0, 1 and 2 s (A2)."""
    rows = course.loc[course["model"] == "urgency"]
    tops: dict[float, float] = {}
    for condition in COND:
        subset = rows.loc[rows["condition"] == condition]
        if individuals:
            for _, subject in subset.groupby("subject"):
                ax.plot(subject["time_s"], subject["urgency"], color=COND[condition], lw=0.35, alpha=0.18)
        stats = subset.groupby("time_s")["urgency"].apply(lambda v: _ci(v.to_numpy()))
        mean = pd.Series([m for m, _ in stats], index=stats.index)
        half = np.array([h for _, h in stats])
        if not individuals:
            ax.fill_between(mean.index, mean - half, mean + half, color=COND[condition], alpha=0.2, lw=0)
        ax.plot(mean.index, mean.to_numpy(), color=COND[condition], lw=1.6)
        for t in tests:
            near = mean.index[np.argmin(np.abs(mean.index - t))]
            tops[t] = max(tops.get(t, 0.0), float(mean.loc[near]))
    for t, p in tests.items():
        ax.text(t, tops[t] + 0.3, significance_marker(p), ha="center", va="bottom", fontsize=6.5, zorder=6,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax.set_xlim(-0.12, 3)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(0, 5 if individuals else 3.5)
    if not individuals:
        ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Urgency, (t + t0) / s")


def urgency_scale_panel(ax, tables: BehaviorTableSet, fits: pd.DataFrame) -> None:
    """Fitted urgency scale s per participant, Fast and Slow (grey lines join
    each participant's pair; open circles sit at the upper limit of the
    fit), with the mean and 95% CI and the paired Fast - Slow test
    (ssmcomparisonstats)."""
    upper = PARAMETER_RANGES["urgency_scale"][1]
    rows = fits.loc[(fits["model"] == "urgency") & fits["converged"].astype(bool)]
    wide = rows.pivot_table(index="subject", columns="condition", values="urgency_scale")[["fast", "slow"]].dropna()
    for _, pair in wide.iterrows():
        ax.plot([0, 1], pair.to_numpy(), color=LIGHT, lw=0.5, zorder=1)
    for x, condition in enumerate(("fast", "slow")):
        values = wide[condition].to_numpy()
        at_limit = values >= 0.99 * upper
        ax.scatter(np.full(values.size, x)[~at_limit], values[~at_limit], s=7, color=COND[condition], zorder=2,
                   linewidths=0)
        ax.scatter(np.full(values.size, x)[at_limit], values[at_limit], s=9, facecolor="white",
                   edgecolor=COND[condition], linewidths=0.7, zorder=2)
        mean, half = _ci(wide[condition])
        ax.errorbar(x + (-0.18 if x == 0 else 0.18), mean, yerr=half, fmt="o", color=INK, ms=3.5, capsize=0,
                    elinewidth=1.0, zorder=3)
    stats = tables.analysis("ssmcomparisonstats")
    stats = stats.loc[(stats["analysis"] == "ssm_urgency_condition_contrast") & (stats["parameter"] == "urgency_scale")]
    bracket(ax, 0, 1, upper + 0.12, float(stats["p"].iloc[0]), 0.05)
    ax.set_xticks([0, 1], ["Fast", "Slow"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylim(0.4, upper + 0.3)
    ax.set_yticks([0.5, 1.0, 1.5, 2.0], ["0.5", "1.0", "1.5", "2.0"])
    ax.set_ylabel("Urgency scale s (s)")


def build_figure2(tables: BehaviorTableSet, predictive: Path) -> Figure:
    """Two rows. Row 1: one trial run through three rules (a), held-out model
    comparison (b), token lead at commitment, data and predictions (c).
    Row 2: chance of winning at commitment (d), psychophysical kernel (e),
    urgency over time (f), fitted urgency scale (g). No panel titles."""
    profile = pd.read_csv(predictive / "predictive_criterion_profile.tsv", sep="\t")
    kernel = pd.read_csv(predictive / "predictive_kernel.tsv", sep="\t")
    course = pd.read_csv(predictive / "urgency_time_course.tsv", sep="\t")
    fits = tables.analysis("ssmcomparison")
    with paper_style():
        fig = Figure(figsize=(NATURE_WIDTH_IN, 150 / 25.4))
        outer = fig.add_gridspec(2, 1, height_ratios=(1.15, 1.0), hspace=0.38, left=0.07, right=0.99, top=0.96,
                                 bottom=0.15)
        top = outer[0].subgridspec(1, 3, width_ratios=(1.1, 1.0, 0.95), wspace=0.75)
        left = top[0].subgridspec(4, 1, height_ratios=(0.8, 1, 1, 1), hspace=0.5)
        axes_a = [fig.add_subplot(left[i]) for i in range(4)]
        for ax in axes_a[1:]:
            ax.sharex(axes_a[0])
        example_rules_panels(axes_a, fits)
        ax_b = fig.add_subplot(top[1])
        heldout_panel(ax_b, tables)
        ax_c = fig.add_subplot(top[2])
        predictive_profile_panel(ax_c, profile, "first_order", "Token lead at commitment", "")
        bottom = outer[1].subgridspec(1, 4, wspace=0.55)
        ax_d, ax_e, ax_f, ax_g = (fig.add_subplot(bottom[i]) for i in range(4))
        predictive_profile_panel(ax_d, profile, "exact_log_odds", "Log odds of winning at commitment", "")
        predictive_kernel_panel(ax_e, kernel)
        urgency_course_panel(ax_f, course, _a2_tests(predictive))
        urgency_scale_panel(ax_g, tables, fits)
        for ax in (*axes_a, ax_b, ax_c, ax_d, ax_e, ax_f, ax_g):
            ax.set_title("")
        legend_row(fig, [
            ("Data", [({"color": INK, "marker": "o", "markersize": 3, "lw": 0}, "Observed")]),
            ("Models", [({"color": MODEL[s.removesuffix("_logodds")], "lw": 1.2, "ls": d}, n)
                        for s, n, d in PREDICTED]),
        ], y=0.05)
        legend_row(fig, [
            ("Evidence input", [({"color": INK, "marker": "o", "markersize": 4, "lw": 0}, "Token lead"),
                           ({"color": INK, "marker": "s", "markersize": 4, "lw": 0, "markerfacecolor": "white"},
                            "Log odds")]),
            ("Condition", [({"color": COND[n], "lw": 1.4}, COND_NAME[n]) for n in COND]),
        ], y=0.02)
        letter(axes_a[1], "a", top_ax=axes_a[0])
        for ax, text in zip((ax_b, ax_c, ax_d, ax_e, ax_f, ax_g), "bcdefg"):
            letter(ax, text)
    return fig
