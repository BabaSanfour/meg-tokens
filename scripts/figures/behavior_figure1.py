"""Behavioural figure (Figure 1) and shared style/table helpers for Figures S1 and S2.

Nature artwork rules: 183 mm wide, at most 170 mm tall, Arial, text
5-7 pt, bold lowercase panel letters. Statistics drawn on the panels come
only from the stored derivative tables or the committed predictive
outputs; nothing is tested here.

Figure 1 rows: the task (a-c, after Thiery et al. 2022, Figure 1A-C),
behaviour (d-f), the commitment rule (g-i).
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from meg_tokens.behavior.analyses.sequential_sampling.models import (
    ADDITIVE_BOUND_FLOOR,
    FILTER_TAU_S,
    TOKEN_INTERVAL_S,
)
from meg_tokens.behavior.math.evidence import log_posterior_odds
from meg_tokens.behavior.math.inference import within_participant_ci95
from meg_tokens.behavior.math.probability import TOTAL_TOKENS, success_probability
from meg_tokens.behavior.tables import read_trial_features
from meg_tokens.core.constants import URGENCY_MODEL, WINDOW_TOL_S
from meg_tokens.core.entities import condition_key
from meg_tokens.io import DerivativeLayout
from meg_tokens.reports import style

# --- style & model names --------------------------------------------------------

INK = style.INK
GREY = "#6b6a66"
LIGHT = "#bdbcb6"
CLASS = {"easy": "#1baf7a", "ambiguous": "#2a78d6", "misleading": "#eb6834"}
CLASS_NAME = {"easy": "Easy", "ambiguous": "Ambiguous", "misleading": "Misleading"}
COND = {"fast": "#e34948", "slow": "#4a3aa7"}
COND_NAME = {"fast": "Fast", "slow": "Slow"}
# One colour per rule, clear of the class and condition colours (a log-odds
# model takes its rule's colour).
RULE_COLOR = {
    "urgency": "#00666e",
    "urgency_free_tau": "#2f9ca4",
    "additive_urgency": "#7cc4c9",
    "collapsing": "#8c5a2b",
    "filtered_fixed": "#c99a06",
    "ddm": "#6b6a66",
}
LOGODDS_SUFFIX = "_logodds"
RULES = ("urgency", "urgency_free_tau", "additive_urgency", "collapsing", "filtered_fixed", "ddm")
RULE_NAME = {
    "urgency": "Multiplicative urgency",
    "urgency_free_tau": "Urgency, free filter",
    "additive_urgency": "Additive urgency",
    "collapsing": "Collapsing threshold",
    "filtered_fixed": "Filtered, fixed threshold",
    "ddm": "DDM",
}
VARIANT_NAME = {
    "ddm_variability": "DDM with variability",
    "urgency_variability": "Urgency with variability",
}
MODEL_ORDER = tuple(m for r in RULES for m in (r, r + LOGODDS_SUFFIX)) + tuple(VARIANT_NAME)
HELDOUT_SCORE = "heldout_log_likelihood_per_trial"

# Model predictions drawn over the data in Figure S2: (model, line style).
PREDICTED = (
    ("urgency", "-"),
    ("collapsing", "-"),
    ("filtered_fixed_logodds", (0, (3, 1.5))),
)


def model_name(model: str) -> str:
    """Display name for one of the fourteen fitted models, in Figure 1's wording."""
    if model in VARIANT_NAME:
        return VARIANT_NAME[model]
    rule = model.removesuffix(LOGODDS_SUFFIX)
    return f"{RULE_NAME[rule]}, {'log odds' if model != rule else 'token lead'}"


NATURE_WIDTH_IN = 183 / 25.4
NATURE_MAX_HEIGHT_IN = 170 / 25.4

_RC = {
    **style.PUBLICATION_RC,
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
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3,
}


@contextmanager
def paper_style():
    with plt.rc_context(_RC):
        yield


# One text scale for Figure 1 and the supplementary figures (Nature: 5-7 pt).
AXIS_PT = 7.0  # axis labels, tick labels, panel letters, legend text
MARK_PT = 7.0  # significance stars, "n.s.", Δ values
LABEL_PT = 6.0  # short labels and titles inside panels; heatmap labels and cell values


def _is_mark(label: str) -> bool:
    return label in ("n.s.", "n.s") or set(label) <= {"*"} or label.startswith("Δ")


def harmonize_text(fig: Figure) -> None:
    """Apply the one text scale to every axes of ``fig``."""
    for ax in fig.axes:
        heatmap = bool(ax.images)
        ax.tick_params(labelsize=LABEL_PT if heatmap else AXIS_PT)
        ax.xaxis.label.set_fontsize(AXIS_PT)
        ax.yaxis.label.set_fontsize(AXIS_PT)
        for title in (ax.title, ax._left_title, ax._right_title):
            title.set_fontsize(LABEL_PT)
        for text in ax.texts:
            text.set_fontsize(MARK_PT if _is_mark(text.get_text().strip()) else LABEL_PT)


def save(fig: Figure, out: Path, name: str) -> None:
    """Save inside the paper style so tick labels render in the paper font."""
    harmonize_text(fig)
    with paper_style():
        fig.savefig(out / f"{name}.pdf")
        fig.savefig(out / f"{name}.png", dpi=220)


def letter(ax, text: str, top_ax=None) -> None:
    """Nature panel letter: 7 pt bold lowercase, outside the top-left corner."""
    anchor = top_ax if top_ax is not None else ax
    x0 = ax.get_position().x0
    y1 = anchor.get_position().y1
    ax.figure.text(
        x0 - 0.06, y1 + 0.022, text.lower(), fontsize=7, fontweight="bold", va="bottom", ha="left"
    )


def legend_row(fig: Figure, blocks, y: float = 0.012, x: float = 0.09) -> float:
    """The colour key on one line at the foot of the figure."""
    renderer = FigureCanvasAgg(fig).get_renderer()
    width_px = fig.get_figwidth() * fig.dpi
    first_sample = None
    for heading, entries in blocks:
        if heading:
            text = fig.text(x, y, " ".join(heading.upper()), fontsize=6, color=GREY, va="center")
            x += text.get_window_extent(renderer).width / width_px + 0.02
        first_sample = x if first_sample is None else first_sample
        for sample, label in entries:
            xs = [x + 0.011] if sample.get("lw", 1) == 0 else [x, x + 0.025]
            fig.add_artist(Line2D(xs, [y, y], transform=fig.transFigure, **sample))
            text = fig.text(x + 0.031, y, label, fontsize=7, va="center")
            x += 0.031 + text.get_window_extent(renderer).width / width_px + 0.016
        x += 0.02
    return first_sample


# --- derivative access & display statistics -------------------------------------


@dataclass
class BehaviorTableSet:
    """Lazy, cached access to Stage 2/2b group derivatives."""

    layout: DerivativeLayout
    _cache: dict[str, pd.DataFrame] = field(default_factory=dict, repr=False)

    def _load(self, key: str, path: Path, read: Callable[[Path], pd.DataFrame]) -> pd.DataFrame:
        if key not in self._cache:
            if not path.is_file():
                raise FileNotFoundError(f"Missing behavior derivative: {path}")
            self._cache[key] = read(path)
        return self._cache[key]

    def analysis(self, name: str) -> pd.DataFrame:
        return self._load(
            name, self.layout.behavior_analysis(name), lambda p: pd.read_csv(p, sep="\t")
        )

    def trial_features(self) -> pd.DataFrame:
        def read(path: Path) -> pd.DataFrame:
            table = read_trial_features(path)
            table = table.loc[table["primary_analysis_eligible"].astype(bool)].copy()
            table = table.loc[pd.to_numeric(table["dt_ms"], errors="coerce").notna()].copy()
            table["condition"] = table["condition"].map(condition_key)
            return table

        return self._load("__trialfeatures__", self.layout.behavior_trial_features(), read)

    def summary(self) -> pd.DataFrame:
        return self._load(
            "__summary__", self.layout.behavior_summary(), lambda p: pd.read_csv(p, sep="\t")
        )


def significance_marker(p: float | None) -> str:
    """'***' p < .001 | '**' p < .01 | '*' p < .05 | 'n.s.' otherwise | '' when non-finite."""
    if p is None or not math.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


# --- Figure 1 -------------------------------------------------------------------

# Illustrative sequence, 1 = token to the left target (the correct one here).
EXAMPLE = [1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0]
PRESS_TOKENS = 7  # the press comes after the 7th jump ...
PRESS_S = 1.50  # ... at 1.5 s
SIMPLE_RT_S = 0.45  # close to the cohort's mean simple reaction time

# Example token sequences of the three trial classes (+1 = jump to the correct
# right target). The first 3 jumps give 2, 1 and 1 tokens to the correct target.
CLASS_EXAMPLES = {
    "easy": [+1, +1, -1, +1, +1, +1, -1, +1, +1, +1, +1, +1],
    "ambiguous": [+1, -1, -1, +1, -1, +1, +1, +1, +1, +1, +1, +1],
    "misleading": [-1, -1, +1, -1, -1, +1, +1, +1, +1, +1, +1, +1],
}
FEEDBACK = {"correct": "#3a9a3a", "incorrect": "#c62828"}
STATE_CONTRASTS = {0.387: "ambiguous_vs_misleading", 0.613: "ambiguous_vs_easy"}
GRID_RULES = (
    ("ddm", "urgency"),
    ("collapsing", "urgency_free_tau"),
    ("filtered_fixed", "additive_urgency"),
)


def bracket(ax, x0: float, x1: float, y: float, p: float, tick: float) -> None:
    """Significance bracket from x0 to x1 at height y (data units)."""
    ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick], color=INK, lw=0.6, clip_on=False)
    ax.text(
        (x0 + x1) / 2,
        y + 0.2 * tick,
        significance_marker(p),
        ha="center",
        va="bottom",
        fontsize=6.5,
    )


def _draw_display(
    ax,
    cx: float,
    cy: float,
    n_left: int,
    n_right: int,
    seed: int,
    rings: dict[str, tuple[float, str]] | None = None,
    dot: float = 3.5,
) -> None:
    """Task display centred at (cx, cy): left target, central circle, right target."""
    rings = rings or {}
    rng = np.random.default_rng(seed)
    for side, x, n in (
        ("left", cx - 2.45, n_left),
        ("centre", cx, TOTAL_TOKENS - n_left - n_right),
        ("right", cx + 2.45, n_right),
    ):
        lw, colour = rings.get(side, (0.8, INK))
        ax.add_patch(Circle((x, cy), 1.0, fill=False, lw=lw, color=colour))
        placed: list[tuple[float, float]] = []
        while len(placed) < n:
            angle = rng.uniform(0, 2 * np.pi)
            radius = 0.72 * np.sqrt(rng.uniform())
            point = (x + radius * np.cos(angle), cy + radius * np.sin(angle))
            if all((point[0] - a) ** 2 + (point[1] - b) ** 2 > 0.07 for a, b in placed):
                placed.append(point)
        if placed:
            xs, ys = zip(*placed)
            ax.scatter(xs, ys, s=dot, color=INK, linewidths=0)


def task_panel(ax) -> None:
    """The task (after Thiery et al. 2022, Figure 1A): one trial top to bottom."""
    ax.set_xlim(-7.7, 7.7)
    ax.set_ylim(-12.2, 1.3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    for i, (k, label) in enumerate(((0, "Go cue"), (3, "3 tokens"), (PRESS_TOKENS, "Press"))):
        right = sum(EXAMPLE[:k])
        _draw_display(ax, 0.0, -2.55 * i, k - right, right, seed=3 + i)
        ax.text(-3.8, -2.55 * i, label, ha="right", va="center", fontsize=6, color=GREY)
    ax.text(
        0.0, -6.75, "Right target chosen", ha="center", va="center", fontsize=6.5, style="italic"
    )
    right = sum(EXAMPLE[:PRESS_TOKENS])
    left = PRESS_TOKENS - right
    for cx, label, n_left, n_right, key in (
        (-3.85, "Correct", left + 4, right + 4, "correct"),
        (3.85, "Incorrect", left + 6, right + 2, "incorrect"),
    ):
        ax.annotate(
            "",
            xy=(cx * 0.8, -8.45),
            xytext=(cx * 0.25, -7.35),
            arrowprops={"arrowstyle": "-|>", "color": GREY, "lw": 0.7, "mutation_scale": 6},
        )
        _draw_display(
            ax,
            cx,
            -9.75,
            n_left,
            n_right,
            seed=9 + int(cx > 0),
            rings={"right": (1.8, FEEDBACK[key])},
        )
        ax.text(cx, -11.1, label, ha="center", va="top", fontsize=6.5, style="italic")


def example_profile_panel(ax) -> None:
    """One example trial (after Thiery et al. 2022, Figure 1B)."""

    def chance(k):
        left = sum(EXAMPLE[:k])
        return success_probability(left, k - left, TOTAL_TOKENS - k)

    commit = PRESS_S - SIMPLE_RT_S
    ax.axvspan(commit, PRESS_S, color="#e6e5e1", lw=0, zorder=0)
    times = [TOKEN_INTERVAL_S * k for k in range(PRESS_TOKENS + 1)] + [PRESS_S]
    values = [chance(k) for k in range(PRESS_TOKENS + 1)] + [chance(PRESS_TOKENS)]
    ax.step(times, values, where="post", color=INK, lw=1.3)
    for name, step in (("fast", 0.02), ("slow", 0.17)):
        tail_t = [PRESS_S + step * i for i in range(1, TOTAL_TOKENS - PRESS_TOKENS + 1)]
        tail_v = [chance(PRESS_TOKENS + i) for i in range(1, TOTAL_TOKENS - PRESS_TOKENS + 1)]
        ax.step(
            [PRESS_S] + tail_t + [tail_t[-1] + 0.15],
            [values[-1]] + tail_v + [tail_v[-1]],
            where="post",
            color=COND[name],
            lw=1.2,
        )
    ax.text(
        PRESS_S + 0.02,
        1.05,
        "Fast",
        color=COND["fast"],
        ha="right",
        va="bottom",
        fontsize=6.5,
        fontweight="bold",
    )
    ax.text(
        2.75,
        1.05,
        "Slow",
        color=COND["slow"],
        ha="center",
        va="bottom",
        fontsize=6.5,
        fontweight="bold",
    )
    seen = int(np.floor(commit / TOKEN_INTERVAL_S + WINDOW_TOL_S))
    sp = chance(seen)
    ax.plot([0, commit], [sp, sp], color=GREY, lw=0.7, ls=(0, (3, 2)))
    ax.plot(commit, sp, "o", color=INK, ms=4, zorder=4)
    ax.plot(PRESS_S, chance(PRESS_TOKENS), "D", color=INK, ms=3.5, zorder=4)
    ax.text(commit - 0.05, sp + 0.04, "commitment", ha="right", va="bottom", fontsize=6)
    ax.text(PRESS_S + 0.06, chance(PRESS_TOKENS) - 0.06, "press", ha="left", va="top", fontsize=6)
    ax.annotate(
        "",
        xy=(commit, 0.2),
        xytext=(0.0, 0.2),
        arrowprops={"arrowstyle": "<|-|>", "color": GREY, "lw": 0.7, "mutation_scale": 5},
    )
    ax.text(commit / 2, 0.24, "decision time", ha="center", va="bottom", fontsize=5.5, color=GREY)
    ax.text(
        (commit + PRESS_S) / 2,
        0.06,
        "simple\nRT",
        ha="center",
        va="bottom",
        fontsize=5.5,
        color=GREY,
    )
    ax.axhline(0.5, color=LIGHT, lw=0.6, zorder=0)
    ax.set_xlim(0, 3.2)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Chance the chosen target wins")


def class_overlay_panel(axes_top, ax) -> None:
    """The three trial classes (after Thiery et al. 2022, Figure 1C)."""
    for i, (ax_top, name) in enumerate(zip(axes_top, CLASS)):
        seq = CLASS_EXAMPLES[name]
        right = sum(1 for s in seq[:5] if s > 0)
        ax_top.set_xlim(-3.7, 3.7)
        ax_top.set_ylim(-1.15, 1.15)
        ax_top.set_aspect("equal", adjustable="datalim")
        ax_top.axis("off")
        _draw_display(
            ax_top, 0.0, 0.0, 5 - right, right, seed=11 + i, rings={"right": (1.6, INK)}, dot=3.0
        )
        ax_top.set_title(
            CLASS_NAME[name], color=CLASS[name], loc="center", fontsize=6, fontweight="bold", pad=2
        )
        correct = np.concatenate([[0], np.cumsum([s > 0 for s in seq])])
        chance = [
            success_probability(int(c), k - int(c), TOTAL_TOKENS - k) for k, c in enumerate(correct)
        ]
        times = np.arange(len(chance)) * TOKEN_INTERVAL_S
        ax.step(
            np.append(times, times[-1] + TOKEN_INTERVAL_S),
            np.append(chance, chance[-1]),
            where="post",
            color=CLASS[name],
            lw=1.2,
        )
    ax.axhline(0.5, color=LIGHT, lw=0.6, zorder=0)
    ax.set_xlim(0, 2.6)
    ax.set_xticks([0, 1, 2])
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Chance the correct target wins")


def spd_panel(ax, tables: BehaviorTableSet) -> None:
    spd = tables.analysis("spdcumulative")
    for name in CLASS:
        rows = spd.loc[spd["trial_class_name"] == name].sort_values("threshold")
        x = rows["threshold"].to_numpy(dtype=float)
        mean = rows["mean_subject_proportion"].to_numpy(dtype=float)
        # Student-t 95% CI across participants of each threshold's proportion.
        ax.fill_between(
            x, rows["ci95_low"], rows["ci95_high"], color=CLASS[name], alpha=0.18, lw=0, step="post"
        )
        ax.step(x, mean, where="post", color=CLASS[name], lw=1.3)
    ax.set_xlim(0.2, 1.0)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])
    ax.set_xlabel("Chance of winning at commitment")
    ax.set_ylabel("Cumulative proportion of trials")


def class_condition_bars(ax, tables: BehaviorTableSet, measure: str, ylabel: str) -> None:
    """Participant means by class, Fast and Slow side by side, with paired Slow - Fast brackets.

    Error bars: within-participant 95% CIs across the six condition × class cells.
    """
    cells = tables.analysis("conditionclass")
    scale = 1e-3 if measure == "mean_dt_ms" else 1.0
    order = pd.MultiIndex.from_tuples([(c, name) for c in ("fast", "slow") for name in CLASS])
    wide = cells.pivot(index="subject", columns=["condition", "trial_class_name"], values=measure)
    values = scale * wide.reindex(columns=order).to_numpy(dtype=float)
    means = np.nanmean(values, axis=0).reshape(2, 3)
    halves = within_participant_ci95(values).reshape(2, 3)
    tops = np.max(means + halves, axis=0)
    for offset, condition, mean, half in zip((-0.2, 0.2), ("fast", "slow"), means, halves):
        x = np.arange(3) + offset
        ax.bar(x, mean, width=0.38, color=COND[condition], lw=0)
        ax.errorbar(x, mean, yerr=half, fmt="none", ecolor=INK, elinewidth=0.8, capsize=0)
    term, tick, gap = (
        ("additive_difference_ms", 0.06, 0.1)
        if measure == "mean_dt_ms"
        else ("accuracy_slow_minus_fast", 0.03, 0.05)
    )
    tests = tables.analysis("conditionclasscontrasts")
    tests = tests.loc[(tests["term"] == term) & (tests["measure"] == measure)].set_index(
        "trial_class_name"
    )
    for j, name in enumerate(CLASS):
        bracket(ax, j - 0.2, j + 0.2, tops[j] + gap, float(tests.loc[name, "p"]), tick)
    if measure == "mean_dt_ms":
        ax.set_ylim(0, 2.0)
        ax.set_yticks([0, 1, 2], ["0.0", "1.0", "2.0"])
    else:
        ax.set_ylim(0, 1.2)
        ax.set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])
    ax.set_xticks(range(3), [CLASS_NAME[n] for n in CLASS])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylabel(ylabel)


def early_state_panel(ax, tables: BehaviorTableSet, measure: str, ylabel: str) -> None:
    """Trials in the same state after 3 tokens, by class, with paired class contrasts.

    Only levels where every participant has a value are drawn. Error bars: within-participant
    95% CIs across all class × level points drawn in the panel.
    """
    profile = tables.analysis("continuousevidenceprofile")
    profile = profile.loc[profile["condition"] == "all"]
    n_subjects = profile["subject"].nunique()
    scale = 1e-3 if measure == "mean_dt_ms" else 1.0
    offsets = {"easy": -0.012, "ambiguous": 0.0, "misleading": 0.012}
    tops: dict[float, float] = {}
    points = []
    for name in CLASS:
        rows = profile.loc[profile["trial_class_name"] == name]
        values = pd.to_numeric(rows[measure], errors="coerce")
        counts = rows.loc[np.isfinite(values)].groupby("sp_design_early")["subject"].nunique()
        points.extend((name, float(level)) for level in sorted(counts[counts == n_subjects].index))
    wide = profile.pivot(
        index="subject", columns=["trial_class_name", "sp_design_early"], values=measure
    )
    matrix = scale * wide.reindex(columns=pd.MultiIndex.from_tuples(points)).to_numpy(dtype=float)
    point_means = matrix.mean(axis=0)
    point_halves = within_participant_ci95(matrix)
    for name in CLASS:
        columns = [i for i, (cls, _) in enumerate(points) if cls == name]
        if not columns:
            continue
        levels = [points[i][1] for i in columns]
        x = np.array(levels, dtype=float) + offsets[name]
        mean, half = point_means[columns], point_halves[columns]
        for level, top in zip(levels, mean + np.nan_to_num(half)):
            tops[round(float(level), 3)] = max(tops.get(round(float(level), 3), -np.inf), top)
        if len(x) > 1:
            ax.plot(x, mean, color=CLASS[name], lw=0.9, alpha=0.6)
        ax.errorbar(
            x, mean, yerr=half, fmt="o", color=CLASS[name], ms=3.5, capsize=0, elinewidth=0.9
        )
    tests = tables.analysis("continuousevidencestats")
    tests = tests.loc[(tests["term"] == "class_contrast_at_level") & (tests["measure"] == measure)]
    span = 0.06 * (1.05 if measure == "accuracy" else 1.2)
    for level, contrast in STATE_CONTRASTS.items():
        row = tests.loc[
            (tests["trial_class_name"] == contrast) & (tests["sp_design_early"].round(3) == level)
        ]
        if len(row) and level in tops:
            marker = significance_marker(float(row["p"].iloc[0]))
            ax.text(level, tops[level] + span, marker, ha="center", va="bottom", fontsize=7)
    all_ticks = [(success_probability(k, 3 - k, TOTAL_TOKENS - 3), str(k)) for k in range(4)]
    shown = [(pos, label) for pos, label in all_ticks if round(pos, 3) in tops]
    if shown:
        positions, labels = zip(*shown)
        ax.set_xticks(positions, labels)
        ax.set_xlim(positions[0] - 0.06, positions[-1] + 0.06)
    ax.set_ylabel(ylabel)
    if measure == "accuracy":
        ax.axhline(0.5, color=LIGHT, lw=0.6, zorder=0)
        ax.set_ylim(-0.03, 1.15)
        ax.set_yticks([0, 1], ["0.0", "1.0"])
        ax.set_xlabel("First 3 tokens to the correct target")
    else:
        ax.set_ylim(0.4, 1.75)
        ax.set_yticks([0.5, 1, 1.5], ["0.5", "1.0", "1.5"])
        ax.tick_params(labelbottom=False)


def rules_grid_panel(ax_inputs, axes, fits: pd.DataFrame) -> None:
    """Example trial inputs (token lead, log odds) and the six rules on its token lead."""
    dt = 0.002
    time = np.arange(0, 3.0, dt)
    jump = np.minimum(
        np.floor(time / TOKEN_INTERVAL_S + WINDOW_TOL_S).astype(int),
        TOTAL_TOKENS,
    )
    lead_after = np.concatenate([[0], np.cumsum([1 if s else -1 for s in EXAMPLE])])
    evidence = lead_after[jump].astype(float)
    log_odds_after = np.array(
        [
            log_posterior_odds(
                success_probability(sum(EXAMPLE[:k]), k - sum(EXAMPLE[:k]), TOTAL_TOKENS - k)
            )[0]
            for k in range(TOTAL_TOKENS + 1)
        ]
    )
    log_odds = log_odds_after[jump]

    ax_inputs.step(time, evidence, where="post", color=INK, lw=1.1)
    ax_inputs.step(time, log_odds, where="post", color=GREY, lw=1.0)
    ax_inputs.set_ylim(0, 6.5)
    ax_inputs.set_yticks([0, 6])
    ax_inputs.set_xlim(0, 3)
    ax_inputs.set_xticks([0, 1, 2])
    ax_inputs.tick_params(labelbottom=False)
    for y, label, colour in ((0.68, "Token lead", INK), (0.28, "Log odds of winning", GREY)):
        ax_inputs.plot(
            [1.12, 1.28], [y, y], color=colour, lw=1.1, transform=ax_inputs.transAxes, clip_on=False
        )
        ax_inputs.text(
            1.33,
            y,
            label,
            transform=ax_inputs.transAxes,
            fontsize=6,
            color=colour,
            va="center",
            ha="left",
        )

    converged_all = fits.loc[fits["condition"].eq("all") & fits["converged"].astype(bool)]
    medians = converged_all.groupby("model").median(numeric_only=True)

    def integrate(rate):
        x = np.zeros_like(time)
        for i in range(1, time.size):
            x[i] = x[i - 1] + dt * rate(i - 1, x[i - 1])
        return x

    def filtered(p):
        return integrate(lambda i, x: (p.drift_scale * evidence[i] - x) / FILTER_TAU_S)

    flat = np.ones_like(time)
    p = medians.loc["ddm"]
    curves = {"ddm": (integrate(lambda i, x: p.drift_scale * evidence[i]) / p.bound, flat)}
    p = medians.loc["collapsing"]
    curves["collapsing"] = (
        integrate(lambda i, x: p.drift_scale * evidence[i]) / p.bound,
        1.0 / (1.0 + p.collapse_rate * time),
    )
    p = medians.loc["filtered_fixed"]
    curves["filtered_fixed"] = (filtered(p) / p.bound, flat)
    p = medians.loc["urgency"]
    urg_gain = np.maximum(time + p.urgency_onset_s, TOKEN_INTERVAL_S) / p.urgency_scale
    curves["urgency"] = (filtered(p) * urg_gain, flat)
    p = medians.loc["urgency_free_tau"]
    leak = integrate(lambda i, x: p.leak_gain * evidence[i] - x / p.filter_tau_s)
    free_gain = np.maximum(time + p.urgency_onset_s, TOKEN_INTERVAL_S) / p.urgency_scale
    curves["urgency_free_tau"] = (leak * free_gain, flat)
    p = medians.loc["additive_urgency"]
    add_bound = np.maximum(p.bound - p.additive_scale * time, ADDITIVE_BOUND_FLOOR) / p.bound
    curves["additive_urgency"] = (filtered(p) / p.bound, add_bound)
    for r, row in enumerate(GRID_RULES):
        for c, name in enumerate(row):
            ax = axes[r][c]
            dv, threshold = curves[name]
            cross = np.flatnonzero(dv >= threshold)
            stop = cross[0] if cross.size else time.size - 1
            ax.plot(time, threshold, color=GREY, lw=0.7, ls=(0, (3, 2)))
            ax.plot(time[: stop + 1], dv[: stop + 1], color=RULE_COLOR[name], lw=1.2)
            if cross.size:
                ax.plot(time[stop], dv[stop], "o", color=RULE_COLOR[name], ms=3)
            ax.set_xlim(0, 3)
            ax.set_ylim(0, 1.3)
            ax.set_yticks([0, 1])
            ax.set_xticks([0, 1, 2])
            ax.text(
                0.0,
                1.05,
                RULE_NAME[name],
                transform=ax.transAxes,
                fontsize=6,
                color=RULE_COLOR[name],
                va="bottom",
            )
            if c:
                ax.tick_params(labelleft=False)
            if r < len(GRID_RULES) - 1:
                ax.tick_params(labelbottom=False)
    fig = ax_inputs.figure
    top_box = axes[0][0].get_position()
    bottom_box = axes[-1][0].get_position()
    fig.text(
        top_box.x0 - 0.04,
        (top_box.y1 + bottom_box.y0) / 2,
        "Decision variable",
        rotation=90,
        ha="center",
        va="center",
        fontsize=7,
    )
    right_box = axes[-1][1].get_position()
    fig.text(
        (bottom_box.x0 + right_box.x1) / 2,
        bottom_box.y0 - 0.032,
        "Time (s)",
        ha="center",
        va="top",
        fontsize=7,
    )


def heldout_panel(ax, tables: BehaviorTableSet) -> None:
    """Held-out log-likelihood per trial against the token-lead DDM, both evidence signals."""
    heldout = tables.analysis("ssmheldoutstats")
    versus = heldout.loc[
        (heldout["condition"] == "all") & (heldout["criterion"] == HELDOUT_SCORE)
    ].set_index("model")
    for row, rule in enumerate(RULES):
        for dy, suffix, filled in ((-0.14, "", True), (0.14, LOGODDS_SUFFIX, False)):
            model = rule + suffix
            if model == "ddm":
                mean = 0.0
                low = np.nan
                high = np.nan
            elif model in versus.index:
                mean = float(versus.loc[model, "mean"])
                low = float(versus.loc[model, "ci95_low"])
                high = float(versus.loc[model, "ci95_high"])
            else:
                continue
            colour = RULE_COLOR[rule]
            if np.isfinite(low):
                ax.plot([low, high], [row + dy] * 2, color=colour, lw=1.0)
            ax.plot(
                mean,
                row + dy,
                "o" if filled else "s",
                color=colour,
                ms=4,
                markerfacecolor=colour if filled else "white",
                markeredgewidth=1.0,
            )
    ax.axvline(0, color=LIGHT, lw=0.6, zorder=0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for row, rule in enumerate(RULES):
        ax.text(
            0.01,
            row - 0.47,
            RULE_NAME[rule],
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=6,
            color=INK,
            zorder=4,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
        )
    ax.set_xticks([-0.1, 0.0, 0.1, 0.2, 0.3])
    ax.set_ylim(len(RULES) - 0.5, -0.85)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Held-out log-likelihood per trial\nminus the DDM")


def _urgency_tests(predictive: Path) -> dict[float, float]:
    """Paired Fast - Slow urgency tests of the token-lead model at 0, 1 and 2 s."""
    stats = pd.read_csv(predictive / "urgency_time_course_stats.tsv", sep="\t")
    stats = stats.loc[stats["model"] == URGENCY_MODEL]
    return dict(zip(stats["time_s"].astype(float), stats["p"].astype(float)))


def urgency_course_panel(ax, course: pd.DataFrame, tests: dict[float, float]) -> None:
    """Urgency of multiplicative urgency in Fast and Slow, with the tests at each time.

    Bands: within-participant 95% CIs across Fast and Slow at each time.
    """
    rows = course.loc[course["model"] == URGENCY_MODEL]
    cube = rows.pivot_table(
        index="subject", columns=["condition", "time_s"], values="urgency", dropna=False
    )
    times = np.sort(rows["time_s"].unique())
    stacked = np.stack([cube[condition].reindex(columns=times).to_numpy() for condition in COND], 1)
    halves = within_participant_ci95(stacked)
    tops: dict[float, float] = {}
    for condition, half in zip(COND, halves):
        mean = rows.loc[rows["condition"] == condition].groupby("time_s")["urgency"].mean()
        mean = mean.reindex(times)
        ax.fill_between(
            mean.index, mean - half, mean + half, color=COND[condition], alpha=0.2, lw=0
        )
        ax.plot(mean.index, mean.to_numpy(), color=COND[condition], lw=1.6)
        for t in tests:
            near = mean.index[np.argmin(np.abs(mean.index - t))]
            tops[t] = max(tops.get(t, 0.0), float(mean.loc[near]))
    for t, p in tests.items():
        ax.text(
            t,
            tops[t] + 0.3,
            significance_marker(p),
            ha="center",
            va="bottom",
            fontsize=6.5,
            zorder=6,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6},
        )
    ax.set_xlim(-0.12, 3)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim(0, 3.5)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Urgency")


def build_figure1(tables: BehaviorTableSet, predictive: Path) -> Figure:
    """Three rows: task (a-c), behaviour (d-f), commitment rule (g-i)."""
    course = pd.read_csv(predictive / "urgency_time_course.tsv", sep="\t")
    fits = tables.analysis("ssmcomparison")
    with paper_style():
        fig = Figure(figsize=(NATURE_WIDTH_IN, NATURE_MAX_HEIGHT_IN))
        grid = fig.add_gridspec(
            3, 3, hspace=0.42, wspace=0.42, left=0.075, right=0.99, top=0.955, bottom=0.125
        )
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
        ax_e1 = fig.add_subplot(e_grid[0])
        ax_e2 = fig.add_subplot(e_grid[1])
        class_condition_bars(ax_e1, tables, "mean_dt_ms", "Decision time (s)")
        class_condition_bars(ax_e2, tables, "accuracy", "Accuracy")
        ax_e1.tick_params(labelbottom=False)
        f_grid = grid[1, 2].subgridspec(2, 1, hspace=0.12)
        ax_f1 = fig.add_subplot(f_grid[0])
        ax_f2 = fig.add_subplot(f_grid[1])
        early_state_panel(ax_f1, tables, "mean_dt_ms", "Decision time (s)")
        early_state_panel(ax_f2, tables, "accuracy", "Accuracy")

        g_grid = grid[2, 0].subgridspec(4, 2, hspace=0.75, wspace=0.12)
        axes_g = [[fig.add_subplot(g_grid[r + 1, c]) for c in range(2)] for r in range(3)]
        ax_g_input = fig.add_subplot(g_grid[0, 0])
        rules_grid_panel(ax_g_input, axes_g, fits)
        ax_h = fig.add_subplot(grid[2, 1])
        heldout_panel(ax_h, tables)
        ax_i = fig.add_subplot(grid[2, 2])
        urgency_course_panel(ax_i, course, _urgency_tests(predictive))

        legend_row(
            fig,
            [
                ("Trial class", [({"color": CLASS[n], "lw": 1.4}, CLASS_NAME[n]) for n in CLASS]),
                ("Condition", [({"color": COND[n], "lw": 4}, COND_NAME[n]) for n in COND]),
            ],
            y=0.035,
        )
        evidence_entries = [
            ({"color": INK, "marker": "o", "markersize": 4, "lw": 0}, "Token lead"),
            (
                {
                    "color": INK,
                    "marker": "s",
                    "markersize": 4,
                    "lw": 0,
                    "markerfacecolor": "white",
                },
                "Log odds of winning",
            ),
        ]
        legend_row(fig, [("Evidence signal", evidence_entries)], y=0.012)
        fig.text(
            0.008, ax_b.get_position().y1 + 0.022, "a", fontsize=7, fontweight="bold", va="bottom"
        )
        letter(ax_c, "c", top_ax=ax_b)
        letter(ax_b, "b")
        letter(axes_g[0][0], "g", top_ax=ax_g_input)
        for ax, text in zip((ax_d, ax_e1, ax_f1, ax_h, ax_i), "defhi"):
            letter(ax, text)
    return fig
