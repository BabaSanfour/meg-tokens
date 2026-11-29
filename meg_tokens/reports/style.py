"""Shared palette, rcParams, and panel geometry for publication figures.

Project-wide, not behavior-specific, so MEG figures can adopt it later.

Palette validated with the ``dataviz`` skill's ``validate_palette.js`` in
light mode with ``--pairs all``: every group of hues that can co-occur in one
panel passes the lightness band, chroma floor, CVD separation, and
normal-vision floor checks.

**Scoping rule.** The palettes below are *scoped*: class hues and condition
hues are disjoint, the eight model hues reuse some of both, and no panel
mixes two scopes as colour. Where class and condition both appear (e.g. condition x
class effects), class is on the x-axis and only condition is coloured. Where
model and condition both appear (e.g. model time courses), condition is a
facet and only model is coloured. This is why each palette can be validated
independently of the others.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Final, Iterator, Literal, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.axes import Axes

CLASS_ORDER: Final[tuple[str, ...]] = ("easy", "ambiguous", "misleading")
CLASS_COLORS: Final[Mapping[str, str]] = {
    "easy": "#1baf7a",  # aqua
    "ambiguous": "#2a78d6",  # blue
    "misleading": "#eb6834",  # orange
}
# validate_palette.js "#1baf7a,#2a78d6,#eb6834" --mode light --pairs all
#   CVD dE 9.2 (deutan) PASS - normal-vision dE 24.0 PASS
#   easy (#1baf7a) is 2.74:1 on white -> relief rule: it always carries a
#   direct label or legend text, never colour alone.

CONDITION_ORDER: Final[tuple[str, ...]] = ("fast", "slow")
CONDITION_COLORS: Final[Mapping[str, str]] = {
    "fast": "#e34948",  # red
    "slow": "#4a3aa7",  # violet
    "all": "#0b0b0b",  # ink, for the pooled reference line
}
# Display names for ticks and legends, so every figure capitalises the same way.
CLASS_LABELS: Final[Mapping[str, str]] = {"easy": "Easy", "ambiguous": "Ambiguous", "misleading": "Misleading"}
CONDITION_LABELS: Final[Mapping[str, str]] = {"fast": "Fast", "slow": "Slow", "all": "All"}
# CVD dE 22.7 PASS - normal-vision dE 33.6 PASS - both >= 3:1 contrast

MODEL_ORDER: Final[tuple[str, ...]] = (
    "urgency", "urgency_free_tau", "urgency_variability", "filtered_fixed",
    "collapsing", "additive_urgency", "ddm", "ddm_variability",
    "urgency_logodds", "urgency_free_tau_logodds", "filtered_fixed_logodds",
    "collapsing_logodds", "additive_urgency_logodds", "ddm_logodds",
)
# The evidence a model receives: the token lead, or the log odds of winning
# (the *_logodds models). A log-odds model wears its lead version's colour and
# is told apart by line style and marker, so the two factors (rule, evidence)
# read separately and identity never rests on colour alone.
LOGODDS_SUFFIX: Final[str] = "_logodds"
EVIDENCE_LINESTYLES: Final[Mapping[str, str]] = {"lead": "-", "logodds": "--"}
EVIDENCE_MARKERS: Final[Mapping[str, str]] = {"lead": "o", "logodds": "s"}


def model_evidence(model: str) -> str:
    """'logodds' for a *_logodds model, 'lead' otherwise."""
    return "logodds" if model.endswith(LOGODDS_SUFFIX) else "lead"


_BASE_MODEL_COLORS: Final[Mapping[str, str]] = {
    "urgency": "#008a17",  # green
    "urgency_free_tau": "#00b894",  # aqua
    "urgency_variability": "#f47230",  # orange
    "filtered_fixed": "#257de0",  # blue
    "collapsing": "#ec4647",  # red
    "additive_urgency": "#6a4ce2",  # violet
    "ddm": "#ee7fac",  # magenta
    "ddm_variability": "#f2a600",  # yellow
}
MODEL_COLORS: Final[Mapping[str, str]] = {
    **_BASE_MODEL_COLORS,
    **{model + LOGODDS_SUFFIX: _BASE_MODEL_COLORS[model]
       for model in ("urgency", "urgency_free_tau", "filtered_fixed", "collapsing", "additive_urgency", "ddm")},
}
# The eight categorical slots of the dataviz reference palette, ordered along
# MODEL_ORDER so that neighbouring models pass the adjacent checks:
# "#008a17,#00b894,#f47230,#257de0,#ec4647,#6a4ce2,#ee7fac,#f2a600" on a light
#   background: colour-vision-deficiency dE 12.6 (deutan), normal-vision dE
#   17.2, lightness and chroma checks all pass. Aqua, orange, magenta and yellow are below 3:1 on white ->
#   relief rule: every model mark carries a legend entry or a direct label.
# Eight hues cannot pass the all-pairs checks (the reference palette caps
# all-pairs forms at three), so a panel that overlays many models relies on
# its legend, and eight models necessarily reuse the class and condition
# hues: the scoping rule (no panel mixes two scopes as colour) is what keeps
# those meanings apart.
MODEL_LABELS: Final[Mapping[str, str]] = {
    "urgency": "Urgency gating",
    "urgency_free_tau": "Urgency gating, free filter",
    "filtered_fixed": "Filtered evidence, fixed threshold",
    "collapsing": "Collapsing threshold",
    "additive_urgency": "Additive urgency",
    "ddm": "Fixed-threshold integrator",
    "urgency_variability": "Urgency gating, trial variability",
    "ddm_variability": "Fixed-threshold integrator, trial variability",
    "urgency_logodds": "Urgency gating, log odds",
    "urgency_free_tau_logodds": "Urgency gating, free filter, log odds",
    "filtered_fixed_logodds": "Filtered evidence, fixed threshold, log odds",
    "collapsing_logodds": "Collapsing threshold, log odds",
    "additive_urgency_logodds": "Additive urgency, log odds",
    "ddm_logodds": "Fixed-threshold integrator, log odds",
}

QC_ORDER: Final[tuple[str, ...]] = ("extreme_dt", "lapse", "anticipation")
QC_COLORS: Final[Mapping[str, str]] = {
    "extreme_dt": "#0b0b0b",  # ink
    "lapse": "#b8860b",  # goldenrod
    "anticipation": "#b7dce8",  # powder blue
}
QC_LABELS: Final[Mapping[str, str]] = {
    "extreme_dt": "extreme DT",
    "lapse": "lapse",
    "anticipation": "anticipation",
}
# A fourth scope, for the data-quality census. The saturated hues are all
# spoken for -- aqua/blue/orange by CLASS, red/violet by CONDITION,
# green/magenta by MODEL -- and the one free neutral (#9a9992) is already
# 'unclassified', which shares F10's legend with these. So this scope
# separates primarily on lightness: solid ink, dark goldenrod, and a pale
# powder blue. Goldenrod sits at hue 43 deg against
# misleading's 15 deg and is darker than it, so the two do not trade even
# in the shared legend. Powder blue adds a cool/warm distinction from lapse,
# while its much higher lightness keeps it apart from the blue and aqua class
# fills. Counts here are frequently 1-3 trials, i.e. a bar a few pixels wide,
# which is why lightness carries the distinction rather than relying on hue
# alone.

STREAM_ORDER: Final[tuple[str, ...]] = ("dss", "ica")
STREAM_COLORS: Final[Mapping[str, str]] = {
    "dss": "#6250d6",  # violet
    "ica": "#c98500",  # dark yellow
}
STREAM_LABELS: Final[Mapping[str, str]] = {"dss": "DSS", "ica": "ICA"}
# The MEG cleaning streams, a fifth scope: MEG figures never share a panel
# with the behavioural scopes, and the one before cleaning is drawn in
# INK_SECONDARY (a reference, not a series), the raw recording in INK_MUTED.
# validate_palette.js "#6250d6,#c98500" --mode light --pairs all
#   CVD dE 32.7 (protan) PASS - normal-vision dE 35.8 PASS
#   ica (#c98500) is 2.99:1 on white -> relief rule: always legend text.

OBSERVED: Final[str] = "#52514e"  # observed data behind model fits
SUBJECT_LINE: Final[str] = "#9a9992"  # per-subject traces
SUBJECT_ALPHA: Final[float] = 0.30
INK: Final[str] = "#0b0b0b"
INK_SECONDARY: Final[str] = "#52514e"
INK_MUTED: Final[str] = "#9a9992"
SURFACE: Final[str] = "#ffffff"
DIVERGING: Final[tuple[str, str, str]] = ("#2a78d6", "#f0efec", "#e34948")

WIDTH_SINGLE_IN: Final[float] = 3.42  # 87 mm, single column
WIDTH_DOUBLE_IN: Final[float] = 7.09  # 180 mm, double column
PANEL_HEIGHT_IN: Final[float] = 2.85

# Type scale for text drawn *inside* a panel. Axis labels, titles, ticks and
# legends come from the rcParams below and must never be overridden at the
# call site; these three cover the cases matplotlib has no rcParam for.
#
# They exist so that in-panel text stays tied to the rc scale. Passing a bare
# `fontsize=` at a call site silently pins that text to whatever the scale
# happened to be the day it was written, which is how this module ended up
# with annotations at 10-13 pt sitting beside 8 pt axis labels.
SIGNIFICANCE_PT: Final[float] = 10.0  # *, **, *** markers over a comparison
ANNOTATION_PT: Final[float] = 9.0     # in-panel notes, bounds, secondary stats
DENSE_PT: Final[float] = 7.5          # small multiples: per-subject panels, matrices
PANEL_LETTER_PT: Final[float] = 12.0  # A, B, C... panel letters

# Raster save resolution. Exported so callers saving a figure *outside* an
# `apply_publication_style()` block (behavior_battery._render_one always
# does -- the builder returns the figure, then the rc_context has already
# exited by the time savefig() runs) can still request it explicitly instead
# of silently falling back to matplotlib's 100 dpi default.
SAVEFIG_DPI: Final[int] = 400

_PUBLICATION_RC: Final[dict[str, object]] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    # Sized for a 180 mm double-column figure that is also read on screen.
    #
    # Axis names and tick labels are the text a reader must resolve to use the
    # figure at all, so they sit deliberately above the 8/7 pt journal floor.
    # The ceiling is set by layout: much larger sizes clip titles and axis
    # labels under constrained_layout.
    #
    # Registered in docs/behavior.md (Figure conventions); change both
    # together.
    "font.size": 9,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "savefig.dpi": SAVEFIG_DPI,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "lines.markersize": 4,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    # Numeric labels stay (the data needs them); the little dash marks are
    # pure clutter at this line weight, so their length is zeroed instead.
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.constrained_layout.use": True,
    "savefig.bbox": "tight",
    "savefig.transparent": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}
# No axes.prop_cycle override: colour is always assigned explicitly by
# entity in this module (never left to cycle order), so a filter that
# changes a panel's series count can never silently repaint the survivors.


@contextmanager
def apply_publication_style() -> Iterator[None]:
    """Scoped publication rcParams. Never leaks into the caller's session.

    Colour is always assigned explicitly by entity in this codebase (never
    relies on the cycler to disambiguate series), so the cycler here is a
    single-colour fallback, not a rotation a filtered series count could
    silently repaint.
    """
    with plt.rc_context(_PUBLICATION_RC):
        yield


def figure_grid(
    n_rows: int = 1,
    n_cols: int = 1,
    *,
    width: Literal["single", "double"] | float = "double",
    panel_height_in: float = PANEL_HEIGHT_IN,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
) -> tuple[Figure, np.ndarray]:
    """Create a styled figure and a 2-D array of Axes at publication size.

    Must be called inside :func:`apply_publication_style`. Returns axes as a
    2-D ``(n_rows, n_cols)`` object array regardless of grid shape, so callers
    can always index ``axes[row, col]``.

    `width` is normally "single" or "double" (the two publication presets);
    pass a float (inches) directly for a one-off width that doesn't fit
    either preset.
    """
    if isinstance(width, str):
        fig_width = WIDTH_DOUBLE_IN if width == "double" else WIDTH_SINGLE_IN
    else:
        fig_width = width
    fig_height = panel_height_in * n_rows
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(fig_width, fig_height),
        squeeze=False,
        gridspec_kw={
            "width_ratios": width_ratios,
            "height_ratios": height_ratios,
        },
    )
    return fig, axes


def panel_label(
    ax: Axes, letter: str, *, offset_points: tuple[float, float] = (-26.0, 10.0)
) -> None:
    """Stamp a bold panel letter (A, B, C...) outside the axes' top-left.

    The offset is in **points**, not axes fractions. An axes-fraction offset
    scales with panel width, so the same constant that clears the y-axis
    label in a one-column figure lands on top of the neighbouring panel's
    label in a four-column one -- which is what it used to do. Points are
    invariant to the grid shape, so one constant is correct everywhere.

    `offset_points` overrides it for the case the constant cannot cover: a
    panel whose y-axis label is long enough to sit where the letter goes. That
    is a property of the label, not of the grid, so it cannot be folded back
    into the default -- widening it for everyone would push the letters of
    short-labelled panels into their neighbours.
    """
    ax.annotate(
        letter,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=offset_points,
        textcoords="offset points",
        fontsize=PANEL_LETTER_PT,
        fontweight="bold",
        va="top",
        ha="left",
        color=INK,
        annotation_clip=False,
    )
