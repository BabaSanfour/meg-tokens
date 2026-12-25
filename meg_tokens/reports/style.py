"""Shared palette, rcParams, and panel geometry for publication figures."""

from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
from typing import Any, Final, Iterator, Literal, Mapping, Sequence

from coco_pipe.viz.base import panel_letter
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from meg_tokens.core import constants as const

STREAM_COLORS: Final[Mapping[str, str]] = {
    "dss": "#6250d6",  # violet
    "ica": "#c98500",  # dark yellow
}
STREAM_LABELS: Final[Mapping[str, str]] = {"dss": "DSS", "ica": "ICA"}
# Display names of the state-space analysis cells (cell ids stay in code and folder names).
STATE_SPACE_CELL_LABELS: Final[Mapping[str, str]] = {
    "dss_sloreta": "DSS × sLORETA",
    "ica_sloreta": "ICA × sLORETA",
    "dss_lcmv": "DSS × LCMV",
    "ica_lcmv": "ICA × LCMV",
    "dss_induced": "Evoked removed",
    "dss_sloreta_log10": "log10 power",
}
# Rows of the checks on the component named "urgency": the main cleaning and source method, then the
# other ones; keys are the state-space cell and the commitment shift (s).
URGENCY_CHECK_GROUPS: Final[tuple[Mapping[tuple[str, float], str], ...]] = (
    {
        (const.DEFAULT_STATE_SPACE_CELL, 0.0): "DSS × sLORETA",
        (const.DEFAULT_STATE_SPACE_CELL, const.COMMITMENT_SHIFT_S): (
            f"DSS × sLORETA, commitment +{const.COMMITMENT_SHIFT_S:g} s"
        ),
        ("dss_induced", 0.0): "DSS × sLORETA, evoked removed",
    },
    {
        (cell, 0.0): STATE_SPACE_CELL_LABELS[cell]
        for cell in ("ica_sloreta", "dss_lcmv", "ica_lcmv")
    },
)
# Short display names of the 22 Glasser sections (keys: const.GLASSER_SECTIONS).
GLASSER_SECTION_LABELS: Final[Mapping[str, str]] = {
    "Primary Visual Cortex (V1)": "V1",
    "Early Visual Cortex": "Early visual",
    "Dorsal Stream Visual Cortex": "Dorsal visual",
    "Ventral Stream Visual Cortex": "Ventral visual",
    "MT+ Complex and Neighboring Visual Areas": "MT+",
    "Somatosensory and Motor Cortex": "Somatomotor",
    "Paracentral Lobular and Mid Cingulate Cortex": "Paracentral, MCC",
    "Premotor Cortex": "Premotor",
    "Posterior Opercular Cortex": "Post. opercular",
    "Early Auditory Cortex": "Early auditory",
    "Auditory Association Cortex": "Auditory assoc.",
    "Insular and Frontal Opercular Cortex": "Insula, FOP",
    "Medial Temporal Cortex": "Medial temporal",
    "Lateral Temporal Cortex": "Lateral temporal",
    "Temporo-Parieto-Occipital Junction": "TPOJ",
    "Superior Parietal Cortex": "Sup. parietal",
    "Inferior Parietal Cortex": "Inf. parietal",
    "Posterior Cingulate Cortex": "Post. cingulate",
    "Anterior Cingulate and Medial Prefrontal Cortex": "ACC, mPFC",
    "Orbital and Polar Frontal Cortex": "Orbital, polar frontal",
    "Inferior Frontal Cortex": "Inf. frontal",
    "DorsoLateral Prefrontal Cortex": "DLPFC",
}
# MEG cleaning streams: before cleaning is drawn in INK_SECONDARY (a reference
# line rather than a data series) and the raw recording in INK_MUTED. The two
# stay apart under colour-vision deficiency (ΔE 32.7, protan) and in normal
# vision (ΔE 35.8); ica (#c98500) is 2.99:1 on white, so it always carries
# legend text.

INK: Final[str] = "#0b0b0b"
INK_SECONDARY: Final[str] = "#52514e"
INK_GREY: Final[str] = "#6b6a66"
INK_MUTED: Final[str] = "#9a9992"
INK_LIGHT: Final[str] = "#bdbcb6"
ZERO_LINE_COLOR: Final[str] = "#cccccc"
COMMIT_SPAN_SHADE: Final[str] = "#e6e5e1"
SURFACE: Final[str] = "#ffffff"
CI_BAND_ALPHA: Final[float] = 0.15
LOADING_CMAP: Final = LinearSegmentedColormap.from_list(
    "loading_div", ["#2a78d6", "#f0efec", "#e34948"]
)
# (hemisphere, medial) of each cortical view, in drawing order.
CORTICAL_VIEWS: Final[tuple[tuple[Literal["lh", "rh"], bool], ...]] = (
    ("lh", False),
    ("rh", False),
    ("lh", True),
    ("rh", True),
)

WIDTH_SINGLE_IN: Final[float] = 3.42  # 87 mm, single column
WIDTH_DOUBLE_IN: Final[float] = 7.09  # 180 mm, double column
PANEL_HEIGHT_IN: Final[float] = 2.85
PANEL_LETTER_PT: Final[float] = 12.0
SAVEFIG_DPI: Final[int] = 400

PUBLICATION_RC: Final[dict[str, object]] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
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


@contextmanager
def apply_publication_style() -> Iterator[None]:
    """Scoped publication rcParams. Never leaks into the caller's session."""
    with plt.rc_context(PUBLICATION_RC):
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
    """Create a styled figure and a 2-D ``(n_rows, n_cols)`` array of Axes."""
    fig_width = (
        (WIDTH_DOUBLE_IN if width == "double" else WIDTH_SINGLE_IN)
        if isinstance(width, str)
        else width
    )
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(fig_width, panel_height_in * n_rows),
        squeeze=False,
        gridspec_kw={"width_ratios": width_ratios, "height_ratios": height_ratios},
    )
    return fig, axes


def panel_label(
    ax: Axes, letter: str, *, offset_points: tuple[float, float] = (-26.0, 10.0)
) -> None:
    """Stamp a bold panel letter outside the axes' top-left in points."""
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


SPEED_COLORS: Final[Mapping[str, str]] = {"Fast": "#e34948", "Slow": "#4a3aa7"}
COND_COLORS: Final[Mapping[str, str]] = {
    "fast": SPEED_COLORS["Fast"],
    "slow": SPEED_COLORS["Slow"],
}
TRIAL_CLASS_COLORS: Final[Mapping[str, str]] = {
    "easy": "#1baf7a",
    "ambiguous": "#2a78d6",
    "misleading": "#eb6834",
}
SSM_RULE_COLORS: Final[Mapping[str, str]] = {
    "urgency": "#00666e",
    "urgency_free_tau": "#2f9ca4",
    "additive_urgency": "#7cc4c9",
    "collapsing": "#8c5a2b",
    "filtered_fixed": "#c99a06",
    "ddm": INK_GREY,
}
TASK_FEEDBACK_COLORS: Final[Mapping[str, str]] = {"correct": "#3a9a3a", "incorrect": "#c62828"}
CHOICE_CONTRAST_COLOR: Final[str] = "#009e73"  # teal, distinct from Fast (red) and Slow (indigo)
# One colour per contrast in every figure.
CONTRAST_COLORS: Final[Mapping[str, str]] = {
    "fast_minus_slow": INK_MUTED,
    "right_minus_left": CHOICE_CONTRAST_COLOR,
    "q5_minus_q1_pooled": "#7a4419",  # brown, distinct from the grey fifths
    "fast_vs_slow": INK_MUTED,
    "right_vs_left": CHOICE_CONTRAST_COLOR,
}
REGRESSOR_COLORS: Final[Mapping[str, str]] = {
    "spd_spatial": SSM_RULE_COLORS["collapsing"],
    "e_filt_spatial": SSM_RULE_COLORS["urgency"],
}
HEMISPHERE_COLORS: Final[Mapping[str, str]] = {
    "contra": SSM_RULE_COLORS["urgency"],
    "ipsi": INK_GREY,
}
OUTCOME_COLORS: Final[Mapping[str, str]] = {"error": "#b2182b", "correct": "#2166ac"}
FIT_LINE_COLOR: Final[str] = "#b2182b"
BLOCK_ORDER_COLOR: Final[str] = "#b2182b"
ROI_COLORS: Final[Mapping[str, str]] = {
    "frontal_theta": "#b2182b",
    "M1_S1": "#0072b2",
    "PMd": "#009e73",
    "pre_SMA": "#d55e00",
    "mid_cingulate": "#cc79a7",
    "ACC": "#e34948",
    "anterior_insula": "#5c2d91",
    "visual": "#c98500",
    "operculum_control": "#52514e",
}
ROI_LABELS: Final[Mapping[str, str]] = {
    "M1_S1": "M1/S1",
    "PMd": "PMd",
    "pre_SMA": "Pre-SMA",
    "mid_cingulate": "Mid cingulate",
    "ACC": "ACC",
    "anterior_insula": "Anterior insula",
    "visual": "Visual cortex",
    "operculum_control": "Operculum control",
    "frontal_theta": "Frontal theta",
}
LOCK_LABELS: Final[Mapping[str, str]] = {
    "decision": "Commitment",
    "enter": "Press",
    "decision_minus_enter": "Difference",
}
REGRESSOR_LABELS: Final[Mapping[str, str]] = {
    "spd_spatial": "Success probability",
    "e_filt_spatial": "Low-pass filtered evidence",
}
FRAME_LABELS: Final[Mapping[str, str]] = {
    "evidence_window": "Side leading at commitment",
    "leading_timevarying": "Side leading at each sample",
    "token_by_token": "Current token side",
}
HEMISPHERE_LABELS: Final[Mapping[str, str]] = {
    "unflipped": "Cortical parcels",
    "contra": "Contralateral",
    "ipsi": "Ipsilateral",
    "contra_minus_ipsi": "Contralateral − ipsilateral",
    "bilateral": "Bilateral",
}
EVIDENCE_CONTRAST_LABELS: Final[Mapping[tuple[str, str], str]] = {
    ("e_filt", "spd"): "Low-pass filtered evidence − success probability",
    ("e_filt", "e_logodds"): "Low-pass filtered evidence − log-odds evidence",
    ("e_filt+u+dv", "e_filt+u"): "Filtered evidence + urgency + decision variable − additive",
}
SENTINEL_LABELS: Final[Mapping[str, str]] = {
    "veog": "Vertical EOG",
    "heog": "Horizontal EOG",
    "rim_65_100": "Occipital rim 65–100 Hz",
    "rim_110_140": "Occipital rim 110–140 Hz",
}
FEEDBACK_TEST_LABELS: Final[Mapping[str, str]] = {
    "error_minus_correct": "Error − Correct",
    "beta_spd": "Slope on success prob.",
}
TOKEN_RESPONSE_LABELS: Final[tuple[str, str]] = ("before commitment", "after press")
EVENT_LINE: Final[Mapping[str, Any]] = {"color": INK_MUTED, "linestyle": ":", "linewidth": 0.7}
COMMIT_TO_PRESS_SPAN: Final[Mapping[str, Any]] = {"color": INK_MUTED, "alpha": 0.15}
ZERO_LINE: Final[Mapping[str, Any]] = {
    "color": ZERO_LINE_COLOR,
    "linestyle": "-",
    "linewidth": 0.6,
}
CHOICE_EVIDENCE_PERIOD_LABELS: Final[Mapping[str, str]] = {
    "pre": "Before\ncommitment",
    "post_premove": "Commitment\nto press",
    "after_press_slow": "After press\n(Slow)",
}
TOKEN_PERIOD_COLORS: Final[Mapping[str, str]] = {
    "pre": "#0072b2",
    "post": "#52514e",
    "post_premove": "#d55e00",
    "after_press_slow": "#009e73",
}
TOKEN_PERIOD_LABELS: Final[Mapping[str, str]] = {
    "pre": "Before commitment",
    "post": "After commitment",
    "post_premove": "After commitment, until 150 ms before the press",
    "after_press_slow": "After press (Slow)",
}
HAND_COLORS: Final[Mapping[str, str]] = {
    "right": "#0072b2",
    "left": "#d55e00",
    "right_minus_left": "#52514e",
}
HAND_LABELS: Final[Mapping[str, str]] = {
    "right": "Right hand",
    "left": "Left hand",
    "right_minus_left": "Right − Left",
}
REPRESENTATION_LABELS: Final[Mapping[str, str]] = {
    "region_360": "Cortical parcels",
    "pair_180": "Left − Right pairs",
    "pair_180_ci": "Contra − ipsi pairs",
}
PRETRIAL_CONTRAST_LABELS: Final[Mapping[str, str]] = {
    "post_error": "Post-error − post-correct",
    "error_neighbors": "Trial after − trial before error",
    "prev_hand": "Previous Right − Left hand",
    "right_choice": "Right choice on the same trial",
}
PRETRIAL_CONTRAST_COLORS: Final[Mapping[str, str]] = {
    "post_error": OUTCOME_COLORS["error"],
    "error_neighbors": "#5c2d91",
    "prev_hand": HAND_COLORS["right"],
    "right_choice": CHOICE_CONTRAST_COLOR,
}
PRETRIAL_SENTINEL_LABELS: Final[Mapping[str, str]] = {
    **SENTINEL_LABELS,
    "heog_signed": "Signed horizontal EOG",
}
CHOICE_SUBSET_LABELS: Final[Mapping[str, str]] = {
    "all": "All linked trials",
    "ambiguous": "Ambiguous trials",
}
INDIVIDUAL_PREDICTOR_LABELS: Final[Mapping[str, str]] = {
    "mean_dt_ms": "Mean decision time (ms)",
    "sat_adjustment_ms": "Speed–accuracy adjustment (ms)",
    "urgency_rate": r"Model urgency rate (s$^{-1}$)",
}
INDIVIDUAL_PREDICTOR_SHORT: Final[Mapping[str, str]] = {
    "mean_dt_ms": "Mean DT",
    "sat_adjustment_ms": "SAT adjustment",
    "urgency_rate": "Urgency rate",
}
INDIVIDUAL_TARGET_LABELS: Final[Mapping[str, str]] = {
    "U": "Urgency rise (U)",
    "T": "Tonic motor β (T)",
    "K": "Token-kernel drop (K)",
    "S": "Choice separation (S)",
}
INDIVIDUAL_TARGET_UNITS: Final[Mapping[str, str]] = {
    "U": "Rise slope (a.u./s)",
    "T": r"Fast − Slow ($\log_{10}$)",
    "K": "Kernel drop (dB)",
    "S": "Right − Left (a.u.)",
}
INDIVIDUAL_UNAVAILABLE_LABELS: Final[Mapping[str, str]] = {
    "unavailable_in_log10_cell": r"Unavailable in $\log_{10}$ cell",
    "no_primary_urgency_component": "No primary urgency PC",
    "no_primary_choice_or_evidence_component": "No primary choice/evidence PC",
    "insufficient_tonic_subjects": "Too few subjects",
    "insufficient_valid_subjects": "Too few subjects",
}
REGIONAL_EXAMPLE_PANELS: Final[tuple[tuple[str, str], ...]] = (
    ("beta", "M1_S1"),
    ("beta", "PMd"),
    ("alpha", "visual"),
)
SIDE_LINESTYLES: Final[Mapping[str, object]] = {"right": "-", "left": (0, (3.0, 1.8))}
BAND_SYMBOLS: Final[Mapping[str, str]] = {
    "theta": "θ",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "highgamma": "high-γ",
}
PNG_DPI: Final[int] = 220
NATURE_WIDTH_IN: Final[float] = 183 / 25.4
NATURE_MAX_HEIGHT_IN: Final[float] = 170 / 25.4
AXIS_PT: Final[float] = 7.0
MARK_PT: Final[float] = 7.0
LABEL_PT: Final[float] = 6.0

PAPER_RC: Final[dict[str, object]] = {
    **PUBLICATION_RC,
    "figure.constrained_layout.use": False,
    "savefig.bbox": "standard",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.5,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "axes.titlelocation": "left",
    "axes.titlecolor": INK_GREY,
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
def paper_style() -> Iterator[None]:
    """Scoped Nature-style rcParams with manual axes placement."""
    with plt.rc_context(PAPER_RC):
        yield


def _is_mark(label: str) -> bool:
    return label in ("n.s.", "n.s") or set(label) <= {"*"} or label.startswith("Δ")


def harmonize_text(fig: Figure) -> None:
    """Apply the Nature text scale to every axes of ``fig``."""
    for ax in fig.axes:
        heatmap = bool(ax.images)
        ax.tick_params(labelsize=LABEL_PT if heatmap else AXIS_PT)
        ax.xaxis.label.set_fontsize(AXIS_PT)
        ax.yaxis.label.set_fontsize(AXIS_PT)
        for title in (ax.title, ax._left_title, ax._right_title):
            title.set_fontsize(LABEL_PT)
        for text in ax.texts:
            text.set_fontsize(MARK_PT if _is_mark(text.get_text().strip()) else LABEL_PT)


def letter(ax: Axes, text: str, top_ax: Axes | None = None) -> None:
    """Nature panel letter: 7 pt bold lowercase, outside the top-left corner."""
    width, height = ax.figure.get_size_inches() * 72
    panel_letter(ax, text, offset=(-0.06 * width, 0.022 * height), level_with=top_ax)


def legend_row(fig: Figure, blocks, y: float = 0.012, x: float = 0.09) -> float | None:
    """Draw a one-line colour key at the foot of ``fig``."""
    renderer = FigureCanvasAgg(fig).get_renderer()
    width_px = fig.get_figwidth() * fig.dpi
    first_sample = None
    for heading, entries in blocks:
        if heading:
            text = fig.text(
                x, y, " ".join(heading.upper()), fontsize=6, color=INK_GREY, va="center"
            )
            x += text.get_window_extent(renderer).width / width_px + 0.02
        first_sample = x if first_sample is None else first_sample
        for sample, label in entries:
            xs = [x + 0.011] if sample.get("lw", 1) == 0 else [x, x + 0.025]
            fig.add_artist(Line2D(xs, [y, y], transform=fig.transFigure, **sample))
            text = fig.text(x + 0.031, y, label, fontsize=7, va="center")
            x += 0.031 + text.get_window_extent(renderer).width / width_px + 0.016
        x += 0.02
    return first_sample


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


def format_window_label(
    window: tuple[float, float], *, template: str = "Over {:g} to {:g} s"
) -> str:
    """Format a time-window label using typographic minus signs."""
    return template.format(*window).replace("-", "−")


_MAIN, _LEVEL = const.EVIDENCE_MAIN_WINDOW, const.EVIDENCE_LEVEL_WINDOW
_MAIN_TEXT = format_window_label(const.EVIDENCE_WINDOW_S)
_LEVEL_TEXT = format_window_label(const.LEVEL_WINDOW_S)
_COMMIT_TEXT = format_window_label(
    const.LEVEL_WINDOW_S, template="Commitment window ({:g} to {:g} s)"
)
# (model a, model b, averaging window, legend text, colour, marker) per evidence check panel.
EVIDENCE_CHECK_SPECS: Final = (
    (
        ("e_filt", "spd", _MAIN, _MAIN_TEXT, INK, "o"),
        ("e_filt", "spd", _LEVEL, _LEVEL_TEXT, INK_SECONDARY, "D"),
        ("e_filt_at_commit", "spd_at_commit", _LEVEL, _COMMIT_TEXT, INK_MUTED, "o"),
        ("e_filt_unit_gain", "spd_pooled", _MAIN, "Unit gain, pooled", INK_MUTED, "s"),
    ),
    (
        ("e_filt", "e_logodds", _MAIN, _MAIN_TEXT, INK, "o"),
        ("e_filt", "e_logodds", _LEVEL, _LEVEL_TEXT, INK_SECONDARY, "D"),
        ("e_filt_at_commit", "e_logodds_at_commit", _LEVEL, _COMMIT_TEXT, INK_MUTED, "o"),
    ),
    (
        ("e_filt+u+dv", "e_filt+u", _MAIN, _MAIN_TEXT, INK, "o"),
        ("e_filt+u+dv", "e_filt+u", _LEVEL, _LEVEL_TEXT, INK_SECONDARY, "D"),
    ),
)


PAPER_PANEL_RC: Final[dict[str, object]] = {
    **PUBLICATION_RC,
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 7.0,
    "figure.labelsize": 7.0,
    "axes.labelsize": 7.0,
    "axes.titlesize": 7.0,
    "axes.titlelocation": "left",
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.titlecolor": INK,
    "axes.titleweight": "normal",
    "axes.titlepad": 4.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.0,
    "axes.unicode_minus": True,
    "savefig.dpi": SAVEFIG_DPI,
}


@contextmanager
def apply_paper_panel_style() -> Iterator[None]:
    """Scoped Nature-style rcParams for standalone MEG panels."""
    with plt.rc_context(PAPER_PANEL_RC):
        yield


def save_panel(
    fig: Figure,
    out_dir: str | Path,
    stem: str,
    *,
    close: bool = True,
) -> tuple[Path, Path]:
    """Save a standalone figure as vector PDF (400 DPI) and PNG (220 DPI)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pdf_path = out / f"{stem}.pdf"
    png_path = out / f"{stem}.png"
    # Saving must not switch the automatic layout on for a figure whose panels are placed by hand.
    automatic = {"figure.constrained_layout.use": fig.get_layout_engine() is not None}
    with apply_paper_panel_style(), plt.rc_context(automatic):
        fig.savefig(pdf_path, dpi=SAVEFIG_DPI)
        fig.savefig(png_path, dpi=PNG_DPI)
    if close:
        plt.close(fig)
    return pdf_path, png_path
