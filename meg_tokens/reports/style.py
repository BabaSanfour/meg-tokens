"""Shared palette, rcParams, and panel geometry for publication figures."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Final, Iterator, Literal, Mapping, Sequence

from matplotlib.axes import Axes
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np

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
INK_MUTED: Final[str] = "#9a9992"
SURFACE: Final[str] = "#ffffff"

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
CHOICE_CONTRAST_COLOR: Final[str] = "#009e73"  # teal, distinct from Fast (red) and Slow (indigo)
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
SIDE_LINESTYLES: Final[Mapping[str, object]] = {"right": "-", "left": (0, (3.0, 1.8))}
BAND_SYMBOLS: Final[Mapping[str, str]] = {
    "theta": "θ",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "highgamma": "high-γ",
}
PNG_DPI: Final[int] = 220

PAPER_PANEL_RC: Final[dict[str, object]] = {
    **PUBLICATION_RC,
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 6.5,
    "axes.labelsize": 7.0,
    "axes.titlesize": 6.0,
    "axes.titlelocation": "left",
    "axes.titlecolor": INK_SECONDARY,
    "axes.titleweight": "normal",
    "axes.titlepad": 4.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.5,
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
    with apply_paper_panel_style():
        fig.savefig(pdf_path, dpi=SAVEFIG_DPI)
        fig.savefig(png_path, dpi=PNG_DPI)
    if close:
        plt.close(fig)
    return pdf_path, png_path
