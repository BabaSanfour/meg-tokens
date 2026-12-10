"""Shared palette, rcParams, and panel geometry for publication figures."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final, Iterator, Literal, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from coco_pipe.io import atomic_path
from matplotlib.axes import Axes
from matplotlib.figure import Figure

STREAM_COLORS: Final[Mapping[str, str]] = {
    "dss": "#6250d6",  # violet
    "ica": "#c98500",  # dark yellow
}
STREAM_LABELS: Final[Mapping[str, str]] = {"dss": "DSS", "ica": "ICA"}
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


def save_figure(
    fig: Figure,
    path: str | Path,
    *,
    dpi: int = SAVEFIG_DPI,
    bbox_inches: str | None = "tight",
    **kwargs: Any,
) -> Path:
    """Atomically save a Matplotlib figure via ``coco_pipe.io.atomic_path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, Any] = {"dpi": dpi, "bbox_inches": bbox_inches, **kwargs}
    if "format" not in save_kwargs and target.suffix:
        save_kwargs["format"] = target.suffix.lstrip(".")
    with atomic_path(target) as tmp:
        fig.savefig(tmp, **save_kwargs)
    return target
