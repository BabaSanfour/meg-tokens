"""State-space figures for decisive tokens."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from coco_pipe.viz.surface import CORTICAL_VIEWS
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from meg_tokens.core import constants as const
from meg_tokens.io import (
    StateSpaceAnalysisLayout as Layout,
)
from meg_tokens.reports import state_space as ss_plot, style, surface


def _band_roi_labels(table: pd.DataFrame) -> list[str]:
    """Band symbol and cortical-region name of each row."""
    return [
        f"{style.BAND_SYMBOLS[r.band]} {style.ROI_LABELS[r.roi_group]}" for r in table.itertuples()
    ]


def _band_groups() -> dict[str, dict[str, str]]:
    """One labelled group of map rows per frequency band."""
    return {style.BAND_SYMBOLS[band]: {"band": band} for band in const.BAND_NAMES}


def _roi_curves_by_band(
    fig: plt.Figure,
    slot,
    curves: pd.DataFrame,
    value: str,
    rois: Sequence[str],
    xlabel: str,
    ylabel: str,
) -> None:
    """One panel per band with the mean and 95% CI of every cortical region."""
    bands = [band for band in const.BAND_NAMES if band in set(curves.get("band", ()))]
    grid = slot.subgridspec(1, max(len(bands), 1), wspace=0.28)
    for col, band in enumerate(bands):
        ax = fig.add_subplot(grid[0, col])
        for roi in rois:
            rows = ss_plot.filter_rows(curves, band=band, roi_group=roi).sort_values("time_s")
            ss_plot.plot_mean_curve(
                ax,
                rows,
                "time_s",
                value,
                color=style.ROI_COLORS[roi],
                linewidth=0.95,
                label=style.ROI_LABELS[roi] if col == 0 else None,
            )
        ax.axhline(0.0, color=style.INK_GREY, ls=":", lw=0.6)
        ax.axvline(0.0, color=style.INK_GREY, ls="--", lw=0.7)
        ax.set(title=style.BAND_SYMBOLS[band], xlabel=xlabel)
        if col == 0:
            ax.set_ylabel(ylabel)
            ax.legend(ncol=2)


def _map_forest_curves_figure(
    layout: Layout,
    prefix: str,
    stem: str,
    value: str,
    labels: tuple[str, str, str, str],
    out: Path,
    surfaces,
    sources,
) -> tuple[Path, Path]:
    """Cortical maps inside passing clusters, cortical-region forest, and region time courses.

    ``prefix`` names the ``decisive_token`` tables; ``labels`` are the map colour bar, the forest
    axis, the time axis and the curve axis.
    """
    maps = ss_plot.load_rows(layout.table("decisive_token", f"{prefix}_maps.tsv"))
    rois = ss_plot.load_rows(layout.table("decisive_token", f"{prefix}_rois.tsv"))
    curves = ss_plot.load_rows(layout.table("decisive_token", f"{prefix}_roi_curves.tsv"))
    map_label, forest_label, time_label, curve_label = labels
    with style.meg_style():
        fig = plt.figure(figsize=(7.2, 6.2))
        n_bands, n_views = len(const.BAND_NAMES), len(CORTICAL_VIEWS)
        ratios = [*([0.6] * n_bands), 1.35, 1.15]
        gs = fig.add_gridspec(n_bands + 2, n_views, height_ratios=ratios, hspace=0.5, wspace=0.25)
        views = np.array(
            [[fig.add_subplot(gs[r, c]) for c in range(n_views)] for r in range(n_bands)]
        )
        rows = ss_plot.cluster_map_rows(maps, "region_name", value, _band_groups())
        surface.plot_parcel_maps(views, rows, surfaces, sources, map_label)
        style.letter(views[0, 0], "a")
        ax_forest = fig.add_subplot(gs[-2, :])
        ss_plot.plot_forest(ax_forest, rois, _band_roi_labels(rois), value)
        ax_forest.set_xlabel(forest_label)
        style.letter(ax_forest, "b")
        n_before = len(fig.axes)
        _roi_curves_by_band(
            fig, gs[-1, :], curves, value, tuple(const.REGIONAL_ROI_STEMS), time_label, curve_label
        )
        style.letter(fig.axes[n_before], "c")
        return style.save_panel(fig, out, stem)


def decisive_token_figure(layout: Layout, out: Path, surfaces, sources) -> tuple[Path, Path]:
    """Slow errors against correct trials around the decisive token."""
    return _map_forest_curves_figure(
        layout,
        "decisive_token_slow_errors",
        "decisive_token_slow_errors",
        "mean_diff_db",
        (
            "Slow Error − Correct (dB)",
            "EOG-adjusted Error − Correct (dB)",
            "Time from decisive token (s)",
            "Error − Correct (dB)",
        ),
        out,
        surfaces,
        sources,
    )


def render_regional_figures(layout: Layout, out: Path, surfaces, sources) -> list[Path]:
    """Render decisive-token figures."""
    written: list[Path] = []
    if layout.table("decisive_token", "decisive_token_slow_errors_maps.tsv").exists():
        written += decisive_token_figure(layout, out, surfaces, sources)
    return written
