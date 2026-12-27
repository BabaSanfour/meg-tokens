"""Shared public plotting helpers for state-space figures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from coco_pipe.viz.base import (
    plot_error_points,
    plot_interval_bars,
    plot_line,
    plot_paired_points,
)
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from meg_tokens.behavior.math.inference import within_participant_ci95
from meg_tokens.core import constants as const
from meg_tokens.io import load_table
from meg_tokens.reports import style, surface


def filter_rows(df: pd.DataFrame, **eq: Any) -> pd.DataFrame:
    """Filter ``df`` to rows matching every ``column=value`` equality."""
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    for col, val in eq.items():
        mask &= df[col].eq(val)
    return df.loc[mask]


def load_rows(path: Path, **eq: Any) -> pd.DataFrame:
    """Matching rows of a saved table; empty when the analysis had nothing to write."""
    return filter_rows(load_table(path), **eq) if path.is_file() else pd.DataFrame()


def cluster_map_rows(
    maps: pd.DataFrame, name_col: str, value: str, groups: Mapping[str, Mapping[str, Any]]
) -> list[tuple[str, pd.Series]]:
    """Parcel values inside the clusters that pass, for each labelled group of map rows."""
    passed = maps.loc[maps[["cluster_p", "cluster_q_fdr"]].lt(const.FDR_ALPHA).all(axis=1)]
    return [
        (label, filter_rows(passed, **eq).set_index(name_col)[value])
        for label, eq in groups.items()
    ]


def component_name(band: str, comp: int) -> str:
    """Band symbol and component number (e.g. ``'β PC2'``)."""
    return f"{style.BAND_SYMBOLS[band]} PC{comp}"


def component_label(naming_df: pd.DataFrame, band: str, comp: int) -> tuple[str, float]:
    """Return formatted title (e.g. ``'β PC2 "choice/evidence"'``) and display sign."""
    sub = filter_rows(naming_df, band=band, component=comp)
    labels = [
        lbl
        for lbl in filter_rows(sub, gate_status="primary")["assigned_quoted_label"]
        .dropna()
        .astype(str)
        if lbl
    ]
    title = component_name(band, comp)
    if labels:
        title += f' "{"/".join(labels)}"'
    sign = float(sub["display_sign"].iloc[0]) if not sub.empty else 1.0
    return title, sign


def replicated_pairs(naming_df: pd.DataFrame) -> list[tuple[str, int]]:
    """Return band-ordered ``(band, component)`` pairs with ``replicated=True``."""
    sub = filter_rows(naming_df, replicated=True).drop_duplicates(["band", "component"])
    order = {b: i for i, b in enumerate(const.BAND_NAMES)}
    return sorted(
        [(str(r.band), int(r.component)) for r in sub.itertuples(index=False)],
        key=lambda item: (order.get(item[0], 99), item[1]),
    )


def ci_errors(
    table: pd.DataFrame, mean: str, *, low: str = "ci95_low", high: str = "ci95_high"
) -> np.ndarray:
    """Distances from ``mean`` down to ``low`` and up to ``high``, one column per row."""
    errors = np.stack([table[mean] - table[low], table[high] - table[mean]])
    # An interval of zero width can miss its mean by a rounding error.
    return errors.round(12)


def plot_mean_curve(
    ax: Axes, table: pd.DataFrame, x: str, mean: str, *, reference_lines: bool = False, **line: Any
) -> None:
    """Curve of the column ``mean`` over ``x`` with its 95% CI band; ``line`` goes to ``plot_line``.

    ``reference_lines`` adds the lines at time 0 and at the value 0.
    """
    if reference_lines:
        line |= {
            "reference_x": 0.0,
            "reference_y": 0.0,
            "reference_style": style.EVENT_LINE,
            "reference_y_style": style.ZERO_LINE,
        }
    errors = ci_errors(table, mean)
    plot_line(table[x], table[mean], errors, band_alpha=style.CI_BAND_ALPHA, ax=ax, **line)


def plot_condition_curves(
    ax: Axes, times: np.ndarray, curves: Sequence[tuple[np.ndarray, dict]]
) -> None:
    """Mean curves with within-participant 95% CI bands (Cousineau-Morey) across ``curves``."""
    stack = np.stack([vals for vals, _ in curves], axis=1)
    half = within_participant_ci95(stack)
    with np.errstate(all="ignore"):
        means = np.nanmean(stack, axis=0)
    for mean, hw, (_, kw) in zip(means, half, curves, strict=True):
        plot_line(times, mean, hw, linewidth=None, band_alpha=style.CI_BAND_ALPHA, ax=ax, **kw)


def draw_cluster_bars(ax: Axes, clusters_df: pd.DataFrame, colors: dict[str, str]) -> None:
    """Draw horizontal significance bars along the axes bottom for FDR-passing clusters."""
    if clusters_df.empty:
        return
    sig = clusters_df.loc[clusters_df["passed"]]
    spans = [
        sig.loc[sig["contrast"] == contrast, ["t_start_s", "t_end_s"]].to_numpy()
        for contrast in colors
    ]
    plot_interval_bars(spans, list(colors.values()), ax)


def cluster_bar_key(color: str, label: str) -> Line2D:
    """Legend entry of the cluster bars of one contrast."""
    return Line2D([], [], color=color, lw=3.5, solid_capstyle="butt", label=label)


def plot_matched_bin_lines(
    ax: Axes, bins_df: pd.DataFrame, *, by_speed: bool = False
) -> np.ndarray:
    """Fast and Slow means per matched DT bin with within-participant 95% CI error bars."""
    scores = bins_df.pivot(index="subject", columns=["speed", "bin"], values="mean_score").dropna()
    if scores.empty or not set(const.TASK_CONDITIONS).issubset(scores.columns.get_level_values(0)):
        return np.empty((0, len(const.TASK_CONDITIONS), 0))
    stack = np.stack([scores[sp].to_numpy() for sp in const.TASK_CONDITIONS], axis=1)
    half = within_participant_ci95(stack.reshape(len(scores), -1)).reshape(stack.shape[1:])
    in_stack = bins_df["subject"].isin(scores.index)
    keys = ["speed", "bin"] if by_speed else ["bin"]
    bin_dt = bins_df.loc[in_stack].groupby(keys)["mean_dt_s"].mean()
    for sp_i, (speed, offset) in enumerate(zip(const.TASK_CONDITIONS, (-0.012, 0.012))):
        plot_line(
            (bin_dt[speed] if by_speed else bin_dt).to_numpy() + offset,
            stack[:, sp_i].mean(axis=0),
            yerr=half[sp_i],
            error_style="bar",
            color=style.SPEED_COLORS[speed],
            marker="o",
            markersize=3.5,
            linewidth=None,
            ax=ax,
        )
    ax.set(xlabel="Decision time (s)")
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    return stack


def speed_legend_entries() -> list[tuple[dict[str, Any], str]]:
    """Legend sample-label pairs for Fast and Slow speeds."""
    return [({"color": style.SPEED_COLORS[sp], "lw": 1.2}, sp) for sp in const.TASK_CONDITIONS]


def plot_paired_levels(
    ax: Axes,
    values: pd.DataFrame,
    tests: pd.DataFrame,
    *,
    mean: str,
    ylabel: str,
    levels: tuple[str, str] = ("commit_level", "press_level"),
    difference: str | None = "commit_minus_press",
    labels: tuple[str, str] = (style.LOCK_LABELS["decision"], style.LOCK_LABELS["enter"]),
    p_col: str = "p_holm",
) -> None:
    """Participant values at two levels, their means and tests, and the paired comparison.

    ``levels`` and ``difference`` are rows of ``tests``, whose column ``mean`` holds the means;
    without ``difference`` no comparison is drawn.
    """
    marks = tests[p_col].map(style.significance_marker)
    plot_paired_points(
        *(values[level] for level in levels),
        labels,
        summaries=tests.loc[list(levels), [mean, "ci95_low", "ci95_high"]].to_numpy(),
        marks=tuple(marks[list(levels)]),
        comparison=None if difference is None else marks[difference],
        color=style.PARTICIPANT_COLOR,
        summary_color=style.INK,
        ylabel=ylabel,
        ax=ax,
    )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))


def plot_forest(
    ax: Axes,
    table: pd.DataFrame,
    labels: Sequence[str],
    value: str,
    *,
    p_col: str = "q_fdr",
    low_col: str = "ci95_low",
    high_col: str = "ci95_high",
    colors: Sequence[str] | None = None,
    ref_lines: Sequence[tuple[float, str, str]] = ((0.0, style.INK_MUTED, "--"),),
) -> None:
    """Means with their Student-t 95% CIs, one row each; filled markers where ``p_col`` < 0.05."""
    for x_val, col, ls in ref_lines:
        ax.axvline(x_val, color=col, ls=ls, lw=0.7)
    y = np.arange(len(table))
    row_colors = np.array([style.INK] * len(table) if colors is None else list(colors))
    passed = table[p_col].lt(const.FDR_ALPHA).to_numpy()
    for color, filled in dict.fromkeys(zip(row_colors.tolist(), passed.tolist(), strict=True)):
        rows = (row_colors == color) & (passed == filled)
        plot_error_points(
            table.loc[rows, value],
            y[rows],
            xerr=ci_errors(table.loc[rows], value, low=low_col, high=high_col),
            markersize=3.7,
            markerfacecolor=color if filled else style.SURFACE,
            color=color,
            capsize=0,
            ax=ax,
        )
    ax.set(yticks=y, yticklabels=labels, ylim=(len(table) - 0.5, -0.5))


# Bands and regions with their own maps and curves, regions from the back of the cortex to the front.
CURVE_BANDS = ("alpha", "beta")
CURVE_ROIS = ("visual", "inferior_parietal", "M1_S1")


def band_region_figure(
    measure: str,
    maps: Mapping[str, pd.DataFrame],
    forests: Sequence[tuple[str, str, pd.DataFrame]],
    value: str,
    surfaces: surface.CorticalSurfaces,
    sources: Sequence[str],
) -> tuple[Figure, np.ndarray]:
    """Lay out one measure of ``CURVE_BANDS`` by region, with one row of maps and curves per band.

    (a) ``value`` of the parcel pairs of ``maps`` that pass, on the left hemisphere; (b) empty axes
    for the curves of ``CURVE_ROIS``, returned for the caller; (c) one forest of the planned regions
    per (band, title, rows) of ``forests``.
    """
    fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 130 / 25.4), layout="none")
    passed = [
        maps[band].loc[maps[band]["q_fdr"].lt(const.FDR_ALPHA)].set_index("pair")[value]
        for band in CURVE_BANDS
    ]
    colors, scale = surface.color_parcels(passed, sources)
    views = []
    for band, rgb, bottom in zip(CURVE_BANDS, colors, (0.755, 0.535), strict=True):
        views.append([fig.add_axes((left, bottom, 0.145, 0.18)) for left in (0.015, 0.16)])
        for ax, medial in zip(views[-1], (False, True), strict=True):
            surface.side_view(ax, surfaces, rgb, "lh", medial=medial)
        fig.text(0.005, bottom + 0.09, style.BAND_SYMBOLS[band], va="center")
    cax = fig.add_axes((0.085, 0.515, 0.145, 0.012))
    fig.colorbar(scale, cax=cax, orientation="horizontal", label=f"{measure} (dB)")
    grid = fig.subplots(
        len(CURVE_BANDS),
        len(CURVE_ROIS),
        sharex=True,
        sharey=True,
        gridspec_kw={
            "left": 0.4, "right": 0.985, "bottom": 0.515, "top": 0.955,
            "wspace": 0.48, "hspace": 0.16,
        },
    )  # fmt: skip
    for row, band in zip(grid, CURVE_BANDS, strict=True):
        for ax, roi in zip(row, CURVE_ROIS, strict=True):
            ax.set_ylabel(f"{style.ROI_LABELS[roi]}\n{style.BAND_SYMBOLS[band]} {measure} (dB)")
    lower = fig.subplots(
        1,
        len(forests),
        sharex=True,
        sharey=True,
        gridspec_kw={
            "left": 0.14, "right": 0.985, "bottom": 0.095, "top": 0.385, "wspace": 0.12,
        },
    )  # fmt: skip
    rois = list(const.PLANNED_ROI_STEMS)
    for ax, (band, title, rows) in zip(lower, forests, strict=True):
        plot_forest(ax, rows.reindex(rois), [style.ROI_LABELS[roi] for roi in rois], value)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.set_title(title, loc="center")
        ax.set_xlabel(f"{style.BAND_SYMBOLS[band]} {measure} (dB)")
    style.letter(views[0][0], "a", grid[0, 0])
    style.letter(grid[0, 0], "b")
    style.letter(lower[0], "c")
    return fig, grid


__all__ = [
    "CURVE_BANDS",
    "CURVE_ROIS",
    "band_region_figure",
    "ci_errors",
    "cluster_map_rows",
    "component_label",
    "component_name",
    "cluster_bar_key",
    "draw_cluster_bars",
    "filter_rows",
    "load_rows",
    "plot_condition_curves",
    "plot_forest",
    "plot_matched_bin_lines",
    "plot_mean_curve",
    "plot_paired_levels",
    "replicated_pairs",
    "speed_legend_entries",
]
