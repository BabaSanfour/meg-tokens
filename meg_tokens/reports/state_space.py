"""Shared public plotting helpers for state-space figures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from coco_pipe.dim_reduction import cluster_passes
from matplotlib.axes import Axes
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd

from meg_tokens.behavior.math.inference import within_participant_ci95
from meg_tokens.core import constants as const
from meg_tokens.io import load_table
from meg_tokens.reports import style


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
    passed = maps.loc[cluster_passes(maps, p_col="cluster_p", q_col="cluster_q_fdr")]
    return [
        (label, filter_rows(passed, **eq).set_index(name_col)[value])
        for label, eq in groups.items()
    ]


def component_label(naming_df: pd.DataFrame, band: str, comp: int) -> tuple[str, float]:
    """Return formatted title (e.g. ``'β PC1 "urgency"'``) and display sign."""
    sub = filter_rows(naming_df, band=band, component=comp)
    labels = [
        f'"{lbl}"'
        for lbl in filter_rows(sub, gate_status="primary")["assigned_quoted_label"]
        .dropna()
        .astype(str)
        if lbl
    ]
    title = " ".join([f"{style.BAND_SYMBOLS.get(band, band)} PC{comp}", " / ".join(labels)])
    sign = float(sub["display_sign"].iloc[0]) if not sub.empty else 1.0
    return title.strip(), sign


def replicated_pairs(naming_df: pd.DataFrame) -> list[tuple[str, int]]:
    """Return band-ordered ``(band, component)`` pairs with ``replicated=True``."""
    sub = filter_rows(naming_df, replicated=True).drop_duplicates(["band", "component"])
    order = {b: i for i, b in enumerate(const.BAND_NAMES)}
    return sorted(
        [(str(r.band), int(r.component)) for r in sub.itertuples(index=False)],
        key=lambda item: (order.get(item[0], 99), item[1]),
    )


def plot_mean_ci(
    ax: Axes, x: np.ndarray, mean: np.ndarray, low: np.ndarray, high: np.ndarray, **line: Any
) -> None:
    """Group mean line with its 95% CI band; ``line`` holds the line's colour, style and label."""
    ax.plot(x, mean, **line)
    ax.fill_between(x, low, high, color=line["color"], alpha=style.CI_BAND_ALPHA, lw=0)


def plot_condition_curves(
    ax: Axes, times: np.ndarray, curves: Sequence[tuple[np.ndarray, dict]]
) -> None:
    """Mean curves with within-participant 95% CI bands (Cousineau-Morey) across ``curves``."""
    stack = np.stack([vals for vals, _ in curves], axis=1)
    half = within_participant_ci95(stack)
    with np.errstate(all="ignore"):
        means = np.nanmean(stack, axis=0)
    for mean, hw, (_, kw) in zip(means, half, curves, strict=True):
        plot_mean_ci(ax, times, mean, mean - hw, mean + hw, **kw)


def draw_cluster_bars(ax: Axes, clusters_df: pd.DataFrame, colors: dict[str, str]) -> None:
    """Draw horizontal significance bars along the axes bottom for FDR-passing clusters."""
    if clusters_df.empty:
        return
    sig = clusters_df.loc[cluster_passes(clusters_df)]
    ymin, ymax = ax.get_ylim()
    span = ymax - ymin if ymax > ymin else 1.0
    for row_i, (contrast, col) in enumerate(colors.items()):
        y_bar = ymin + (0.04 + 0.035 * row_i) * span
        for row in sig.loc[sig["contrast"] == contrast].itertuples(index=False):
            ax.plot([row.t_start_s, row.t_end_s], [y_bar, y_bar], color=col, lw=1.8)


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
        ax.errorbar(
            (bin_dt[speed] if by_speed else bin_dt).to_numpy() + offset,
            stack[:, sp_i].mean(axis=0),
            yerr=half[sp_i],
            color=style.SPEED_COLORS[speed],
            marker="o",
            ms=3.5,
            lw=1.2,
            elinewidth=0.85,
            capsize=0,
        )
    ax.set(xlabel="Decision time (s)")
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    return stack


def plot_mean_ci_point(ax: Axes, x: float, mean: float, low: float, high: float, p: float) -> None:
    """Group mean with its 95% CI and significance marker above it."""
    ax.errorbar(
        [x],
        [mean],
        yerr=[[mean - low], [high - mean]],
        color="black",
        marker="o",
        ms=3.5,
        elinewidth=0.9,
        capsize=0,
    )
    ax.annotate(
        style.significance_marker(p),
        (x, high),
        xytext=(0, 2),
        textcoords="offset points",
        ha="center",
        va="bottom",
    )


def speed_legend_entries() -> list[tuple[dict[str, Any], str]]:
    """Legend sample-label pairs for Fast and Slow speeds."""
    return [({"color": style.SPEED_COLORS[sp], "lw": 1.2}, sp) for sp in const.TASK_CONDITIONS]


def plot_paired_slopes(ax: Axes, slopes: pd.DataFrame, tests: pd.DataFrame) -> None:
    """Participant slopes at commitment and press with their paired comparison."""
    levels = ["commit_level", "press_level"]
    wide = slopes.reindex(columns=levels).to_numpy(dtype=float)
    ax.plot([0, 1], wide.T, color=style.INK_GREY, lw=0.4, alpha=0.6, marker="o", ms=2.2, mew=0)
    for x, level in zip((-0.3, 1.3), levels, strict=True):
        row = tests.loc[level]
        plot_mean_ci_point(
            ax, x, row["mean_beta_log_dt"], row["ci95_low"], row["ci95_high"], row["p_holm"]
        )
    y_lo, y_hi = ax.get_ylim()
    span = y_hi - y_lo
    top = y_hi + 0.08 * span
    ax.plot([0, 0, 1, 1], [top - 0.03 * span, top, top, top - 0.03 * span], color="black", lw=0.6)
    ax.text(
        0.5,
        top,
        style.significance_marker(tests.loc["commit_minus_press", "p_holm"]),
        ha="center",
        va="bottom",
    )
    ax.set(
        ylim=(y_lo, top + 0.15 * span),
        xlim=(-0.6, 1.6),
        xticks=[0, 1],
        xticklabels=[style.LOCK_LABELS["decision"], style.LOCK_LABELS["enter"]],
        ylabel="Slope on log\ndecision time (a.u.)",
    )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))


def plot_period_curves(
    ax: Axes,
    table: pd.DataFrame,
    periods: Sequence[str],
    *,
    x_col: str = "lag_s",
    y_col: str = "mean_beta",
    lw: float = 1.0,
    show_legend: bool = False,
) -> None:
    """Plot group-mean period curves with 95% CI bands and zero reference lines."""
    for period in periods:
        rows = filter_rows(table, period=period).sort_values(x_col)
        if rows.empty:
            continue
        plot_mean_ci(
            ax,
            rows[x_col].to_numpy(dtype=float),
            rows[y_col].to_numpy(dtype=float),
            rows["ci95_low"].to_numpy(dtype=float),
            rows["ci95_high"].to_numpy(dtype=float),
            color=style.TOKEN_PERIOD_COLORS[period],
            lw=lw,
            label=style.TOKEN_PERIOD_LABELS[period] if show_legend else None,
        )
    ax.axhline(0.0, color=style.INK_GREY, ls=":", lw=0.6)
    ax.axvline(0.0, color=style.INK_GREY, ls="--", lw=0.7)


def plot_forest(
    ax: Axes,
    table: pd.DataFrame,
    labels: Sequence[str],
    value: str,
    *,
    low_col: str = "ci95_low",
    high_col: str = "ci95_high",
    colors: Sequence[str] | None = None,
    ref_lines: Sequence[tuple[float, str, str]] = ((0.0, style.INK_MUTED, "--"),),
) -> None:
    """Means with their Student-t 95% CIs, one row each; filled markers where q < 0.05."""
    for x_val, col, ls in ref_lines:
        ax.axvline(x_val, color=col, ls=ls, lw=0.75)
    if table.empty:
        return
    y = np.arange(len(table))
    row_colors = [style.INK] * len(table) if colors is None else list(colors)
    ax.hlines(y, table[low_col], table[high_col], color=row_colors, lw=1.0)
    filled = table["q_fdr"].lt(const.FDR_ALPHA).fillna(False).to_numpy(dtype=bool)
    faces = [c if ok else style.SURFACE for c, ok in zip(row_colors, filled, strict=True)]
    ax.scatter(table[value], y, facecolor=faces, edgecolor=row_colors, s=14, zorder=3)
    ax.set(yticks=y, yticklabels=labels, ylim=(len(table) - 0.5, -0.5))


__all__ = [
    "cluster_map_rows",
    "component_label",
    "draw_cluster_bars",
    "filter_rows",
    "load_rows",
    "plot_condition_curves",
    "plot_forest",
    "plot_matched_bin_lines",
    "plot_mean_ci",
    "plot_mean_ci_point",
    "plot_paired_slopes",
    "plot_period_curves",
    "replicated_pairs",
    "speed_legend_entries",
]
