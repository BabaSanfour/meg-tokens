"""State-space figures, drawn from the saved analysis tables and component projections.

Draws the replicated components (replication, agreement across analyses, anatomy), their cortical
maps, time courses to estimated commitment, decision-time fifths, and the component named
"urgency" by speed and its checks, followed by separation scaling, 3D trajectories, toward-chosen
scores, evidence-signal fits and hemisphere lateralization. Each figure is saved as PDF and PNG.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

from coco_pipe.dim_reduction import smooth_trajectory, window_mask
from coco_pipe.viz.base import panel_letter, plot_heatmap, plot_line
import matplotlib
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from meg_tokens.core import ProjectConfig, StateSpaceAnalysisConfig, constants as const
from meg_tokens.io import (
    StateSpaceAnalysisLayout as Layout,
    StateSpaceLayout as Steps,
    index_by_name,
    load_table,
    read_pca_band,
    read_pca_replication,
    read_trial_table,
    require_file,
)
from meg_tokens.reports import state_space as ss_plot, style, surface


def _commit_to_press_s(steps: Steps) -> float:
    """Mean over participants of the motor baseline (estimated commitment to press), in s."""
    summary = load_table(require_file(steps.trial_summary(), purpose="Step 1 trial summary"))
    per_subject = [
        read_trial_table(steps, sub, "decision")["motor_baseline_ms"].mean()
        for sub in ss_plot.filter_rows(summary, lock="decision")["subject"].astype(str)
    ]
    return float(np.mean(per_subject)) / 1000.0


def _component_grid(
    naming_df: pd.DataFrame,
    out_dir: Path,
    stem: str,
    draw: Any,
    key: Sequence[Any],
    *,
    event: str,
    xticks: Sequence[float],
    press_s: float | None = None,
) -> tuple[Path, Path]:
    """One small plot per replicated component, 5 per row, dotted line at time 0 (``event``).

    press_s, when given, shades commitment to press (time 0 at estimated commitment).
    """
    pairs = ss_plot.replicated_pairs(naming_df)
    n_cols = 5
    n_rows = max(-(-len(pairs) // n_cols), 1)
    with style.apply_paper_panel_style():
        fig, axes = plt.subplots(
            n_rows, n_cols, sharex=True, figsize=(style.WIDTH_DOUBLE_IN, 1.2 * n_rows + 0.6)
        )
        axes = np.atleast_2d(axes)
        for ax in axes.ravel()[len(pairs) :]:
            ax.set_axis_off()
        for ax, (band, comp) in zip(axes.ravel(), pairs):
            if press_s is not None:
                ax.axvspan(0.0, press_s, color=style.INK_MUTED, alpha=0.15, lw=0, zorder=0)
            ax.axvline(0.0, color=style.INK_MUTED, ls=":", lw=0.7)
            title, sign = ss_plot.component_label(naming_df, band, comp)
            draw(ax, band, comp, sign)
            ax.set_title(title, loc="left")
            ax.set_xticks(xticks)
            # Whole-number y ticks in steps of 1, 2, 5 or 10, three to five per panel.
            ax.yaxis.set_major_locator(
                MaxNLocator(nbins=5, steps=(1, 2, 5, 10), integer=True, min_n_ticks=3)
            )
        fig.supxlabel(f"Time from {event} (s)")
        fig.supylabel("Score (a.u.)")
        handles = list(key)
        if press_s is not None:
            handles.append(
                Patch(color=style.INK_MUTED, alpha=0.15, lw=0, label="Commitment to press")
            )
        fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False)
        return style.save_panel(fig, out_dir, stem)


def _draw_replication(sub: Any, layout: Layout, steps_root: str | Path) -> np.ndarray:
    """Split-half replication (200 splits) per band (columns) for each 2 × 2 method (rows)."""
    cells, bands = const.FULL_STATE_SPACE_CELLS, const.BAND_NAMES
    gates = (const.SPLIT_HALF_MEDIAN_MIN, const.SPLIT_HALF_Q05_MIN)
    axes = sub.subplots(len(cells), len(bands), squeeze=False)
    sub.supylabel("Split-half |cos|")
    for row_i, cell in enumerate(cells):
        steps = layout.steps_layout(cell, base_steps_root=steps_root)
        cell_sum = load_table(steps.pca_summary())
        for col_i, band in enumerate(bands):
            b_df = ss_plot.filter_rows(cell_sum, band=band).sort_values("component")
            arr = read_pca_replication(steps, band)
            ax = axes[row_i, col_i]
            for g_val in gates:
                ax.axhline(g_val, color=style.INK, ls="--", lw=0.6)
            for pos, row in enumerate(b_df.itertuples(index=False), 1):
                x_j = pos + np.linspace(-0.14, 0.14, arr.shape[0])
                ax.scatter(x_j, arr[:, pos - 1], s=3, color=style.INK_MUTED, alpha=0.35, lw=0)
                ax.scatter(
                    [pos],
                    [row.split_half_median_abs_cos],
                    s=22,
                    color=style.INK if row.split_half_pass else style.SURFACE,
                    edgecolor=style.INK,
                    zorder=4,
                )
            pr = float(b_df["participation_ratio"].iloc[0])
            ax.text(
                0.03,
                0.04,
                f"Effective dim. {pr:.1f}",
                ha="left",
                va="bottom",
                transform=ax.transAxes,
            )
            if row_i == 0:
                ax.annotate(
                    style.BAND_SYMBOLS.get(band, band),
                    (0.5, 1.0),
                    xycoords="axes fraction",
                    xytext=(0.0, 14.0),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                )
            ax.set(
                ylim=(0.0, 1.05),
                yticks=(0.0, 0.5, 1.0),
                xticks=range(1, len(b_df) + 1),
                xticklabels=[f"PC{int(c)}" for c in b_df["component"]],
                title=style.STATE_SPACE_CELL_LABELS[cell] if col_i == 0 else "",
            )
            ax.label_outer()
    return axes


def _draw_agreement(
    ax: Axes, layout: Layout, pairs: Sequence[tuple[str, int]], cells: Sequence[str]
) -> None:
    """|cos| of each main-cell component (rows) with its match in every other cell (columns)."""
    tables = {
        cell: ss_plot.load_rows(layout.table("components", "replication_summary.tsv", cell))
        for cell in const.ROBUSTNESS_CELLS
        if cell in cells
    }
    # Cells whose analysis has not run yet have no table.
    matches = {
        style.STATE_SPACE_CELL_LABELS[cell]: table.set_index(["band", "component"])[
            "matched_abs_cos"
        ].reindex(pairs)
        for cell, table in tables.items()
        if not table.empty
    }
    if not matches:
        ax.set_axis_off()
        return
    plot_heatmap(
        pd.DataFrame(matches),
        y_labels=[ss_plot.component_name(*pair) for pair in pairs],
        cmap="Blues",
        vmin=0.5,
        vmax=1.0,
        colorbar_label="Loading |cos| with DSS × sLORETA",
        ax=ax,
    )
    # White line between the other 2 × 2 methods and the two checks of the main analysis.
    n_checks = sum(
        style.STATE_SPACE_CELL_LABELS[c] in matches for c in const.GROUP_STATE_SPACE_CELLS
    )
    ax.axvline(len(matches) - n_checks - 0.5, color=style.SURFACE, lw=3)


def _draw_anatomy(ax: Axes, layout: Layout, pairs: Sequence[tuple[str, int]]) -> None:
    """Weight per region of each Glasser section, relative to the cortex average."""
    n_parcels = pd.Series({name: len(rois) for name, rois in const.GLASSER_SECTIONS.items()})
    # Rows: components, in the same order as the agreement matrix; columns: sections.
    shares = (
        load_table(layout.table("components", "anatomical_loadings.tsv"))
        .pivot(index=["band", "component"], columns="region_group", values="weight_sq_share")
        .reindex(index=pairs, columns=n_parcels.index)
    )
    # Doubling scale from the cortex average (1, white) up; values below 1 stay white.
    ratio = (shares / (n_parcels / n_parcels.sum())).clip(lower=1.0)
    plot_heatmap(
        ratio,
        x_labels=[style.GLASSER_SECTION_LABELS[name] for name in n_parcels.index],
        y_labels=[ss_plot.component_name(*pair) for pair in pairs],
        cmap="Blues",
        norm=LogNorm(vmin=1.0, vmax=ratio.to_numpy().max()),
        colorbar_label="Squared loading (× cortex average)",
        ax=ax,
    )
    ax.tick_params(axis="y", labelleft=False)
    cbar = ax.images[0].colorbar
    cbar.set_ticks([1, 2, 4, 8], labels=["1", "2", "4", "8"])
    cbar.minorticks_off()
    # Five section groups, in the order of const.GLASSER_SECTIONS: (name, number of sections).
    groups = (
        ("Visual", 5),
        ("Sensorimotor,\npremotor", 3),
        ("Opercular,\nauditory,\ninsular", 4),
        ("Temporal,\nparietal, post.\ncingulate", 6),
        ("Prefrontal", 4),
    )
    ends = np.cumsum([n for _, n in groups])
    for end in ends[:-1]:
        ax.axvline(end - 0.5, color=style.INK, lw=0.6, ls=":")
    # Group names go below the section names: offset by the height of the tick labels.
    dpi = ax.figure.dpi
    below_pt = ax.xaxis.get_tightbbox(ax.figure.canvas.get_renderer()).height * 72 / dpi + 4
    for (name, n), end in zip(groups, ends, strict=True):
        ax.annotate(
            name,
            xy=(end - (n + 1) / 2, 0),
            xycoords=ax.get_xaxis_transform(),
            xytext=(0, -below_pt),
            textcoords="offset points",
            ha="center",
            va="top",
        )


def components_figure(
    layout: Layout,
    steps_root: str | Path,
    naming_df: pd.DataFrame,
    out_dir: Path,
    cells: Sequence[str],
) -> tuple[Path, Path]:
    """Supplementary figure: (a) replication, (b) agreement across analyses, (c) anatomy."""
    pairs = ss_plot.replicated_pairs(naming_df)
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(style.WIDTH_DOUBLE_IN, 7.6))
        fig.get_layout_engine().set(w_pad=0.08, h_pad=0.1)
        top, bottom = fig.subfigures(2, 1, height_ratios=(1.0, 0.9))
        axes_a = _draw_replication(top, layout, steps_root)
        # b and c share their rows: one row per replicated component, in the same order.
        ax_b, ax_c = bottom.subplots(1, 2, sharey=True, width_ratios=(1.0, 3.0))
        _draw_agreement(ax_b, layout, pairs, cells)
        _draw_anatomy(ax_c, layout, pairs)
        panel_letter(axes_a[0, 0], "a", offset=(0, 0), at_figure_edge=True)
        panel_letter(ax_b, "b", offset=(0, 0), at_figure_edge=True)
        panel_letter(ax_c, "c", offset=(-12, 0))
        return style.save_panel(fig, out_dir, "components")


def loading_maps_figure(
    layout: Layout,
    naming_df: pd.DataFrame,
    out_dir: Path,
    surfaces: surface.CorticalSurfaces,
    sources: Sequence[str],
    *,
    cell: str = const.DEFAULT_STATE_SPACE_CELL,
) -> list[Path]:
    """Supplementary figure: top-10% loading maps of the replicated components, two columns."""
    parcel_df = load_table(layout.table("components", "parcel_loadings.tsv", cell))
    pairs = ss_plot.replicated_pairs(naming_df)
    if not pairs or parcel_df.empty:
        return []
    weights = parcel_df.set_index(["band", "component", "source"])["weight"].sort_index()
    # Left column one row longer than the right; the colour bar takes the right's free row.
    n_rows, n_views = len(pairs) // 2 + 1, len(style.CORTICAL_VIEWS)
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(style.WIDTH_DOUBLE_IN, 0.55 * n_rows + 0.3))
        # One grid, so every brain has the same size; the middle column holds the right labels.
        grid = fig.subplots(
            n_rows, 2 * n_views + 1, width_ratios=(1,) * n_views + (0.6,) + (1,) * n_views
        )
        for ax in grid.ravel():
            ax.set_axis_off()
        columns = ((grid[:, :n_views], pairs[:n_rows]), (grid[:, n_views + 1 :], pairs[n_rows:]))
        for axes, chunk in columns:
            for ax, (hemi, medial) in zip(axes[0], style.CORTICAL_VIEWS, strict=True):
                side = "Left" if hemi == "lh" else "Right"
                ax.set_title(
                    f"{side} {'medial' if medial else 'lateral'}",
                    fontweight="bold",
                )
            for r_i, (band, comp) in enumerate(chunk):
                _, sign = ss_plot.component_label(naming_df, band, comp)
                vals = sign * weights.loc[band, comp].reindex(sources)
                surface.render_loading_views(axes[r_i], surfaces, vals, top_fraction=0.10)
                label = axes[r_i, 0].text(
                    -0.05,
                    0.5,
                    ss_plot.component_name(band, comp),
                    ha="right",
                    va="center",
                    transform=axes[r_i, 0].transAxes,
                )
                # Right-column labels sit in the middle grid column, outside the layout.
                label.set_in_layout(axes is columns[0][0])
        # Colour bar across the two middle views of the right column's first free row.
        free = columns[1][0][len(columns[1][1]), 1]
        cax = free.inset_axes((0.0, 0.45, 2.0, 0.15))
        cax.set_in_layout(False)
        sm = plt.cm.ScalarMappable(norm=Normalize(-1.0, 1.0), cmap=style.LOADING_CMAP)
        cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", label="Scaled loading")
        cbar.set_ticks((-1.0, 0.0, 1.0))
        return list(style.save_panel(fig, out_dir, "loading_maps"))


def _display_scores(scores: np.ndarray, times: np.ndarray, band: str) -> np.ndarray:
    """Scores to plot: gamma and high-gamma smoothed; clusters were tested without smoothing."""
    if band not in ("gamma", "highgamma"):
        return scores
    return smooth_trajectory(scores, const.SMOOTH_SIGMAS_MS[0] / 1000.0, time=times)


def _read_bands(steps: Steps, naming_df: pd.DataFrame, lock: str) -> dict[str, dict[str, Any]]:
    """Projections of one lock for each band with a replicated component."""
    bands = dict.fromkeys(band for band, _ in ss_plot.replicated_pairs(naming_df))
    return {b: read_pca_band(steps, b, locks=(lock,), load_basis=False) for b in bands}


def _draw_timecourse_panel(
    ax: Axes,
    band: str,
    comp: int,
    sign: float,
    *,
    pca_by_band: dict[str, dict[str, Any]],
    conditions: Sequence[tuple[str, str, str]],
    clusters: pd.DataFrame,
    bar_colors: dict[str, str],
) -> None:
    pca = pca_by_band[band]
    grp = pca["projections"]["decision"]
    f_idx, times = index_by_name(pca["fit_groups"]), grp["times"]
    sc = sign * _display_scores(grp["fit_scores"], times, band)[..., comp - 1]
    curves = [
        (
            sc[:, f_idx[f"{key}-{side}"]],
            {"color": style.SPEED_COLORS[label], "linestyle": style.SIDE_LINESTYLES[side]},
        )
        for key, label, side in conditions
    ]
    ss_plot.plot_condition_curves(ax, times, curves)
    ss_plot.draw_cluster_bars(
        ax, ss_plot.filter_rows(clusters, band=band, component=comp), bar_colors
    )


def timecourses_figure(
    layout: Layout, steps: Steps, naming_df: pd.DataFrame, out_dir: Path, press_s: float
) -> tuple[Path, Path]:
    """Condition time courses, time 0 at estimated commitment, with cluster bars."""
    clusters = load_table(layout.table("timecourses", "lock-decision_clusters.tsv"))
    bar_colors = {"fast_minus_slow": style.INK_MUTED, "right_minus_left": style.INK}
    conditions = [
        (key, const.CONDITION_BY_KEY[key], side)
        for key in const.TASK_CONDITION_KEYS
        for side in const.SIDE_LABELS
    ]
    draw = partial(
        _draw_timecourse_panel,
        pca_by_band=_read_bands(steps, naming_df, "decision"),
        conditions=conditions,
        clusters=clusters,
        bar_colors=bar_colors,
    )
    key = [
        Line2D(
            [],
            [],
            color=style.SPEED_COLORS[label],
            ls=style.SIDE_LINESTYLES[side],
            label=f"{label} {side}",
        )
        for _, label, side in conditions
    ] + [
        ss_plot.cluster_bar_key(bar_colors[contrast], label)
        for contrast, label in (
            ("fast_minus_slow", "Fast − Slow"),
            ("right_minus_left", "Right − Left"),
        )
    ]
    return _component_grid(
        naming_df,
        out_dir,
        "timecourses",
        draw,
        key,
        event="commitment",
        xticks=(-1.0, 0.0, 1.0, 2.0),
        press_s=press_s,
    )


def _fifth_means(values: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """Mean of the Fast and Slow blocks, fastest to slowest fifth on the second axis."""
    idx = index_by_name(names)
    fast, slow = (
        values[:, [idx[f"{key}-q{k}"] for k in range(1, const.QUINTILE_COUNT + 1)]]
        for key in const.TASK_CONDITION_KEYS
    )
    return 0.5 * (fast + slow)


def _draw_fifths_panel(
    ax: Axes,
    band: str,
    comp: int,
    sign: float,
    *,
    pca_by_band: dict[str, dict[str, Any]],
    lock: str,
    window: tuple[float, float],
    colors: np.ndarray,
    clusters: pd.DataFrame,
    bar_colors: dict[str, str],
) -> None:
    grp = pca_by_band[band]["projections"][lock]
    times = grp["times"]
    keep = window_mask(times, window, tol=const.WINDOW_TOL_S)
    scores = _fifth_means(
        _display_scores(grp["quintile_scores"], times, band), grp["quintile_names"]
    )
    curves = sign * np.nanmean(scores[:, :, keep, comp - 1], axis=0)
    for curve, color in zip(curves, colors, strict=True):
        plot_line(times[keep], curve, color=color, linewidth=None, ax=ax)
    if lock == "go":
        ax.axvline(const.FIRST_TOKEN_S, color=style.INK_MUTED, lw=0.5)
    ss_plot.draw_cluster_bars(
        ax, ss_plot.filter_rows(clusters, band=band, component=comp), bar_colors
    )
    ax.set_xlim(window)


def fifths_figure(
    layout: Layout, steps: Steps, naming_df: pd.DataFrame, out_dir: Path, lock: str
) -> tuple[Path, Path]:
    """Mean scores per fifth of decision time, time 0 at the go cue or at the press."""
    clusters = load_table(layout.table("timecourses", f"lock-{lock}_clusters.tsv"))
    contrast = "q5_minus_q1_pooled"
    bar_color = style.CONTRAST_COLORS[contrast]
    stem, event, window, xticks = {
        "go": ("fifths_go", "go cue", const.WINDOWS["go"], (-0.5, 0.0, 0.5, 1.0)),
        # Clusters are tested over the whole press window; the plot ends 0.5 s after the press.
        "enter": (
            "fifths_press",
            "press",
            (const.WINDOWS["enter"][0], 0.5),
            (-1.0, -0.5, 0.0, 0.5),
        ),
    }[lock]
    colors = matplotlib.colormaps["Greys"](np.linspace(0.3, 0.8, const.QUINTILE_COUNT))
    pca_by_band = _read_bands(steps, naming_df, lock)
    # Decision time per fifth is the same in every band file.
    grp = next(iter(pca_by_band.values()))["projections"][lock]
    dt_s = np.nanmean(_fifth_means(grp["quintile_dt_ms"], grp["quintile_names"]), axis=0) / 1000
    draw = partial(
        _draw_fifths_panel,
        pca_by_band=pca_by_band,
        lock=lock,
        window=window,
        colors=colors,
        clusters=clusters,
        bar_colors={contrast: bar_color},
    )
    key = [
        Line2D([], [], color=color, label=f"Fifth {k}: {dt:.2f} s")
        for k, (color, dt) in enumerate(zip(colors, dt_s, strict=True), 1)
    ]
    key.append(ss_plot.cluster_bar_key(bar_color, f"Fifth {const.QUINTILE_COUNT} − Fifth 1"))
    return _component_grid(naming_df, out_dir, stem, draw, key, event=event, xticks=xticks)


def urgency_fast_slow_figure(layout: Layout, out_dir: Path) -> list[Path]:
    """The component named "urgency" before estimated commitment and before the press.

    One figure per component named "urgency" in the main analysis; none when nothing is named.
    Fast and Slow per matched decision-time bin over the 0.5 s before (a) estimated commitment
    and (b) the press; each participant's (c) Fast - Slow and (d) slope on log decision time at
    both moments, with their one-sample tests and the paired test.
    """
    if not (path := layout.table("timecourses", "shared_quintile_fast_vs_slow.tsv")).is_file():
        return []
    fast_slow = load_table(path)
    bins_df = ss_plot.filter_rows(
        load_table(layout.table("timecourses", "shared_quintile_fast_vs_slow_bins.tsv")),
        window=const.LEVEL_WINDOW,
    )
    reg, slopes_df = (
        ss_plot.filter_rows(load_table(layout.table("timecourses", name)), speed_scope="all")
        for name in ("commit_level_vs_dt.tsv", "commit_level_vs_dt_slopes.tsv")
    )
    written: list[Path] = []
    named = fast_slow[["band", "component"]].drop_duplicates()
    for band, comp in named.itertuples(index=False, name=None):
        sub = ss_plot.filter_rows(bins_df, band=band, component=comp)
        scores = sub.pivot(index=["subject", "lock"], columns=["speed", "bin"], values="mean_score")
        means = scores.dropna().T.groupby("speed").mean().T
        diffs = (means[const.FAST_CONDITION] - means[const.SLOW_CONDITION]).unstack("lock")
        diffs = diffs.rename(columns={"decision": "commit_level", "enter": "press_level"})
        slopes = ss_plot.filter_rows(slopes_df, band=band, component=comp).pivot(
            index="subject", columns="outcome", values="beta_log_dt"
        )
        name = ss_plot.component_name(band, comp)
        with style.paper_style():
            fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 55 / 25.4))
            ax_a = fig.add_axes((0.065, 0.27, 0.22, 0.66))
            ax_b = fig.add_axes((0.345, 0.27, 0.22, 0.66), sharey=ax_a)
            ax_c = fig.add_axes((0.625, 0.27, 0.15, 0.66))
            ax_d = fig.add_axes((0.845, 0.27, 0.15, 0.66))
            for ax, lock, moment in ((ax_a, "decision", "commitment"), (ax_b, "enter", "press")):
                ss_plot.plot_matched_bin_lines(ax, ss_plot.filter_rows(sub, lock=lock))
                ax.set_ylabel(f"{name} {moment} (a.u.)")
            for ax, values, table, mean, ylabel in (
                (ax_c, diffs, fast_slow, "mean_diff", f"{name} Fast − Slow (a.u.)"),
                (
                    ax_d,
                    slopes,
                    reg,
                    "mean_beta_log_dt",
                    f"{name} slope on log\ndecision time (a.u.)",
                ),
            ):
                tests = ss_plot.filter_rows(table, band=band, component=comp).set_index("outcome")
                ax.axhline(0.0, color=style.ZERO_LINE_COLOR, lw=0.6)
                ss_plot.plot_commit_vs_press(ax, values, tests, mean=mean, ylabel=ylabel)
            for ax, text in zip((ax_a, ax_b, ax_c, ax_d), "abcd"):
                style.letter(ax, text)
            style.legend_row(fig, [("", ss_plot.speed_legend_entries())], y=0.04, x=0.065)
            style.harmonize_text(fig)
        stem = "urgency_fast_slow" + (f"_{band}_pc{comp}" if len(named) > 1 else "")
        written.extend(style.save_panel(fig, out_dir, stem))
    return written


def urgency_checks_figure(layout: Layout, out_dir: Path, cells: Sequence[str]) -> list[Path]:
    """Checks of the Fast - Slow and decision-time effects on the component named "urgency".

    (a) Rise from before the go cue to estimated commitment, Fast and Slow per matched
    decision-time bin; (b) Fast - Slow and (c) slope on log decision time before commitment, one
    row per analysis. Other cells show the component whose loadings match the main one.
    """
    if not (path := layout.table("timecourses", "shared_quintile_fast_vs_slow.tsv")).is_file():
        return []
    named = load_table(path)[["band", "component"]].drop_duplicates()
    rise = ss_plot.filter_rows(
        load_table(layout.table("timecourses", "shared_quintile_fast_vs_slow_bins.tsv")),
        window=f"{const.LEVEL_WINDOW}_minus_pre_go",
    )
    groups = [
        {
            key: label
            for key, label in group.items()
            if key[0] in cells
            and layout.table("timecourses", path.name, key[0], shift_s=key[1]).is_file()
        }
        for group in style.URGENCY_CHECK_GROUPS
    ]
    checks = {key: label for group in groups for key, label in group.items()}
    # A line above the first row of every group but the first.
    borders = np.unique(np.cumsum([len(group) for group in groups]))[:-1] - 0.5
    written: list[Path] = []
    for band, comp in named.itertuples(index=False, name=None):
        name = ss_plot.component_name(band, comp)
        with style.paper_style():
            fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 70 / 25.4))
            ax_a = fig.add_axes((0.065, 0.24, 0.20, 0.70))
            ax_b = fig.add_axes((0.55, 0.24, 0.19, 0.70))
            ax_c = fig.add_axes((0.805, 0.24, 0.19, 0.70))
            ss_plot.plot_matched_bin_lines(
                ax_a, ss_plot.filter_rows(rise, band=band, component=comp)
            )
            ax_a.set_ylabel(f"{name} commitment − pre-go (a.u.)")
            for ax, table, value, scope, xlabel in (
                (
                    ax_b,
                    "shared_quintile_fast_vs_slow.tsv",
                    "mean_diff",
                    {},
                    f"{name} Fast − Slow (a.u.)",
                ),
                (
                    ax_c,
                    "commit_level_vs_dt.tsv",
                    "mean_beta_log_dt",
                    {"speed_scope": "all"},
                    f"{name} slope on log\ndecision time (a.u.)",
                ),
            ):
                rows = pd.concat(
                    ss_plot.filter_rows(
                        load_table(layout.table("timecourses", table, cell, shift_s=shift)),
                        band=band,
                        outcome="commit_level",
                        **scope,
                    )
                    for cell, shift in checks
                )
                ss_plot.plot_forest(ax, rows, list(checks.values()), value, p_col="p_holm")
                ax.set_xlabel(xlabel)
            for border in borders:
                y = fig.transFigure.inverted().transform(ax_b.transData.transform((0.0, border)))[1]
                fig.add_artist(Line2D([0.325, 0.995], [y, y], color=style.INK_MUTED, lw=0.5))
            ax_c.tick_params(labelleft=False)
            for ax, text in zip((ax_a, ax_b, ax_c), "abc"):
                style.letter(ax, text)
            style.legend_row(fig, [("", ss_plot.speed_legend_entries())], y=0.04, x=0.065)
            style.harmonize_text(fig)
        stem = "urgency_checks" + (f"_{band}_pc{comp}" if len(named) > 1 else "")
        written.extend(style.save_panel(fig, out_dir, stem))
    return written


def render_figures(
    analysis_root: str | Path,
    steps_root: str | Path,
    *,
    subjects_dir: str | Path,
    cells: Sequence[str] | None = None,
    smooth_s: float = const.CLASS_PATH_SMOOTH_S,
    exclude_components: Sequence[tuple[str, int]] = (),
) -> list[Path]:
    """Draw every figure of the requested cells and return the files written."""
    import state_space_dynamics as dyn
    import state_space_regional as reg

    layout, base = Layout(analysis_root), const.DEFAULT_STATE_SPACE_CELL
    pool = (
        tuple(cells)
        if cells is not None
        else tuple(
            c
            for c in const.STATE_SPACE_CELLS
            if c == base or layout.table("components", "naming_criteria.tsv", c).is_file()
        )
    )
    written: list[Path] = []
    parcels = load_table(layout.table("components", "parcel_loadings.tsv", pool[0]))
    sources = parcels["source"].drop_duplicates().tolist()
    surfaces = surface.load_fsaverage_surfaces(subjects_dir, sources)
    if base in pool:
        naming = load_table(layout.table("components", "naming_criteria.tsv"))
        steps = layout.steps_layout(base, base_steps_root=steps_root)
        out = layout.cell_dir(base) / "figures"
        press_s = _commit_to_press_s(steps)
        comp_idx = pd.MultiIndex.from_frame(naming[["band", "component"]])
        shown = naming.loc[~comp_idx.isin(exclude_components)]
        named_choice = not ss_plot.filter_rows(
            naming, candidate_label="choice", gate_status="primary"
        ).empty
        written += components_figure(layout, steps_root, naming, out, pool)
        written += loading_maps_figure(layout, shown, out, surfaces, sources)
        written += timecourses_figure(layout, steps, shown, out, press_s)
        for lock in const.QUINTILE_LOCKS:
            written += fifths_figure(layout, steps, naming, out, lock)
        written += urgency_fast_slow_figure(layout, out)
        written += urgency_checks_figure(layout, out, pool)
        written += dyn.secondary_passers_figure(naming, out)
        written += dyn.visual_check_figure(layout, steps, naming, out, surfaces, parcels)
        written += dyn.separation_figure(layout, steps, naming, out, press_s)
        written += dyn.class_paths_figure(layout, out, base, smooth_s=smooth_s)
        if named_choice:
            written += dyn.choice_by_dt_figure(layout, naming, out)
        written += dyn.evidence_slopes_figure(layout, naming, out)
        written += dyn.evidence_comparison_figure(layout, naming, out)
        written += dyn.evidence_lag_figure(layout, naming, out)
        written += dyn.roi_lateralization_figure(layout, naming, out, press_s, motor=True)
        written += dyn.roi_lateralization_figure(layout, naming, out, press_s, motor=False)
        written += dyn.half_peak_latency_figure(layout, out)
        written += dyn.chosen_hand_lateralization_maps_figure(layout, out, surfaces, sources)
        written += dyn.motor_beta_by_dt_figure(layout, out)
        written += dyn.commit_power_vs_dt_maps_figure(layout, out, surfaces, sources)
        written += reg.render_regional_figures(layout, steps, naming, out, surfaces, sources)
    for cell in (c for c in pool if c != base):
        out = layout.cell_dir(cell) / "figures"
        if cell in const.FULL_STATE_SPACE_CELLS:
            naming = load_table(layout.table("components", "naming_criteria.tsv", cell))
            written += loading_maps_figure(layout, naming, out, surfaces, sources, cell=cell)
            written += dyn.class_paths_figure(layout, out, cell, smooth_s=smooth_s)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description="Draw the state-space figures.")
    p.add_argument("--config", required=True, help="State-space analysis TOML file.")
    p.add_argument("--cell", dest="cells", nargs="+", choices=const.STATE_SPACE_CELLS)
    args = p.parse_args(argv)
    cfg = StateSpaceAnalysisConfig.from_toml(args.config)
    ss = cfg.state_space
    written = render_figures(
        cfg.resolved_analysis_root,
        ss.output_root,
        subjects_dir=ProjectConfig(ss.bids_root.parent).subjects_dir,
        cells=args.cells,
    )
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
