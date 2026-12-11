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

from coco_pipe.dim_reduction import window_mask
import matplotlib
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation, blended_transform_factory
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

FAST_SLOW_TABLE = "shared_quintile_fast_vs_slow.tsv"
FAST_SLOW_BINS_TABLE = "shared_quintile_fast_vs_slow_bins.tsv"
COMMIT_DT_TABLE = "commit_level_vs_dt.tsv"
COMMIT_DT_SLOPES_TABLE = "commit_level_vs_dt_slopes.tsv"
RISE_WINDOW = f"{const.LEVEL_WINDOW}_minus_pre_go"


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
    xticks: Sequence[float],
    press_s: float | None = None,
) -> tuple[Path, Path]:
    """One small plot per replicated component, 5 per row, dotted line at time 0.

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
        fig.supxlabel("Time (s)", fontsize=plt.rcParams["axes.labelsize"])
        fig.supylabel("Score (a.u.)", fontsize=plt.rcParams["axes.labelsize"])
        handles = list(key)
        if press_s is not None:
            handles.append(
                Patch(color=style.INK_MUTED, alpha=0.15, lw=0, label="Commitment to press")
            )
        fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False)
        return style.save_panel(fig, out_dir, stem)


def _letter(fig: Any, ax: Axes, text: str, x: float | None = None) -> None:
    """7 pt bold lowercase panel letter, level with the axes top.

    x=None puts the letter at the (sub)figure's left edge; a number is a fraction of the axes
    width (negative: left of the axes).
    """
    x_transform = fig.transSubfigure if x is None else ax.transAxes
    transform = blended_transform_factory(x_transform, ax.transAxes)
    ann = fig.text(0.0 if x is None else x, 1.0, text, transform=transform)
    ann.set(fontsize=7, fontweight="bold", va="bottom", ha="left", in_layout=False)


def _row_colorbar(sub: Any, ax: Axes, im: Any, label: str) -> Any:
    """Colour bar 0.08 in wide, 0.06 in right of ax, as tall as ax (same size for b and c)."""
    fig = sub.figure
    # x in inches from the axes' right edge, y in axes fractions.
    x_inches = fig.dpi_scale_trans + ScaledTranslation(1, 0, ax.transAxes)
    cax = ax.inset_axes(
        (0.06, 0.0, 0.08, 1.0), transform=blended_transform_factory(x_inches, ax.transAxes)
    )
    return sub.colorbar(im, cax=cax, label=label)


def _draw_replication(sub: Any, layout: Layout, steps_root: str | Path) -> np.ndarray:
    """Split-half replication (200 splits) per band (columns) for each 2 × 2 method (rows)."""
    cells, bands = const.FULL_STATE_SPACE_CELLS, const.BAND_NAMES
    gates = (const.SPLIT_HALF_MEDIAN_MIN, const.SPLIT_HALF_Q05_MIN)
    axes = sub.subplots(len(cells), len(bands), squeeze=False)
    sub.supylabel("Split-half |cos|", fontsize=plt.rcParams["axes.labelsize"])
    for row_i, cell in enumerate(cells):
        steps = layout.steps_layout(cell, base_steps_root=steps_root)
        cell_sum = load_table(steps.pca_summary())
        for col_i, band in enumerate(bands):
            b_df = ss_plot.filter_rows(cell_sum, band=band).sort_values("component")
            arr = read_pca_replication(steps, band)
            ax = axes[row_i, col_i]
            for g_val in gates:
                ax.axhline(g_val, color=style.INK_MUTED, ls="--", lw=0.6)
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
                f"PR {pr:.1f}",
                ha="left",
                va="bottom",
                color=style.INK_SECONDARY,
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
                    fontsize=plt.rcParams["axes.titlesize"],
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


def _agreement_matrix(
    layout: Layout, pairs: Sequence[tuple[str, int]], cells: Sequence[str]
) -> tuple[list[str], np.ndarray]:
    """|cos| of each main-cell component (rows) with its match in every other cell (columns)."""
    cell_frames = {
        c: df
        for c in cells
        if c != const.DEFAULT_STATE_SPACE_CELL
        and (p := layout.table("components", "replication_summary.tsv", c)).is_file()
        and not (df := load_table(p)).empty
    }
    # The other 2 × 2 methods first, then the two checks (stable sort keeps the run order).
    others = sorted(cell_frames, key=lambda c: c not in const.FULL_STATE_SPACE_CELLS)
    mat = np.full((max(len(pairs), 1), max(len(others), 1)), np.nan, dtype=float)
    for c_i, cell in enumerate(others):
        for r_i, (band, comp) in enumerate(pairs):
            match = ss_plot.filter_rows(cell_frames[cell], band=band, component=comp)
            if not match.empty:
                mat[r_i, c_i] = float(match["matched_abs_cos"].iloc[0])
    return others, mat


def _draw_agreement(
    sub: Any,
    ax: Axes,
    naming_df: pd.DataFrame,
    pairs: Sequence[tuple[str, int]],
    others: Sequence[str],
    mat: np.ndarray,
) -> None:
    """Agreement of the main analysis's components (rows) with each other analysis."""
    im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0.5, vmax=1.0)
    for r_i, c_i in np.argwhere(np.isfinite(mat)):
        # On "Blues", white text reads better than black above |cos| 0.85.
        ax.text(
            c_i,
            r_i,
            f"{mat[r_i, c_i]:.2f}",
            ha="center",
            va="center",
            color=style.SURFACE if mat[r_i, c_i] > 0.85 else style.INK,
        )
    n_full = sum(c in const.FULL_STATE_SPACE_CELLS for c in others)
    if 0 < n_full < len(others):
        ax.axvline(n_full - 0.5, color=style.SURFACE, lw=3)
    ax.set(
        yticks=range(len(pairs)),
        yticklabels=[ss_plot.component_label(naming_df, b, c)[0] for b, c in pairs],
        xticks=range(len(others)),
        title="Loading |cos| with the main analysis",
    )
    ax.set_xticklabels(
        [style.STATE_SPACE_CELL_LABELS[c] for c in others],
        rotation=30,
        ha="right",
        rotation_mode="anchor",
    )
    _row_colorbar(sub, ax, im, "|cos|")


def _draw_anatomy(sub: Any, ax: Axes, layout: Layout, pairs: Sequence[tuple[str, int]]) -> None:
    """Weight per region of each Glasser section, relative to the cortex average."""
    anat_df = load_table(layout.table("components", "anatomical_loadings.tsv"))
    sections = list(const.GLASSER_SECTIONS)
    n_parcels = np.array([len(const.GLASSER_SECTIONS[sec]) for sec in sections], dtype=float)
    # Rows: components, in the same order as the agreement matrix; columns: sections.
    mat = np.zeros((max(len(pairs), 1), len(sections)), dtype=float)
    for r_i, (band, comp) in enumerate(pairs):
        sub_df = ss_plot.filter_rows(anat_df, band=band, component=comp)
        shares = dict(zip(sub_df["region_group"], sub_df["weight_sq_share"], strict=False))
        mat[r_i] = [float(shares.get(sec, 0.0)) for sec in sections]
    mat /= n_parcels / n_parcels.sum()
    # Five section groups, in the order of const.GLASSER_SECTIONS: (name, number of sections).
    groups = (
        ("Visual", 5),
        ("Sensorimotor,\npremotor", 3),
        ("Opercular,\nauditory,\ninsular", 4),
        ("Temporal,\nparietal, post.\ncingulate", 6),
        ("Prefrontal", 4),
    )
    ends = np.cumsum([n for _, n in groups])
    # Doubling scale from the cortex average (1, white) up; values below 1 stay white.
    norm = LogNorm(vmin=1.0, vmax=max(float(mat.max()), 2.0))
    im = ax.imshow(mat, aspect="auto", cmap="Blues", norm=norm)
    for end in ends[:-1]:
        ax.axvline(end - 0.5, color=style.INK_SECONDARY, lw=0.6, ls=":")
    ax.set(xticks=range(len(sections)), title="Weight per region vs cortex average")
    ax.set_xticklabels(
        [style.GLASSER_SECTION_LABELS[sec] for sec in sections],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    ax.tick_params(axis="y", labelleft=False)
    # Group names go below the section names: offset by the height of the tick labels.
    renderer = sub.figure.canvas.get_renderer()
    below_pt = ax.xaxis.get_tightbbox(renderer).height * 72 / sub.figure.dpi + 4
    for (name, n), end in zip(groups, ends, strict=True):
        ax.annotate(
            name,
            xy=(end - (n + 1) / 2, 0),
            xycoords=ax.get_xaxis_transform(),
            xytext=(0, -below_pt),
            textcoords="offset points",
            ha="center",
            va="top",
            color=style.INK_SECONDARY,
        )
    cbar = _row_colorbar(sub, ax, im, "× cortex average")
    ticks = [t for t in (1, 2, 4, 8, 16) if t <= norm.vmax]
    cbar.set_ticks(ticks, labels=[str(t) for t in ticks])
    cbar.minorticks_off()


def components_figure(
    layout: Layout,
    steps_root: str | Path,
    naming_df: pd.DataFrame,
    out_dir: Path,
    cells: Sequence[str],
) -> tuple[Path, Path]:
    """Supplementary figure: (a) replication, (b) agreement across analyses, (c) anatomy."""
    pairs = ss_plot.replicated_pairs(naming_df)
    others, cos_mat = _agreement_matrix(layout, pairs, cells)
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(style.WIDTH_DOUBLE_IN, 7.6))
        fig.get_layout_engine().set(w_pad=0.08, h_pad=0.1)
        top, bottom = fig.subfigures(2, 1, height_ratios=(1.0, 0.9))
        axes_a = _draw_replication(top, layout, steps_root)
        # b and c share their rows: one row per replicated component, in the same order.
        ax_b, ax_c = bottom.subplots(1, 2, sharey=True, width_ratios=(1.0, 3.0))
        _draw_agreement(bottom, ax_b, naming_df, pairs, others, cos_mat)
        _draw_anatomy(bottom, ax_c, layout, pairs)
        _letter(fig, axes_a[0, 0], "a")
        _letter(bottom, ax_b, "b")
        _letter(bottom, ax_c, "c", x=-0.04)
        return style.save_panel(fig, out_dir, "components")


def loading_maps_figure(
    layout: Layout,
    naming_df: pd.DataFrame,
    out_dir: Path,
    *,
    cell: str = const.DEFAULT_STATE_SPACE_CELL,
    surfaces: surface.CorticalSurfaces | None = None,
    subjects_dir: str | Path | None = None,
) -> list[Path]:
    """Supplementary figure: top-10% loading maps of the replicated components, two columns."""
    parcel_df = load_table(layout.table("components", "parcel_loadings.tsv", cell))
    pairs = ss_plot.replicated_pairs(naming_df)
    if not pairs or parcel_df.empty:
        return []
    sources = parcel_df["source"].astype(str).drop_duplicates().tolist()
    if surfaces is None:
        if subjects_dir is None or not Path(subjects_dir).is_dir():
            raise FileNotFoundError(
                f"The cortical maps need the fsaverage subjects directory: {subjects_dir}"
            )
        surfaces = surface.load_fsaverage_surfaces(subjects_dir, sources)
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
                    color=style.INK,
                    fontweight="bold",
                )
            for r_i, (band, comp) in enumerate(chunk):
                sub_df = ss_plot.filter_rows(parcel_df, band=band, component=comp)
                title, sign = ss_plot.component_label(naming_df, band, comp)
                w_map = dict(
                    zip(sub_df["source"].astype(str), sign * sub_df["weight"], strict=False)
                )
                vals = np.array([float(w_map.get(s, np.nan)) for s in sources], dtype=float)
                surface.render_loading_views(axes[r_i], surfaces, vals, top_fraction=0.10)
                label = axes[r_i, 0].text(
                    -0.05,
                    0.5,
                    title,
                    ha="right",
                    va="center",
                    fontsize=plt.rcParams["ytick.labelsize"],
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
    sc = sign * grp["fit_scores"][:, :, :, comp - 1]
    curves = [
        (
            sc[:, f_idx[f"{key}-{side}"]],
            {"color": style.SPEED_COLORS[label], "ls": style.SIDE_LINESTYLES[side]},
        )
        for key, label, side in conditions
    ]
    ss_plot.plot_condition_curves(ax, times, curves)
    sub = ss_plot.filter_rows(clusters, band=band, component=comp)
    if not sub.empty:
        ss_plot.draw_cluster_bars(ax, sub.loc[sub["contrast"].isin(bar_colors)], bar_colors)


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
    pca_by_band = {
        band: read_pca_band(steps, band, locks=("decision",), load_basis=False)
        for band in dict.fromkeys(b for b, _ in ss_plot.replicated_pairs(naming_df))
    }
    draw = partial(
        _draw_timecourse_panel,
        pca_by_band=pca_by_band,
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
        Line2D(
            [],
            [],
            color=bar_colors["fast_minus_slow"],
            lw=3.5,
            solid_capstyle="butt",
            label="Fast − Slow",
        ),
        Line2D(
            [],
            [],
            color=bar_colors["right_minus_left"],
            lw=3.5,
            solid_capstyle="butt",
            label="Right − Left",
        ),
    ]
    return _component_grid(
        naming_df,
        out_dir,
        "timecourses",
        draw,
        key,
        xticks=(-1.0, 0.0, 1.0, 2.0),
        press_s=press_s,
    )


def _draw_fifths_panel(
    ax: Axes,
    band: str,
    comp: int,
    sign: float,
    *,
    pca_by_band: dict[str, dict[str, Any]],
    lock: str,
    window: tuple[float, float],
    fifths: Sequence[int],
    colors: Any,
    clusters: pd.DataFrame,
    bar_colors: dict[str, str],
) -> None:
    grp = pca_by_band[band]["projections"][lock]
    q_idx, times = index_by_name(grp["quintile_names"]), grp["times"]
    sc = sign * grp["quintile_scores"][:, :, :, comp - 1]
    keep = window_mask(times, window, tol=const.WINDOW_TOL_S)
    for k, color in zip(fifths, colors, strict=True):
        pooled = 0.5 * (sc[:, q_idx[f"fast-q{k}"], keep] + sc[:, q_idx[f"slow-q{k}"], keep])
        ax.plot(times[keep], np.nanmean(pooled, axis=0), color=color)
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
    bar_colors = {"q5_minus_q1_pooled": style.INK}
    stem, window, xticks = {
        "go": ("fifths_go", const.WINDOWS["go"], (-0.5, 0.0, 0.5, 1.0)),
        # Clusters are tested over the whole press window; the plot ends 0.5 s after the press.
        "enter": ("fifths_press", (const.WINDOWS["enter"][0], 0.5), (-1.0, -0.5, 0.0, 0.5)),
    }[lock]
    fifths = tuple(range(1, const.QUINTILE_COUNT + 1))
    colors = matplotlib.colormaps["Blues"](np.linspace(0.35, 1.0, const.QUINTILE_COUNT))
    # Decision time per fifth is the same in every band file.
    needed_bands = list(
        dict.fromkeys([const.BAND_NAMES[0], *(b for b, _ in ss_plot.replicated_pairs(naming_df))])
    )
    pca_by_band = {
        band: read_pca_band(steps, band, locks=(lock,), load_basis=False) for band in needed_bands
    }
    first_grp = pca_by_band[const.BAND_NAMES[0]]["projections"][lock]
    q_idx, dt_ms = index_by_name(first_grp["quintile_names"]), first_grp["quintile_dt_ms"]
    dt_s = [
        np.nanmean(0.5 * (dt_ms[:, q_idx[f"fast-q{k}"]] + dt_ms[:, q_idx[f"slow-q{k}"]])) / 1000
        for k in fifths
    ]
    draw = partial(
        _draw_fifths_panel,
        pca_by_band=pca_by_band,
        lock=lock,
        window=window,
        fifths=fifths,
        colors=colors,
        clusters=clusters,
        bar_colors=bar_colors,
    )
    key = [
        Line2D([], [], color=color, label=f"Fifth {k}: {dt:.2f} s")
        for k, color, dt in zip(fifths, colors, dt_s, strict=True)
    ] + [
        Line2D(
            [],
            [],
            color=bar_colors["q5_minus_q1_pooled"],
            lw=3.5,
            solid_capstyle="butt",
            label="Slowest − fastest fifth",
        )
    ]
    return _component_grid(naming_df, out_dir, stem, draw, key, xticks=xticks)


def urgency_fast_slow_figure(layout: Layout, out_dir: Path, *, cell: str) -> list[Path]:
    """The component named "urgency" before estimated commitment and before the press.

    One figure per component named "urgency" in the cell; none when nothing is named.
    (a) Fast and Slow per matched decision-time bin over the 0.5 s before estimated
    commitment; (b) each participant's Fast - Slow and its test; (c) as (a) over the 0.5 s
    before the press; (d) each participant's slope on log decision time at commitment and at
    the press, their one-sample tests and the paired test.
    """
    if not (path := layout.table("timecourses", FAST_SLOW_TABLE, cell)).is_file():
        return []
    test = load_table(path)
    bins_df = ss_plot.filter_rows(
        load_table(layout.table("timecourses", FAST_SLOW_BINS_TABLE, cell)),
        window=const.LEVEL_WINDOW,
    )
    reg = ss_plot.filter_rows(
        load_table(layout.table("timecourses", COMMIT_DT_TABLE, cell)), speed_scope="all"
    )
    slopes_df = ss_plot.filter_rows(
        load_table(layout.table("timecourses", COMMIT_DT_SLOPES_TABLE, cell)), speed_scope="all"
    )
    written: list[Path] = []
    for row in test.itertuples(index=False):
        band, comp = str(row.band), int(row.component)
        sub = ss_plot.filter_rows(bins_df, band=band, component=comp)
        tests = ss_plot.filter_rows(reg, band=band, component=comp).set_index("outcome")
        wide = ss_plot.filter_rows(slopes_df, band=band, component=comp).pivot(
            index="subject", columns="outcome", values="beta_log_dt"
        )
        sym = style.BAND_SYMBOLS.get(band, band)
        with style.paper_style():
            fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 55 / 25.4))
            ax_a = fig.add_axes((0.065, 0.27, 0.24, 0.66))
            ax_b = fig.add_axes((0.36, 0.27, 0.05, 0.66))
            ax_c = fig.add_axes((0.475, 0.27, 0.24, 0.66))
            ax_d = fig.add_axes((0.80, 0.27, 0.18, 0.66))
            stack = ss_plot.plot_matched_bin_lines(ax_a, ss_plot.filter_rows(sub, lock="decision"))
            ss_plot.plot_matched_bin_lines(ax_c, ss_plot.filter_rows(sub, lock="enter"))
            y_lim = (
                min(ax_a.get_ylim()[0], ax_c.get_ylim()[0]),
                max(ax_a.get_ylim()[1], ax_c.get_ylim()[1]),
            )
            for ax in (ax_a, ax_c):
                ax.set(ylim=y_lim, ylabel=f"{sym} PC{comp} score (a.u.)")
            diffs = stack[:, 0].mean(axis=1) - stack[:, 1].mean(axis=1)
            x_jit = np.random.default_rng(0).uniform(-0.25, 0.25, diffs.size)
            ax_b.axhline(0.0, color=style.ZERO_LINE_COLOR, lw=0.6)
            ax_b.scatter(x_jit, diffs, s=5, color=style.INK_GREY, alpha=0.7, lw=0)
            ss_plot.plot_mean_ci_point(
                ax_b, 0.62, row.mean_diff, row.ci95_low, row.ci95_high, row.p_holm
            )
            ax_b.set(xlim=(-0.4, 0.9), xticks=[], ylabel="Fast − Slow (a.u.)")
            ax_b.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax_b.spines["bottom"].set_visible(False)
            ax_d.axhline(0.0, color=style.ZERO_LINE_COLOR, lw=0.6)
            ss_plot.plot_paired_slopes(ax_d, wide, tests)
            for ax, name in zip((ax_a, ax_b, ax_c, ax_d), "abcd"):
                style.letter(ax, name)
            style.legend_row(fig, [("Speed", ss_plot.speed_legend_entries())], y=0.04, x=0.065)
            style.harmonize_text(fig)
        stem = "urgency_fast_slow" + (f"_{band}_pc{comp}" if len(test) > 1 else "")
        written.extend(style.save_panel(fig, out_dir, stem))
    return written


def _urgency_check_groups(
    tables: dict[tuple[str, float], pd.DataFrame], base: str, band: str, comp: int
) -> list[tuple[str, pd.DataFrame]]:
    groups: list[tuple[str, pd.DataFrame]] = []
    for (c, sh), df_c in tables.items():
        pairs = df_c[["band", "component"]].drop_duplicates().itertuples(index=False)
        for b_c, k_c in [(band, comp)] if c == base else pairs:
            rows_c = ss_plot.filter_rows(df_c, band=b_c, component=k_c).set_index("outcome")
            tag = f"{style.STATE_SPACE_CELL_LABELS[c]} {style.BAND_SYMBOLS.get(b_c, b_c)}"
            tag = f"{tag} PC{k_c}" + (f"\ncommitment {sh:g} s later" if sh else "")
            groups.append((tag, rows_c))
    return groups


def urgency_checks_figure(layout: Layout, out_dir: Path, cells: Sequence[str]) -> list[Path]:
    """The component named "urgency": rise to estimated commitment, slopes in other analyses."""
    base = const.DEFAULT_STATE_SPACE_CELL
    if not (path := layout.table("timecourses", COMMIT_DT_TABLE, base)).is_file():
        return []
    named = ss_plot.filter_rows(load_table(path), outcome="commit_level", speed_scope="all")
    rise = ss_plot.filter_rows(
        load_table(layout.table("timecourses", FAST_SLOW_BINS_TABLE, base)), window=RISE_WINDOW
    )
    sources = [
        (base, 0.0),
        (base, const.COMMITMENT_SHIFT_S),
        *((c, 0.0) for c in cells if c in const.FAST_SLOW_CELLS and c != base),
    ]
    tables = {
        (c, sh): ss_plot.filter_rows(load_table(path), speed_scope="all")
        for c, sh in sources
        if (path := layout.table("timecourses", COMMIT_DT_TABLE, c, shift_s=sh)).is_file()
    }
    measures = (
        ("commit_level", style.LOCK_LABELS["decision"], style.INK),
        ("press_level", style.LOCK_LABELS["enter"], style.INK_GREY),
        ("commit_minus_press", "Commitment − press", style.SURFACE),
    )
    written: list[Path] = []
    for row in named.itertuples(index=False):
        band, comp = str(row.band), int(row.component)
        sym = style.BAND_SYMBOLS.get(band, band)
        groups = _urgency_check_groups(tables, base, band, comp)
        with style.paper_style():
            fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 70 / 25.4))
            ax_a = fig.add_axes((0.07, 0.25, 0.30, 0.68))
            ax_b = fig.add_axes((0.66, 0.25, 0.32, 0.68))
            ss_plot.plot_matched_bin_lines(
                ax_a, ss_plot.filter_rows(rise, band=band, component=comp)
            )
            ax_a.set(ylabel=f"Rise in {sym} PC{comp} score (a.u.)")
            ax_b.axvline(0.0, color=style.INK_MUTED, ls="--", lw=0.6)
            for g_i, (_, rows_c) in enumerate(groups):
                for m_i, (out_name, _, face) in enumerate(measures):
                    y_m, r_m = g_i + 0.22 * (m_i - 1), rows_c.loc[out_name]
                    ax_b.plot([r_m["ci95_low"], r_m["ci95_high"]], [y_m, y_m], color=style.INK)
                    ax_b.plot(
                        [r_m["mean_beta_log_dt"]],
                        [y_m],
                        marker="o",
                        ms=3.5,
                        mfc=face,
                        mec=style.INK,
                        lw=0,
                    )
            ax_b.set(
                yticks=np.arange(len(groups)),
                yticklabels=[tag for tag, _ in groups],
                ylim=(len(groups) - 0.5, -0.5),
                xlabel="Slope on log decision time (a.u.)",
            )
            style.letter(ax_a, "a")
            style.letter(ax_b, "b", top_ax=ax_a)
            slope_key = [
                ({"color": face, "mec": style.INK, "marker": "o", "ms": 3.5, "lw": 0}, label)
                for _, label, face in measures
            ]
            style.legend_row(
                fig,
                [("Speed", ss_plot.speed_legend_entries()), ("Slope", slope_key)],
                y=0.04,
                x=0.07,
            )
            style.harmonize_text(fig)
        stem = "urgency_checks" + (f"_{band}_pc{comp}" if len(named) > 1 else "")
        written.extend(style.save_panel(fig, out_dir, stem))
    return written


def render_figures(
    analysis_root: str | Path,
    steps_root: str | Path,
    *,
    subjects_dir: str | Path | None = None,
    surfaces: surface.CorticalSurfaces | None = None,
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
    if base in pool:
        naming = load_table(layout.table("components", "naming_criteria.tsv"))
        steps = layout.steps_layout(base, base_steps_root=steps_root)
        out = layout.cell_dir(base) / "figures"
        press_s = _commit_to_press_s(steps)
        parcels = load_table(layout.table("components", "parcel_loadings.tsv"))
        sources = parcels["source"].drop_duplicates().tolist()
        base_surfaces = surfaces
        if base_surfaces is None:
            if subjects_dir is None:
                raise FileNotFoundError("The cortical maps need the fsaverage subjects directory")
            base_surfaces = surface.load_fsaverage_surfaces(subjects_dir, sources)
        comp_idx = pd.MultiIndex.from_frame(naming[["band", "component"]])
        shown = naming.loc[~comp_idx.isin(exclude_components)]
        named_choice = not ss_plot.filter_rows(
            naming, candidate_label="choice", gate_status="primary"
        ).empty
        written += components_figure(layout, steps_root, naming, out, pool)
        written += loading_maps_figure(layout, shown, out, surfaces=base_surfaces)
        written += timecourses_figure(layout, steps, shown, out, press_s)
        for lock in const.QUINTILE_LOCKS:
            written += fifths_figure(layout, steps, naming, out, lock)
        written += urgency_fast_slow_figure(layout, out, cell=base)
        written += urgency_checks_figure(layout, out, pool)
        written += dyn.secondary_passers_figure(naming, out)
        written += dyn.visual_check_figure(layout, steps, naming, out, base_surfaces, parcels)
        written += dyn.separation_figure(layout, steps, naming, out, press_s)
        written += dyn.class_paths_figure(layout, out, base, smooth_s=smooth_s)
        if named_choice:
            written += dyn.toward_chosen_errors_figure(layout, naming, out, press_s)
            written += dyn.choice_by_dt_figure(layout, naming, out)
        written += dyn.evidence_slopes_figure(layout, naming, out)
        written += dyn.evidence_comparison_figure(layout, naming, out, base_surfaces, sources)
        written += dyn.evidence_lag_figure(layout, naming, out)
        written += dyn.roi_lateralization_figure(layout, naming, out, press_s, motor=True)
        written += dyn.roi_lateralization_figure(layout, naming, out, press_s, motor=False)
        written += dyn.half_peak_latency_figure(layout, out)
        written += dyn.chosen_hand_lateralization_maps_figure(layout, out, base_surfaces, sources)
        written += dyn.motor_beta_by_dt_figure(layout, out)
        written += dyn.commit_power_vs_dt_maps_figure(layout, out, base_surfaces, sources)
        written += reg.render_regional_figures(layout, steps, naming, out, base_surfaces, sources)
    for cell in (c for c in pool if c != base):
        out = layout.cell_dir(cell) / "figures"
        if cell in const.FULL_STATE_SPACE_CELLS:
            naming = load_table(layout.table("components", "naming_criteria.tsv", cell))
            written += loading_maps_figure(
                layout, naming, out, cell=cell, surfaces=surfaces, subjects_dir=subjects_dir
            )
            written += dyn.class_paths_figure(layout, out, cell, smooth_s=smooth_s)
        if cell in const.FAST_SLOW_CELLS:
            written += urgency_fast_slow_figure(layout, out, cell=cell)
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
