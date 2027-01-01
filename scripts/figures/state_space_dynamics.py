"""State-space figures for separation, trajectories, evidence-signal fits and lateralization."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from coco_pipe.viz.base import plot_references
from coco_pipe.viz.dim_reduction import plot_trajectory
from coco_pipe.viz.surface import CorticalSurfaces, color_regions, plot_cortical_view
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np

from meg_tokens.core import constants as const
from meg_tokens.io import (
    StateSpaceAnalysisLayout as Layout,
    load_table,
    read_trial_paths,
)
from meg_tokens.reports import state_space as ss_plot, style, surface


PATH_EVENT_MARKERS = {"s": "First token", "o": "Commitment", "D": "Press"}


def _draw_paths(
    ax,
    paths: np.ndarray,
    colors,
    events,
    names: Sequence[str],
    lines=style.SIDE_LINESTYLES,
    **options,
) -> None:
    """Paths (levels x ``lines`` x samples x components) with a marker at the sample of each event."""
    labels = [(level, line) for level in colors for line in lines]
    plot_trajectory(
        paths.reshape(len(labels), *paths.shape[2:]),
        labels=[f"{level}-{line}" for level, line in labels],
        color_map={f"{level}-{line}": colors[level] for level, line in labels},
        linestyle_map={f"{level}-{line}": lines[line] for level, line in labels},
        show_markers=False,
        markers=events,
        markersize=5,
        linewidth=style.PATH_LINE_WIDTH,
        dimensions=paths.shape[-1],
        title=None,
        axis_labels=list(names),
        showlegend=False,
        ax=ax,
        **options,
    )
    _draw_start(ax, *np.zeros((paths.shape[-1], 1)))


def _draw_path_box(fig, position, paths: np.ndarray, colors, events, names, pads, **options):
    """3D panel of ``paths`` with its floor at zero; returns its axes."""
    box = fig.add_axes(position, projection="3d", computed_zorder=False)
    for axis in (box.xaxis, box.yaxis, box.zaxis):
        axis.set_pane_color(style.BOX_WALL_COLOR)
    box.set_proj_type("ortho")
    low, high = 1.03 * paths.min(axis=(0, 1, 2)), 1.03 * paths.max(axis=(0, 1, 2))
    limits = dict(zip(("xlim", "ylim", "zlim"), zip(low, high), strict=True))
    _draw_paths(box, paths, colors, events, names, plane_z=0.0, axes_kws=limits, **options)
    box.grid(False)
    box.tick_params(pad=-2)
    for axis, pad in zip((box.xaxis, box.yaxis, box.zaxis), pads, strict=True):
        axis.labelpad = pad
        axis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
    for artist in box.get_children():
        artist.set_clip_on(False)
    return box


def _draw_start(ax, *point) -> None:
    """Square at the start, behind the paths, so that a path ending near its start stays visible."""
    ax.plot(*point, "s", ms=5, color=style.INK, zorder=1.5, clip_on=False)


def _draw_path_key(
    fig,
    color: str,
    events,
    loc: str,
    levels=(),
    lines=style.SIDE_LINESTYLES,
    measure="side separation",
) -> None:
    """One-row key: ``levels``, ``lines`` and their difference ``measure`` in ``color``, and events."""
    lines = {**lines, measure: style.DIFFERENCE_LINESTYLE}
    handles = [
        *levels,
        *(
            Line2D([], [], color=color, lw=style.PATH_LINE_WIDTH, ls=ls, label=name.capitalize())
            for name, ls in lines.items()
        ),
        *(
            Line2D([], [], ls="", marker=marker, ms=5, color=style.INK, label=label)
            for marker, label in events.items()
        ),
    ]
    fig.legend(
        handles=handles,
        loc=loc,
        ncols=len(handles),
        columnspacing=1.1,
        handletextpad=0.5,
        handlelength=2.3,
    )


def _level_key(colors) -> list[Line2D]:
    """Key entries of the coloured levels."""
    return [
        Line2D([], [], color=color, label=level.capitalize(), lw=style.PATH_LINE_WIDTH)
        for level, color in colors.items()
    ]


def _path_tables(layout: Layout, naming, grouping: str):
    """Curves and clusters of ``grouping``, its components, and their axis names."""
    curves, clusters = (
        ss_plot.filter_rows(
            load_table(layout.table("trajectories", f"trial_path_{name}.tsv")), grouping=grouping
        )
        for name in ("curves", "clusters")
    )
    components = list(curves[["band", "component"]].drop_duplicates().itertuples(index=False))
    names = [f"{ss_plot.component_label(naming, *pc)[0]} (a.u.)" for pc in components]
    return curves, clusters, components, names


def _draw_difference(
    ax, curves, clusters, band: str, component: int, colors, events=None, measure="side separation"
) -> None:
    """Difference ``measure`` of a component against time by level, with the clusters against zero.

    ``events`` maps a marker to the sample where it is drawn.
    """
    terms = {"band": band, "component": component}
    for level, color in colors.items():
        rows = ss_plot.filter_rows(curves, level=level, **terms)
        ss_plot.plot_mean_curve(
            ax,
            rows,
            "time_s",
            "mean_diff",
            color=color,
            linestyle=style.DIFFERENCE_LINESTYLE,
            linewidth=style.PATH_LINE_WIDTH,
            markers=events,
            markersize=5,
        )
    plot_references(ax, None, 0.0, y_style=style.ZERO_LINE)
    ax.margins(y=0.1)  # room for the bars below the intervals
    bars = ss_plot.filter_rows(clusters, **terms).rename(columns={"level": "contrast"})
    ss_plot.draw_cluster_bars(ax, bars, dict(reversed(colors.items())))
    ax.yaxis.set_major_locator(MaxNLocator(8, steps=[1, 2, 5, 10]))
    ax.set_ylabel(f"{ss_plot.component_name(band, component)} {measure} (a.u.)")


def trial_paths_figure(layout: Layout, naming, out: Path, grouping: str, colors):
    """Single trials followed from the first token to the press, by the levels of ``grouping``.

    (a) Paths of the three components; (b) "urgency" and "choice" up to estimated commitment;
    (c) "urgency" and "movement" up to the press; (d, e) Right - Left of the "choice" and
    "movement" components against time, with the clusters against zero.
    """
    if not (path := layout.table("trajectories", "trial_paths.h5")).is_file():
        return []
    stored = read_trial_paths(path)
    curves, clusters, components, names = _path_tables(layout, naming, grouping)
    times, paths = stored["times"], stored["mean"][grouping]
    press, commitment = times.size - 1, const.PATH_SAMPLES_TO_COMMITMENT - 1
    size = (style.NATURE_WIDTH_IN, 6.6)
    with style.meg_style():
        fig = plt.figure(figsize=size, layout="none")
        to_press = {"o": commitment, "D": press}
        box = _draw_path_box(
            fig,
            (0.04, 0.285, 0.6, 0.652),
            paths,
            colors,
            to_press,
            names,
            (-6, -5, -7),
            view=(38, -110),
            box_aspect=(1.6, 1.6, 1.15),
            zoom=1.1,
        )
        # Average path up to estimated commitment, as a straight line from the first token.
        reach = np.array([0.0, box.get_xlim()[1]])
        line = stored["choice_per_urgency"][grouping] * reach
        box.plot(reach, line, 0 * reach, color=style.INK_MUTED, lw=0.7, zorder=1)
        # A number at the front corner would touch the first one of the "urgency" axis.
        box.set_yticks((-6, -4, -2, 0))
        flat = [fig.add_axes((0.76, bottom, 0.21, 0.22)) for bottom in (0.7, 0.379)]
        for ax, axis, events in zip(flat, (1, 2), ({"o": commitment}, to_press), strict=True):
            shown = paths[:, :, : max(events.values()) + 1][..., [0, axis]]
            _draw_paths(ax, shown, colors, events, [names[0], names[axis]])
            plot_references(ax, None, 0.0, y_style=style.ZERO_LINE)
            ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
            ax.yaxis.set_label_coords(-0.2, 0.5)
        lower = [fig.add_axes((left, 0.064, 0.365, 0.197)) for left in (0.075, 0.58)]
        for ax, (band, component) in zip(lower, components[1:], strict=True):
            _draw_difference(ax, curves, clusters, band, component, colors, to_press)
            _draw_start(ax, times[0], 0)
            plot_references(ax, 0.0, style=style.EVENT_LINE)
            ax.set(
                xlim=(times[0] - 0.02, times[-1] + 0.02),
                xticks=times[[0, commitment, press]],
                xticklabels=["First token", "Commitment", "Press"],
                xlabel="Time from first token to press",
            )
            ax.yaxis.set_label_coords(-0.095, 0.5)
        for text, x, y in (
            ("a", 0.01, 0.942), ("b", 0.685, 0.942), ("c", 0.685, 0.617),
            ("d", 0.01, 0.273), ("e", 0.535, 0.273),
        ):  # fmt: skip
            fig.text(x, y, text, fontweight="bold")
        _draw_path_key(fig, style.INK, PATH_EVENT_MARKERS, "upper center", _level_key(colors))
        return style.save_panel(fig, out, f"trajectory_{grouping}")


def after_press_figure(layout: Layout, naming, out: Path):
    """Slow trials after the press, where tokens keep moving at one speed.

    (a) Paths of "urgency" and "movement", pale up to the press; (b, c) Right - Left of the
    "choice" and "movement" components from the press on, with the clusters against zero.
    """
    if not (path := layout.table("trajectories", "trial_paths.h5")).is_file():
        return []
    curves, clusters, components, names = _path_tables(layout, naming, "after_press")
    paths = read_trial_paths(path)["mean"]["after_press"][..., [0, 2]]
    press = const.PATH_SAMPLES_TO_COMMITMENT + const.PATH_SAMPLES_TO_PRESS - 1
    slow = const.SLOW_CONDITION
    colors, pale = {slow: style.SPEED_COLORS[slow]}, {slow: style.PATH_BEFORE_PRESS_COLOR}
    events = {"s": "First token", "D": "Press", "^": f"{const.PATH_AFTER_PRESS_S:g} s after press"}
    with style.meg_style():
        fig, axes = style.figure_grid(1, 3, width=style.NATURE_WIDTH_IN, panel_height_in=2.15)
        ax, *lower = axes[0]
        _draw_paths(ax, paths[:, :, : press + 1], pale, {}, names[::2])
        _draw_paths(ax, paths[:, :, press:], colors, {"D": 0, "^": -1}, names[::2])
        plot_references(ax, None, 0.0, y_style=style.ZERO_LINE)
        for ax, (band, component) in zip(lower, components[1:], strict=True):
            _draw_difference(ax, curves, clusters, band, component, colors)
            ax.set_xlabel("Time from press (s)")
        for ax, text in zip(axes[0], "abc", strict=True):
            ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
            style.letter(ax, text)
        _draw_path_key(fig, colors[slow], events, "outside upper center")
        return style.save_panel(fig, out, "trajectory_after_press")


def feedback_figure(layout: Layout, naming, out: Path):
    """Error and correct trials after feedback, in Fast and Slow.

    (a) Paths of the three components from feedback to 1 s after it; (b-d) error - correct of each
    component around feedback, with the clusters against zero.
    """
    paths, curves, clusters = (
        ss_plot.load_rows(layout.table("feedback", f"pc_error_vs_correct_{name}.tsv"))
        for name in ("paths", "curves", "clusters")
    )
    if paths.empty:
        return []
    components, colors = list(const.FEEDBACK_COMPONENTS), style.SPEED_COLORS
    names = [f"{ss_plot.component_label(naming, *pc)[0]} (a.u.)" for pc in components]
    wide = paths.pivot(
        index=["level", "outcome", "time_s"], columns=["band", "component"], values="mean_score"
    )[components]
    shown = np.stack(
        [[wide.loc[level, outcome] for outcome in style.OUTCOME_LINESTYLES] for level in colors]
    )
    times = paths["time_s"].unique()
    marks = {"^": int(np.abs(times - 0.5).argmin()), "v": times.size - 1}
    measure = "error − correct"
    with style.meg_style():
        fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 5.0), layout="none")
        _draw_path_box(
            fig,
            (0.015, 0.07, 0.56, 0.84),
            shown,
            colors,
            marks,
            names,
            (-4, -4, -6),
            lines=style.OUTCOME_LINESTYLES,
            view=(54, -50),
            box_aspect=(1.5, 1.3, 1.1),
            zoom=1.04,
        )
        grid = {"left": 0.72, "right": 0.985, "bottom": 0.095, "top": 0.915, "hspace": 0.14}
        right = fig.subplots(len(components), 1, sharex=True, gridspec_kw=grid)
        for ax, text, (band, component) in zip(right, "bcd", components, strict=True):
            _draw_difference(ax, curves, clusters, band, component, colors, measure=measure)
            plot_references(ax, 0.0, style=style.EVENT_LINE)
            ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
            ax.yaxis.set_label_coords(-0.14, 0.5)
            fig.text(0.645, ax.get_position().y1, text, fontweight="bold", va="top")
        fig.text(0.01, grid["top"], "a", fontweight="bold", va="top")
        ax.set(
            xlim=const.FEEDBACK_CURVE_WINDOW_S,
            xticks=(-0.5, 0, 0.5, 1),
            xlabel="Time from feedback (s)",
        )
        events = {"s": "Feedback", "^": "0.5 s", "v": "1 s"}
        _draw_path_key(
            fig,
            style.INK,
            events,
            "upper center",
            _level_key(colors),
            style.OUTCOME_LINESTYLES,
            measure,
        )
        return style.save_panel(fig, out, "trajectory_feedback")


def choice_lateralization_figure(
    layout: Layout,
    out: Path,
    surfaces: CorticalSurfaces,
    sources: Sequence[str],
    press_s: float,
):
    """Alpha and beta power opposite minus on the side of the chosen hand.

    (a) Mean over the 0.5 s before estimated commitment in the parcel pairs that pass; (b) curves
    around commitment with their clusters against zero; (c) the same mean in every planned region.
    """
    curves, clusters, level_rois, level_pairs = (
        ss_plot.filter_rows(
            load_table(layout.table("lateralization", f"{table}.tsv")), frame="choice"
        )
        for table in (
            "planned_roi_curves",
            "planned_roi_summary",
            "pre_commitment_rois",
            "pre_commitment_pairs",
        )
    )
    bands, measure = ss_plot.CURVE_BANDS, "contra − ipsi"
    rois = list(const.PLANNED_ROI_STEMS)
    passed = level_pairs.loc[level_pairs["q_fdr"].lt(const.FDR_ALPHA)].set_index("pair")
    with style.meg_style():
        fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 130 / 25.4), layout="none")
        maps = [ss_plot.filter_rows(passed, band=band)["mean_diff_db"] for band in bands]
        colors, scale = color_regions(
            [surface.parcel_values(values, sources) for values in maps], cmap=style.LOADING_CMAP
        )
        views = []
        for band, rgb, bottom in zip(bands, colors, (0.755, 0.535), strict=True):
            views.append([fig.add_axes((left, bottom, 0.145, 0.18)) for left in (0.015, 0.16)])
            for ax, medial in zip(views[-1], (False, True), strict=True):
                plot_cortical_view(surfaces, rgb, "lh", medial=medial, ax=ax)
            fig.text(0.005, bottom + 0.09, style.BAND_SYMBOLS[band], va="center")
        cax = fig.add_axes((0.085, 0.515, 0.145, 0.012))
        fig.colorbar(scale, cax=cax, orientation="horizontal", label=f"{measure} (dB)")
        grid = ss_plot.band_region_axes(
            fig, measure, left=0.4, right=0.985, bottom=0.515, top=0.955
        )
        lower = fig.subplots(
            1,
            len(bands),
            sharex=True,
            sharey=True,
            gridspec_kw={
                "left": 0.14, "right": 0.985, "bottom": 0.095, "top": 0.385, "wspace": 0.12,
            },
        )  # fmt: skip
        for ax, band in zip(lower, bands, strict=True):
            rows = ss_plot.filter_rows(level_rois, band=band).set_index("roi_group").reindex(rois)
            ss_plot.plot_forest(ax, rows, [style.ROI_LABELS[roi] for roi in rois], "mean_diff_db")
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.set_xlabel(f"{style.BAND_SYMBOLS[band]} {measure} (dB)")
        panels = [
            (ax, {"band": band, "roi_group": roi, "lock": "decision"})
            for row, band in zip(grid, bands, strict=True)
            for ax, roi in zip(row, ss_plot.CURVE_ROIS, strict=True)
        ]
        for ax, terms in panels:
            ss_plot.plot_mean_curve(
                ax,
                ss_plot.filter_rows(curves, **terms),
                "time_s",
                "mean_diff_db",
                reference_lines=True,
                color=style.CHOICE_CONTRAST_COLOR,
                linewidth=1.2,
                span_x=(0.0, press_s),
                span_style=style.COMMIT_TO_PRESS_SPAN,
            )
        # The bars sit at the bottom of the shared y axis, final once every curve is drawn.
        for ax, terms in panels:
            rows = ss_plot.filter_rows(clusters, **terms)
            ss_plot.draw_cluster_bars(ax, rows, {"balanced_vs_zero": style.INK})
        for ax in grid[-1]:
            ax.set_xlabel("Time from commitment (s)")
        style.letter(views[0][0], "a", grid[0, 0])
        style.letter(grid[0, 0], "b")
        style.letter(lower[0], "c")
        return style.save_panel(fig, out, "choice_lateralization")


def commit_power_vs_dt_maps_figure(layout: Layout, out: Path, surfaces, sources):
    """Slope of power before estimated commitment on log decision time, one row per band.

    Bands without a passing cluster have no row.
    """
    maps = load_table(layout.table("lateralization", "commit_power_vs_dt_maps.tsv"))
    groups = {
        style.BAND_SYMBOLS[band]: {
            "band": band,
            "lock": "decision",
            "hemisphere_measure": "unflipped",
        }
        for band in const.BAND_NAMES
    }
    rows = ss_plot.cluster_map_rows(maps, "unit_name", "mean_slope", groups)
    rows = {label: values for label, values in rows.items() if not values.empty}
    return surface.save_surface_map(
        out,
        "commit_power_vs_dt_maps",
        rows,
        surfaces,
        sources,
        "Power slope on log\ndecision time (dB)",
    )
