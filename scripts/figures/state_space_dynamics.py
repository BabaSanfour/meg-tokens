"""State-space figures for separation, trajectories, evidence-signal fits and lateralization."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from coco_pipe.dim_reduction import apply_pca_score_baseline
from coco_pipe.viz.base import plot_references
from coco_pipe.viz.dim_reduction import plot_trajectory
from coco_pipe.viz.surface import CorticalSurfaces, color_regions, plot_cortical_view
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from meg_tokens.core import constants as const
from meg_tokens.io import (
    StateSpaceAnalysisLayout as Layout,
    StateSpaceLayout as Steps,
    index_by_name,
    load_table,
    read_class_paths_3d,
    read_pca_band,
    read_trial_paths,
)
from meg_tokens.reports import state_space as ss_plot, style, surface


def separation_figure(
    layout: Layout, steps: Steps, naming: pd.DataFrame, out: Path, press_s: float
):
    table = load_table(layout.table("timecourses", "separation_scaling.tsv"))
    pairs = ss_plot.replicated_pairs(naming)
    if not pairs:
        return []
    titles = [ss_plot.component_label(naming, b, c)[0] for b, c in pairs]
    levels = ["level_band", "level_component"]
    gaps = ["separation_band", "separation_component"]
    wide = table.pivot(index=levels, columns=gaps)
    slopes, qs = (
        wide[col].reindex(index=pairs, columns=pairs).to_numpy() for col in ("mean_slope", "q_fdr")
    )
    primary = ss_plot.filter_rows(naming, gate_status="primary")[
        ["band", "component", "candidate_label"]
    ]
    urg = ss_plot.filter_rows(primary, candidate_label="urgency")
    named = table
    for keys, name in ((levels, "urgency"), (gaps, "choice")):
        keep = ss_plot.filter_rows(primary, candidate_label=name)[["band", "component"]]
        named = named.merge(keep.set_axis(keys, axis=1), on=keys)
    with style.meg_style():
        fig, axes = style.figure_grid(
            1, 1 + (not urg.empty) + (not named.empty), panel_height_in=2.9
        )
        panels = iter(axes[0])
        if not urg.empty:
            row = urg.iloc[0]
            band, comp = str(row["band"]), int(row["component"])
            title, sign = ss_plot.component_label(naming, band, comp)
            grp = read_pca_band(steps, band, locks=("decision",), load_basis=False)["projections"][
                "decision"
            ]
            times, idx = grp["times"], index_by_name(grp["class12_names"])
            scores = sign * grp["class12_scores"][:, :, :, comp - 1]
            ax = next(panels)
            ax.axvspan(0, press_s, lw=0, **style.COMMIT_TO_PRESS_SPAN)
            curves = []
            for cls in const.TRIAL_CLASSES:
                for sd in const.SIDE_LABELS:
                    m = scores[
                        :, [idx[f"{sp}-{cls}-{sd}"] for sp in const.TASK_CONDITION_KEYS]
                    ].mean(1)
                    line_style = {
                        "color": style.TRIAL_CLASS_COLORS[cls],
                        "linestyle": style.SIDE_LINESTYLES[sd],
                        "label": f"{cls.capitalize()} · {sd.capitalize()}",
                    }
                    curves.append((m, line_style))
            ss_plot.plot_condition_curves(ax, times, curves)
            ax.set(title=title, xlabel="Time (s)", ylabel="Score (a.u.)")
            ax.legend(ncols=2)
        ax = next(panels)
        finite = np.abs(slopes[np.isfinite(slopes)])
        lim = (np.percentile(finite, 98) if finite.size else 0.0) or 1.0
        im = ax.imshow(slopes, cmap=style.LOADING_CMAP, vmin=-lim, vmax=lim)
        row_i, col_i = np.nonzero(qs < const.FDR_ALPHA)
        ax.scatter(col_i, row_i, s=4, color=style.INK, lw=0)
        ax.set(xlabel="Separation (Right − Left)", ylabel="Level (mean of Right and Left)")
        ax.set_xticks(range(len(titles)), titles, rotation=90)
        ax.set_yticks(range(len(titles)), titles)
        fig.colorbar(im, ax=ax, label="Slope of separation on level", shrink=0.65, extend="both")
        if not named.empty:
            ax = next(panels)
            pair_labels = [
                f"{ss_plot.component_label(naming, b, c)[0]}"
                f" → {ss_plot.component_label(naming, d, e)[0]}"
                for b, c, d, e in named[[*levels, *gaps]].itertuples(index=False, name=None)
            ]
            ss_plot.plot_forest(ax, named, pair_labels, "mean_slope")
            ax.set_xlabel("Slope (95% CI)")
        return style.save_panel(fig, out, "separation_vs_level")


def class_paths_figure(
    layout: Layout, out: Path, cell: str, *, smooth_s: float = const.CLASS_PATH_SMOOTH_S
) -> list[Path]:
    if not (path := layout.table("trajectories", "class_paths_3d_axes.tsv", cell)).is_file():
        return []
    axes = load_table(path)
    written = []
    paths_by_band = read_class_paths_3d(layout.table("trajectories", "class_paths_3d.h5", cell))
    for row in axes.itertuples(index=False):
        grp = paths_by_band[row.band]
        times, paths = grp["times"], grp["paths"][..., [0, 2, 1]]
        span = int(round(smooth_s / np.median(np.diff(times))))
        if span > 1:
            paths = uniform_filter1d(paths, span, axis=1, mode="nearest")
        with style.meg_style():
            fig = plt.figure(figsize=(4.7, 4.2), layout="none")
            ax = fig.add_axes((0.02, 0.16, 0.92, 0.80), projection="3d", computed_zorder=False)
            limits = [np.zeros((1, 3))]
            z = zip(
                grp["class_names"],
                paths,
                grp["t_first_token_s"],
                grp["t_press_s"],
                grp["first_token_clipped"],
                strict=True,
            )
            for name, path, first, press, clipped in z:
                if not np.isfinite(path).any() or not np.isfinite(first + press):
                    continue
                cls, side = name.split("-")
                lo = 0 if clipped else np.argmin(np.abs(times - first))
                hi = np.argmin(np.abs(times - press))
                t = times[lo : hi + 1]
                xy = apply_pca_score_baseline(t, pd.DataFrame(path[lo : hi + 1].T), n_points=1)
                xy = xy.to_numpy().T
                limits.append(xy)
                rgb = to_rgb(style.TRIAL_CLASS_COLORS[cls])
                segments = np.stack([xy[:-1], xy[1:]], axis=1)
                alpha = np.linspace(0.25, 1, len(segments)) ** 1.2
                keep = ((t[:-1] - t[0]) // 0.04) % 2 == 0 if side == "left" else slice(None)
                cols = [(*rgb, a) for a in alpha[keep]]
                ax.add_collection3d(Line3DCollection(segments[keep], colors=cols, lw=1.2))
                marks = [(xy[-1], "D")]
                if t[0] <= 0 <= t[-1]:
                    marks.append((xy[np.argmin(np.abs(t))], "o"))
                for pos, marker in marks:
                    ax.scatter(*pos, marker=marker, s=13, c=[rgb], depthshade=False, zorder=5)
            ax.scatter(0, 0, 0, marker="s", s=13, color=style.INK, depthshade=False)
            sym = style.BAND_SYMBOLS[row.band]
            ax.set(
                xlabel=f'{sym} PC{row.urgency_component} "urgency"',
                ylabel=f"{sym} PC{row.third_component}",
                zlabel=f'{sym} PC{row.choice_component} "choice"',
            )
            ax.auto_scale_xyz(*np.concatenate(limits).T)
            ax.view_init(elev=12, azim=-72)
            ax.grid(False)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_pane_color((1, 1, 1, 0))
                axis.set_major_locator(MaxNLocator(nbins=3))
            cls_k = [({"color": co}, c.capitalize()) for c, co in style.TRIAL_CLASS_COLORS.items()]
            sd_k = [
                ({"ls": ls, "color": style.INK}, s.title())
                for s, ls in style.SIDE_LINESTYLES.items()
            ]
            ev_k = [
                ({"lw": 0, "marker": m, "color": style.INK}, n)
                for m, n in (("s", "Origin"), ("o", "Commitment"), ("D", "Press"))
            ]
            style.legend_row(fig, [("", cls_k), ("", sd_k)], y=0.08)
            style.legend_row(fig, [("", ev_k)], y=0.04)
            stem = "class_paths_3d" + (f"_{row.band}" if len(axes) > 1 else "")
            written.extend(style.save_panel(fig, out, stem))
    return written


PATH_EVENT_MARKERS = {"s": "First token", "o": "Commitment", "D": "Press"}


def _draw_paths(ax, paths: np.ndarray, colors, events, names: Sequence[str], **options) -> None:
    """Paths (levels x sides x samples x components) with a marker at the sample of each event."""
    labels = [(level, side) for level in colors for side in const.SIDE_LABELS]
    plot_trajectory(
        paths.reshape(len(labels), *paths.shape[2:]),
        labels=[f"{level}-{side}" for level, side in labels],
        color_map={f"{level}-{side}": colors[level] for level, side in labels},
        linestyle_map={f"{level}-{side}": style.SIDE_LINESTYLES[side] for level, side in labels},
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
    _draw_first_token(ax, *np.zeros((paths.shape[-1], 1)))


def _draw_first_token(ax, *point) -> None:
    """Open square, so that a path ending near its start stays visible."""
    ax.plot(*point, "s", ms=5, mfc="none", color=style.INK, zorder=9, clip_on=False)


def _path_key(color: str, events) -> list[Line2D]:
    """Legend entries of the two sides, in ``color``, and of the events (marker to label)."""
    sides = [
        Line2D([], [], color=color, lw=style.PATH_LINE_WIDTH, ls=ls, label=side.capitalize())
        for side, ls in style.SIDE_LINESTYLES.items()
    ]
    return sides + [
        Line2D(
            [],
            [],
            ls="",
            marker=marker,
            ms=5,
            color=style.INK,
            mfc="none" if marker == "s" else style.INK,
            label=label,
        )
        for marker, label in events.items()
    ]


def trial_paths_figure(layout: Layout, naming, out: Path, grouping: str, colors):
    """Single trials followed from the first token to the press, by the levels of ``grouping``.

    (a) Paths of the three components; (b) "urgency" and "choice" up to estimated commitment;
    (c) "urgency" and "movement" up to the press; (d, e) Right - Left of the "choice" and
    "movement" components against time, with the clusters against zero.
    """
    if not (path := layout.table("trajectories", "trial_paths.h5")).is_file():
        return []
    stored = read_trial_paths(path)
    curves, clusters = (
        ss_plot.filter_rows(
            load_table(layout.table("trajectories", f"trial_path_{name}.tsv")), grouping=grouping
        )
        for name in ("curves", "clusters")
    )
    times, paths = stored["times"], stored[grouping].mean(axis=0)
    components = list(curves[["band", "component"]].drop_duplicates().itertuples(index=False))
    names = [f"{ss_plot.component_label(naming, *pc)[0]} (a.u.)" for pc in components]
    press, commitment = times.size - 1, const.PATH_SAMPLES_TO_COMMITMENT - 1
    size = (style.NATURE_WIDTH_IN, 6.6)
    with style.meg_style():
        fig = plt.figure(figsize=size, layout="none")
        box = fig.add_axes((0.0, 0.295, 0.6, 0.652), projection="3d", computed_zorder=False)
        for axis in (box.xaxis, box.yaxis, box.zaxis):
            axis.set_pane_color(style.BOX_WALL_COLOR)
        box.set_proj_type("ortho")
        low, high = 1.03 * paths.min(axis=(0, 1, 2)), 1.03 * paths.max(axis=(0, 1, 2))
        _draw_paths(
            box,
            paths,
            colors,
            {"o": commitment, "D": press},
            names,
            plane_z=0.0,
            view=(24, -70),
            box_aspect=(1.6, 2.2, 1.2),
            zoom=1.18,
            axes_kws=dict(zip(("xlim", "ylim", "zlim"), zip(low, high), strict=True)),
        )
        # Average path up to estimated commitment, as a straight line from the first token.
        mean = paths[:, :, : commitment + 1].mean(axis=(0, 1))
        slope = (mean[:, 0] @ mean[:, 1]) / (mean[:, 0] @ mean[:, 0])
        reach = np.array([0.0, box.get_xlim()[1]])
        box.plot(reach, slope * reach, 0 * reach, color=style.INK_MUTED, lw=0.7, zorder=1)
        box.grid(False)
        box.tick_params(pad=-2)
        for axis, pad in zip((box.xaxis, box.yaxis, box.zaxis), (-6, -5, -7), strict=True):
            axis.labelpad = pad
            axis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
        for artist in box.get_children():
            artist.set_clip_on(False)
        flat = [fig.add_axes((0.76, bottom, 0.21, 0.22)) for bottom in (0.7, 0.379)]
        for ax, axis, events in zip(
            flat, (1, 2), ({"o": commitment}, {"o": commitment, "D": press}), strict=True
        ):
            shown = paths[:, :, : max(events.values()) + 1][..., [0, axis]]
            _draw_paths(ax, shown, colors, events, [names[0], names[axis]])
            plot_references(ax, None, 0.0, y_style=style.ZERO_LINE)
            ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
            ax.yaxis.set_label_coords(-0.2, 0.5)
        lower = [fig.add_axes((left, 0.064, 0.365, 0.197)) for left in (0.075, 0.58)]
        for ax, (band, component) in zip(lower, components[1:], strict=True):
            terms = {"band": band, "component": component}
            for level, color in colors.items():
                rows = ss_plot.filter_rows(curves, level=level, **terms)
                ss_plot.plot_mean_curve(
                    ax, rows, "time_s", "mean_diff", color=color, linewidth=style.PATH_LINE_WIDTH
                )
                for sample, marker in ((commitment, "o"), (press, "D")):
                    ax.plot(
                        times[sample],
                        rows["mean_diff"].iloc[sample],
                        marker,
                        ms=5,
                        color=color,
                        mec="white",
                        mew=0.4,
                        zorder=8,
                        clip_on=False,
                    )
            _draw_first_token(ax, times[0], 0)
            plot_references(ax, 0.0, 0.0, style=style.EVENT_LINE, y_style=style.ZERO_LINE)
            bars = ss_plot.filter_rows(clusters, **terms).rename(columns={"level": "contrast"})
            ss_plot.draw_cluster_bars(ax, bars, dict(reversed(colors.items())))
            ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
            ax.set(
                xlim=(times[0] - 0.02, times[-1] + 0.02),
                xticks=times[[0, commitment, press]],
                xticklabels=["First token", "Commitment", "Press"],
                xlabel="Time from first token to press",
                ylabel=f"{ss_plot.component_name(band, component)} Right − Left (a.u.)",
            )
            ax.yaxis.set_label_coords(-0.095, 0.5)
        for text, x, y in (
            ("a", 0.01, 0.942), ("b", 0.685, 0.942), ("c", 0.685, 0.617),
            ("d", 0.01, 0.273), ("e", 0.535, 0.273),
        ):  # fmt: skip
            fig.text(x, y, text, fontweight="bold")
        fig.legend(
            handles=[
                Line2D([], [], color=c, label=k.capitalize(), lw=style.PATH_LINE_WIDTH)
                for k, c in colors.items()
            ],
            loc="upper center",
            ncols=len(colors),
        )
        fig.legend(
            handles=_path_key(style.INK, PATH_EVENT_MARKERS),
            loc="upper left",
            bbox_to_anchor=(0.03, 0.927),
            labelspacing=0.45,
            handlelength=2.2,
        )
        return style.save_panel(fig, out, f"trajectory_{grouping}")


def after_press_figure(layout: Layout, naming, out: Path):
    """Slow trials after the press, where tokens keep moving at one speed.

    (a) Paths of "urgency" and "movement", pale up to the press; (b, c) Right - Left of the
    "choice" and "movement" components from the press on, with the clusters against zero.
    """
    if not (path := layout.table("trajectories", "trial_paths.h5")).is_file():
        return []
    curves, clusters = (
        ss_plot.filter_rows(
            load_table(layout.table("trajectories", f"trial_path_{name}.tsv")),
            grouping="after_press",
        )
        for name in ("curves", "clusters")
    )
    paths = read_trial_paths(path)["after_press"].mean(axis=0)[..., [0, 2]]
    components = list(curves[["band", "component"]].drop_duplicates().itertuples(index=False))
    names = [f"{ss_plot.component_label(naming, *components[i])[0]} (a.u.)" for i in (0, 2)]
    press = const.PATH_SAMPLES_TO_COMMITMENT + const.PATH_SAMPLES_TO_PRESS - 1
    slow, color = const.SLOW_CONDITION, style.SPEED_COLORS[const.SLOW_CONDITION]
    pale = tuple(1 - 0.35 * (1 - np.array(to_rgb(color))))
    events = {"s": "First token", "D": "Press", "^": f"{const.PATH_AFTER_PRESS_S:g} s after press"}
    with style.meg_style():
        fig, axes = style.figure_grid(1, 3, width=style.NATURE_WIDTH_IN, panel_height_in=2.15)
        ax, *lower = axes[0]
        _draw_paths(ax, paths[:, :, : press + 1], {slow: pale}, {}, names)
        _draw_paths(ax, paths[:, :, press:], {slow: color}, {"D": 0, "^": -1}, names)
        plot_references(ax, None, 0.0, y_style=style.ZERO_LINE)
        for ax, (band, component) in zip(lower, components[1:], strict=True):
            terms = {"band": band, "component": component}
            ss_plot.plot_mean_curve(
                ax,
                ss_plot.filter_rows(curves, **terms),
                "time_s",
                "mean_diff",
                color=color,
                linewidth=style.PATH_LINE_WIDTH,
            )
            plot_references(ax, None, 0.0, y_style=style.ZERO_LINE)
            bars = ss_plot.filter_rows(clusters, **terms).rename(columns={"level": "contrast"})
            ax.margins(y=0.1)  # room for the bars below the interval
            ss_plot.draw_cluster_bars(ax, bars, {slow: color})
            ax.set(
                xlabel="Time from press (s)",
                ylabel=f"{ss_plot.component_name(band, component)} Right − Left (a.u.)",
            )
        for ax, text in zip(axes[0], "abc", strict=True):
            ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
            style.letter(ax, text)
        fig.legend(handles=_path_key(color, events), loc="outside upper center", ncols=5)
        return style.save_panel(fig, out, "trajectory_after_press")


# Regions with their own curve, from the back of the cortex to the front.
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
