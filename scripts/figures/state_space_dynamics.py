"""State-space figures for separation, trajectories, evidence-signal fits and lateralization."""

from __future__ import annotations

import math
from pathlib import Path

from coco_pipe.dim_reduction import apply_pca_score_baseline, window_mask
from coco_pipe.viz.base import plot_line, plot_paired_points
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from meg_tokens.behavior.math.inference import t_confidence_interval
from meg_tokens.core import constants as const
from meg_tokens.io import (
    StateSpaceAnalysisLayout as Layout,
    StateSpaceLayout as Steps,
    index_by_name,
    load_table,
    read_class_paths_3d,
    read_pca_band,
)
from meg_tokens.reports import state_space as ss_plot, style, surface


def _evidence_target_label(naming: pd.DataFrame, band: str, target_type: str, target: str) -> str:
    if target_type == "component":
        return ss_plot.component_label(naming, band, int(target.removeprefix("PC")))[0]
    return f"{style.BAND_SYMBOLS[band]} {style.ROI_LABELS[target]}"


def _evidence_target_key(
    item: tuple[str, str, str], b_pos: dict[str, int], r_pos: dict[str, int]
) -> tuple[int, int, int]:
    pos = int(item[2].removeprefix("PC")) if item[1] == "component" else r_pos.get(item[2], 99)
    return (b_pos.get(item[0], 99), int(item[1] != "component"), pos)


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
    with style.apply_paper_panel_style():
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
            ax.axvspan(0, press_s, color=style.INK_MUTED, alpha=0.15, lw=0)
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
            ax.legend(ncols=2, fontsize=5)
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
        with style.paper_style():
            fig = plt.figure(figsize=(4.7, 4.2))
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
            style.legend_row(fig, [("Class", cls_k), ("Choice", sd_k)], y=0.08)
            style.legend_row(fig, [("", ev_k)], y=0.04)
            stem = "class_paths_3d" + (f"_{row.band}" if len(axes) > 1 else "")
            written.extend(style.save_panel(fig, out, stem))
    return written


def _draw_evidence_checks(
    sub,
    comp: pd.DataFrame,
    keys: list[tuple[str, str, str]],
    key_labels: list[str],
    idx: list[str],
    dr2: str,
) -> None:
    chk_axs = sub.subplots(1, len(style.EVIDENCE_CHECK_SPECS), sharey=True)
    y_base = np.arange(len(keys), dtype=float)
    splits = [i - 0.5 for i in range(1, len(keys)) if keys[i][0] != keys[i - 1][0]]
    n_tgt = max(len(keys), 1)
    for ax, specs in zip(chk_axs, style.EVIDENCE_CHECK_SPECS, strict=True):
        ax.axvline(0.0, color=style.INK_MUTED, ls="--", lw=0.7)
        for y_sep in splits:
            ax.axhline(y_sep, color=style.INK_MUTED, ls=":", lw=0.5)
        for j, (a, b, w, _, color, mk) in enumerate(specs):
            d = (
                ss_plot.filter_rows(comp, model_a=a, model_b=b, window=w)
                .set_index(idx)
                .reindex(keys)
            )
            y = y_base + 0.2 * (j - (len(specs) - 1) / 2)
            ax.hlines(y, d["ci95_low"], d["ci95_high"], color=color, lw=0.9)
            face = np.where(d["q_fdr"].lt(const.FDR_ALPHA), color, style.SURFACE)
            marker_style = {"marker": mk, "s": 11, "zorder": 3}
            ax.scatter(d["mean_delta_r2"], y, facecolor=face, edgecolor=color, **marker_style)
        ax.set(title=style.EVIDENCE_CONTRAST_LABELS[specs[0][:2]], xlabel=dr2, yticks=y_base)
        ax.set(yticklabels=key_labels, ylim=(n_tgt - 0.5, -0.5))
        ax.tick_params(axis="y", labelleft=ax is chk_axs[0])
    chk_key = [
        Line2D([], [], color=c, marker=mk, ms=3.5, lw=0.9, label=lb)
        for _, _, _, lb, c, mk in style.EVIDENCE_CHECK_SPECS[0]
    ]
    sub.legend(handles=chk_key, loc="outside upper center", ncols=len(chk_key))


def evidence_slopes_figure(layout: Layout, naming: pd.DataFrame, out: Path) -> list[Path]:
    """Per-component choice-adjusted OLS evidence slopes over time with 95% CI and clusters."""
    pairs = ss_plot.replicated_pairs(naming)
    if not pairs:
        return []
    curves = ss_plot.filter_rows(
        load_table(layout.table("evidence_regressors", "evidence_slope_curves.tsv")),
        window=const.EVIDENCE_MAIN_WINDOW,
        scope="all",
    )
    clusters = ss_plot.filter_rows(
        load_table(layout.table("evidence_regressors", "evidence_slope_clusters.tsv")),
        window=const.EVIDENCE_MAIN_WINDOW,
        scope="all",
    )
    n_cols = min(len(pairs), 4)
    n_rows = math.ceil(len(pairs) / n_cols)
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(n_rows, n_cols, panel_height_in=1.55)
        flat = axes.ravel()
        for ax, (band, comp) in zip(flat, pairs, strict=False):
            ax.axhline(0.0, color=style.INK_MUTED, ls=":", lw=0.6)
            ax.axvline(0.0, color=style.INK_MUTED, ls=":", lw=0.6)
            for reg in style.REGRESSOR_LABELS:
                color = style.REGRESSOR_COLORS[reg]
                d = ss_plot.filter_rows(
                    curves, band=band, component=comp, regressor=reg
                ).sort_values("time_s")
                if not d.empty:
                    plot_line(
                        d["time_s"],
                        d["mean_slope"],
                        ss_plot.ci_errors(d, "mean_slope"),
                        band_alpha=style.CI_BAND_ALPHA,
                        ax=ax,
                        color=color,
                        linewidth=1.0,
                    )
                sig = ss_plot.filter_rows(clusters, band=band, component=comp, regressor=reg)
                sig = sig.loc[sig["passed"].astype(bool)] if not sig.empty else sig
                for row in sig.itertuples(index=False):
                    ax.axvspan(row.t_start_s, row.t_end_s, color=color, alpha=0.16, lw=0)
            ax.set_title(ss_plot.component_label(naming, band, comp)[0])
            ax.set_xlim(const.EVIDENCE_WINDOW_S)
        for ax in flat[len(pairs) :]:
            ax.set_axis_off()
        key = [
            Line2D([], [], color=style.REGRESSOR_COLORS[reg], lw=1.2, label=label)
            for reg, label in style.REGRESSOR_LABELS.items()
        ]
        fig.legend(handles=key, loc="outside upper center", ncols=len(key))
        fs = plt.rcParams["axes.labelsize"]
        fig.supxlabel("Time from estimated commitment (s)", fontsize=fs)
        fig.supylabel("Evidence slope (a.u.)", fontsize=fs)
        return list(style.save_panel(fig, out, "evidence_slope_timecourses"))


def evidence_comparison_figure(layout: Layout, naming: pd.DataFrame, out: Path):
    comp = load_table(layout.table("evidence_regressors", "cv_r2_comparison.tsv"))
    b_pos = {b: i for i, b in enumerate(const.BAND_NAMES)}
    r_pos = {r: i for i, r in enumerate(style.ROI_LABELS)}
    idx = ["band", "target_type", "target"]
    keys = sorted(
        {tuple(r) for r in comp[idx].itertuples(index=False)},
        key=lambda item: _evidence_target_key(item, b_pos, r_pos),
    )
    key_labels = [_evidence_target_label(naming, *k) for k in keys]
    n_tgt = max(len(keys), 1)
    dr2 = "Difference in R²"
    heights = (
        *(max(2.6, 0.11 * n_tgt + 0.5),) * len(const.EVIDENCE_CONTRASTS),
        max(1.8, 0.16 * n_tgt + 0.7),
    )
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(style.WIDTH_DOUBLE_IN, sum(heights)))
        subs = fig.subfigures(len(heights), 1, height_ratios=heights)
        for sub, (a, b) in zip(subs[:-1], const.EVIDENCE_CONTRASTS, strict=True):
            ax = sub.add_subplot()
            c_df = (
                ss_plot.filter_rows(comp, model_a=a, model_b=b, window=const.EVIDENCE_MAIN_WINDOW)
                .set_index(idx)
                .reindex(keys)
            )
            c_df = c_df.dropna(subset=["model_a"])
            if not c_df.empty:
                lbls = [_evidence_target_label(naming, *k) for k in c_df.index]
                ss_plot.plot_forest(ax, c_df, lbls, "mean_delta_r2")
            ax.set(title=style.EVIDENCE_CONTRAST_LABELS[a, b], xlabel=dr2)
        _draw_evidence_checks(subs[-1], comp, keys, key_labels, idx, dr2)
        return style.save_panel(fig, out, "filtered_evidence_vs_success_probability")


def motor_choice_lateralization_figure(layout: Layout, out: Path, press_s: float):
    """Beta power opposite minus on the side of the chosen hand, around estimated commitment.

    (a) M1/S1 and (b) PMd curves with their clusters against zero; (c) each participant's mean
    over the 0.5 s before commitment in both regions, with the one-sample tests.
    """
    curves, summary, tests, subjects = (
        load_table(layout.table("lateralization", name))
        for name in (
            "planned_roi_curves.tsv",
            "planned_roi_summary.tsv",
            "motor_pre_commitment_tests.tsv",
            "motor_pre_commitment_subjects.tsv",
        )
    )
    rois = list(const.MOTOR_BETA_ROIS)
    labels = [style.ROI_LABELS[roi] for roi in rois]
    span = {"color": style.INK_MUTED, "alpha": style.CI_BAND_ALPHA}
    with style.paper_style():
        fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 55 / 25.4))
        boxes = ((0.065, 0.27), (0.405, 0.27), (0.775, 0.215))
        ax_a, ax_b, ax_c = (fig.add_axes((left, 0.27, width, 0.66)) for left, width in boxes)
        ax_b.sharey(ax_a)
        bars = []
        for roi, label, ax in zip(rois, labels, (ax_a, ax_b), strict=True):
            terms = {"band": "beta", "frame": "choice", "roi_group": roi, "lock": "decision"}
            curve = ss_plot.filter_rows(curves, **terms)
            plot_line(
                curve["time_s"],
                curve["mean_diff_db"],
                ss_plot.ci_errors(curve, "mean_diff_db"),
                color=style.INK,
                linewidth=1.2,
                band_alpha=style.CI_BAND_ALPHA,
                reference_x=0.0,
                reference_y=0.0,
                reference_style=style.EVENT_LINE,
                reference_y_style=style.ZERO_LINE,
                span_x=(0.0, press_s),
                span_style=span,
                xlabel="Time from commitment (s)",
                ylabel=f"{label} β contra − ipsi (dB)",
                ax=ax,
            )
            bars.append((ax, ss_plot.filter_rows(summary, **terms)))
        # The bars sit at the bottom of the shared y axis, final once both curves are drawn.
        for ax, clusters in bars:
            ss_plot.draw_cluster_bars(ax, clusters, {"balanced_vs_zero": style.INK})
        values = subjects.pivot(index="subject", columns="roi_group", values="mean_diff_db")
        levels = ss_plot.filter_rows(tests, contrast="balanced_vs_zero").set_index("roi_group")
        ax_c.axhline(0.0, color=style.ZERO_LINE_COLOR, lw=0.6)
        plot_paired_points(
            *(values[roi] for roi in rois),
            tuple(labels),
            summaries=levels.loc[rois, ["mean_diff_db", "ci95_low", "ci95_high"]].to_numpy(),
            marks=tuple(levels.loc[rois, "q_fdr"].map(style.significance_marker)),
            color=style.INK_GREY,
            summary_color=style.INK,
            ylabel="β contra − ipsi\nbefore commitment (dB)",
            ax=ax_c,
        )
        for ax, text in zip((ax_a, ax_b, ax_c), "abc"):
            style.letter(ax, text)
        entries = [
            ({"color": style.INK, "lw": 3.5, "solid_capstyle": "butt"}, "Different from zero"),
            ({**span, "lw": 6, "solid_capstyle": "butt"}, "Commitment to press"),
        ]
        style.legend_row(fig, [("", entries)], y=0.04, x=0.065)
        style.harmonize_text(fig)
        return style.save_panel(fig, out, "motor_choice_lateralization")


def visual_stimulus_lateralization_figure(
    layout: Layout, naming: pd.DataFrame, out: Path, press_s: float
):
    curves = load_table(layout.table("lateralization", "planned_roi_curves.tsv"))
    summary = load_table(layout.table("lateralization", "planned_roi_summary.tsv"))
    alignment = load_table(layout.table("lateralization", "lateralization_vs_pc_corr.tsv"))
    specs = [("alpha", frame, "visual") for frame in style.FRAME_LABELS]
    bar_colors = {"balanced_vs_zero": style.INK, "fast_minus_slow": style.INK_MUTED}
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(len(specs), 3, panel_height_in=1.55)
        for row_i, (band, frame, roi) in enumerate(specs):
            for ax, lock in zip(axes[row_i, :2], ("decision", "enter"), strict=True):
                terms = dict(band=band, frame=frame, roi_group=roi, lock=lock)
                d = ss_plot.filter_rows(curves, **terms)
                if lock == "decision":
                    ax.axvspan(0, press_s, color=style.INK_MUTED, alpha=0.15, lw=0)
                ax.axvline(0, color=style.INK_MUTED, ls=":", lw=0.7)
                plot_line(
                    d["time_s"],
                    d["mean_diff_db"],
                    ss_plot.ci_errors(d, "mean_diff_db"),
                    band_alpha=style.CI_BAND_ALPHA,
                    ax=ax,
                    color=style.INK,
                    linewidth=None,
                )
                ss_plot.draw_cluster_bars(ax, ss_plot.filter_rows(summary, **terms), bar_colors)
                title = style.FRAME_LABELS[frame]
                ax.set(
                    title=f"{title} · {style.LOCK_LABELS[lock]}",
                    xlabel="Time (s)",
                    ylabel="Lateralization (dB)",
                )
            ax = axes[row_i, 2]
            d = ss_plot.filter_rows(alignment, roi_band=band, roi_group=roi, frame=frame)
            if d.empty:
                ax.set_axis_off()
                continue
            labels = [
                ss_plot.component_label(naming, r.pc_band, r.component)[0] for r in d.itertuples()
            ]
            ss_plot.plot_forest(ax, d, labels, "mean_r")
            ax.set(xlim=(-1, 1), xlabel="Correlation with component (r)")
        key = [
            ss_plot.cluster_bar_key(c, lb)
            for c, lb in zip(bar_colors.values(), ("Lateralization vs zero", "Fast − Slow"))
        ]
        fig.legend(handles=key, loc="outside upper center", ncols=2)
        return style.save_panel(fig, out, "visual_stimulus_lateralization")


def motor_beta_by_dt_figure(layout: Layout, out: Path):
    bins = load_table(layout.table("lateralization", "commit_power_vs_dt_quintiles.tsv"))
    bins = bins.query("band == 'beta' and speed == 'pooled'")
    rois = ss_plot.filter_rows(
        load_table(layout.table("lateralization", "commit_power_vs_dt_rois.tsv")), band="beta"
    )
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(1, 3, panel_height_in=3.2)
        for ax, roi in zip(axes[0], const.MOTOR_BETA_ROIS):
            for (m, lk), rows in ss_plot.filter_rows(bins, roi_group=roi).groupby(
                ["hemisphere_measure", "lock"]
            ):
                r = rows.sort_values("quintile")
                errorbar_style = {
                    "yerr": r["within_ci95_half"],
                    "color": style.HEMISPHERE_COLORS[m],
                    "ls": "-" if lk == "decision" else "--",
                    "label": f"{style.HEMISPHERE_LABELS[m]} · {style.LOCK_LABELS[lk]}",
                }
                ax.errorbar(r["mean_dt_s"], r["mean_value"], **errorbar_style)
            ax.set(
                title=style.ROI_LABELS[roi], xlabel="Decision time (s)", ylabel="Beta power (dB)"
            )
        axes[0, 0].legend(fontsize=5)
        labels = [
            f"{style.ROI_LABELS[r.roi_group]} · {style.HEMISPHERE_LABELS[r.hemisphere_measure]}"
            f" · {style.LOCK_LABELS[r.lock]}"
            for r in rois.itertuples()
        ]
        ss_plot.plot_forest(axes[0, 2], rois, labels, "mean_slope")
        axes[0, 2].set_xlabel("Slope on log decision time (dB)")
        return style.save_panel(fig, out, "motor_beta_commit_vs_dt")


def choice_by_dt_figure(layout: Layout, naming: pd.DataFrame, out: Path) -> list[Path]:
    summary = ss_plot.filter_rows(
        load_table(layout.table("timecourses", "toward_chosen_commit_vs_dt.tsv")), speed_scope="all"
    )
    slopes = ss_plot.filter_rows(
        load_table(layout.table("timecourses", "toward_chosen_commit_vs_dt_slopes.tsv")),
        speed_scope="all",
    )
    fifths = load_table(layout.table("timecourses", "toward_chosen_commit_dt_fifths.tsv"))
    groups = summary.groupby(["band", "component"], sort=False)
    written = []
    for (band, comp), tests in groups:
        sub = ss_plot.filter_rows(slopes, band=band, component=comp)
        wide = sub.pivot(index="subject", columns="outcome", values="beta_log_dt")
        with style.paper_style():
            fig = plt.figure(figsize=(4.7, 2.2))
            ax_a = fig.add_axes((0.12, 0.26, 0.47, 0.68))
            ax_b = fig.add_axes((0.73, 0.26, 0.25, 0.68))
            ss_plot.plot_matched_bin_lines(
                ax_a, ss_plot.filter_rows(fifths, band=band, component=comp), by_speed=True
            )
            title = ss_plot.component_label(naming, band, comp)[0]
            ax_a.set_ylabel(f"{title}\nToward-chosen score (a.u.)")
            ax_b.axhline(0, color=style.INK_MUTED, lw=0.6, ls="--")
            ss_plot.plot_commit_vs_press(
                ax_b,
                wide,
                tests.set_index("outcome"),
                mean="mean_beta_log_dt",
                ylabel="Slope on log\ndecision time (a.u.)",
            )
            style.letter(ax_a, "a")
            style.letter(ax_b, "b")
            style.legend_row(fig, [("Speed", ss_plot.speed_legend_entries())], y=0.04, x=0.12)
            style.harmonize_text(fig)
        stem = "choice_commit_vs_dt" + (f"_{band}_pc{comp}" if len(groups) > 1 else "")
        written.extend(style.save_panel(fig, out, stem))
    return written


def secondary_passers_figure(naming: pd.DataFrame, out: Path):
    rows = naming.loc[naming["gate_status"].isin(("primary", "secondary_passer"))].sort_values(
        ["candidate_label", "band", "rank_among_passers"]
    )
    if rows.empty:
        return []
    labels = [
        f'{ss_plot.component_name(r.band, r.component)} · "{r.candidate_label}"'
        for r in rows.itertuples()
    ]
    with style.apply_paper_panel_style():
        fig, axs = style.figure_grid(1, 1, panel_height_in=0.24 * len(rows) + 0.75)
        ax = axs[0, 0]
        y = np.arange(len(rows))
        colors = np.where(rows["gate_status"].eq("primary"), style.INK, style.SURFACE)
        ax.scatter(rows["rank_among_passers"], y, facecolor=colors, edgecolor=style.INK)
        ax.set(yticks=y, yticklabels=labels, xlabel="Rank within band and naming test")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.invert_yaxis()
        return style.save_panel(fig, out, "secondary_passers")


def _draw_visual_check_row(
    view,
    band: str,
    comp: int,
    naming: pd.DataFrame,
    parcels: pd.DataFrame,
    sources: list[str],
    anatomy: pd.DataFrame,
    deciles: pd.DataFrame,
    pca_band: dict,
    surfaces,
) -> None:
    title, sign = ss_plot.component_label(naming, band, comp)
    w = ss_plot.filter_rows(parcels, band=band, component=comp).set_index("source")["weight"]
    surface.side_view(view[0], surfaces, surface.top_signed(sign * w.reindex(sources)), "lh")
    sections = ss_plot.filter_rows(anatomy, band=band, component=comp).nlargest(
        const.TOP_ANAT_SECTIONS_K, "weight_sq_share"
    )["region_group"]
    lines = [style.GLASSER_SECTION_LABELS.get(name, name) for name in sections]
    view[0].set_title(title + "\n" + "\n".join(lines))
    enter = pca_band["projections"]["enter"]
    t = enter["times"]
    keep = window_mask(t, const.VISUAL_CHECK_WINDOW_S, tol=const.WINDOW_TOL_S)
    means = sign * np.nanmean(enter["class12_scores"][:, :, :, comp - 1], axis=0)
    for name, vals in zip(enter["class12_names"], means, strict=True):
        _, cls, side = name.split("-")
        view[1].plot(
            t[keep],
            vals[keep],
            color=style.TRIAL_CLASS_COLORS[cls],
            ls=style.SIDE_LINESTYLES[side],
        )
    specs = (
        ("enter", "fit_scores", pca_band["fit_groups"], style.INK, "-", "Press"),
        ("decision", "fit_scores", pca_band["fit_groups"], style.INK, "--", "Commitment"),
        ("enter", "err_ch_scores", enter["err_ch_names"], style.INK_GREY, "-", "Errors · press"),
    )
    for lock, key, lbls, color, ls, label in specs:
        grp = pca_band["projections"][lock]
        scores = sign * grp[key][:, :, :, comp - 1]
        right, left = (
            np.nanmean(scores[:, [n.endswith(s) for n in lbls]], 1) for s in const.SIDE_LABELS
        )
        diff = right - left
        lo, hi = np.array([t_confidence_interval(col) for col in diff.T]).T
        times = grp["times"]
        mean = np.nanmean(diff, axis=0)
        plot_line(
            times,
            mean,
            np.stack([mean - lo, hi - mean]),
            color=color,
            linestyle=ls,
            linewidth=None,
            band_alpha=style.CI_BAND_ALPHA,
            label=label,
            ax=view[2],
        )
    for reg, label in style.REGRESSOR_LABELS.items():
        color = style.REGRESSOR_COLORS[reg]
        for side in const.SIDE_LABELS:
            d = ss_plot.filter_rows(
                deciles, band=band, component=comp, regressor=reg, choice_side=side
            ).sort_values("decile_idx")
            view[3].plot(
                d["mean_regressor_val"],
                sign * d["mean_score"],
                marker="o",
                ms=2.2,
                color=color,
                ls=style.SIDE_LINESTYLES[side],
                label=f"{label} · {side.title()}",
            )


def visual_check_figure(
    layout: Layout, steps: Steps, naming: pd.DataFrame, out: Path, surfaces, parcels
):
    pairs = ss_plot.replicated_pairs(naming)
    if not pairs:
        return []
    anatomy = load_table(layout.table("components", "anatomical_loadings.tsv"))
    deciles = load_table(
        layout.table("evidence_regressors", "single_regressor_decile_profiles.tsv")
    )
    sources = parcels["source"].drop_duplicates().tolist()
    pca_by_band = {
        band: read_pca_band(steps, band, locks=("enter", "decision"), load_basis=False)
        for band in dict.fromkeys(band for band, _ in pairs)
    }
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(len(pairs), 4, panel_height_in=1.45)
        for view, (band, comp) in zip(axes, pairs, strict=True):
            _draw_visual_check_row(
                view,
                band,
                comp,
                naming,
                parcels,
                sources,
                anatomy,
                deciles,
                pca_by_band[band],
                surfaces,
            )
        for ax, title in zip(
            axes[0, 1:], ("Press-locked classes", "Right − Left", "By decile within choice")
        ):
            ax.set_title(title)
        axes[0, 2].legend(fontsize=5)
        axes[0, 3].legend(fontsize=4.5)
        for ax, label in zip(axes[-1, 1:], ("Time (s)", "Time (s)", "Regressor value")):
            ax.set_xlabel(label)
        result = style.save_panel(fig, out, "visual_check_sheet")
    sheet = out / "visual_check_sheet.tsv"
    if not sheet.is_file():
        df = pd.DataFrame(pairs, columns=["band", "component"])
        df.assign(visual_check_status="", visual_check_note="").to_csv(sheet, sep="\t", index=False)
    return (*result, sheet)


def evidence_lag_figure(layout: Layout, naming: pd.DataFrame, out: Path):
    cv = ss_plot.filter_rows(
        load_table(layout.table("evidence_regressors", "single_regressor_cv_r2.tsv")),
        lag_mode="fixed",
    )
    vif = load_table(layout.table("evidence_regressors", "collinearity_vif.tsv"))
    pcs = ss_plot.replicated_pairs(naming)
    pal, lss = plt.get_cmap("tab20").colors, ("-", "--", ":", "-.")
    pc_kw = {
        k: {"color": pal[i % len(pal)], "linestyle": lss[i // len(pal) % 4]}
        for i, k in enumerate(pcs)
    }
    with style.apply_paper_panel_style():
        fig, axs = style.figure_grid(1, 3, panel_height_in=2.65)
        for ax, (reg, name) in zip(axs[0], style.REGRESSOR_LABELS.items()):
            for key, d in ss_plot.filter_rows(cv, regressor=reg).groupby(["band", "component"]):
                plot_line(
                    d["lag_ms"],
                    d["mean_cv_r2"],
                    ss_plot.ci_errors(d, "mean_cv_r2"),
                    band_alpha=style.CI_BAND_ALPHA,
                    ax=ax,
                    linewidth=0.7,
                    **pc_kw[key],
                )
            ax.set(title=name, xlabel="Lag (ms)", ylabel="Cross-validated R²")
        ax = axs[0, 2]
        ls = dict(zip(const.TRIAL_CLASSES, ("-", "--", ":"), strict=True))
        for (speed, cls), d in vif.groupby(["condition", "trial_class"]):
            lbl = f"{speed} · {cls.capitalize()}"
            ax.plot(
                d["lag_ms"],
                d["mean_vif_efilt"],
                color=style.SPEED_COLORS[speed],
                ls=ls[cls],
                label=lbl,
            )
        ax.set(title="Regressor overlap", xlabel="Lag (ms)", ylabel="Variance inflation factor")
        ax.legend(fontsize=5)
        key = [Line2D([], [], **pc_kw[b, c], label=ss_plot.component_name(b, c)) for b, c in pcs]
        fig.legend(handles=key, loc="outside upper center", ncols=5)
        return style.save_panel(fig, out, "evidence_lag_profiles")


def half_peak_latency_figure(layout: Layout, out: Path):
    summary = ss_plot.filter_rows(
        load_table(layout.table("lateralization", "planned_roi_summary.tsv")),
        lock="decision",
        contrast="balanced_vs_zero",
    ).drop_duplicates(["band", "frame", "roi_group"])
    subjects = ss_plot.filter_rows(
        load_table(layout.table("lateralization", "planned_roi_half_peak_subjects.tsv")),
        lock="decision",
    )
    if summary.empty:
        return []
    rois, bands = list(const.PLANNED_ROI_STEMS), list(const.BAND_NAMES)
    sz = (style.WIDTH_DOUBLE_IN, 1.05 * len(rois) + 0.5)
    with style.apply_paper_panel_style():
        fig, axes = plt.subplots(len(rois), len(bands), sharex=True, sharey=True, figsize=sz)
        for row_i, roi in enumerate(rois):
            frame = "evidence_window" if roi == "visual" else "choice"
            for col_i, band in enumerate(bands):
                ax = axes[row_i, col_i]
                ax.axhline(0.0, color=style.INK_MUTED, ls=":", lw=0.6)
                pts = ss_plot.filter_rows(subjects, band=band, frame=frame, roi_group=roi)
                ax.scatter(
                    pts["mean_dt_s"], pts["half_peak_s"], s=8, color=style.INK, alpha=0.7, lw=0
                )
                sub = ss_plot.filter_rows(summary, band=band, frame=frame, roi_group=roi)
                if not sub.empty:
                    r = sub.iloc[0]
                    rho, pval = float(r["half_peak_dt_spearman_r"]), float(r["half_peak_dt_p"])
                    if np.isfinite(rho) and np.isfinite(pval):
                        txt = f"r = {rho:+.2f}\np = {pval:.2g}"
                        ax.text(0.04, 0.04, txt, color=style.INK_SECONDARY, transform=ax.transAxes)
                if row_i == 0:
                    ax.set_title(style.BAND_SYMBOLS[band])
                if col_i == 0:
                    lbl = (
                        "Visual cortex\n(token lead)" if roi == "visual" else style.ROI_LABELS[roi]
                    )
                    ax.set_ylabel(lbl)
                ax.label_outer()
        fs = plt.rcParams["axes.labelsize"]
        fig.supxlabel("Mean decision time (s)", fontsize=fs)
        fig.supylabel("Half-peak latency before commitment (s)", fontsize=fs)
        return style.save_panel(fig, out, "lateralization_half_peak_vs_dt")


def commit_power_vs_dt_maps_figure(layout: Layout, out: Path, surfaces, sources):
    maps = load_table(layout.table("lateralization", "commit_power_vs_dt_maps.tsv"))
    groups = {
        f"{style.LOCK_LABELS[lk]} · {style.BAND_SYMBOLS[b]}\n{style.HEMISPHERE_LABELS[m]}": {
            "lock": lk,
            "band": b,
            "hemisphere_measure": m,
        }
        for lk in ("decision", "enter")
        for b in const.BAND_NAMES
        for m in ("unflipped", "contra", "ipsi", "contra_minus_ipsi")
    }
    rows = ss_plot.cluster_map_rows(maps, "unit_name", "mean_slope", groups)
    return surface.save_surface_map(
        out, "commit_power_vs_dt_maps", rows, surfaces, sources, "Slope on log decision time (dB)"
    )
