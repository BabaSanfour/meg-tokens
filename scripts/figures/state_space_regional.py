"""State-space figures for trajectory geometry, tonic baselines, feedback, and pre-press DT."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from coco_pipe.viz.base import plot_error_points, plot_line
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from meg_tokens.core import constants as const
from meg_tokens.io import (
    StateSpaceAnalysisLayout as Layout,
    StateSpaceLayout as Steps,
    index_by_name,
    read_geometry_band,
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


def trajectory_speed_figure(layout: Layout, steps: Steps, out: Path) -> tuple[Path, Path]:
    """Press-locked top-4 trajectory speed time courses and scalar speed contrasts."""
    main = {"space": "top4", "sigma_ms": const.SMOOTH_SIGMAS_MS[0]}
    clusters = ss_plot.load_rows(layout.table("geometry_stats", "speed_clusters.tsv"), **main)
    all_scalars = ss_plot.load_rows(layout.table("geometry_stats", "speed_scalars.tsv"), **main)
    scalars = ss_plot.filter_rows(all_scalars, scalar_metric="auc")
    peaks = ss_plot.filter_rows(all_scalars, scalar_metric="peak_time", contrast="fast_minus_slow")
    commitment = ss_plot.load_rows(
        layout.table("geometry_stats", "turn_time_vs_commitment.tsv"),
        window_tag="narrow",
        **main,
    )
    bands = [band for band in const.BAND_NAMES if steps.geometry_band(band=band).exists()]
    with style.meg_style():
        fig = plt.figure(figsize=(7.2, 3.6))
        gs = fig.add_gridspec(2, len(bands), height_ratios=[1.1, 1.0], hspace=0.55, wspace=0.3)
        bars = {key: style.CONTRAST_COLORS[key] for key in ("fast_minus_slow", "right_minus_left")}
        speed_key = f"speed_timecourse_sigma{round(const.SMOOTH_SIGMAS_MS[0])}ms"
        for col, band in enumerate(bands):
            ax = fig.add_subplot(gs[0, col])
            geometry = read_geometry_band(steps, band)
            groups = index_by_name(geometry["groups"])
            speed = geometry["condition_metrics"]["top4"][speed_key]
            curves = [
                (
                    speed[
                        :,
                        [
                            groups[f"{const.CONDITION_KEYS[condition]}-{side}"]
                            for side in ("right", "left")
                        ],
                    ].mean(axis=1),
                    {
                        "color": style.SPEED_COLORS[condition],
                        "label": condition.capitalize() if col == 0 else None,
                    },
                )
                for condition in const.TASK_CONDITIONS
            ]
            ss_plot.plot_condition_curves(ax, geometry["speed_times"], curves)
            ax.axvline(0.0, color=style.INK_GREY, ls="--", lw=0.7)
            ss_plot.draw_cluster_bars(ax, ss_plot.filter_rows(clusters, band=band), bars)
            ax.set(title=style.BAND_SYMBOLS[band], xlabel="Time from press (s)")
            if col == 0:
                ax.set_ylabel("Speed (a.u./s)")
                ax.legend()
                style.letter(ax, "a")
        bottom = gs[1, :].subgridspec(1, 2, width_ratios=[2.0, 1.0], wspace=0.45)
        ax_forest = fig.add_subplot(bottom[0, 0])
        labels = [
            f"{style.BAND_SYMBOLS[r.band]} {r.contrast.replace('_', ' ')}"
            for r in scalars.itertuples()
        ]
        ss_plot.plot_forest(ax_forest, scalars, labels, "mean_diff")
        ax_forest.set_xlabel("Speed AUC contrast (a.u.)")
        style.letter(ax_forest, "b")
        ax_peak = fig.add_subplot(bottom[0, 1])
        _speed_peak_vs_commitment(ax_peak, peaks, commitment)
        style.letter(ax_peak, "c")
        return style.save_panel(fig, out, "trajectory_speed")


def _speed_peak_vs_commitment(ax, peaks: pd.DataFrame, commitment: pd.DataFrame) -> None:
    """Group mean time of peak trajectory speed in each speed block, and estimated commitment."""
    bands = [band for band in const.BAND_NAMES if band in set(peaks.get("band", ()))]
    y = np.arange(len(bands))
    peaks, commitment = (table.set_index("band").reindex(bands) for table in (peaks, commitment))
    for column, condition in (("mean_a", const.FAST_CONDITION), ("mean_b", const.SLOW_CONDITION)):
        color = style.SPEED_COLORS[condition]
        ax.scatter(peaks[column], y, s=12, color=color, label=f"Speed peak · {condition}")
    ax.scatter(
        commitment["mean_commit_rel_press_s"],
        y,
        s=24,
        marker="|",
        color=style.INK,
        label="Estimated commitment",
    )
    ax.set(yticks=y, yticklabels=[style.BAND_SYMBOLS[band] for band in bands])
    ax.set_xlabel("Time from press (s)")
    ax.legend()


def trajectory_separation_figure(layout: Layout, steps: Steps, out: Path) -> tuple[Path, Path]:
    """Cross-validated squared separation time courses, scalar contrasts, and familywise AUC."""
    clusters = ss_plot.load_rows(
        layout.table("geometry_stats", "separation_clusters.tsv"), space="top4"
    )
    scalars = ss_plot.load_rows(
        layout.table("geometry_stats", "separation_scalars.tsv"),
        space="top4",
        scalar_metric="cv_separation_sq_auc",
    )
    familywise = ss_plot.load_rows(layout.table("geometry_stats", "familywise_separation_auc.tsv"))
    bands = [band for band in const.BAND_NAMES if steps.geometry_band(band=band).exists()]
    pairs = {"fast_vs_slow": "Fast vs Slow", "right_vs_left": "Right vs Left"}
    with style.meg_style():
        fig = plt.figure(figsize=(7.2, 3.8))
        gs = fig.add_gridspec(2, len(bands), height_ratios=[1.1, 1.0], hspace=0.55, wspace=0.3)
        bars = {pair: style.CONTRAST_COLORS[pair] for pair in pairs}
        for col, band in enumerate(bands):
            ax = fig.add_subplot(gs[0, col])
            geometry = read_geometry_band(steps, band)
            pair_metrics = geometry["pair_metrics"]["top4"]
            curves = [
                (
                    pair_metrics[pair]["cv_separation_sq"],
                    {
                        "color": style.CONTRAST_COLORS[pair],
                        "label": label if col == 0 else None,
                    },
                )
                for pair, label in pairs.items()
            ]
            ss_plot.plot_condition_curves(ax, geometry["times"], curves)
            ax.axhline(0.0, color=style.INK_GREY, ls=":", lw=0.6)
            ax.axvline(0.0, color=style.INK_GREY, ls="--", lw=0.7)
            band_clusters = ss_plot.filter_rows(clusters, band=band)
            ss_plot.draw_cluster_bars(ax, band_clusters.rename(columns={"pair": "contrast"}), bars)
            ax.set(title=style.BAND_SYMBOLS[band], xlabel="Time from press (s)")
            if col == 0:
                ax.set_ylabel("Cross-validated squared distance (a.u.²)")
                ax.legend()
                style.letter(ax, "a")
        bottom = gs[1, :].subgridspec(1, 2, wspace=0.4)
        ax_scalars = fig.add_subplot(bottom[0])
        labels = [
            f"{style.BAND_SYMBOLS[r.band]} {r.comparison.replace('_', ' ')}"
            for r in scalars.itertuples()
        ]
        ss_plot.plot_forest(ax_scalars, scalars, labels, "mean_diff")
        ax_scalars.set_xlabel("Cross-validated squared distance AUC diff (a.u.²·s)")
        style.letter(ax_scalars, "b")
        ax_auc = fig.add_subplot(bottom[1])
        if not familywise.empty:
            x = np.arange(len(bands))
            for pair, offset in (("fast_vs_slow", -0.18), ("right_vs_left", 0.18)):
                rows = (
                    ss_plot.filter_rows(familywise, contrast=pair).set_index("band").reindex(bands)
                )
                auc = rows["observed_auc"].to_numpy(dtype=float)
                ax_auc.bar(
                    x + offset, auc, 0.34, color=style.CONTRAST_COLORS[pair], label=pairs[pair]
                )
                p_fwer = rows["p_fwer"].to_numpy(dtype=float)
                for col in np.flatnonzero(np.isfinite(auc) & (p_fwer < const.FDR_ALPHA)):
                    marker = style.significance_marker(p_fwer[col])
                    ax_auc.text(col + offset, auc[col], marker, ha="center", va="bottom")
            ax_auc.set(
                xticks=x,
                xticklabels=[style.BAND_SYMBOLS[band] for band in bands],
                ylabel="Single-trial separation AUC",
            )
            ax_auc.legend()
        style.letter(ax_auc, "c")
        return style.save_panel(fig, out, "trajectory_separation")


def trajectory_turn_times_figure(layout: Layout, out: Path) -> tuple[Path, Path]:
    """Hinge turn time against estimated commitment and turn-time contrasts."""
    main = {"window_tag": "narrow", "sigma_ms": const.SMOOTH_SIGMAS_MS[0]}
    versus = ss_plot.load_rows(
        layout.table("geometry_stats", "turn_time_vs_commitment.tsv"), space="top4", **main
    )
    subjects = ss_plot.load_rows(
        layout.table("geometry_stats", "turn_time_subjects.tsv"), space="top4", **main
    )
    tests = ss_plot.load_rows(layout.table("geometry_stats", "turn_time_tests.tsv"), **main)
    wide = ss_plot.load_rows(
        layout.table("geometry_stats", "turn_time_vs_commitment.tsv"),
        space="top4",
        window_tag="wide",
        sigma_ms=const.SMOOTH_SIGMAS_MS[0],
    )
    tests = tests.loc[tests["n_subjects"].gt(0)] if not tests.empty else tests
    bands = [band for band in const.BAND_NAMES if band in set(versus["band"])]
    seconds = {"ci95_low_s": "ci95_low", "ci95_high_s": "ci95_high"}
    with style.meg_style():
        fig = plt.figure(figsize=(7.2, 3.8))
        gs = fig.add_gridspec(2, len(bands), height_ratios=[1.1, 1.0], hspace=0.58, wspace=0.32)
        for col, band in enumerate(bands):
            ax = fig.add_subplot(gs[0, col])
            points = ss_plot.filter_rows(subjects, band=band)
            commit = points["commit_rel_press_s"].to_numpy(dtype=float)
            turn = points["turn_time_s"].to_numpy(dtype=float)
            ax.scatter(commit, turn, s=10, color=style.INK, alpha=0.75)
            low = min(np.nanmin(commit), np.nanmin(turn)) if commit.size else -0.6
            high = max(np.nanmax(commit), np.nanmax(turn)) if commit.size else 0.0
            grid = np.linspace(low, high, 20)
            ax.plot(grid, grid, color=style.INK_GREY, ls="--", lw=0.7)
            fit = ss_plot.filter_rows(versus, band=band).iloc[0]
            if np.isfinite(fit["ols_slope"]) and np.isfinite(fit["ols_intercept"]):
                line = fit["ols_intercept"] + fit["ols_slope"] * grid
                ax.plot(grid, line, color=style.FIT_LINE_COLOR, lw=1.1)
            ax.set(
                title=f"{style.BAND_SYMBOLS[band]} (boundary={fit['frac_boundary']:.0%})",
                xlabel="Estimated commitment from press (s)",
            )
            if col == 0:
                ax.set_ylabel("Turn time from press (s)")
                style.letter(ax, "a")
        bottom = gs[1, :].subgridspec(1, 3, wspace=0.6)
        for slot, (table, window, letter) in enumerate(
            ((versus, "Main window", "b"), (wide, "Wide window", "d"))
        ):
            ax_delta = fig.add_subplot(bottom[0, 2 * slot])
            delta = table.rename(columns=seconds)
            band_labels = [
                f"{style.BAND_SYMBOLS[r.band]} (boundary {r.frac_boundary:.0%})"
                for r in delta.itertuples()
            ]
            ss_plot.plot_forest(ax_delta, delta, band_labels, "mean_delta_s")
            ax_delta.set(xlabel="Turn − estimated commitment (s)", title=window)
            style.letter(ax_delta, letter)
        ax_tests = fig.add_subplot(bottom[0, 1])
        if not tests.empty:
            tests = tests.rename(columns=seconds)
            labels = [
                f"{r.band} {r.space} {r.contrast.replace('_', ' ')}" for r in tests.itertuples()
            ]
            ss_plot.plot_forest(ax_tests, tests, labels, "mean_diff_s")
        ax_tests.set_xlabel("Turn-time difference (s)")
        style.letter(ax_tests, "c")
        return style.save_panel(fig, out, "trajectory_turn_times")


def tonic_baseline_figures(layout: Layout, out: Path, surfaces, sources) -> list[Path]:
    """Tonic Fast − Slow cortical maps and the cortical-region and component summary."""
    regions = ss_plot.load_rows(layout.table("tonic", "regions.tsv"))
    rows = ss_plot.cluster_map_rows(regions, "region_name", "mean_diff_log10", _band_groups())
    label = "Tonic Fast − Slow (log10)"
    written = list(
        surface.save_surface_map(out, "tonic_baseline_maps", rows, surfaces, sources, label)
    )
    rois = ss_plot.load_rows(layout.table("tonic", "rois.tsv"))
    pcs = ss_plot.load_rows(layout.table("tonic", "pcs.tsv"))
    order = {"marker": "D", "s": 10, "color": style.BLOCK_ORDER_COLOR, "zorder": 4}
    with style.meg_style():
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"wspace": 0.55})
        ss_plot.plot_forest(axes[0], rois, _band_roi_labels(rois), "mean_diff_log10")
        axes[0].scatter(rois["order_adj_mean"], np.arange(len(rois)), **order)
        legend_handles = [
            Line2D([], [], marker="o", ls="none", ms=3.5, color=style.INK, label="Unadjusted"),
            Line2D(
                [],
                [],
                marker="D",
                ls="none",
                ms=3.5,
                color=style.BLOCK_ORDER_COLOR,
                label="Block-order adjusted",
            ),
        ]
        axes[0].legend(handles=legend_handles, loc="best")
        axes[0].set(xlabel="Fast − Slow (log10)", title="Planned regions")
        style.letter(axes[0], "a")
        if not pcs.empty:
            labels = [ss_plot.component_name(r.band, int(r.component)) for r in pcs.itertuples()]
            ss_plot.plot_forest(axes[1], pcs, labels, "mean_diff_db")
            axes[1].scatter(pcs["order_adj_mean"], np.arange(len(pcs)), **order)
        axes[1].set(xlabel="Fast − Slow (dB)", title="Replicated PCs")
        style.letter(axes[1], "b")
        written += list(style.save_panel(fig, out, "tonic_baseline_summary"))
    return written


def _feedback_components_figure(layout: Layout, naming: pd.DataFrame, out: Path) -> list[Path]:
    """Error and correct scores of the replicated components, and their frontal-theta match."""
    curves = ss_plot.load_rows(layout.table("feedback", "pc_error_vs_correct_curves.tsv"))
    clusters = ss_plot.load_rows(layout.table("feedback", "pc_error_vs_correct_clusters.tsv"))
    theta = ss_plot.load_rows(layout.table("feedback", "frontal_theta_vs_pc_corr.tsv"))
    pcs = ss_plot.replicated_pairs(naming)
    with style.meg_style():
        n_cols = max(2, len(pcs) + 1)
        fig, axes = plt.subplots(1, n_cols, figsize=(7.2, 2.2), gridspec_kw={"wspace": 0.38})
        for col, (band, comp) in enumerate(pcs):
            ax = axes[col]
            for outcome in ("error", "correct"):
                rows = ss_plot.filter_rows(
                    curves, band=band, component=comp, condition_label=outcome
                ).sort_values("time_s")
                plot_line(
                    rows["time_s"],
                    rows["mean_score"],
                    rows["within_ci95_half"],
                    band_alpha=style.CI_BAND_ALPHA,
                    ax=ax,
                    color=style.OUTCOME_COLORS[outcome],
                    linewidth=1.1,
                    label=outcome.capitalize() if col == 0 else None,
                )
            ax.axvline(0.0, color=style.INK_GREY, ls="--", lw=0.7)
            ss_plot.draw_cluster_bars(
                ax,
                ss_plot.filter_rows(clusters, band=band, component=comp),
                {"error_minus_correct": style.OUTCOME_COLORS["error"]},
            )
            ax.set(
                title=ss_plot.component_label(naming, band, comp)[0],
                xlabel="Time from feedback (s)",
            )
            if col == 0:
                ax.set_ylabel("Score (a.u.)")
                ax.legend()
                style.letter(ax, "a")
        ax_theta = axes[-1]
        if not theta.empty:
            labels = [
                ss_plot.component_name(r.pc_band, int(r.component)) for r in theta.itertuples()
            ]
            ss_plot.plot_forest(ax_theta, theta, labels, "mean_r")
        ax_theta.set(xlabel="r with frontal θ", title="Frontal θ alignment")
        style.letter(ax_theta, "b")
        return list(style.save_panel(fig, out, "feedback_components"))


def _feedback_rois_figure(layout: Layout, out: Path) -> list[Path]:
    """Error minus correct in the cortical regions, and the sentinel feedback effects."""
    error = {"test_name": "error_minus_correct"}
    curves = ss_plot.load_rows(
        layout.table("feedback", "regional_feedback_roi_curves.tsv"), **error
    )
    rois = ss_plot.load_rows(layout.table("feedback", "regional_feedback_rois.tsv"), **error)
    sentinels = ss_plot.load_rows(layout.table("feedback", "sentinel_feedback_summary.tsv"))
    effect_label = "EOG-adjusted Error − Correct (dB)"
    with style.meg_style():
        fig = plt.figure(figsize=(7.2, 4.4))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.15], hspace=0.55, wspace=0.45)
        feedback_rois = ("frontal_theta", *const.REGIONAL_ROI_STEMS)
        _roi_curves_by_band(
            fig, gs[0, :], curves, "mean_val", feedback_rois, "Time from feedback (s)", effect_label
        )
        style.letter(fig.axes[0], "a")
        ax_rois = fig.add_subplot(gs[1, 0])
        ss_plot.plot_forest(ax_rois, rois, _band_roi_labels(rois), "mean_val")
        ax_rois.set_xlabel(effect_label)
        style.letter(ax_rois, "b")
        ax_sentinels = fig.add_subplot(gs[1, 1])
        labels = [
            f"{style.SENTINEL_LABELS[r.sentinel]} ({style.FEEDBACK_TEST_LABELS[r.test_name]})"
            for r in sentinels.itertuples()
        ]
        ss_plot.plot_forest(ax_sentinels, sentinels, labels, "mean_val")
        ax_sentinels.set_xlabel("Sentinel feedback effect")
        style.letter(ax_sentinels, "c")
        return list(style.save_panel(fig, out, "feedback_planned_rois"))


def feedback_figures(
    layout: Layout, naming: pd.DataFrame, out: Path, surfaces, sources
) -> list[Path]:
    """Feedback component curves, eye-movement-adjusted cortical maps, regions and sentinels."""
    written = _feedback_components_figure(layout, naming, out)
    maps = ss_plot.load_rows(layout.table("feedback", "regional_feedback_maps.tsv"))
    groups = {
        f"{style.BAND_SYMBOLS[band]}\n{label}": {"band": band, "test_name": test}
        for band in const.BAND_NAMES
        for test, label in style.FEEDBACK_TEST_LABELS.items()
    }
    rows = ss_plot.cluster_map_rows(maps, "region_name", "mean_val", groups)
    written += list(
        surface.save_surface_map(
            out, "feedback_regional_maps", rows, surfaces, sources, "Feedback effect (dB)"
        )
    )
    return written + _feedback_rois_figure(layout, out)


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

    ``prefix`` names the ``prepress_dt`` tables; ``labels`` are the map colour bar, the forest
    axis, the time axis and the curve axis.
    """
    maps = ss_plot.load_rows(layout.table("prepress_dt", f"{prefix}_maps.tsv"))
    rois = ss_plot.load_rows(layout.table("prepress_dt", f"{prefix}_rois.tsv"))
    curves = ss_plot.load_rows(layout.table("prepress_dt", f"{prefix}_roi_curves.tsv"))
    map_label, forest_label, time_label, curve_label = labels
    with style.meg_style():
        fig = plt.figure(figsize=(7.2, 6.2))
        n_bands, n_views = len(const.BAND_NAMES), len(style.CORTICAL_VIEWS)
        ratios = [*([0.6] * n_bands), 1.35, 1.15]
        gs = fig.add_gridspec(n_bands + 2, n_views, height_ratios=ratios, hspace=0.5, wspace=0.25)
        views = np.array(
            [[fig.add_subplot(gs[r, c]) for c in range(n_views)] for r in range(n_bands)]
        )
        rows = ss_plot.cluster_map_rows(maps, "region_name", value, _band_groups())
        surface.render_surface_rows(fig, views, rows, surfaces, sources, map_label)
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


def prepress_and_decisive_figures(layout: Layout, out: Path, surfaces, sources) -> list[Path]:
    """Pre-press slope on log decision time, and Slow errors around the decisive token."""
    written = list(
        _map_forest_curves_figure(
            layout,
            "regional_logdt",
            "prepress_dt_regional",
            "mean_beta_logdt",
            (
                "Slope on log DT (dB per log unit)",
                "Pre-press slope (dB per log unit)",
                "Time from press (s)",
                "Slope (dB per log unit)",
            ),
            out,
            surfaces,
            sources,
        )
    )
    if layout.table("prepress_dt", "decisive_token_slow_errors_maps.tsv").is_file():
        written += _map_forest_curves_figure(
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
    return written


# Regions with their own token-response curves, from the back of the cortex to the front.
TOKEN_CURVE_ROIS = ("visual", "inferior_parietal", "M1_S1")


def token_response_figure(layout: Layout, out: Path, surfaces, sources) -> tuple[Path, Path]:
    """Beta token slope by region: power opposite minus on the side of the token, per token.

    The regression also contains the chosen hand and the token lead. (a) Tokens before estimated
    commitment, mean over ``TOKEN_RESPONSE_WINDOW_S`` in the parcel pairs that pass, left
    hemisphere; (b) curves of ``TOKEN_CURVE_ROIS`` in each period; (c) the same mean in every
    cortical region, in each period and for the change at commitment.
    """
    name = "β token slope"
    curves = ss_plot.load_rows(
        layout.table("token_kernels", "regional_kernels_summary.tsv"),
        representation="roi_pair",
        band="beta",
    )
    means = ss_plot.load_rows(
        layout.table("token_kernels", "regional_token_response.tsv"), band="beta"
    )
    periods, rois = const.CHOICE_EVIDENCE_PERIODS, list(const.PLANNED_ROI_STEMS)
    with style.meg_style():
        fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 145 / 25.4), layout="none")
        views = [fig.add_axes((0.0, bottom, 0.235, 0.19)) for bottom in (0.755, 0.57)]
        pairs = ss_plot.filter_rows(means, representation="pair_180", period_or_contrast="pre")
        passed = pairs.loc[pairs["q_fdr"].lt(const.FDR_ALPHA)].set_index("target")["mean_beta"]
        (colors,), scale = surface.color_parcels([passed], sources)
        for ax, medial in zip(views, (False, True), strict=True):
            surface.side_view(ax, surfaces, colors, "lh", medial=medial)
        cax = fig.add_axes((0.045, 0.555, 0.145, 0.011))
        fig.colorbar(
            scale, cax=cax, orientation="horizontal", label=f"{name}\nbefore commitment (dB)"
        )
        grid = fig.subplots(
            len(TOKEN_CURVE_ROIS),
            len(periods),
            sharex=True,
            sharey=True,
            gridspec_kw={
                "left": 0.35, "right": 0.985, "bottom": 0.475, "top": 0.945,
                "wspace": 0.12, "hspace": 0.16,
            },
        )  # fmt: skip
        for row, roi in zip(grid, TOKEN_CURVE_ROIS, strict=True):
            for ax, period in zip(row, periods, strict=True):
                ss_plot.plot_mean_curve(
                    ax,
                    ss_plot.filter_rows(curves, target=roi, period=period).sort_values("lag_s"),
                    "lag_s",
                    "mean_beta",
                    reference_lines=True,
                    color=style.CURVE_COLOR,
                    linewidth=1.2,
                )
            row[0].set_ylabel(f"{style.ROI_LABELS[roi]}\n{name} (dB)")
        for ax, period in zip(grid[0], periods, strict=True):
            label = style.CHOICE_EVIDENCE_PERIOD_LABELS[period].replace("\n", " ")
            ax.set_title(label, loc="center")
        for ax in grid[-1]:
            ax.set_xlabel("Time from token (s)")
        lower = fig.subplots(
            1,
            len(const.TOKEN_RESPONSE_COLUMNS),
            sharex=True,
            sharey=True,
            gridspec_kw={
                "left": 0.14, "right": 0.985, "bottom": 0.135, "top": 0.375, "wspace": 0.12,
            },
        )  # fmt: skip
        levels = ss_plot.filter_rows(means, representation="roi_pair")
        for ax, column in zip(lower, const.TOKEN_RESPONSE_COLUMNS, strict=True):
            rows = ss_plot.filter_rows(levels, period_or_contrast=column)
            rows = rows.set_index("target").reindex(rois)
            ss_plot.plot_forest(ax, rows, [style.ROI_LABELS[roi] for roi in rois], "mean_beta")
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.set_xlabel(f"{name}\n{style.TOKEN_RESPONSE_COLUMN_LABELS[column]} (dB)")
        fig.align_ylabels(grid[:, 0])
        style.letter(views[0], "a", grid[0, 0])
        style.letter(grid[0, 0], "b")
        style.letter(lower[0], "c")
        return style.save_panel(fig, out, "token_response")


def token_response_eye_check_figure(layout: Layout, out: Path) -> tuple[Path, Path]:
    """Eye movements and muscle activity after a token, and their effect on the token response.

    Tokens before estimated commitment. (a) Token slope of the two eye signals and of the occipital
    muscle power; (b) each participant's beta token slope, mean over ``TOKEN_RESPONSE_WINDOW_S``,
    with against without the eye signals in the regression.
    """
    signals = ss_plot.load_rows(layout.table("token_kernels", "sentinel_kernels.tsv"), period="pre")
    participants = ss_plot.load_rows(
        layout.table("token_kernels", "token_response_eye_participants.tsv"), band="beta"
    )
    rois = (*TOKEN_CURVE_ROIS, "PMd")
    with style.meg_style():
        fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 98 / 25.4), layout="none")
        columns = {"left": 0.085, "right": 0.985, "wspace": 0.62}
        upper = fig.subplots(
            1, 4, sharex=True, gridspec_kw={**columns, "bottom": 0.64, "top": 0.94}
        )
        for ax, (name, axis) in zip(upper, style.SENTINEL_TOKEN_AXES.items(), strict=True):
            label, unit, factor = axis
            curve = ss_plot.filter_rows(signals, sentinel=name).sort_values("lag_s")
            values = ["mean_beta", "ci95_low", "ci95_high"]
            ss_plot.plot_mean_curve(
                ax,
                curve.assign(**(curve[values] * factor)),
                "lag_s",
                "mean_beta",
                reference_lines=True,
                color=style.CURVE_COLOR,
                linewidth=1.2,
                xlabel="Time from token (s)",
                ylabel=f"{label}\ntoken slope ({unit})",
            )
            ax.xaxis.set_major_locator(MaxNLocator(4))
        # The two eye signals share one scale, and so do the two muscle bands.
        for first, second in (upper[:2], upper[2:]):
            second.sharey(first)
            first.autoscale(axis="y")
        lower = fig.subplots(
            1, 4, sharex=True, sharey=True, gridspec_kw={**columns, "bottom": 0.13, "top": 0.43}
        )
        for ax, roi in zip(lower, rois, strict=True):
            rows = ss_plot.filter_rows(participants, target=roi)
            ax.axline((0.0, 0.0), slope=1.0, zorder=0, **style.ZERO_LINE)
            ax.plot(rows["without_eye"], rows["with_eye"], "o", color=style.INK, markeredgewidth=0)
            ax.set(
                xlabel="β token slope\nwithout eye signals (dB)",
                ylabel=f"{style.ROI_LABELS[roi]} β token\nslope with eye signals (dB)",
            )
        style.letter(upper[0], "a")
        style.letter(lower[0], "b")
        return style.save_panel(fig, out, "token_response_eye_check")


def _draw_timing_scatter_panel(
    ax, lags_df: pd.DataFrame, rois_df: pd.DataFrame, band: str, roi: str, *, show_legend: bool
) -> None:
    """Participant lag vs motor baseline per hand: OLS fit and 0/-1 lines through the hand mean."""
    sub_lags = ss_plot.filter_rows(lags_df, band=band, representation="roi_pair", target=roi)
    for hand in const.COMMITMENT_TIMING_HANDS:
        pts = ss_plot.filter_rows(sub_lags, hand=hand)
        ok = pts["is_valid"].astype(bool) if not pts.empty else pd.Series(dtype=bool)
        if not ok.any():
            continue
        color = style.HAND_COLORS[hand]
        xv = pts.loc[ok, "motor_baseline_s"].to_numpy(dtype=float)
        yv = pts.loc[ok, "lag_s"].to_numpy(dtype=float)
        label = style.HAND_LABELS[hand] if show_legend else None
        ax.scatter(xv, yv, s=10, color=color, alpha=0.8, label=label)
        fit = ss_plot.filter_rows(rois_df, band=band, target=roi, hand=hand)
        if fit.empty or not np.isfinite(fit["slope"].iloc[0]):
            continue
        row = fit.iloc[0]
        grid = np.linspace(float(xv.min()), float(xv.max()), 20)
        ax.plot(grid, float(row["intercept"]) + float(row["slope"]) * grid, color=color, lw=1.0)
        mx = float(row["mean_baseline_s"])
        my = float(row["mean_lag_s"])
        ax.plot(grid, np.full_like(grid, my), color=color, ls="--", lw=0.6, alpha=0.7)
        ax.plot(grid, my - (grid - mx), color=color, ls=":", lw=0.7, alpha=0.7)
    ax.set(
        title=f"{style.BAND_SYMBOLS[band]} {style.ROI_LABELS[roi]}",
        xlabel="Motor baseline (s)",
    )


def commitment_timing_scatter_figure(layout: Layout, out: Path) -> tuple[Path, Path]:
    """Participant lag vs motor baseline scatter and press-lock slope summary across ROIs/PCs."""
    lags_df = ss_plot.load_rows(
        layout.table("commitment_timing", "participant_lags.tsv"),
        lock=const.COMMITMENT_TIMING_PRIMARY_LOCK,
    )
    rois_df = ss_plot.load_rows(
        layout.table("commitment_timing", "lag_regression_regional.tsv"),
        representation="roi_pair",
        lock=const.COMMITMENT_TIMING_PRIMARY_LOCK,
        null_slope=0.0,
    )
    pcs_df = ss_plot.load_rows(
        layout.table("commitment_timing", "lag_regression_pcs.tsv"),
        lock=const.COMMITMENT_TIMING_PRIMARY_LOCK,
        null_slope=0.0,
    )
    ref_lines = ((0.0, style.INK_MUTED, "--"), (-1.0, style.INK_GREY, ":"))
    with style.meg_style():
        fig = plt.figure(figsize=(7.2, 5.2))
        gs = fig.add_gridspec(2, 6, height_ratios=(1.0, 1.35))
        ax0 = None
        for col, (band, roi) in enumerate(style.REGIONAL_EXAMPLE_PANELS):
            ax = fig.add_subplot(gs[0, 2 * col : 2 * col + 2], sharex=ax0, sharey=ax0)
            if col == 0:
                ax0 = ax
            _draw_timing_scatter_panel(ax, lags_df, rois_df, band, roi, show_legend=col == 0)
            if col == 0:
                ax.set_ylabel("Curve lag on press lock (s)")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend()
                style.letter(ax, "a")
        ax_roi = fig.add_subplot(gs[1, 0:3])
        roi_shown = rois_df.loc[rois_df["slope"].notna()] if not rois_df.empty else rois_df
        roi_labels = [
            f"{style.BAND_SYMBOLS[r.band]} {style.ROI_LABELS[r.target]} "
            f"({style.HAND_LABELS[r.hand]})"
            for r in roi_shown.itertuples()
        ]
        ss_plot.plot_forest(
            ax_roi,
            roi_shown,
            roi_labels,
            "slope",
            low_col="slope_ci95_low",
            high_col="slope_ci95_high",
            colors=[style.HAND_COLORS[h] for h in roi_shown["hand"]],
            ref_lines=ref_lines,
        )
        ax_roi.set(xlabel="Lag vs baseline slope (s/s)", title="Regions of interest")
        style.letter(ax_roi, "b")
        ax_pc = fig.add_subplot(gs[1, 3:6])
        pc_shown = pcs_df.loc[pcs_df["slope"].notna()] if not pcs_df.empty else pcs_df
        pc_labels = [
            f"{style.BAND_SYMBOLS[r.band]} PC{int(r.component)} ({style.HAND_LABELS[r.hand]})"
            for r in pc_shown.itertuples()
        ]
        ss_plot.plot_forest(
            ax_pc,
            pc_shown,
            pc_labels,
            "slope",
            low_col="slope_ci95_low",
            high_col="slope_ci95_high",
            colors=[style.HAND_COLORS[h] for h in pc_shown["hand"]],
            ref_lines=ref_lines,
        )
        ax_pc.set(xlabel="Lag vs baseline slope (s/s)", title="Replicated PCs")
        style.letter(ax_pc, "c")
        return style.save_panel(fig, out, "commitment_timing_scatter")


def wholecortex_timing_slopes_figures(layout: Layout, out: Path, surfaces, sources) -> list[Path]:
    """Whole-cortex press-lock lag-vs-baseline slopes, one figure per representation and null."""
    reg = ss_plot.load_rows(
        layout.table("commitment_timing", "lag_regression_regional.tsv"),
        lock=const.COMMITMENT_TIMING_PRIMARY_LOCK,
    )
    maps = reg.loc[reg["reliable"].astype(bool)]
    groups = {
        f"{style.BAND_SYMBOLS[band]}\n{style.HAND_LABELS[hand]}": {"band": band, "hand": hand}
        for hand in const.COMMITMENT_TIMING_HANDS
        for band in const.BAND_NAMES
    }
    written: list[Path] = []
    for rep, rep_stem in (("region_360", "parcels"), ("pair_180", "pairs")):
        for null, null_stem, null_label in (
            (0.0, "press", "0 (press timing)"),
            (-1.0, "commitment", "−1 (commitment timing)"),
        ):
            rows = ss_plot.cluster_map_rows(
                ss_plot.filter_rows(maps, representation=rep, null_slope=null),
                "target",
                "slope",
                groups,
            )
            written += surface.save_surface_map(
                out,
                f"wholecortex_timing_slopes_{rep_stem}_{null_stem}",
                rows,
                surfaces,
                sources,
                f"Press-lock lag slope (s/s), tested against {null_label}",
            )
    return written


def choice_evidence_tests_figure(
    layout: Layout, naming: pd.DataFrame, out: Path
) -> tuple[Path, ...]:
    """Response to one token in Slow blocks before estimated commitment and after the press.

    One row per component named both "choice" and "evidence": slope of the score on the token
    direction by time from the token (a, d) before commitment and (b, e) after the press; (c, f)
    each participant's mean slope in the grey window at both moments, with their one-sample tests
    and the paired test. Draws nothing when no component carries both names.
    """
    primary = ss_plot.filter_rows(naming, gate_status="primary")
    names = primary.groupby(["band", "component"], sort=False)["assigned_quoted_label"].agg(set)
    pairs = [pair for pair, given in names.items() if given >= {"choice", "evidence"}]
    if not pairs:
        return ()
    curves, points, tests = (
        ss_plot.load_rows(layout.table("token_kernels", f"pc_token_response_{table}.tsv"))
        for table in ("curves", "participants", "tests")
    )
    periods, labels = const.TOKEN_RESPONSE_PERIODS, style.TOKEN_RESPONSE_LABELS
    with style.meg_style():
        height_mm = 48 * len(pairs) + 4
        fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, height_mm / 25.4), layout="none")
        # Panel boxes in mm: (left, width) of each column; rows from the top.
        columns = ((14, 46), (76, 46), (139, 43))
        axes = np.array(
            [
                [
                    fig.add_axes(
                        (
                            left / 183,
                            (height_mm - 40 - 48 * row_i) / height_mm,
                            width / 183,
                            35 / height_mm,
                        )
                    )
                    for left, width in columns
                ]
                for row_i in range(len(pairs))
            ]
        )
        for (band, comp), row in zip(pairs, axes, strict=True):
            terms = {"band": band, "component": comp}
            slope = f"{ss_plot.component_name(band, comp)} token slope"
            row[1].sharey(row[0])
            for ax, period, label in zip(row, periods, labels):
                curve = ss_plot.filter_rows(curves, period=period, **terms)
                ss_plot.plot_mean_curve(
                    ax,
                    curve,
                    "lag_s",
                    "mean_beta",
                    reference_lines=True,
                    color=style.SPEED_COLORS["Slow"],
                    linewidth=1.2,
                )
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.set_ylabel(f"{slope}\n{label} (a.u.)")
            ss_plot.plot_paired_levels(
                row[2],
                ss_plot.filter_rows(points, **terms),
                ss_plot.filter_rows(tests, **terms).set_index("period_or_contrast"),
                mean="mean",
                ylabel=f"{slope} (a.u.)",
                levels=periods,
                difference="_minus_".join(periods),
                labels=tuple(label.capitalize().replace(" ", "\n") for label in labels),
                p_col="p",
            )
            row[2].axhline(0.0, zorder=0, **style.ZERO_LINE)
        for ax in axes[:, :2].flat:
            ax.set_xlabel("Time from token (s)")
        for ax, text in zip(axes.flat, "abcdef"):
            style.letter(ax, text)
        return style.save_panel(fig, out, "choice_evidence_tests")


def choice_evidence_periods_figure(
    layout: Layout, naming: pd.DataFrame, out: Path
) -> tuple[Path, ...]:
    """Response to tokens and to the token lead before and after estimated commitment.

    One row per component named "choice", "evidence" or "movement": (a) slope of the score on the
    current token in each period, by time from the token; (b) slope on the token lead before it,
    averaged over 0 to 0.5 s. Draws nothing when no component carries such a name.
    """
    named = ss_plot.filter_rows(naming, gate_status="primary")
    ce_named = named.loc[named["candidate_label"].isin(("choice", "evidence"))]
    pairs = ss_plot.replicated_pairs(ce_named) if not ce_named.empty else []
    if not pairs:
        return ()
    curves = ss_plot.load_rows(
        layout.table("token_kernels", "regional_kernels_summary.tsv"), representation="pc"
    )
    clusters = ss_plot.load_rows(layout.table("token_kernels", "pc_kernels_clusters.tsv"))
    leads = ss_plot.load_rows(
        layout.table("token_kernels", "pc_choice_evidence_tests.tsv"), coefficient="lead"
    )
    periods = const.CHOICE_EVIDENCE_PERIODS
    labels = [style.CHOICE_EVIDENCE_PERIOD_LABELS[period] for period in periods]
    with style.meg_style():
        fig, axes = plt.subplots(
            len(pairs),
            len(periods) + 1,
            figsize=(style.WIDTH_DOUBLE_IN, 1.05 * len(pairs) + 0.5),
            sharex="col",
            squeeze=False,
            width_ratios=[1.0] * len(periods) + [1.4],
        )
        for (band, comp), row in zip(pairs, axes, strict=True):
            name = ss_plot.component_name(band, comp)
            terms = {"band": band, "component": comp}
            for ax, period in zip(row, periods):
                ax.sharey(row[0])
                curve = ss_plot.filter_rows(curves, period=period, **terms).sort_values("lag_s")
                ss_plot.plot_mean_curve(
                    ax,
                    curve,
                    "lag_s",
                    "mean_beta",
                    reference_lines=True,
                    color=style.CURVE_COLOR,
                    linewidth=None,
                )
            # After every curve of the row, so that the bars share one height.
            for ax, period in zip(row, periods):
                ss_plot.draw_cluster_bars(
                    ax, ss_plot.filter_rows(clusters, **terms), {period: style.INK}
                )
            for ax in row[1 : len(periods)]:
                ax.tick_params(labelleft=False)
            lead = ss_plot.filter_rows(leads, **terms).set_index("period").loc[list(periods)]
            plot_error_points(
                np.arange(len(periods)),
                lead["mean"],
                yerr=ss_plot.ci_errors(lead, "mean"),
                color=style.INK,
                capsize=0,
                ax=row[-1],
            )
            row[-1].axhline(0.0, zorder=0, **style.ZERO_LINE)
            for ax in row:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            row[0].set_ylabel(f"{name}\ntoken slope (a.u.)")
            row[-1].set_ylabel(f"{name}\nlead slope (a.u.)")
        for ax, label in zip(axes[0], labels):
            ax.set_title(label.replace("\n", " "))
        for ax in axes[-1, :-1]:
            ax.set_xlabel("Time from token (s)")
        axes[-1, -1].set(
            xlim=(-0.5, len(periods) - 0.5), xticks=range(len(periods)), xticklabels=labels
        )
        fig.align_ylabels(axes)
        style.letter(axes[0, 0], "a")
        style.letter(axes[0, -1], "b")
        return style.save_panel(fig, out, "choice_evidence_periods")


def _primary_pretrial_window(df: pd.DataFrame) -> pd.DataFrame:
    """Filter a pretrial-history table to the primary -0.5..-0.2 s window."""
    if df.empty:
        return df
    w0, w1 = const.PRETRIAL_PRIMARY_WINDOW_S
    return df.loc[
        np.isclose(df["window_start_s"].astype(float), w0)
        & np.isclose(df["window_end_s"].astype(float), w1)
    ]


def _plot_grouped_forest(
    ax,
    df: pd.DataFrame,
    y_keys: Sequence[str],
    y_labels: Sequence[str],
    key_col: str,
    contrasts: Sequence[str],
    *,
    val_col: str = "mean_beta",
    ci: bool = True,
    show_ylabels: bool = True,
) -> None:
    """Plot horizontal dot/whisker (or Cohen's dz stem) rows grouped by contrast color."""
    ax.axvline(0.0, color=style.INK_GREY, ls=":", lw=0.6)
    offsets = np.linspace(-0.16, 0.16, len(contrasts)) if len(contrasts) > 1 else [0.0]
    for contrast, off in zip(contrasts, offsets, strict=True):
        color = style.PRETRIAL_CONTRAST_COLORS[contrast]
        sub = ss_plot.filter_rows(df, contrast=contrast) if "contrast" in df else df
        by_key = sub.set_index(key_col) if not sub.empty else pd.DataFrame()
        for idx, key in enumerate(y_keys):
            if key not in by_key.index:
                continue
            row = by_key.loc[key]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            val = float(row[val_col])
            if not np.isfinite(val):
                continue
            y = idx + off
            if ci:
                ax.hlines(y, float(row["ci95_low"]), float(row["ci95_high"]), color=color, lw=0.9)
            else:
                ax.hlines(y, 0.0, val, color=color, lw=0.9, alpha=0.65)
            sig = np.isfinite(row["q_fdr"]) and float(row["q_fdr"]) < 0.05
            ax.scatter(
                [val],
                [y],
                s=14,
                facecolors=color if sig else "white",
                edgecolors=color,
                lw=0.8,
                zorder=3,
            )
    ax.set_yticks(range(len(y_keys)))
    if show_ylabels:
        ax.set_yticklabels(list(y_labels))
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.set_ylim(-0.55, max(len(y_keys) - 0.45, 0.55))
    ax.invert_yaxis()


def _band_forest_row(
    fig,
    gs,
    row: int,
    df: pd.DataFrame,
    keys: Sequence[str | int],
    labels: Sequence[str],
    key_col: str,
    contrasts: Sequence[str],
    xlabel: str,
    letter: str,
) -> None:
    """One forest column per frequency band with shared row labels."""
    axes = [fig.add_subplot(gs[row, 4 * i : 4 * i + 4]) for i in range(len(const.BAND_NAMES))]
    for ax, band in zip(axes, const.BAND_NAMES, strict=True):
        rows = ss_plot.filter_rows(df, band=band)
        _plot_grouped_forest(ax, rows, keys, labels, key_col, contrasts, show_ylabels=ax is axes[0])
        ax.set_title(style.BAND_SYMBOLS[band])
    axes[len(axes) // 2].set_xlabel(xlabel)
    style.letter(axes[0], letter)


def _pretrial_composite_figure(
    maps: pd.DataFrame,
    rois: pd.DataFrame,
    mid_df: pd.DataFrame,
    sent: pd.DataFrame,
    *,
    map_label: str,
    contrasts: Sequence[str],
    roi_xlabel: str,
    mid_spec: tuple[Sequence[Any], Sequence[str], str, str, Sequence[str]],
    mid_by_band: bool,
    out: Path,
    stem: str,
    surfaces,
    sources,
) -> tuple[Path, Path]:
    """One-GridSpec pretrial figure: 5-band maps, region x band grid, mid forest, dz sentinels."""
    n_bands, n_views = len(const.BAND_NAMES), len(style.CORTICAL_VIEWS)
    roi_keys, sent_keys = list(const.REGIONAL_ROI_STEMS), list(const.PRETRIAL_SENTINEL_NAMES)
    mid_keys, mid_labels, mid_key_col, mid_xlabel, mid_contrasts = mid_spec
    ratios = [*([0.62] * n_bands), 0.2, 2.8, 0.2 * len(mid_keys) + 0.75, 1.85]
    with style.meg_style():
        fig = plt.figure(figsize=(7.2, sum(ratios)))
        gs = fig.add_gridspec(len(ratios), 20, height_ratios=ratios)
        views = np.array(
            [
                [fig.add_subplot(gs[r, 5 * c : 5 * c + 5]) for c in range(n_views)]
                for r in range(n_bands)
            ]
        )
        rows = ss_plot.cluster_map_rows(maps, "target", "mean_beta", _band_groups())
        surface.render_surface_rows(fig, views, rows, surfaces, sources, map_label)
        style.letter(views[0, 0], "a")
        ax_key = fig.add_subplot(gs[n_bands, :])
        ax_key.axis("off")
        key = [
            Line2D(
                [],
                [],
                color=style.PRETRIAL_CONTRAST_COLORS[c],
                marker="o",
                ms=3.5,
                lw=0.9,
                label=style.PRETRIAL_CONTRAST_LABELS[c],
            )
            for c in contrasts
        ]
        ax_key.legend(handles=key, ncols=len(key), loc="center")
        _band_forest_row(
            fig,
            gs,
            n_bands + 1,
            rois,
            roi_keys,
            [style.ROI_LABELS[r] for r in roi_keys],
            "target",
            contrasts,
            roi_xlabel,
            "b",
        )
        mid_args = (mid_df, mid_keys, mid_labels, mid_key_col, mid_contrasts)
        if mid_by_band:
            _band_forest_row(fig, gs, n_bands + 2, *mid_args, mid_xlabel, "c")
        else:
            ax_mid = fig.add_subplot(gs[n_bands + 2, :])
            _plot_grouped_forest(ax_mid, *mid_args)
            ax_mid.set_xlabel(mid_xlabel)
            style.letter(ax_mid, "c")
        ax_sent = fig.add_subplot(gs[n_bands + 3, :])
        _plot_grouped_forest(
            ax_sent,
            sent,
            sent_keys,
            [style.PRETRIAL_SENTINEL_LABELS[s] for s in sent_keys],
            "sentinel",
            contrasts,
            val_col="cohens_dz",
            ci=False,
        )
        ax_sent.set(xlabel=r"Effect size (Cohen's $d_z$)", title="Eye and muscle signals")
        style.letter(ax_sent, "d")
        return style.save_panel(fig, out, stem)


def post_error_pretrial_figure(layout: Layout, out: Path, surfaces, sources) -> tuple[Path, Path]:
    """Post-error pretrial cortical maps, region/PC contrasts, and ocular/rim sentinels."""
    reg = _primary_pretrial_window(
        ss_plot.load_rows(layout.table("post_error_pretrial", "post_error_pretrial_regions.tsv"))
    )
    pcs = _primary_pretrial_window(
        ss_plot.load_rows(layout.table("post_error_pretrial", "post_error_pretrial_pcs.tsv"))
    )
    sent = _primary_pretrial_window(
        ss_plot.load_rows(layout.table("post_error_pretrial", "post_error_pretrial_sentinels.tsv"))
    )
    contrasts = ("post_error", "error_neighbors")
    maps = reg.loc[reg["representation"].eq("region_360") & reg["contrast"].eq("post_error")]
    rois = reg.loc[reg["representation"].eq("roi_360") & reg["contrast"].isin(contrasts)]
    sent_pe = sent.loc[sent["contrast"].isin(contrasts)]
    comps = [] if pcs.empty else sorted(int(c) for c in pcs["component"].unique())
    mid_spec = (
        comps,
        [f"PC{c}" for c in comps],
        "component",
        "Replicated component score difference (a.u.)",
        contrasts,
    )
    return _pretrial_composite_figure(
        maps,
        rois,
        pcs,
        sent_pe,
        map_label="Post-error power (dB)",
        contrasts=contrasts,
        roi_xlabel="Pretrial power difference, −0.5 to −0.2 s (dB)",
        mid_spec=mid_spec,
        mid_by_band=True,
        out=out,
        stem="post_error_pretrial",
        surfaces=surfaces,
        sources=sources,
    )


def previous_hand_carryover_figure(
    layout: Layout, out: Path, surfaces, sources
) -> tuple[Path, Path]:
    """Previous-hand hemispheric carryover maps, ROI slopes, Firth choice model, and sentinels."""
    tbl = _primary_pretrial_window(
        ss_plot.load_rows(layout.table("post_error_pretrial", "prev_hand_carryover_and_choice.tsv"))
    )
    sent = _primary_pretrial_window(
        ss_plot.load_rows(
            layout.table("post_error_pretrial", "post_error_pretrial_sentinels.tsv"),
            contrast="prev_hand",
        )
    )
    maps = tbl.loc[tbl["representation"].eq("pair_180")]
    rois = tbl.loc[tbl["representation"].eq("roi_pair")]
    choice = tbl.loc[tbl["representation"].eq("choice_firth")]
    sub_keys = list(const.PRETRIAL_CHOICE_SUBSETS)
    sub_labels = [style.CHOICE_SUBSET_LABELS[s] for s in sub_keys]
    mid_spec = (
        sub_keys,
        sub_labels,
        "subset",
        "Right choice on the same trial: log-odds per SD of M1/S1 β power (left − right)",
        ("right_choice",),
    )
    return _pretrial_composite_figure(
        maps,
        rois,
        choice,
        sent,
        map_label="Previous-hand carryover (dB)",
        contrasts=("prev_hand",),
        roi_xlabel="Previous Right − Left hand, L − R power (dB)",
        mid_spec=mid_spec,
        mid_by_band=False,
        out=out,
        stem="previous_hand_carryover",
        surfaces=surfaces,
        sources=sources,
    )


def _overlay_expanded_bounds(
    ax, prof: pd.DataFrame, conf: pd.DataFrame, py: pd.Series, pred: str, tgt: str
) -> None:
    """Overlay expanded-bounds urgency-rate scatter and dotted OLS line on ``ax``."""
    exp_cfg = const.INDIVIDUAL_DIFFS_EXPANDED_CONFIG
    exp = ss_plot.filter_rows(conf, fit_configuration=exp_cfg, predictor=pred, target=tgt)
    exp_x = ss_plot.filter_rows(
        prof, fit_configuration=exp_cfg, measure_kind="predictor", measure=pred
    ).set_index("subject")["value"]
    joined = pd.concat([exp_x.rename("x"), py.rename("y")], axis=1).dropna()
    if exp.empty or not bool(exp["available"].iloc[0]) or len(joined) < 2:
        return
    ex = joined["x"].to_numpy(dtype=float)
    ax.scatter(
        ex,
        joined["y"].to_numpy(dtype=float),
        s=11,
        marker="^",
        facecolors="none",
        edgecolors=style.SSM_RULE_COLORS["urgency"],
        lw=0.7,
    )
    er = exp.iloc[0]
    if np.isfinite(er["slope"]) and np.isfinite(er["intercept"]):
        egrid = np.linspace(float(ex.min()), float(ex.max()), 20)
        ax.plot(
            egrid,
            float(er["intercept"]) + float(er["slope"]) * egrid,
            color=style.SSM_RULE_COLORS["urgency"],
            lw=0.85,
            ls=":",
        )


def _draw_responder_cell(
    ax,
    prof: pd.DataFrame,
    conf: pd.DataFrame,
    pred: str,
    tgt: str,
    *,
    is_bottom: bool,
    is_left: bool,
) -> None:
    """Plot one predictor x target scatter cell with precomputed OLS line and LOO influence."""
    orig = ss_plot.filter_rows(conf, fit_configuration="original", predictor=pred, target=tgt)
    if orig.empty or not bool(orig["available"].iloc[0]):
        reason = "" if orig.empty else str(orig["unavailable_reason"].iloc[0])
        msg = style.INDIVIDUAL_UNAVAILABLE_LABELS.get(reason, "Unavailable")
        ax.text(
            0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, color=style.INK_MUTED
        )
        ax.set(xticks=[], yticks=[])
        if is_bottom:
            ax.set_xlabel(style.INDIVIDUAL_PREDICTOR_LABELS[pred])
        if is_left:
            ax.set_ylabel(
                f"{style.INDIVIDUAL_TARGET_LABELS[tgt]}\n{style.INDIVIDUAL_TARGET_UNITS[tgt]}"
            )
        return
    row = orig.iloc[0]
    px = ss_plot.filter_rows(
        prof, fit_configuration="original", measure_kind="predictor", measure=pred
    ).set_index("subject")["value"]
    py = ss_plot.filter_rows(
        prof, fit_configuration="original", measure_kind="target", measure=tgt
    ).set_index("subject")["value"]
    joined = pd.concat([px.rename("x"), py.rename("y")], axis=1).dropna()
    xv, yv = joined["x"].to_numpy(dtype=float), joined["y"].to_numpy(dtype=float)
    sig = np.isfinite(row["q_fdr"]) and float(row["q_fdr"]) < 0.05
    color = style.FIT_LINE_COLOR if sig else style.INK_SECONDARY
    ax.scatter(xv, yv, s=11, color=style.INK, alpha=0.8)
    if xv.size >= 2 and np.isfinite(row["slope"]) and np.isfinite(row["intercept"]):
        grid = np.linspace(float(xv.min()), float(xv.max()), 20)
        ax.plot(
            grid,
            float(row["intercept"]) + float(row["slope"]) * grid,
            color=color,
            lw=1.1,
            ls="-" if sig else "--",
        )
    if pred == "urgency_rate":
        _overlay_expanded_bounds(ax, prof, conf, py, pred, tgt)
    ax.set_title(
        f"slope {row['slope']:.2g} [{row['slope_ci95_low']:.2g}, {row['slope_ci95_high']:.2g}], "
        f"adjusted p = {row['q_fdr']:.2g}",
        color=color,
    )
    if is_bottom:
        ax.set_xlabel(style.INDIVIDUAL_PREDICTOR_LABELS[pred])
    if is_left:
        band = str(row["band"]) if pd.notna(row["band"]) else ""
        comp = row["component"]
        tag = f"{style.BAND_SYMBOLS[band]} PC{int(comp)}, " if band and pd.notna(comp) else ""
        ax.set_ylabel(
            f"{style.INDIVIDUAL_TARGET_LABELS[tgt]}\n{tag}{style.INDIVIDUAL_TARGET_UNITS[tgt]}"
        )


def responder_associations_figure(layout: Layout, out: Path) -> tuple[Path, Path]:
    """Confirmatory 4 x 3 scatter grid of neural targets vs behavioural predictors."""
    prof = ss_plot.load_rows(layout.table("individual_diffs", "individual_neural_profile.tsv"))
    conf = ss_plot.load_rows(layout.table("individual_diffs", "confirmatory_correlations.tsv"))
    n_rows = len(const.INDIVIDUAL_DIFFS_TARGETS)
    n_cols = len(const.INDIVIDUAL_DIFFS_PREDICTORS)
    with style.meg_style():
        fig = plt.figure(figsize=(7.2, 6.2))
        gs = fig.add_gridspec(n_rows, n_cols)
        for r_i, tgt in enumerate(const.INDIVIDUAL_DIFFS_TARGETS):
            for c_i, pred in enumerate(const.INDIVIDUAL_DIFFS_PREDICTORS):
                ax = fig.add_subplot(gs[r_i, c_i])
                _draw_responder_cell(
                    ax,
                    prof,
                    conf,
                    pred,
                    tgt,
                    is_bottom=r_i == n_rows - 1,
                    is_left=c_i == 0,
                )
                if c_i == 0:
                    style.letter(ax, chr(ord("a") + r_i))
        return style.save_panel(fig, out, "responder_associations")


def pretrial_responder_maps_figures(layout: Layout, out: Path, surfaces, sources) -> list[Path]:
    """Whole-cortex slope maps on the predictors, one figure per participant measure."""
    maps = ss_plot.load_rows(layout.table("individual_diffs", "regional_pretrial_correlations.tsv"))
    groups = {
        f"{style.BAND_SYMBOLS[band]}\n{style.INDIVIDUAL_PREDICTOR_SHORT[pred]}": {
            "band": band,
            "predictor": pred,
        }
        for pred in const.INDIVIDUAL_DIFFS_PREDICTORS
        for band in const.BAND_NAMES
    }
    written: list[Path] = []
    for rep, stem, label in (
        ("region_360", "pretrial_responder_maps_baseline", "Run-baseline power: slope t"),
        ("pair_180", "pretrial_responder_maps_kernel_drop", "Token-kernel drop: slope t"),
    ):
        rep_maps = ss_plot.filter_rows(maps, representation=rep)
        if not rep_maps.empty:
            rows = ss_plot.cluster_map_rows(rep_maps, "target", "t", groups)
            written += surface.save_surface_map(out, stem, rows, surfaces, sources, label)
    return written


def render_regional_figures(
    layout: Layout, steps: Steps, naming: pd.DataFrame, out: Path, surfaces, sources
) -> list[Path]:
    """Render trajectory geometry, tonic, feedback, pre-press, token-kernel, and timing figures."""
    written: list[Path] = []
    if layout.table("geometry_stats", "speed_clusters.tsv").exists():
        written += list(trajectory_speed_figure(layout, steps, out))
        written += list(trajectory_separation_figure(layout, steps, out))
        written += list(trajectory_turn_times_figure(layout, out))
    if layout.table("tonic", "regions.tsv").exists():
        written += tonic_baseline_figures(layout, out, surfaces, sources)
    if layout.table("feedback", "regional_feedback_maps.tsv").exists():
        written += feedback_figures(layout, naming, out, surfaces, sources)
    if layout.table("prepress_dt", "regional_logdt_maps.tsv").exists():
        written += prepress_and_decisive_figures(layout, out, surfaces, sources)
    if layout.table("token_kernels", "regional_kernels_summary.tsv").exists():
        written += list(token_response_figure(layout, out, surfaces, sources))
    if layout.table("token_kernels", "sentinel_kernels.tsv").exists():
        written += list(token_response_eye_check_figure(layout, out))
    if layout.table("token_kernels", "pc_choice_evidence_tests.tsv").exists():
        written += list(choice_evidence_tests_figure(layout, naming, out))
        written += list(choice_evidence_periods_figure(layout, naming, out))
    if layout.table("commitment_timing", "lag_regression_regional.tsv").exists():
        written += list(commitment_timing_scatter_figure(layout, out))
        written += wholecortex_timing_slopes_figures(layout, out, surfaces, sources)
    if layout.table("post_error_pretrial", "post_error_pretrial_regions.tsv").exists():
        written += list(post_error_pretrial_figure(layout, out, surfaces, sources))
    if layout.table("post_error_pretrial", "prev_hand_carryover_and_choice.tsv").exists():
        written += list(previous_hand_carryover_figure(layout, out, surfaces, sources))
    if layout.table("individual_diffs", "confirmatory_correlations.tsv").exists():
        written += list(responder_associations_figure(layout, out))
    if layout.table("individual_diffs", "regional_pretrial_correlations.tsv").exists():
        written += pretrial_responder_maps_figures(layout, out, surfaces, sources)
    return written
