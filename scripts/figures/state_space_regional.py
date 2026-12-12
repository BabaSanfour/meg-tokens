"""State-space figures for trajectory geometry, tonic baselines, feedback, and pre-press DT."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from matplotlib.lines import Line2D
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
            ss_plot.plot_mean_ci(
                ax,
                rows["time_s"],
                rows[value],
                rows["ci95_low"],
                rows["ci95_high"],
                color=style.ROI_COLORS[roi],
                lw=0.95,
                label=style.ROI_LABELS[roi] if col == 0 else None,
            )
        ax.axhline(0.0, color=style.INK_GREY, ls=":", lw=0.6)
        ax.axvline(0.0, color=style.INK_GREY, ls="--", lw=0.7)
        ax.set(title=style.BAND_SYMBOLS[band], xlabel=xlabel)
        if col == 0:
            ax.set_ylabel(ylabel)
            ax.legend(frameon=False, fontsize=5.0, ncol=2)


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
    with style.apply_paper_panel_style():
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
                        "lw": 1.1,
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
                ax.legend(frameon=False, fontsize=5.5)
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
    ax.legend(frameon=False, fontsize=5.0)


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
    with style.apply_paper_panel_style():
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
                        "lw": 1.1,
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
                ax.legend(frameon=False, fontsize=5.5)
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
                    ax_auc.text(
                        col + offset, auc[col], marker, ha="center", va="bottom", fontsize=6
                    )
            ax_auc.set(
                xticks=x,
                xticklabels=[style.BAND_SYMBOLS[band] for band in bands],
                ylabel="Single-trial separation AUC",
            )
            ax_auc.legend(frameon=False, fontsize=5.5)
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
    with style.apply_paper_panel_style():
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
    with style.apply_paper_panel_style():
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
        axes[0].legend(handles=legend_handles, frameon=False, fontsize=5.5, loc="best")
        axes[0].set(xlabel="Fast − Slow (log10)", title="Planned regions")
        style.letter(axes[0], "a")
        if not pcs.empty:
            labels = [
                f"{style.BAND_SYMBOLS[r.band]} PC{int(r.component)}" for r in pcs.itertuples()
            ]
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
    with style.apply_paper_panel_style():
        n_cols = max(2, len(pcs) + 1)
        fig, axes = plt.subplots(1, n_cols, figsize=(7.2, 2.2), gridspec_kw={"wspace": 0.38})
        for col, (band, comp) in enumerate(pcs):
            ax = axes[col]
            for outcome in ("error", "correct"):
                rows = ss_plot.filter_rows(
                    curves, band=band, component=comp, condition_label=outcome
                ).sort_values("time_s")
                mean, half = rows["mean_score"], rows["within_ci95_half"]
                ss_plot.plot_mean_ci(
                    ax,
                    rows["time_s"],
                    mean,
                    mean - half,
                    mean + half,
                    color=style.OUTCOME_COLORS[outcome],
                    lw=1.1,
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
                ax.legend(frameon=False, fontsize=5.5)
                style.letter(ax, "a")
        ax_theta = axes[-1]
        if not theta.empty:
            labels = [
                f"{style.BAND_SYMBOLS[r.pc_band]} PC{int(r.component)}" for r in theta.itertuples()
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
    with style.apply_paper_panel_style():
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
    with style.apply_paper_panel_style():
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


def motor_visual_token_kernels_figure(layout: Layout, out: Path) -> tuple[Path, Path]:
    """Token-sensitivity kernels by period in motor/visual regions and 0-0.5 s ROI drop."""
    summary = ss_plot.load_rows(
        layout.table("token_kernels", "regional_kernels_summary.tsv"), representation="roi_pair"
    )
    curves = summary.loc[summary["period"].isin(const.TOKEN_KERNEL_PERIODS)]
    drops = summary.loc[
        summary["contrast"].eq("pre_minus_post_premove") & summary["window_start_s"].notna()
    ]
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(7.2, 5.0))
        top, bottom = fig.subfigures(2, 1, height_ratios=(1.0, 1.35))
        axes_top = top.subplots(1, len(style.TOKEN_KERNEL_EXAMPLE_PANELS), sharex=True)
        for col, (band, roi) in enumerate(style.TOKEN_KERNEL_EXAMPLE_PANELS):
            ax = axes_top[col]
            sub = ss_plot.filter_rows(curves, band=band, target=roi)
            for period in const.TOKEN_KERNEL_PERIODS:
                rows = ss_plot.filter_rows(sub, period=period).sort_values("lag_s")
                if rows.empty:
                    continue
                ss_plot.plot_mean_ci(
                    ax,
                    rows["lag_s"].to_numpy(dtype=float),
                    rows["mean_beta"].to_numpy(dtype=float),
                    rows["ci95_low"].to_numpy(dtype=float),
                    rows["ci95_high"].to_numpy(dtype=float),
                    color=style.TOKEN_PERIOD_COLORS[period],
                    lw=1.05,
                    label=style.TOKEN_PERIOD_LABELS[period] if col == 0 else None,
                )
            ax.axhline(0.0, color=style.INK_GREY, ls=":", lw=0.6)
            ax.axvline(0.0, color=style.INK_GREY, ls="--", lw=0.7)
            ax.set(
                title=f"{style.BAND_SYMBOLS[band]} {style.ROI_LABELS[roi]}",
                xlabel="Time from token (s)",
            )
            if col == 0:
                ax.set_ylabel("Left − Right token slope (dB)")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(frameon=False, fontsize=5.0)
                style.panel_label(ax, "a", offset_points=(-20.0, 6.0))
        ax_drop = bottom.subplots(1, 1)
        if not drops.empty:
            labels = [
                f"{style.BAND_SYMBOLS[r.band]} {style.ROI_LABELS[r.target]}"
                for r in drops.itertuples()
            ]
            ss_plot.plot_forest(ax_drop, drops, labels, "mean_beta")
        ax_drop.set_xlabel("0–0.5 s pre − post_premove drop (dB)")
        style.panel_label(ax_drop, "b", offset_points=(-20.0, 6.0))
        return style.save_panel(fig, out, "motor_visual_token_kernels")


def wholecortex_kernel_drop_figure(
    layout: Layout, out: Path, surfaces, sources
) -> tuple[Path, Path]:
    """Whole-cortex 0-0.5 s pre minus post_premove token-kernel drop across bands."""
    summary = ss_plot.load_rows(
        layout.table("token_kernels", "regional_kernels_summary.tsv"),
        contrast="pre_minus_post_premove",
    )
    maps = summary.loc[
        summary["window_start_s"].notna()
        & summary["representation"].isin(("region_360", "pair_180"))
    ]
    groups = {
        f"{style.BAND_SYMBOLS[band]}\n{style.REPRESENTATION_LABELS[rep]}": {
            "band": band,
            "representation": rep,
        }
        for band in const.BAND_NAMES
        for rep in ("region_360", "pair_180")
    }
    rows = ss_plot.cluster_map_rows(maps, "target", "mean_beta", groups)
    return surface.save_surface_map(
        out, "wholecortex_kernel_drop", rows, surfaces, sources, "0–0.5 s token-kernel drop (dB)"
    )


def sentinel_token_kernels_figure(layout: Layout, out: Path) -> tuple[Path, Path]:
    """Standalone eye-movement and occipital-rim muscle sentinel token kernels."""
    sentinels = ss_plot.load_rows(layout.table("token_kernels", "sentinel_kernels.tsv"))
    with style.apply_paper_panel_style():
        fig, axes = plt.subplots(1, len(const.SENTINEL_NAMES), figsize=(7.2, 2.3), sharex=True)
        for col, name in enumerate(const.SENTINEL_NAMES):
            ax = axes[col]
            sub = ss_plot.filter_rows(sentinels, sentinel=name)
            for period in const.TOKEN_KERNEL_PERIODS:
                rows = ss_plot.filter_rows(sub, period=period).sort_values("lag_s")
                if rows.empty:
                    continue
                ss_plot.plot_mean_ci(
                    ax,
                    rows["lag_s"].to_numpy(dtype=float),
                    rows["mean_beta"].to_numpy(dtype=float),
                    rows["ci95_low"].to_numpy(dtype=float),
                    rows["ci95_high"].to_numpy(dtype=float),
                    color=style.TOKEN_PERIOD_COLORS[period],
                    lw=1.0,
                    label=style.TOKEN_PERIOD_LABELS[period] if col == 0 else None,
                )
            ax.axhline(0.0, color=style.INK_GREY, ls=":", lw=0.6)
            ax.axvline(0.0, color=style.INK_GREY, ls="--", lw=0.7)
            ax.set(title=style.SENTINEL_LABELS[name], xlabel="Time from token (s)")
            if col == 0:
                ax.set_ylabel("Sentinel token slope")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(frameon=False, fontsize=4.8)
        return style.save_panel(fig, out, "sentinel_token_kernels")


def _plot_timing_forest(ax, table: pd.DataFrame, labels: Sequence[str]) -> None:
    """Slope estimates and Student-t 95% CIs against press (0) and commitment (-1) lines."""
    ax.axvline(0.0, color=style.INK_MUTED, ls="--", lw=0.7)
    ax.axvline(-1.0, color=style.INK_GREY, ls=":", lw=0.8)
    if table.empty:
        return
    y = np.arange(len(table))
    colors = [style.HAND_COLORS[h] for h in table["hand"]]
    ax.hlines(y, table["slope_ci95_low"], table["slope_ci95_high"], color=colors, lw=1.0)
    filled = table["q_fdr"].lt(const.FDR_ALPHA).fillna(False).to_numpy(dtype=bool)
    faces = [c if ok else style.SURFACE for c, ok in zip(colors, filled, strict=True)]
    ax.scatter(table["slope"], y, facecolor=faces, edgecolor=colors, s=14, zorder=3)
    ax.set(yticks=y, yticklabels=labels, ylim=(len(table) - 0.5, -0.5))


def _draw_timing_scatter_panel(
    ax, lags_df: pd.DataFrame, rois_df: pd.DataFrame, band: str, roi: str, *, show_legend: bool
) -> None:
    """Participant lag vs motor baseline scatter with OLS fits and 0/-1 reference lines."""
    sub_lags = ss_plot.filter_rows(lags_df, band=band, representation="roi_pair", target=roi)
    valid_x: list[np.ndarray] = []
    valid_y: list[np.ndarray] = []
    for hand in const.COMMITMENT_TIMING_HANDS:
        pts = ss_plot.filter_rows(sub_lags, hand=hand)
        ok = pts["is_valid"].astype(bool) if not pts.empty else pd.Series(dtype=bool)
        if not ok.any():
            continue
        xv = pts.loc[ok, "motor_baseline_s"].to_numpy(dtype=float)
        yv = pts.loc[ok, "lag_s"].to_numpy(dtype=float)
        valid_x.append(xv)
        valid_y.append(yv)
        ax.scatter(
            xv,
            yv,
            s=10,
            color=style.HAND_COLORS[hand],
            alpha=0.8,
            label=style.HAND_LABELS[hand] if show_legend else None,
        )
        fit = ss_plot.filter_rows(rois_df, band=band, target=roi, hand=hand)
        if not fit.empty and np.isfinite(fit["slope"].iloc[0]):
            grid = np.linspace(float(xv.min()), float(xv.max()), 20)
            line = float(fit["intercept"].iloc[0]) + float(fit["slope"].iloc[0]) * grid
            ax.plot(grid, line, color=style.HAND_COLORS[hand], lw=1.0)
    if valid_x:
        all_x, all_y = np.concatenate(valid_x), np.concatenate(valid_y)
        grid = np.linspace(float(all_x.min()), float(all_x.max()), 20)
        mx, my = float(np.mean(all_x)), float(np.mean(all_y))
        ax.plot(grid, np.full_like(grid, my), color=style.INK_MUTED, ls="--", lw=0.7)
        ax.plot(grid, my - (grid - mx), color=style.INK_GREY, ls=":", lw=0.8)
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
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(7.2, 5.2))
        top, bottom = fig.subfigures(2, 1, height_ratios=(1.0, 1.35))
        axes_top = top.subplots(1, len(style.TIMING_SCATTER_PANELS), sharex=True, sharey=True)
        for col, (band, roi) in enumerate(style.TIMING_SCATTER_PANELS):
            ax = axes_top[col]
            _draw_timing_scatter_panel(ax, lags_df, rois_df, band, roi, show_legend=col == 0)
            if col == 0:
                ax.set_ylabel("Curve lag on press lock (s)")
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(frameon=False, fontsize=5.0)
                style.panel_label(ax, "a", offset_points=(-20.0, 6.0))
        ax_roi, ax_pc = bottom.subplots(1, 2)
        roi_shown = rois_df.loc[rois_df["slope"].notna()] if not rois_df.empty else rois_df
        roi_labels = [
            f"{style.BAND_SYMBOLS[r.band]} {style.ROI_LABELS[r.target]} ({style.HAND_LABELS[r.hand]})"
            for r in roi_shown.itertuples()
        ]
        _plot_timing_forest(ax_roi, roi_shown, roi_labels)
        ax_roi.set(xlabel="Lag vs baseline slope (s/s)", title="Planned regions")
        style.panel_label(ax_roi, "b", offset_points=(-20.0, 6.0))
        pc_shown = pcs_df.loc[pcs_df["slope"].notna()] if not pcs_df.empty else pcs_df
        pc_labels = [
            f"{style.BAND_SYMBOLS[r.band]} PC{int(r.component)} ({style.HAND_LABELS[r.hand]})"
            for r in pc_shown.itertuples()
        ]
        _plot_timing_forest(ax_pc, pc_shown, pc_labels)
        ax_pc.set(xlabel="Lag vs baseline slope (s/s)", title="Replicated PCs")
        style.panel_label(ax_pc, "c", offset_points=(-20.0, 6.0))
        return style.save_panel(fig, out, "commitment_timing_scatter")


def wholecortex_timing_slopes_figure(
    layout: Layout, out: Path, surfaces, sources
) -> tuple[Path, Path]:
    """Whole-cortex press-lock lag-vs-baseline slopes across bands, representations, and hands."""
    reg = ss_plot.load_rows(
        layout.table("commitment_timing", "lag_regression_regional.tsv"),
        lock=const.COMMITMENT_TIMING_PRIMARY_LOCK,
    )
    maps = reg.loc[
        reg["representation"].isin(("region_360", "pair_180"))
        & reg["hand"].isin(const.COMMITMENT_TIMING_HANDS)
        & reg["reliable"].astype(bool)
    ]
    if not maps.empty:
        maps = maps.sort_values("cluster_q_fdr", na_position="last").drop_duplicates(
            ["band", "representation", "hand", "target"]
        )
    rep_lbl = {
        "region_360": style.REPRESENTATION_LABELS["region_360"],
        "pair_180": style.REPRESENTATION_LABELS["pair_180_ci"],
    }
    groups = {
        f"{style.BAND_SYMBOLS[band]}\n{rep_lbl[rep]} · {style.HAND_LABELS[hand]}": {
            "band": band,
            "representation": rep,
            "hand": hand,
        }
        for band in const.BAND_NAMES
        for rep in ("region_360", "pair_180")
        for hand in const.COMMITMENT_TIMING_HANDS
    }
    rows = ss_plot.cluster_map_rows(maps, "target", "slope", groups)
    return surface.save_surface_map(
        out,
        "wholecortex_timing_slopes",
        rows,
        surfaces,
        sources,
        "Press-lock lag vs baseline slope (s/s)",
    )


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
        written += list(motor_visual_token_kernels_figure(layout, out))
        written += list(wholecortex_kernel_drop_figure(layout, out, surfaces, sources))
    if layout.table("token_kernels", "sentinel_kernels.tsv").exists():
        written += list(sentinel_token_kernels_figure(layout, out))
    if layout.table("commitment_timing", "lag_regression_regional.tsv").exists():
        written += list(commitment_timing_scatter_figure(layout, out))
        written += list(wholecortex_timing_slopes_figure(layout, out, surfaces, sources))
    return written
