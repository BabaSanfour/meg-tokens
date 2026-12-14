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


def render_regional_figures(
    layout: Layout, steps: Steps, naming: pd.DataFrame, out: Path, surfaces, sources
) -> list[Path]:
    """Render trajectory geometry, tonic baseline, feedback, and pre-press regional figures."""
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
    return written
