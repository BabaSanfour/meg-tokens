"""State-space figures for separation, evidence-signal fits and cortical lateralization."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from coco_pipe.dim_reduction import apply_pca_score_baseline, window_mask
import h5py
from matplotlib.axes import Axes
from matplotlib.colors import Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
from matplotlib.transforms import blended_transform_factory
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from meg_tokens.behavior.math.inference import t_confidence_interval, within_participant_ci95
from meg_tokens.core import constants as const
from meg_tokens.io import (
    StateSpaceAnalysisLayout as Layout,
    StateSpaceLayout as Steps,
    index_by_name,
    load_table,
)
from meg_tokens.reports import style, surface
from behavior_figure1 import (
    CLASS,
    GREY,
    LIGHT,
    harmonize_text,
    legend_row,
    letter,
    paper_style,
    significance_marker,
)

DF = pd.DataFrame
Pair = tuple[str, int]
LOCK_LABELS = {"decision": "Commitment", "enter": "Press", "decision_minus_enter": "Difference"}
REGRESSORS = {
    "spd_spatial": ("Success probability", style.SPEED_COLORS["Slow"]),
    "e_filt_spatial": ("Low-pass filtered evidence", style.SPEED_COLORS["Fast"]),
}
ROI_LABELS = {"M1_S1": "M1/S1", "PMd": "PMd", "visual": "Visual cortex"}
FRAME_LABELS = {
    "evidence_window": "Side leading at commitment",
    "leading_timevarying": "Side leading at each sample",
    "token_by_token": "Current token side",
}
HEMISPHERE_LABELS = {
    "unflipped": "Cortical parcels",
    "contra": "Contralateral",
    "ipsi": "Ipsilateral",
    "contra_minus_ipsi": "Contralateral − ipsilateral",
    "bilateral": "Bilateral",
}
SLOPE_LABEL = "Slope on log\ndecision time (a.u.)"


def _where(df: DF, **eq: Any) -> DF:
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    for col, val in eq.items():
        mask &= df[col].eq(val)
    return df.loc[mask]


def _component(naming_df: DF, band: str, comp: int) -> tuple[str, float]:
    """Title ("β PC1", with the assigned name in quotes) and display sign of one component."""
    sub = _where(naming_df, band=band, component=comp)
    labels = [
        f'"{lbl}"'
        for lbl in _where(sub, gate_status="primary")["assigned_quoted_label"].dropna().astype(str)
        if lbl
    ]
    title = " ".join([f"{style.BAND_SYMBOLS.get(band, band)} PC{comp}", " / ".join(labels)])
    sign = float(sub["display_sign"].iloc[0]) if not sub.empty else 1.0
    return title.strip(), sign


def _replicated_pairs(naming_df: DF) -> list[Pair]:
    sub = _where(naming_df, replicated=True).drop_duplicates(["band", "component"])
    order = {b: i for i, b in enumerate(const.BAND_NAMES)}
    return sorted(
        [(str(r.band), int(r.component)) for r in sub.itertuples(index=False)],
        key=lambda item: (order.get(item[0], 99), item[1]),
    )


def _condition_curves(
    ax: Axes, times: np.ndarray, curves: Sequence[tuple[np.ndarray, dict]]
) -> None:
    """Mean curves with within-participant 95% CI bands (Cousineau–Morey) across the curves.

    Each curve is a (participants × time) array with its line keywords (color, ls, label).
    """
    stack = np.stack([vals for vals, _ in curves], axis=1)
    half = within_participant_ci95(stack)
    with np.errstate(all="ignore"):
        means = np.nanmean(stack, axis=0)
    for mean, hw, (_, kw) in zip(means, half, curves, strict=True):
        ax.plot(times, mean, **kw)
        ax.fill_between(times, mean - hw, mean + hw, color=kw["color"], alpha=0.14, lw=0)


def _draw_cluster_bars(ax: Axes, clusters_df: DF, colors: dict[str, str]) -> None:
    if clusters_df.empty:
        return
    sig = clusters_df.loc[
        clusters_df["q_fdr"].lt(const.FDR_ALPHA) & clusters_df["p_cluster"].lt(const.FDR_ALPHA)
    ]
    ymin, ymax = ax.get_ylim()
    span = ymax - ymin
    for row_i, (contrast, col) in enumerate(colors.items()):
        y_bar = ymin + (0.04 + 0.035 * row_i) * span
        for row in sig.loc[sig["contrast"] == contrast].itertuples(index=False):
            ax.plot([row.t_start_s, row.t_end_s], [y_bar, y_bar], color=col, lw=1.8)


def _matched_bin_lines(ax: Axes, bins_df: DF, *, by_speed: bool = False) -> np.ndarray:
    """Fast and Slow means per matched decision-time bin, within-participant 95% CI bars.

    Uses the participants with a value in every bin for both blocks; x is each bin's mean
    decision time, calculated per block when by_speed is true. Returns (participants, speed, bin).
    """
    scores = bins_df.pivot(index="subject", columns=["speed", "bin"], values="mean_score")
    scores = scores.dropna()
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


def _mean_ci_point(ax: Axes, x: float, mean: float, low: float, high: float, p: float) -> None:
    """Group mean with its 95% CI and the significance marker of ``p`` above it."""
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
        significance_marker(p),
        (x, high),
        xytext=(0, 2),
        textcoords="offset points",
        ha="center",
        va="bottom",
    )


def _speed_key() -> list[tuple[dict[str, Any], str]]:
    return [({"color": style.SPEED_COLORS[sp], "lw": 1.2}, sp) for sp in const.TASK_CONDITIONS]


def _paired_slopes(ax: Axes, slopes: DF, tests: DF) -> None:
    """Participant slopes at commitment and press, with their paired comparison."""
    levels = ["commit_level", "press_level"]
    wide = slopes.reindex(columns=levels).to_numpy(dtype=float)
    ax.plot([0, 1], wide.T, color=GREY, lw=0.4, alpha=0.6, marker="o", ms=2.2, mew=0)
    for x, level in zip((-0.3, 1.3), levels, strict=True):
        row = tests.loc[level]
        _mean_ci_point(
            ax, x, row["mean_beta_log_dt"], row["ci95_low"], row["ci95_high"], row["p_holm"]
        )
    y_lo, y_hi = ax.get_ylim()
    span = y_hi - y_lo
    top = y_hi + 0.08 * span
    ax.plot([0, 0, 1, 1], [top - 0.03 * span, top, top, top - 0.03 * span], color="black", lw=0.6)
    ax.text(
        0.5,
        top,
        significance_marker(tests.loc["commit_minus_press", "p_holm"]),
        ha="center",
        va="bottom",
    )
    ax.set(
        ylim=(y_lo, top + 0.15 * span),
        xlim=(-0.6, 1.6),
        xticks=[0, 1],
        xticklabels=["Commitment", "Press"],
        ylabel=SLOPE_LABEL,
    )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))


def _forest(ax: Axes, table: DF, labels: Sequence[str], value: str, passed: pd.Series) -> None:
    """Draw means with Student-t 95% confidence intervals and filled markers for passers."""
    y = np.arange(len(table))
    ax.axvline(0.0, color=style.INK_MUTED, ls="--", lw=0.7)
    ax.hlines(y, table["ci95_low"], table["ci95_high"], color=style.INK)
    ax.scatter(
        table[value],
        y,
        facecolor=np.where(passed, style.INK, style.SURFACE),
        edgecolor=style.INK,
        s=14,
        zorder=3,
    )
    ax.set(yticks=y, yticklabels=labels, ylim=(len(table) - 0.5, -0.5))


def _cluster_values(table: DF, value: str) -> pd.Series:
    """Values for member pairs of clusters meeting both significance criteria."""
    pairs = table.loc[
        table["p_cluster"].lt(const.FDR_ALPHA) & table["q_fdr"].lt(const.FDR_ALPHA)
    ].sort_values("p_cluster")
    pairs = pairs.assign(pairs=pairs["pairs"].astype("string").str.split(";")).explode("pairs")
    return pairs.drop_duplicates("pairs").set_index("pairs")[value]


def _surface_rows(fig, axes, rows, surfaces, sources, label: str) -> None:
    """Four views per row, with a common colour scale in the measure's units."""
    stems = pd.Index(sources).str.extract(r"^[LR]_(.+)_ROI-[lr]h$", expand=False)
    values = [
        vals.reindex(sources).fillna(pd.Series(vals.reindex(stems).to_numpy(), index=sources))
        for _, vals in rows
    ]
    colors = np.asarray(values, dtype=float)
    lim = np.max(np.abs(colors), where=np.isfinite(colors), initial=0.0) or 1.0
    scale = plt.cm.ScalarMappable(norm=Normalize(-lim, lim), cmap=surface.LOADING_CMAP)
    for view_axes, (title, _), vals in zip(axes, rows, colors, strict=True):
        rgb = scale.to_rgba(vals)[..., :3]
        rgb[~np.isfinite(vals)] = np.nan
        for ax, (hemi, medial) in zip(view_axes, surface.VIEWS, strict=True):
            surface.side_view(ax, surfaces, rgb, hemi, medial=medial)
        view_axes[0].text(0, 0.5, title, ha="right", va="center", transform=view_axes[0].transAxes)
    fig.colorbar(scale, ax=axes.ravel().tolist(), label=label, shrink=0.65)


def separation_figure(layout: Layout, steps: Steps, naming: DF, out: Path, press_s: float):
    table = load_table(layout.table("timecourses", "separation_scaling.tsv"))
    pairs = _replicated_pairs(naming)
    if not pairs:
        return []
    titles = [_component(naming, b, c)[0] for b, c in pairs]
    levels, gaps = ["urgency_band", "urgency_component"], ["choice_band", "choice_component"]
    wide = table.pivot(index=levels, columns=gaps)
    slopes, qs = (
        wide[col].reindex(index=pairs, columns=pairs).to_numpy() for col in ("mean_slope", "q_fdr")
    )
    primary = _where(naming, gate_status="primary")[["band", "component", "candidate_label"]]
    urg = _where(primary, candidate_label="urgency")
    named = table
    for keys, name in ((levels, "urgency"), (gaps, "choice")):
        keep = _where(primary, candidate_label=name)[["band", "component"]]
        named = named.merge(keep.set_axis(keys, axis=1), on=keys)
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(
            1, 1 + (not urg.empty) + (not named.empty), panel_height_in=2.9
        )
        panels = iter(axes[0])
        if not urg.empty:
            row = urg.iloc[0]
            band, comp = str(row["band"]), int(row["component"])
            title, sign = _component(naming, band, comp)
            with h5py.File(steps.pca_band(band=band), "r") as handle:
                grp = handle["projections/decision"]
                times, idx = grp["times"][:], index_by_name(grp["class12_names"])
                scores = sign * grp["class12_scores"][:, :, :, comp - 1]
            ax = next(panels)
            ax.axvspan(0, press_s, color=style.INK_MUTED, alpha=0.15, lw=0)
            curves = [
                (
                    scores[:, [idx[f"{sp}-{cls}-{sd}"] for sp in const.TASK_CONDITION_KEYS]].mean(
                        1
                    ),
                    {
                        "color": CLASS[cls],
                        "ls": style.SIDE_LINESTYLES[sd],
                        "label": f"{cls.capitalize()} · {sd.capitalize()}",
                    },
                )
                for cls in const.TRIAL_CLASSES
                for sd in const.SIDE_LABELS
            ]
            _condition_curves(ax, times, curves)
            ax.set(title=title, xlabel="Time (s)", ylabel="Score (a.u.)")
            ax.legend(ncols=2, fontsize=5)
        ax = next(panels)
        finite = np.abs(slopes[np.isfinite(slopes)])
        lim = (np.percentile(finite, 98) if finite.size else 0.0) or 1.0
        im = ax.imshow(slopes, cmap=surface.LOADING_CMAP, vmin=-lim, vmax=lim)
        row_i, col_i = np.nonzero(qs < const.FDR_ALPHA)
        ax.scatter(col_i, row_i, s=4, color=style.INK, lw=0)
        ax.set(xlabel="Separation (Right − Left)", ylabel="Level (mean of Right and Left)")
        ax.set_xticks(range(len(titles)), titles, rotation=90)
        ax.set_yticks(range(len(titles)), titles)
        fig.colorbar(im, ax=ax, label="Slope of separation on level", shrink=0.65, extend="both")
        if not named.empty:
            ax = next(panels)
            pair_labels = [
                f"{_component(naming, b, c)[0]} → {_component(naming, d, e)[0]}"
                for b, c, d, e in named[[*levels, *gaps]].itertuples(index=False, name=None)
            ]
            _forest(ax, named, pair_labels, "mean_slope", named["q_fdr"].lt(const.FDR_ALPHA))
            ax.set_xlabel("Slope (95% CI)")
        return style.save_panel(fig, out, "separation_vs_level")


def class_paths_figure(
    layout: Layout, out: Path, cell: str, *, smooth_s: float = 0.2
) -> list[Path]:
    axes = load_table(layout.table("trajectories", "class_paths_3d_axes.tsv", cell))
    if axes.empty:
        return []
    written = []
    with h5py.File(layout.table("trajectories", "class_paths_3d.h5", cell), "r") as handle:
        for row in axes.itertuples(index=False):
            grp = handle[row.band]
            times, paths = grp["times"][:], grp["paths"][:][..., [0, 2, 1]]
            span = int(round(smooth_s / np.median(np.diff(times))))
            if span > 1:
                paths = uniform_filter1d(paths, span, axis=1, mode="nearest")
            with paper_style():
                fig = plt.figure(figsize=(4.7, 4.2))
                ax = fig.add_axes((0.02, 0.16, 0.92, 0.80), projection="3d", computed_zorder=False)
                limits = [np.zeros((1, 3))]
                for name, path, first, press, clipped in zip(
                    grp["class_names"].asstr()[:],
                    paths,
                    grp["t_first_token_s"][:],
                    grp["t_press_s"][:],
                    grp["first_token_clipped"][:],
                    strict=True,
                ):
                    if not np.isfinite(path).any() or not np.isfinite(first + press):
                        continue
                    cls, side = name.split("-")
                    lo = 0 if clipped else np.argmin(np.abs(times - first))
                    hi = np.argmin(np.abs(times - press))
                    t = times[lo : hi + 1]
                    scores = pd.DataFrame(path[lo : hi + 1].T)
                    xy = apply_pca_score_baseline(t, scores, n_points=1).to_numpy().T
                    limits.append(xy)
                    rgb = to_rgb(CLASS[cls])
                    segments = np.stack([xy[:-1], xy[1:]], axis=1)
                    alpha = np.linspace(0.25, 1, len(segments)) ** 1.2
                    keep = np.ones(len(segments), dtype=bool)
                    if side == "left":
                        keep = ((t[:-1] - t[0]) // 0.04) % 2 == 0
                    ax.add_collection3d(
                        Line3DCollection(
                            segments[keep],
                            colors=[(*rgb, a) for a in alpha[keep]],
                            lw=1.2,
                        )
                    )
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
                classes = [({"color": co}, c.capitalize()) for c, co in CLASS.items()]
                sides = [
                    ({"ls": ls, "color": style.INK}, s.title())
                    for s, ls in style.SIDE_LINESTYLES.items()
                ]
                events = [
                    ({"lw": 0, "marker": m, "color": style.INK}, name)
                    for m, name in (("s", "Origin"), ("o", "Commitment"), ("D", "Press"))
                ]
                legend_row(fig, [("Class", classes), ("Choice", sides)], y=0.08)
                legend_row(fig, [("", events)], y=0.04)
                stem = "class_paths_3d" + (f"_{row.band}" if len(axes) > 1 else "")
                written.extend(style.save_panel(fig, out, stem))
    return written


def evidence_comparison_figure(layout: Layout, naming: DF, out: Path, surfaces, sources):
    cv = _where(
        load_table(layout.table("evidence_regressors", "single_regressor_cv_r2.tsv")),
        lag_mode="nested",
    )
    contrasts = _where(
        load_table(layout.table("evidence_regressors", "cv_r2_comparison.tsv")),
        model_a="e_filt",
        model_b="spd",
    )
    regional = _where(
        load_table(layout.table("evidence_regressors", "regional_180pair_clusters.tsv")),
        model_contrast="e_filt_vs_spd",
    )
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(style.WIDTH_DOUBLE_IN, 5.8))
        top, bottom = fig.subfigures(2, 1, height_ratios=(1, 1))
        axs = top.subplots(1, 3)
        for ax, (reg, (name, _)) in zip(axs, REGRESSORS.items()):
            rows = _where(cv, regressor=reg)
            labels = [_component(naming, r.band, r.component)[0] for r in rows.itertuples()]
            _forest(ax, rows, labels, "mean_cv_r2", rows["passed"])
            ax.set(title=name, xlabel="Cross-validated R²")
        labels = [
            f"{style.BAND_SYMBOLS[r.band]} {ROI_LABELS.get(r.target, r.target)}"
            for r in contrasts.itertuples()
        ]
        _forest(axs[2], contrasts, labels, "mean_delta_r2", contrasts["q_fdr"].lt(const.FDR_ALPHA))
        axs[2].set(title="Filtered evidence − success probability", xlabel="Difference in R²")
        rows = [
            (style.BAND_SYMBOLS[b], _cluster_values(_where(regional, band=b), "mean_delta_r2"))
            for b in const.BAND_NAMES
        ]
        views = bottom.subplots(len(rows), len(surface.VIEWS), squeeze=False)
        _surface_rows(bottom, views, rows, surfaces, sources, "Difference in R²")
        return style.save_panel(fig, out, "filtered_evidence_vs_success_probability")


def roi_lateralization_figure(
    layout: Layout, naming: DF, out: Path, press_s: float, *, motor: bool
):
    curves = load_table(layout.table("lateralization", "planned_roi_curves.tsv"))
    summary = load_table(layout.table("lateralization", "planned_roi_summary.tsv"))
    alignment = load_table(layout.table("lateralization", "lateralization_vs_pc_corr.tsv"))
    if motor:
        specs = [("beta", "choice", roi) for roi in const.MOTOR_BETA_ROIS]
        stem = "motor_choice_lateralization"
    else:
        specs = [("alpha", frame, "visual") for frame in const.STIMULUS_MODES[:3]]
        stem = "visual_stimulus_lateralization"
    bar_colors = {"balanced_vs_zero": style.INK, "fast_minus_slow": style.SPEED_COLORS["Fast"]}
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(len(specs), 3, panel_height_in=1.55)
        for row_i, (band, frame, roi) in enumerate(specs):
            for ax, lock in zip(axes[row_i, :2], ("decision", "enter"), strict=True):
                terms = dict(band=band, frame=frame, roi_group=roi, lock=lock)
                d = _where(curves, **terms)
                if lock == "decision":
                    ax.axvspan(0, press_s, color=style.INK_MUTED, alpha=0.15, lw=0)
                ax.axvline(0, color=style.INK_MUTED, ls=":", lw=0.7)
                ax.plot(d["time_s"], d["mean_diff_db"], color=style.INK)
                ax.fill_between(
                    d["time_s"], d["ci95_low"], d["ci95_high"], color=style.INK, alpha=0.15
                )
                _draw_cluster_bars(ax, _where(summary, **terms), bar_colors)
                title = ROI_LABELS[roi] if motor else FRAME_LABELS[frame]
                ax.set(
                    title=f"{title} · {LOCK_LABELS[lock]}",
                    xlabel="Time (s)",
                    ylabel="Lateralization (dB)",
                )
            ax = axes[row_i, 2]
            d = _where(alignment, roi_band=band, roi_group=roi, frame=frame)
            if d.empty:
                ax.set_axis_off()
                continue
            labels = [_component(naming, r.pc_band, r.component)[0] for r in d.itertuples()]
            _forest(ax, d, labels, "mean_r", d["q_fdr"].lt(const.FDR_ALPHA))
            ax.set(xlim=(-1, 1), xlabel="Correlation with component (r)")
        key = [
            Line2D([], [], color=color, label=label)
            for color, label in zip(
                bar_colors.values(),
                ("Lateralization vs zero", "Fast − Slow"),
                strict=True,
            )
        ]
        fig.legend(handles=key, loc="outside upper center", ncols=2)
        return style.save_panel(fig, out, stem)


def motor_beta_by_dt_figure(layout: Layout, out: Path):
    bins = load_table(layout.table("lateralization", "commit_power_vs_dt_quintiles.tsv"))
    bins = bins.query("band == 'beta' and speed == 'pooled'")
    rois = _where(
        load_table(layout.table("lateralization", "commit_power_vs_dt_rois.tsv")), band="beta"
    )
    colors = {"contra": style.SPEED_COLORS["Fast"], "ipsi": "#2a78d6"}
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(1, 3, panel_height_in=3.2)
        for ax, roi in zip(axes[0], const.MOTOR_BETA_ROIS):
            for (measure, lock), rows in _where(bins, roi_group=roi).groupby(
                ["hemisphere_measure", "lock"]
            ):
                ax.errorbar(
                    rows["mean_dt_s"],
                    rows["mean_value"],
                    yerr=rows["within_ci95_half"],
                    color=colors[measure],
                    ls="-" if lock == "decision" else "--",
                    label=f"{HEMISPHERE_LABELS[measure]} · {LOCK_LABELS[lock]}",
                )
            ax.set(title=ROI_LABELS[roi], xlabel="Decision time (s)", ylabel="Beta power (dB)")
        axes[0, 0].legend(fontsize=5)
        labels = [
            f"{ROI_LABELS[r.roi_group]} · {HEMISPHERE_LABELS[r.hemisphere_measure]} · "
            f"{LOCK_LABELS[r.lock]}"
            for r in rois.itertuples()
        ]
        _forest(axes[0, 2], rois, labels, "mean_slope", rois["q_fdr"].lt(const.FDR_ALPHA))
        axes[0, 2].set_xlabel("Slope on log decision time (dB)")
        return style.save_panel(fig, out, "motor_beta_commit_vs_dt")


def choice_by_dt_figure(layout: Layout, naming: DF, out: Path) -> list[Path]:
    summary = _where(
        load_table(layout.table("timecourses", "toward_chosen_commit_vs_dt.tsv")), speed_scope="all"
    )
    slopes = _where(
        load_table(layout.table("timecourses", "toward_chosen_commit_vs_dt_slopes.tsv")),
        speed_scope="all",
    )
    fifths = load_table(layout.table("timecourses", "toward_chosen_commit_dt_fifths.tsv"))
    groups = summary.groupby(["band", "component"], sort=False)
    written = []
    for (band, comp), tests in groups:
        sub = _where(slopes, band=band, component=comp)
        wide = sub.pivot(index="subject", columns="outcome", values="beta_log_dt")
        with paper_style():
            fig = plt.figure(figsize=(4.7, 2.2))
            ax_a = fig.add_axes((0.12, 0.26, 0.47, 0.68))
            ax_b = fig.add_axes((0.73, 0.26, 0.25, 0.68))
            _matched_bin_lines(ax_a, _where(fifths, band=band, component=comp), by_speed=True)
            title = _component(naming, band, comp)[0]
            ax_a.set_ylabel(f"{title}\nToward-chosen score (a.u.)")
            ax_b.axhline(0, color=style.INK_MUTED, lw=0.6, ls="--")
            _paired_slopes(ax_b, wide, tests.set_index("outcome"))
            letter(ax_a, "a")
            letter(ax_b, "b")
            legend_row(fig, [("Speed", _speed_key())], y=0.04, x=0.12)
            harmonize_text(fig)
        stem = "choice_commit_vs_dt" + (f"_{band}_pc{comp}" if len(groups) > 1 else "")
        written.extend(style.save_panel(fig, out, stem))
    return written


def secondary_passers_figure(naming: DF, out: Path):
    rows = naming.loc[naming["gate_status"].isin(("primary", "secondary_passer"))].sort_values(
        ["candidate_label", "band", "rank_among_passers"]
    )
    if rows.empty:
        return []
    labels = [
        f'{style.BAND_SYMBOLS[r.band]} PC{r.component} · "{r.candidate_label}"'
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


def visual_check_figure(layout: Layout, steps: Steps, naming: DF, out: Path, surfaces, parcels):
    pairs = _replicated_pairs(naming)
    if not pairs:
        return []
    anatomy = load_table(layout.table("components", "anatomical_loadings.tsv"))
    deciles = load_table(
        layout.table("evidence_regressors", "single_regressor_decile_profiles.tsv")
    )
    cv = _where(
        load_table(layout.table("evidence_regressors", "single_regressor_cv_r2.tsv")),
        lag_mode="nested",
    )
    sources = parcels["source"].drop_duplicates().tolist()
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(len(pairs), 4, panel_height_in=1.45)
        for view, (band, comp) in zip(axes, pairs, strict=True):
            title, sign = _component(naming, band, comp)
            w = _where(parcels, band=band, component=comp).set_index("source")["weight"]
            surface.side_view(
                view[0], surfaces, surface.top_signed(sign * w.reindex(sources)), "lh"
            )
            sections = _where(anatomy, band=band, component=comp).nlargest(
                const.TOP_ANAT_SECTIONS_K, "weight_sq_share"
            )["region_group"]
            lines = [style.GLASSER_SECTION_LABELS.get(name, name) for name in sections]
            view[0].set_title(title + "\n" + "\n".join(lines))
            with h5py.File(steps.pca_band(band=band), "r") as handle:
                enter = handle["projections/enter"]
                t = enter["times"][:]
                keep = window_mask(t, (-1.0, 0.5), tol=const.WINDOW_TOL_S)
                means = sign * np.nanmean(enter["class12_scores"][:, :, :, comp - 1], axis=0)
                for name, vals in zip(enter["class12_names"].asstr()[:], means, strict=True):
                    _, cls, side = name.split("-")
                    view[1].plot(
                        t[keep], vals[keep], color=CLASS[cls], ls=style.SIDE_LINESTYLES[side]
                    )
                for lock, key, names, color, ls, label in (
                    ("enter", "fit_scores", handle["fit_groups"], style.INK, "-", "Press"),
                    ("decision", "fit_scores", handle["fit_groups"], style.INK, "--", "Commitment"),
                    (
                        "enter",
                        "err_ch_scores",
                        enter["err_ch_names"],
                        style.SPEED_COLORS["Fast"],
                        "-",
                        "Errors · press",
                    ),
                ):
                    grp = handle[f"projections/{lock}"]
                    scores = sign * grp[key][:, :, :, comp - 1]
                    side_mask = [
                        [name.endswith(side) for name in names.asstr()[:]]
                        for side in const.SIDE_LABELS
                    ]
                    right, left = (np.nanmean(scores[:, mask], axis=1) for mask in side_mask)
                    diff = right - left
                    lo, hi = np.array([t_confidence_interval(col) for col in diff.T]).T
                    times = grp["times"][:]
                    view[2].plot(times, np.nanmean(diff, axis=0), color=color, ls=ls, label=label)
                    view[2].fill_between(times, lo, hi, color=color, alpha=0.13, lw=0)
            for reg, (label, color) in REGRESSORS.items():
                d = _where(deciles, band=band, component=comp, regressor=reg)
                r2 = _where(cv, band=band, component=comp, regressor=reg)["mean_cv_r2"]
                legend = f"{label} · R² {r2.iloc[0]:.3g}" if len(r2) else label
                view[3].plot(
                    d["mean_regressor_val"], sign * d["mean_score"], "o-", color=color, label=legend
                )
            view[3].legend(fontsize=4.5)
        for ax, title in zip(axes[0, 1:], ("Press-locked classes", "Right − Left", "By decile")):
            ax.set_title(title)
        axes[0, 2].legend(fontsize=5)
        for ax, label in zip(axes[-1, 1:], ("Time (s)", "Time (s)", "Regressor value")):
            ax.set_xlabel(label)
        result = style.save_panel(fig, out, "visual_check_sheet")
    sheet = out / "visual_check_sheet.tsv"
    if not sheet.is_file():
        pd.DataFrame(pairs, columns=["band", "component"]).assign(
            visual_check_status="", visual_check_note=""
        ).to_csv(sheet, sep="\t", index=False)
    return (*result, sheet)


def toward_chosen_errors_figure(layout: Layout, naming: DF, out: Path, press_s: float):
    table = load_table(layout.table("timecourses", "toward_chosen_errors.tsv"))
    groups = table.loc[table["n_subjects"].gt(0)].groupby(["band", "component"], sort=False)
    if len(groups) == 0:
        return []
    colors = ("black", "0.5", "0.72")
    labels = ("Errors · evidence against choice", "Correct", "Errors · evidence for choice")
    sets = tuple(const.TOWARD_CHOSEN_SET_QUERIES)
    written = []
    with h5py.File(layout.table("timecourses", "toward_chosen_error_curves.h5"), "r") as handle:
        for (band, comp), rows in groups:
            grp = handle[f"{band}/pc{comp}"]
            tests = rows.set_index("set_or_contrast")
            with paper_style():
                fig = plt.figure(figsize=(5.45, 2.3))
                ax_a = fig.add_axes((0.14, 0.28, 0.47, 0.65))
                ax_b = fig.add_axes((0.73, 0.28, 0.25, 0.65))
                ax_a.axvspan(0, press_s, color=style.INK_MUTED, alpha=0.15, lw=0)
                ax_a.axhline(0, color=LIGHT, lw=0.6)
                ax_a.plot(
                    const.LEVEL_WINDOW_S,
                    [0.98, 0.98],
                    color=LIGHT,
                    lw=2,
                    transform=blended_transform_factory(ax_a.transData, ax_a.transAxes),
                )
                curves = [
                    (grp[f"curve_{name}"][:], {"color": col, "ls": ls})
                    for name, col, ls in zip(sets, colors, ("-", "-", "--"), strict=True)
                ]
                _condition_curves(ax_a, grp["times"][:], curves)
                title = _component(naming, band, comp)[0]
                ax_a.set(
                    xlim=const.TOWARD_CHOSEN_CURVE_WINDOW_S,
                    xlabel="Time (s)",
                    ylabel=f"{title}\nToward-chosen score (a.u.)",
                )
                rng = np.random.default_rng(0)
                ax_b.axhline(0, color=LIGHT, lw=0.6)
                for x, name in enumerate(sets[:2]):
                    vals, row = grp[f"window_{name}"][:], tests.loc[name]
                    ax_b.scatter(
                        x - 0.1 + rng.uniform(-0.08, 0.08, len(vals)), vals, s=5, color=GREY
                    )
                    _mean_ci_point(
                        ax_b,
                        x + 0.14,
                        row["mean"],
                        row["ci95_low"],
                        row["ci95_high"],
                        row["p_holm"],
                    )
                contrast = tests.loc[f"{sets[0]}_minus_{sets[1]}", "p_holm"]
                top = ax_b.get_ylim()[1]
                ax_b.plot([0.14, 1.14], [top, top], color=style.INK, lw=0.6, clip_on=False)
                ax_b.text(0.64, top, significance_marker(contrast), ha="center", va="bottom")
                ax_b.set(
                    xticks=[0, 1],
                    xticklabels=["Evidence\nagainst", "Correct"],
                    ylabel="Window mean (a.u.)",
                )
                for ax, lab in zip((ax_a, ax_b), ("a", "b")):
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, min_n_ticks=3))
                    letter(ax, lab)
                key = [(kw, label) for (_, kw), label in zip(curves, labels, strict=True)]
                legend_row(fig, [("", key)], y=0.045, x=0.07)
                harmonize_text(fig)
            stem = "toward_chosen_errors" + (f"_{band}_pc{comp}" if len(groups) > 1 else "")
            written.extend(style.save_panel(fig, out, stem))
    return written


def evidence_lag_figure(layout: Layout, naming: DF, out: Path):
    cv = _where(
        load_table(layout.table("evidence_regressors", "single_regressor_cv_r2.tsv")),
        lag_mode="fixed",
    )
    vif = load_table(layout.table("evidence_regressors", "collinearity_vif.tsv"))
    pcs = _replicated_pairs(naming)
    colors = dict(zip(pcs, plt.get_cmap("tab20").colors))
    with style.apply_paper_panel_style():
        fig, axs = style.figure_grid(1, 3, panel_height_in=2.65)
        for ax, (reg, (name, _)) in zip(axs[0], REGRESSORS.items()):
            for key, d in _where(cv, regressor=reg).groupby(["band", "component"]):
                ax.plot(d["lag_ms"], d["mean_cv_r2"], color=colors[key], lw=0.7)
                ax.fill_between(
                    d["lag_ms"], d["ci95_low"], d["ci95_high"], color=colors[key], alpha=0.1, lw=0
                )
            ax.set(title=name, xlabel="Lag (ms)", ylabel="Cross-validated R²")
        ax = axs[0, 2]
        ls = dict(zip(const.TRIAL_CLASSES, ("-", "--", ":"), strict=True))
        for (speed, cls), d in vif.groupby(["condition", "trial_class"]):
            ax.plot(
                d["lag_ms"],
                d["mean_vif_efilt"],
                color=style.SPEED_COLORS[speed],
                ls=ls[cls],
                label=f"{speed} · {cls.capitalize()}",
            )
        ax.set(title="Regressor overlap", xlabel="Lag (ms)", ylabel="Variance inflation factor")
        ax.legend(fontsize=5)
        key = [
            Line2D([], [], color=colors[b, c], label=f"{style.BAND_SYMBOLS[b]} PC{c}")
            for b, c in pcs
        ]
        fig.legend(handles=key, loc="outside upper center", ncols=5)
        return style.save_panel(fig, out, "evidence_lag_profiles")


def lateralization_maps(layout: Layout, out: Path, surfaces, sources, *, slopes: bool):
    if slopes:
        maps = load_table(layout.table("lateralization", "commit_power_vs_dt_maps.tsv"))
        maps = _where(maps.loc[maps["cluster_p"].lt(const.FDR_ALPHA)], lock="decision")
        rows = [
            (
                f"{style.BAND_SYMBOLS[b]}\n{HEMISPHERE_LABELS[m]}",
                _where(maps, band=b, hemisphere_measure=m).set_index("unit_name")["mean_slope"],
            )
            for b in const.BAND_NAMES
            for m in ("unflipped", "contra", "ipsi", "contra_minus_ipsi")
        ]
        stem, label = "commit_power_vs_dt_maps", "Slope on log decision time (dB)"
    else:
        clusters = _where(
            load_table(layout.table("lateralization", "frame_choice_clusters.tsv")),
            lock="enter",
            contrast="balanced_vs_zero",
        )
        rows = [
            (style.BAND_SYMBOLS[b], _cluster_values(_where(clusters, band=b), "mean_diff_db"))
            for b in const.BAND_NAMES
        ]
        stem, label = "chosen_hand_lateralization_maps", "Contralateral − ipsilateral (dB)"
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(len(rows), len(surface.VIEWS), panel_height_in=0.62)
        _surface_rows(fig, axes, rows, surfaces, sources, label)
        return style.save_panel(fig, out, stem)
