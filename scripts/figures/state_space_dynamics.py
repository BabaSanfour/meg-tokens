"""State-space figures for separation, trajectories, evidence-signal fits and lateralization."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from coco_pipe.dim_reduction import apply_pca_score_baseline, window_mask
import h5py
from matplotlib.axes import Axes
from matplotlib.colors import Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory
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
from state_space import (
    DF,
    _component,
    _condition_curves,
    _draw_cluster_bars,
    _matched_bin_lines,
    _mean_ci_point,
    _paired_slopes,
    _replicated_pairs,
    _speed_key,
    _where,
)

LOCK_LABELS = {"decision": "Commitment", "enter": "Press", "decision_minus_enter": "Difference"}
REGRESSORS = {
    "spd_spatial": ("Success probability", "#8c5a2b"),
    "e_filt_spatial": ("Low-pass filtered evidence", "#00666e"),
}
ROI_LABELS = {
    "M1_S1": "M1/S1",
    "PMd": "PMd",
    "pre_SMA": "Pre-SMA",
    "mid_cingulate": "Mid cingulate",
    "ACC": "ACC",
    "anterior_insula": "Anterior insula",
    "visual": "Visual cortex",
}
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
CONTRAST_LABELS = {
    ("e_filt", "spd"): "Low-pass filtered evidence − success probability",
    ("e_filt", "e_logodds"): "Low-pass filtered evidence − log-odds evidence",
    ("e_filt+u+dv", "e_filt+u"): "Filtered evidence + urgency + decision variable − additive",
}
MAIN, LEVEL = const.EVIDENCE_MAIN_WINDOW, const.EVIDENCE_LEVEL_WINDOW
MAIN_TEXT = "Over {:g} to {:g} s".format(*const.EVIDENCE_WINDOW_S).replace("-", "−")
LEVEL_TEXT = "Over {:g} to {:g} s".format(*const.LEVEL_WINDOW_S).replace("-", "−")
COMMIT_TEXT = "Commitment window ({:g} to {:g} s)".format(*const.LEVEL_WINDOW_S).replace("-", "−")
# (model a, model b, averaging window, legend text, colour, marker) per check panel.
EVIDENCE_CHECKS = (
    (
        ("e_filt", "spd", MAIN, MAIN_TEXT, style.INK, "o"),
        ("e_filt", "spd", LEVEL, LEVEL_TEXT, style.INK_SECONDARY, "D"),
        ("e_filt_at_commit", "spd_at_commit", LEVEL, COMMIT_TEXT, style.INK_MUTED, "o"),
        ("e_filt_unit_gain", "spd_pooled", MAIN, "Unit gain, pooled", style.INK_MUTED, "s"),
    ),
    (
        ("e_filt", "e_logodds", MAIN, MAIN_TEXT, style.INK, "o"),
        ("e_filt", "e_logodds", LEVEL, LEVEL_TEXT, style.INK_SECONDARY, "D"),
        ("e_filt_at_commit", "e_logodds_at_commit", LEVEL, COMMIT_TEXT, style.INK_MUTED, "o"),
    ),
    (
        ("e_filt+u+dv", "e_filt+u", MAIN, MAIN_TEXT, style.INK, "o"),
        ("e_filt+u+dv", "e_filt+u", LEVEL, LEVEL_TEXT, style.INK_SECONDARY, "D"),
    ),
)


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
    levels = ["level_band", "level_component"]
    gaps = ["separation_band", "separation_component"]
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
            curves = []
            for cls in const.TRIAL_CLASSES:
                for sd in const.SIDE_LABELS:
                    m = scores[
                        :, [idx[f"{sp}-{cls}-{sd}"] for sp in const.TASK_CONDITION_KEYS]
                    ].mean(1)
                    kw = {
                        "color": CLASS[cls],
                        "ls": style.SIDE_LINESTYLES[sd],
                        "label": f"{cls.capitalize()} · {sd.capitalize()}",
                    }
                    curves.append((m, kw))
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
    layout: Layout, out: Path, cell: str, *, smooth_s: float = const.CLASS_PATH_SMOOTH_S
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
                z = zip(
                    grp["class_names"].asstr()[:],
                    paths,
                    grp["t_first_token_s"][:],
                    grp["t_press_s"][:],
                    grp["first_token_clipped"][:],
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
                    rgb = to_rgb(CLASS[cls])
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
                cls_k = [({"color": co}, c.capitalize()) for c, co in CLASS.items()]
                sd_k = [
                    ({"ls": ls, "color": style.INK}, s.title())
                    for s, ls in style.SIDE_LINESTYLES.items()
                ]
                ev_k = [
                    ({"lw": 0, "marker": m, "color": style.INK}, n)
                    for m, n in (("s", "Origin"), ("o", "Commitment"), ("D", "Press"))
                ]
                legend_row(fig, [("Class", cls_k), ("Choice", sd_k)], y=0.08)
                legend_row(fig, [("", ev_k)], y=0.04)
                stem = "class_paths_3d" + (f"_{row.band}" if len(axes) > 1 else "")
                written.extend(style.save_panel(fig, out, stem))
    return written


def evidence_comparison_figure(layout: Layout, naming: DF, out: Path, surfaces, sources):
    cv = _where(
        load_table(layout.table("evidence_regressors", "single_regressor_cv_r2.tsv")),
        lag_mode="nested",
        window=MAIN,
    )
    comp = load_table(layout.table("evidence_regressors", "cv_r2_comparison.tsv"))
    reg_df = load_table(layout.table("evidence_regressors", "regional_180pair_clusters.tsv"))
    b_pos = {b: i for i, b in enumerate(const.BAND_NAMES)}
    r_pos = {r: i for i, r in enumerate(ROI_LABELS)}
    idx = ["band", "target_type", "target"]

    def _lbl(b: str, tt: str, tgt: str) -> str:
        if tt == "component":
            return _component(naming, b, int(tgt.removeprefix("PC")))[0]
        return f"{style.BAND_SYMBOLS[b]} {ROI_LABELS[tgt]}"

    def _ord(k: tuple[str, str, str]) -> tuple[int, int, int]:
        pos = int(k[2].removeprefix("PC")) if k[1] == "component" else r_pos.get(k[2], 99)
        return (b_pos.get(k[0], 99), int(k[1] != "component"), pos)

    keys = sorted({tuple(r) for r in comp[idx].itertuples(index=False)}, key=_ord)
    key_labels = [_lbl(*k) for k in keys]
    n_pcs, n_tgt, nv = max(len(_where(cv, regressor="spd_spatial")), 1), max(len(keys), 1), 4
    dr2 = "Difference in R²"
    heights = (
        max(1.6, 0.14 * n_pcs + 0.5),
        *(max(2.6, 0.11 * n_tgt + 0.5),) * len(const.EVIDENCE_CONTRASTS),
        max(1.8, 0.16 * n_tgt + 0.7),
    )
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(style.WIDTH_DOUBLE_IN, sum(heights)))
        subs = fig.subfigures(len(heights), 1, height_ratios=heights)
        for ax, (reg, (name, _)) in zip(subs[0].subplots(1, len(REGRESSORS)), REGRESSORS.items()):
            rows = _where(cv, regressor=reg).sort_values(
                ["band", "component"], key=lambda s: s.map(b_pos) if s.name == "band" else s
            )
            lbls = [_component(naming, r.band, r.component)[0] for r in rows.itertuples()]
            _forest(ax, rows, lbls, "mean_cv_r2", rows["passed"])
            ax.set(title=name, xlabel="Cross-validated R²")
        for sub, (a, b) in zip(subs[1:-1], const.EVIDENCE_CONTRASTS, strict=True):
            gs = sub.add_gridspec(len(const.BAND_NAMES), 1 + nv, width_ratios=(3.2, 1, 1, 1, 1))
            ax = sub.add_subplot(gs[:, 0])
            c_df = _where(comp, model_a=a, model_b=b, window=MAIN).set_index(idx).reindex(keys)
            c_df = c_df.dropna(subset=["model_a"])
            if not c_df.empty:
                lbls = [_lbl(*k) for k in c_df.index]
                _forest(ax, c_df, lbls, "mean_delta_r2", c_df["q_fdr"].lt(const.FDR_ALPHA))
            ax.set(title=CONTRAST_LABELS[a, b], xlabel=dr2)
            r_sub = _where(reg_df, model_contrast=f"{a}_vs_{b}")
            s_rows = [
                (style.BAND_SYMBOLS[bd], _cluster_values(_where(r_sub, band=bd), "mean_delta_r2"))
                for bd in const.BAND_NAMES
            ]
            views = np.array([[sub.add_subplot(gs[r, c + 1]) for c in range(nv)] for r in range(5)])
            _surface_rows(sub, views, s_rows, surfaces, sources, dr2)
        chk_axs = subs[-1].subplots(1, len(EVIDENCE_CHECKS), sharey=True)
        y_base = np.arange(len(keys), dtype=float)
        splits = [i - 0.5 for i in range(1, len(keys)) if keys[i][0] != keys[i - 1][0]]
        for ax, specs in zip(chk_axs, EVIDENCE_CHECKS, strict=True):
            ax.axvline(0.0, color=style.INK_MUTED, ls="--", lw=0.7)
            for y_sep in splits:
                ax.axhline(y_sep, color=style.INK_MUTED, ls=":", lw=0.5)
            for j, (a, b, w, _, color, mk) in enumerate(specs):
                d = _where(comp, model_a=a, model_b=b, window=w).set_index(idx).reindex(keys)
                y = y_base + 0.2 * (j - (len(specs) - 1) / 2)
                ax.hlines(y, d["ci95_low"], d["ci95_high"], color=color, lw=0.9)
                face = np.where(d["q_fdr"].lt(const.FDR_ALPHA), color, style.SURFACE)
                kw = {"facecolor": face, "edgecolor": color, "marker": mk, "s": 11, "zorder": 3}
                ax.scatter(d["mean_delta_r2"], y, **kw)
            ax.set(title=CONTRAST_LABELS[specs[0][:2]], xlabel=dr2, yticks=y_base)
            ax.set(yticklabels=key_labels, ylim=(n_tgt - 0.5, -0.5))
            ax.tick_params(axis="y", labelleft=ax is chk_axs[0])
        chk_key = [
            Line2D([], [], color=c, marker=mk, ms=3.5, lw=0.9, label=lb)
            for _, _, _, lb, c, mk in EVIDENCE_CHECKS[0]
        ]
        subs[-1].legend(handles=chk_key, loc="outside upper center", ncols=len(chk_key))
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
        specs = [("alpha", frame, "visual") for frame in FRAME_LABELS]
        stem = "visual_stimulus_lateralization"
    bar_colors = {"balanced_vs_zero": style.INK, "fast_minus_slow": style.INK_MUTED}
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
            Line2D([], [], color=c, lw=3.5, solid_capstyle="butt", label=lb)
            for c, lb in zip(bar_colors.values(), ("Lateralization vs zero", "Fast − Slow"))
        ]
        fig.legend(handles=key, loc="outside upper center", ncols=2)
        return style.save_panel(fig, out, stem)


def motor_beta_by_dt_figure(layout: Layout, out: Path):
    bins = load_table(layout.table("lateralization", "commit_power_vs_dt_quintiles.tsv"))
    bins = bins.query("band == 'beta' and speed == 'pooled'")
    rois = _where(
        load_table(layout.table("lateralization", "commit_power_vs_dt_rois.tsv")), band="beta"
    )
    colors = {"contra": "#00666e", "ipsi": GREY}
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(1, 3, panel_height_in=3.2)
        for ax, roi in zip(axes[0], const.MOTOR_BETA_ROIS):
            for (m, lk), rows in _where(bins, roi_group=roi).groupby(
                ["hemisphere_measure", "lock"]
            ):
                r = rows.sort_values("quintile")
                kw = {
                    "yerr": r["within_ci95_half"],
                    "color": colors[m],
                    "ls": "-" if lk == "decision" else "--",
                    "label": f"{HEMISPHERE_LABELS[m]} · {LOCK_LABELS[lk]}",
                }
                ax.errorbar(r["mean_dt_s"], r["mean_value"], **kw)
            ax.set(title=ROI_LABELS[roi], xlabel="Decision time (s)", ylabel="Beta power (dB)")
        axes[0, 0].legend(fontsize=5)
        labels = [
            f"{ROI_LABELS[r.roi_group]} · {HEMISPHERE_LABELS[r.hemisphere_measure]}"
            f" · {LOCK_LABELS[r.lock]}"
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
        window=MAIN,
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
                keep = window_mask(t, const.VISUAL_CHECK_WINDOW_S, tol=const.WINDOW_TOL_S)
                means = sign * np.nanmean(enter["class12_scores"][:, :, :, comp - 1], axis=0)
                for name, vals in zip(enter["class12_names"].asstr()[:], means, strict=True):
                    _, cls, side = name.split("-")
                    view[1].plot(
                        t[keep], vals[keep], color=CLASS[cls], ls=style.SIDE_LINESTYLES[side]
                    )
                specs = (
                    ("enter", "fit_scores", handle["fit_groups"], style.INK, "-", "Press"),
                    ("decision", "fit_scores", handle["fit_groups"], style.INK, "--", "Commitment"),
                    ("enter", "err_ch_scores", enter["err_ch_names"], GREY, "-", "Errors · press"),
                )
                for lock, key, names, color, ls, label in specs:
                    grp = handle[f"projections/{lock}"]
                    scores = sign * grp[key][:, :, :, comp - 1]
                    lbls = names.asstr()[:]
                    right, left = (
                        np.nanmean(scores[:, [n.endswith(s) for n in lbls]], 1)
                        for s in const.SIDE_LABELS
                    )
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
        df = pd.DataFrame(pairs, columns=["band", "component"])
        df.assign(visual_check_status="", visual_check_note="").to_csv(sheet, sep="\t", index=False)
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
                trans = blended_transform_factory(ax_a.transData, ax_a.transAxes)
                ax_a.plot(const.LEVEL_WINDOW_S, [0.98, 0.98], color=LIGHT, lw=2, transform=trans)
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
                    vals, r = grp[f"window_{name}"][:], tests.loc[name]
                    ax_b.scatter(
                        x - 0.1 + rng.uniform(-0.08, 0.08, len(vals)), vals, s=5, color=GREY
                    )
                    _mean_ci_point(
                        ax_b, x + 0.14, r["mean"], r["ci95_low"], r["ci95_high"], r["p_holm"]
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
    pal, lss = plt.get_cmap("tab20").colors, ("-", "--", ":", "-.")
    pc_kw = {
        k: {"color": pal[i % len(pal)], "ls": lss[i // len(pal) % 4]} for i, k in enumerate(pcs)
    }
    with style.apply_paper_panel_style():
        fig, axs = style.figure_grid(1, 3, panel_height_in=2.65)
        for ax, (reg, (name, _)) in zip(axs[0], REGRESSORS.items()):
            for key, d in _where(cv, regressor=reg).groupby(["band", "component"]):
                kw = pc_kw[key]
                ax.plot(d["lag_ms"], d["mean_cv_r2"], lw=0.7, **kw)
                ax.fill_between(
                    d["lag_ms"], d["ci95_low"], d["ci95_high"], color=kw["color"], alpha=0.1, lw=0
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
        key = [
            Line2D([], [], **pc_kw[b, c], label=f"{style.BAND_SYMBOLS[b]} PC{c}") for b, c in pcs
        ]
        fig.legend(handles=key, loc="outside upper center", ncols=5)
        return style.save_panel(fig, out, "evidence_lag_profiles")


def _save_surface_map(
    out: Path, stem: str, rows: Sequence[tuple[str, pd.Series]], surfaces, sources, label: str
) -> tuple[Path, Path]:
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(len(rows), len(surface.VIEWS), panel_height_in=0.62)
        _surface_rows(fig, axes, rows, surfaces, sources, label)
        return style.save_panel(fig, out, stem)


def chosen_hand_lateralization_maps_figure(layout: Layout, out: Path, surfaces, sources):
    clusters = _where(
        load_table(layout.table("lateralization", "frame_choice_clusters.tsv")),
        lock="enter",
        contrast="balanced_vs_zero",
    )
    rows = [
        (style.BAND_SYMBOLS[b], _cluster_values(_where(clusters, band=b), "mean_diff_db"))
        for b in const.BAND_NAMES
    ]
    return _save_surface_map(
        out,
        "chosen_hand_lateralization_maps",
        rows,
        surfaces,
        sources,
        "Contralateral − ipsilateral (dB)",
    )


def half_peak_latency_figure(layout: Layout, out: Path):
    summary = _where(
        load_table(layout.table("lateralization", "planned_roi_summary.tsv")),
        lock="decision",
        contrast="balanced_vs_zero",
    ).drop_duplicates(["band", "frame", "roi_group"])
    subjects = _where(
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
                pts = _where(subjects, band=band, frame=frame, roi_group=roi)
                ax.scatter(
                    pts["mean_dt_s"], pts["half_peak_s"], s=8, color=style.INK, alpha=0.7, lw=0
                )
                sub = _where(summary, band=band, frame=frame, roi_group=roi)
                if not sub.empty:
                    r = sub.iloc[0]
                    rho, pval = float(r["half_peak_dt_spearman_r"]), float(r["half_peak_dt_p"])
                    if np.isfinite(rho) and np.isfinite(pval):
                        txt = f"r = {rho:+.2f}\np = {pval:.2g}"
                        ax.text(0.04, 0.04, txt, color=style.INK_SECONDARY, transform=ax.transAxes)
                if row_i == 0:
                    ax.set_title(style.BAND_SYMBOLS[band])
                if col_i == 0:
                    lbl = "Visual cortex\n(token lead)" if roi == "visual" else ROI_LABELS[roi]
                    ax.set_ylabel(lbl)
                ax.label_outer()
        fs = plt.rcParams["axes.labelsize"]
        fig.supxlabel("Mean decision time (s)", fontsize=fs)
        fig.supylabel("Half-peak latency before commitment (s)", fontsize=fs)
        return style.save_panel(fig, out, "lateralization_half_peak_vs_dt")


def commit_power_vs_dt_maps_figure(layout: Layout, out: Path, surfaces, sources):
    maps = load_table(layout.table("lateralization", "commit_power_vs_dt_maps.tsv"))
    maps = maps.loc[
        maps["cluster_p"].lt(const.FDR_ALPHA) & maps["cluster_q_fdr"].lt(const.FDR_ALPHA)
    ]
    rows = [
        (
            f"{LOCK_LABELS[lk]} · {style.BAND_SYMBOLS[b]}\n{HEMISPHERE_LABELS[m]}",
            _where(maps, lock=lk, band=b, hemisphere_measure=m).set_index("unit_name")[
                "mean_slope"
            ],
        )
        for lk in ("decision", "enter")
        for b in const.BAND_NAMES
        for m in ("unflipped", "contra", "ipsi", "contra_minus_ipsi")
    ]
    return _save_surface_map(
        out, "commit_power_vs_dt_maps", rows, surfaces, sources, "Slope on log decision time (dB)"
    )
