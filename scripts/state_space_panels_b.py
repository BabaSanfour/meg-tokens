"""Render the standalone PR-B state-space panels from saved tables only."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import h5py
import matplotlib
from matplotlib.colors import to_rgb
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd
from behavior_figure1 import (
    GREY,
    LIGHT,
    harmonize_text,
    legend_row,
    letter,
    paper_style,
    significance_marker,
)
from behavior_figures import within_subject_error
from state_space_panels_a import (
    CLUSTER_NOTE,
    MARKER_NOTE,
    VISUAL_CAVEAT,
    commit_to_press_s,
    component_meta,
    draw_cluster_bars,
    finish_panel,
    focus_urgency,
    forest_ci_ax,
    format_test,
    render_pr_a_panels,
    replicated_pairs,
    slope_pair_ax,
    speed_bin_lines,
    speed_key,
    where_rows,
)

from meg_tokens.core import StateSpaceAnalysisConfig, constants as const
from meg_tokens.io import (
    StateSpaceAnalysisLayout as Layout,
    StateSpaceLayout as Steps,
    index_by_name,
    load_table,
    require_file,
)
from meg_tokens.reports import style, surface

DF = pd.DataFrame
MAP_NOTE = (
    "Coloured parcels belong to a cluster with a cluster permutation p value below 0.05 and a "
    "Benjamini–Hochberg adjusted p value below 0.05, coloured by the cluster mean; each "
    "left/right pair value is drawn on both hemispheres."
)
LOCK_TITLES = {"decision": "Estimated commitment lock", "enter": "Button-press lock"}
LAT_DEF = (
    "Lateralization is contralateral minus ipsilateral power (dB), averaged over right-side "
    "and left-side trials so fixed hemisphere differences cancel."
)


def _mean_sem_band(
    ax, times: np.ndarray, vals: np.ndarray, *, color: str, ls: object = "-"
) -> None:
    """Mean across participants with a ± SEM band."""
    if not vals.size:
        return
    n_ok = np.sum(np.isfinite(vals), axis=0)
    with np.errstate(all="ignore"):
        mean, sd = np.nanmean(vals, axis=0), np.nanstd(vals, axis=0, ddof=1)
    sem = np.where(n_ok >= 2, sd / np.sqrt(np.maximum(n_ok, 1)), np.nan)
    ax.plot(times, mean, color=color, ls=ls)
    ax.fill_between(times, mean - sem, mean + sem, color=color, alpha=0.14, lw=0)


def _sig(df: DF) -> DF:
    return df.loc[(df["p_cluster"] < const.FDR_ALPHA) & (df["q_fdr"] < const.FDR_ALPHA)]


def _cluster_values(df: DF, members: str, value: str, sources: Sequence[str]) -> np.ndarray:
    """One value per parcel from significant clusters (strongest cluster wins)."""
    vals = dict.fromkeys(sources, np.nan)
    for row in _sig(df).sort_values("p_cluster", ascending=False).itertuples(index=False):
        for unit in str(getattr(row, members)).split(";"):
            for name in (unit, f"L_{unit}_ROI-lh", f"R_{unit}_ROI-rh"):
                if name in vals:
                    vals[name] = getattr(row, value)
    return np.array(list(vals.values()), dtype=float)


def _map_panel(maps, surfaces, sources, out_dir: Path, stem: str, caption: str):
    """Rows of dorsal, lateral and medial surface views, one per ``(title, frame, ...)``."""
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(len(maps), 5, width="double", panel_height_in=1.0)
        for r_i, (title, df, members, value) in enumerate(maps):
            vals = _cluster_values(df, members, value, sources)
            surface.render_loading_views(axes[r_i], surfaces, vals, top_fraction=1.0, title=title)
        return style.save_panel(fig, out_dir, stem, caption=f"{caption} {MAP_NOTE}")


def panel_a1d_secondary_passers(naming_df: DF, out_dir: Path):
    """Panel A1d: every gate passer with its rank among passers (G1) and gate status."""
    df = where_rows(naming_df, gate_pass=True).sort_values(["candidate_label", "band"])
    labels = [
        f"{component_meta(naming_df, r.band, int(r.component))['title']} {r.candidate_label} "
        f"rank {r.rank_among_passers} ({r.gate_status})"
        for r in df.itertuples(index=False)
    ]
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(1, 1, width="double", panel_height_in=0.3 * len(df) + 1)
        ax = axes[0, 0]
        prim = df["gate_status"].eq("primary").to_numpy()
        ax.barh(np.arange(len(df)), df["gate_rank_t"], color=np.where(prim, style.INK, "#bbbbbb"))
        ax.set(yticks=np.arange(len(df)), yticklabels=labels, xlabel="Gate ranking |t|")
        ax.invert_yaxis()
        shown = [(str(r.band), int(r.component)) for r in df.itertuples(index=False)]
        lead = (
            "Components passing each naming test, ranked within band by the test statistic "
            "used for ranking (black: rank 1, which carries the name; grey: further passers, "
            "which carry no name). A band with no passer has no name and no substitute."
        )
        return finish_panel(fig, out_dir, "panel_A1d_secondary_passers", lead, naming_df, shown)


def panel_a1e_visual_check_sheet(
    layout: Layout, steps: Steps, naming_df: DF, out_dir: Path, surfaces
):
    """Panel A1e: one four-plot row per replicated component, plus the sheet Hamza fills."""
    pairs = replicated_pairs(naming_df)
    parcels = load_table(layout.table("components", "parcel_loadings.tsv"))
    deciles = load_table(
        layout.table("evidence_regressors", "single_regressor_decile_profiles.tsv")
    )
    cv = where_rows(
        load_table(layout.table("evidence_regressors", "single_regressor_cv_r2.tsv")),
        lag_mode="nested",
    )
    sources = parcels["source"].astype(str).drop_duplicates().tolist()
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(len(pairs), 4, width="double", panel_height_in=1.3)
        for r_i, (band, comp) in enumerate(pairs):
            meta = component_meta(naming_df, band, comp)
            sign = meta["display_sign"]
            w = where_rows(parcels, band=band, component=comp).set_index("source")
            vals = w["oriented_weight"].reindex(sources).to_numpy(float)
            surface.surface_view(axes[r_i, 0], surfaces, surface.top_signed(vals))
            top3 = where_rows(naming_df, band=band, component=comp)["top3_anat_groups"].iloc[0]
            axes[r_i, 0].set_title(f"{meta['title']}\n{top3}", fontsize=5)
            with h5py.File(require_file(steps.pca_band(band=band), purpose="pca.h5")) as h:
                ent, dec = h["projections/enter"], h["projections/decision"]
                t = ent["times"][:]
                keep = (t >= -1.0) & (t <= 0.5)
                c_idx = index_by_name(ent["class12_names"])
                for name, i in c_idx.items():
                    cls = next(c for c in const.TRIAL_CLASSES if f"-{c}-" in name)
                    curve = sign * np.nanmean(ent["class12_scores"][:, i, keep, comp - 1], 0)
                    axes[r_i, 1].plot(t[keep], curve, color=style.CLASS_COLORS[cls], lw=0.6)
                f_idx = index_by_name(h["fit_groups"])
                for lock, grp in (("enter", ent), ("decision", dec)):
                    sc = sign * grp["fit_scores"][:, :, :, comp - 1]
                    rl = sc[:, [i for n, i in f_idx.items() if n.endswith("right")]].mean(1)
                    rl -= sc[:, [i for n, i in f_idx.items() if n.endswith("left")]].mean(1)
                    ls = "-" if lock == "enter" else "--"
                    _mean_sem_band(axes[r_i, 2], grp["times"][:], rl, color=style.INK, ls=ls)
                e_idx = index_by_name(ent["err_ch_names"])
                err = sign * ent["err_ch_scores"][:, :, :, comp - 1]
                err_rl = np.nanmean(
                    err[:, [i for n, i in e_idx.items() if n.endswith("right")]], 1
                ) - np.nanmean(err[:, [i for n, i in e_idx.items() if n.endswith("left")]], 1)
                _mean_sem_band(axes[r_i, 2], t, err_rl, color=style.OUTCOME_COLORS["error"])
            for reg, color in (("spd_spatial", "#4a3aa7"), ("e_filt_spatial", "#e34948")):
                d = where_rows(deciles, band=band, component=comp, regressor=reg)
                axes[r_i, 3].plot(
                    d["mean_regressor_val"],
                    sign * d["mean_score"],
                    "o-",
                    ms=2,
                    color=color,
                    label=reg,
                )
                r2 = where_rows(cv, band=band, component=comp, regressor=reg)["mean_cv_r2"]
                axes[r_i, 3].text(
                    0.02,
                    0.9 - 0.12 * (color == "#e34948"),
                    f"{reg} CV R² {r2.iloc[0]:.4f}" if len(r2) else reg,
                    transform=axes[r_i, 3].transAxes,
                    fontsize=5,
                    color=color,
                )
        titles = ("Press-locked classes", "Right − Left", "Score by regressor decile")
        for c_i, title in enumerate(titles, 1):
            axes[0, c_i].set_title(title)
        sheet = naming_df.loc[naming_df["replicated"].astype(bool)].drop_duplicates(
            ["band", "component"]
        )[["band", "component", "visual_check_status", "visual_check_note"]]
        sheet.to_csv(out_dir / "panel_A1e_visual_check_sheet.tsv", sep="\t", index=False)
        lead = (
            "Visual check rows: (1) top 10% loading weights and the three Glasser sections "
            "with the largest squared-weight share; (2) press-locked mean curves of the 12 "
            "speed x trial-class x side conditions, coloured by trial class; (3) Right − Left "
            "condition-mean difference at the press (solid) and at estimated commitment "
            "(dashed), and on error trials by chosen side (red), mean ± SEM across "
            "participants; (4) score by decile of the spatial running success probability "
            "minus 0.5 (purple) and of the low-pass filtered evidence signal (red) over "
            "[-0.8, 0] s before estimated commitment, with each regressor's cross-validated "
            "R². Hamza records agree or disagree per row; the naming test decides the name."
        )
        return finish_panel(fig, out_dir, "panel_A1e_visual_check_sheet", lead, naming_df, pairs)


def panel_a2c_separation_vs_level(layout: Layout, steps: Steps, naming_df: DF, out_dir: Path):
    """Panel A2c: "urgency" class curves and the slopes of separation on level (k_cells)."""
    k_df = load_table(layout.table("timecourses", "k_cells_scaling.tsv"))
    named = load_table(layout.table("timecourses", "k_cells_named_pair.tsv"))
    named = named.loc[named["gate_status"] != "gate_unmet"]
    focus, pairs = focus_urgency(naming_df), replicated_pairs(naming_df)
    titles = {f"{b}_pc{c}": component_meta(naming_df, b, c)["title"] for b, c in pairs}
    tags = [t for t in titles if t in set(k_df["urgency_component"])]
    wide = k_df.pivot(index="urgency_component", columns="choice_component")
    slopes = wide["mean_slope"].reindex(index=tags, columns=tags).to_numpy(float)
    q_vals = wide["q_fdr"].reindex(index=tags, columns=tags).to_numpy(float)
    sig_rows, sig_cols = np.nonzero(q_vals < const.FDR_ALPHA)
    lim = float(np.nanpercentile(np.abs(slopes), 98)) or 1.0
    win = const.COMMITMENT_WINDOW_S
    parts = []
    with style.apply_paper_panel_style():
        n_cols = 1 + (focus is not None) + (not named.empty)
        fig, axes = style.figure_grid(1, n_cols, width="double", panel_height_in=2.4)
        axes = list(axes[0])
        if focus is not None:
            classes = axes.pop(0)
            band, comp = focus
            meta = component_meta(naming_df, band, comp)
            pca_path = require_file(steps.pca_band(band=band), purpose="Step 2 pca.h5")
            with h5py.File(pca_path, "r") as handle:
                grp = handle["projections/enter"]
                times, c_idx = grp["times"][:], index_by_name(grp["class12_names"])
                sc = meta["display_sign"] * grp["class12_scores"][:, :, :, comp - 1]
            for t_cls in const.TRIAL_CLASSES:
                for side in const.SIDE_LABELS:
                    curve = 0.5 * (
                        sc[:, c_idx[f"fast-{t_cls}-{side}"]] + sc[:, c_idx[f"slow-{t_cls}-{side}"]]
                    )
                    with np.errstate(all="ignore"):
                        mean_c = np.nanmean(curve, axis=0)
                    classes.plot(
                        times,
                        mean_c,
                        color=style.CLASS_COLORS[t_cls],
                        ls=style.SIDE_LINESTYLES[side],
                    )
            classes.axvline(0.0, color=style.INK_MUTED, ls=":", lw=0.7)
            classes.set(title=meta["title"], xlabel="Time (s)", ylabel="Score (a.u.)")
            parts.append(
                'Scores of the "urgency" component for each trial class and side, averaged over '
                "Fast and Slow, time 0 at the button press. Easy is green, Ambiguous is blue and "
                "Misleading is orange; Right is solid and Left is dashed."
            )
        mat = axes.pop(0)
        im = mat.imshow(slopes, cmap="RdBu_r", vmin=-lim, vmax=lim)
        mat.scatter(sig_cols, sig_rows, s=3, color=style.INK, lw=0)
        names = [titles[t] for t in tags]
        mat.set(
            xticks=range(len(tags)),
            yticks=range(len(tags)),
            xlabel="Separation (Right − Left)",
            ylabel="Level (mean of Right and Left)",
            title="Replicated pairs",
        )
        mat.set_xticklabels(names, rotation=90)
        mat.set_yticklabels(names)
        fig.colorbar(im, ax=mat, label="Slope of separation on level", shrink=0.55, extend="both")
        parts.append(
            "For each pair of replicated components, the slope of one component's separation "
            "(Right − Left score; columns) on the other component's level (mean of the Right and "
            "Left scores; rows) across the six speed × trial-class cells, each score averaged "
            f"from {win[0]:.1f} to {win[1]:.1f} s relative to estimated commitment; slopes are "
            "fitted per participant and averaged across participants. Dots mark pairs whose "
            "Benjamini–Hochberg adjusted p value (adjusted across all pairs) is below 0.05. The "
            f"colour scale is symmetric around zero and ends at ±{lim:.2g}, the 98th percentile "
            "of the absolute mean slopes; larger slopes take the end colours."
        )
        if not named.empty:
            lbls = [
                f"{titles[r.urgency_component]} → {titles[r.choice_component]}"
                for r in named.itertuples(index=False)
            ]
            forest_ci_ax(
                axes.pop(0),
                named,
                lbls,
                "mean_slope",
                title="“Choice” separation on “urgency” level",
                xlabel="Slope (95% CI)",
            )
            parts.append(
                'The same slope for the components named "urgency" (level) and "choice" '
                f"(separation), with its 95% confidence interval across participants. {MARKER_NOTE}"
            )
        prefixes = {1: ("",), 2: ("Left: ", "Right: "), 3: ("Left: ", "Middle: ", "Right: ")}
        lead = " ".join(w + p for w, p in zip(prefixes[len(parts)], parts, strict=True))
        if named.empty:
            lead += ' No named pair is drawn: "urgency" or "choice" has no component.'
        return finish_panel(fig, out_dir, "panel_A2c_separation_vs_level", lead, naming_df, pairs)


def panel_a5a_efilt_vs_spd(layout: Layout, naming_df: DF, out_dir: Path, surfaces, sources):
    """Panel A5a: single-regressor CV R2 (gate) and the e_filt - spd contrast with its map."""
    cv = where_rows(
        load_table(layout.table("evidence_regressors", "single_regressor_cv_r2.tsv")),
        lag_mode="nested",
    )
    cmp = where_rows(
        load_table(layout.table("evidence_regressors", "cv_r2_comparison.tsv")),
        model_a="e_filt",
        model_b="spd",
    )
    regional = load_table(layout.table("evidence_regressors", "regional_180pair_clusters.tsv"))
    regional = where_rows(regional, model_contrast="e_filt_vs_spd")
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(
            1 + len(const.BAND_NAMES), 5, width="double", panel_height_in=1.0
        )
        for c_i, reg in enumerate(("spd_spatial", "e_filt_spatial")):
            d = where_rows(cv, regressor=reg)
            forest_ci_ax(
                axes[0, c_i],
                d,
                [f"{r.band} PC{r.component}" for r in d.itertuples()],
                "mean_cv_r2",
                q_col="q_fdr_t",
                title=f"{reg} alone",
                xlabel="CV R²",
            )
        forest_ci_ax(
            axes[0, 2],
            cmp,
            list(cmp["band"] + " " + cmp["target"]),
            "mean_delta_r2",
            title="e_filt − spd",
            xlabel="ΔR²",
        )
        for ax in axes[0, 3:]:
            ax.set_axis_off()
        for r_i, band in enumerate(const.BAND_NAMES, 1):
            vals = _cluster_values(
                where_rows(regional, band=band), "pairs", "mean_delta_r2", sources
            )
            surface.render_loading_views(
                axes[r_i], surfaces, vals, top_fraction=1.0, title=f"{band}: e_filt − spd ΔR²"
            )
        shown = [(str(r.band), int(r.component)) for r in cv.itertuples(index=False)]
        vis = any(component_meta(naming_df, b, c)["visual_flag"] for b, c in shown)
        lead = (
            "Out-of-sample R² of single-trial activity over [-0.8, 0] s before estimated "
            "commitment for the spatial running success probability minus 0.5 (spd) alone and "
            'the 200 ms low-pass filtered token lead (e_filt) alone (the "evidence" naming '
            "test, one-sided test of R² > 0), then the head-to-head difference e_filt − spd, "
            "which is separate evidence; bars are 95% confidence intervals across participants. "
            f"{MARKER_NOTE} Maps show left − right pair clusters of the difference. {MAP_NOTE}"
        )
        return finish_panel(
            fig,
            out_dir,
            "panel_A5a_efilt_vs_spd_r2",
            lead,
            naming_df,
            shown,
            include_speed_def=False,
            extra="" if vis else VISUAL_CAVEAT,
        )


def panel_a5b_lag_profiles_and_vif(layout: Layout, naming_df: DF, out_dir: Path):
    """Panel A5b: fixed-lag CV R2 profiles of each regressor and e_filt-spd collinearity."""
    cv = where_rows(
        load_table(layout.table("evidence_regressors", "single_regressor_cv_r2.tsv")),
        lag_mode="fixed",
    )
    vif = load_table(layout.table("evidence_regressors", "collinearity_vif.tsv"))
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(1, 3, width="double", panel_height_in=2.2)
        for c_i, reg in enumerate(("spd_spatial", "e_filt_spatial")):
            for (band, comp), d in where_rows(cv, regressor=reg).groupby(["band", "component"]):
                axes[0, c_i].errorbar(
                    d["lag_ms"],
                    d["mean_cv_r2"],
                    d["sem"],
                    lw=0.7,
                    capsize=1,
                    label=component_meta(naming_df, band, comp)["title"],
                )
            axes[0, c_i].set(title=reg, xlabel="Lag (ms)", ylabel="CV R²")
        for (cond, cls), d in vif.groupby(["condition", "trial_class"]):
            axes[0, 2].plot(
                d["lag_ms"],
                d["mean_vif_efilt"],
                color=style.SPEED_COLORS[cond],
                ls="-" if cls == const.TRIAL_CLASSES[0] else "--",
                lw=0.7,
            )
        axes[0, 2].set(title="Collinearity", xlabel="Lag (ms)", ylabel="Mean VIF")
        axes[0, 0].legend(fontsize=4)
        lead = (
            "Cross-validated R² at each fixed lag between the token clock and the MEG sample "
            "(mean ± SEM across participants; the naming test chooses the lag inside training "
            "folds), and the variance inflation factor of e_filt and spd by speed (colour) "
            "and trial class (line style)."
        )
        return finish_panel(
            fig,
            out_dir,
            "panel_A5b_lag_profiles_and_vif",
            lead,
            naming_df,
            replicated_pairs(naming_df),
        )


def _roi_curve_panel(layout, naming_df, out_dir, stem, specs, lead, extra=""):
    """Rows of planned-region curves with cluster bars and the PC alignment forest."""
    curves = load_table(layout.table("lateralization", "planned_roi_curves.tsv"))
    summary = load_table(layout.table("lateralization", "planned_roi_summary.tsv"))
    align = load_table(layout.table("lateralization", "lateralization_vs_pc_corr.tsv"))
    locks = ("decision", "enter")
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(len(specs), 3, width="double", panel_height_in=1.2)
        for r_i, (band, frame, roi) in enumerate(specs):
            for c_i, lock in enumerate(locks):
                ax = axes[r_i, c_i]
                d = where_rows(curves, band=band, frame=frame, roi_group=roi, lock=lock)
                ax.plot(d["time_s"], d["mean_diff_db"], color=style.INK)
                ax.fill_between(
                    d["time_s"],
                    d["mean_diff_db"] - d["sem_diff_db"],
                    d["mean_diff_db"] + d["sem_diff_db"],
                    color=style.INK,
                    alpha=0.15,
                )
                draw_cluster_bars(
                    ax,
                    where_rows(summary, band=band, frame=frame, roi_group=roi, lock=lock),
                    {"balanced_vs_zero": style.INK, "fast_minus_slow": "#e34948"},
                )
                ax.axvline(0.0, color=style.INK_MUTED, ls=":", lw=0.7)
                ax.set(title=f"{band} {roi} {frame}: {LOCK_TITLES[lock]}", ylabel="dB")
            a = where_rows(align, roi_band=band, roi_group=roi, frame=frame)
            titles = [
                component_meta(naming_df, r.pc_band, int(r.component))["title"]
                for r in a.itertuples(index=False)
            ]
            forest_ci_ax(
                axes[r_i, 2], a, titles, "mean_r", title="Correlation with PCs", xlabel="r"
            )
        shown = [(str(r.pc_band), int(r.component)) for r in align.itertuples(index=False)]
        cap = f"{lead} {LAT_DEF} {CLUSTER_NOTE} Black bars: lateralization vs 0; red: Fast − Slow."
        return finish_panel(
            fig, out_dir, stem, cap, naming_df, shown, extra=f"{MARKER_NOTE} {extra}".strip()
        )


def panel_a7a_motor_choice(layout, naming_df, out_dir):
    """Panel A7a: chosen-hand lateralization of motor beta and its correlation with each PC."""
    return _roi_curve_panel(
        layout,
        naming_df,
        out_dir,
        "panel_A7a_motor_choice_lateralization",
        [("beta", "choice", "M1_S1"), ("beta", "choice", "PMd")],
        "Beta-band lateralization relative to the chosen hand in primary sensorimotor (M1/S1) "
        "and dorsal premotor (PMd) regions, mean ± SEM across participants, and the Fisher-z "
        "Pearson correlation of each replicated component's Right − Left curve with it.",
    )


def panel_a7b_visual_stimulus(layout, naming_df, out_dir):
    """Panel A7b: posterior alpha lateralization relative to the leading side and each token."""
    return _roi_curve_panel(
        layout,
        naming_df,
        out_dir,
        "panel_A7b_visual_stimulus_lateralization",
        [("alpha", f, "visual") for f in const.STIMULUS_MODES[:3]],
        "Alpha-band lateralization in planned visual regions relative to the side leading at "
        "the decision, the side leading at each sample, and the side of the current token "
        "(before the press only), mean ± SEM across participants.",
        extra=VISUAL_CAVEAT,
    )


def panel_a7e_motor_beta_commit_vs_dt(layout, naming_df, out_dir):
    """Panel A7e: motor beta at commitment and at the press across DT quintiles, and slopes."""
    q = where_rows(
        load_table(layout.table("lateralization", "commit_power_vs_dt_quintiles.tsv")),
        band="beta",
        speed="pooled",
    )
    rois = where_rows(
        load_table(layout.table("lateralization", "commit_power_vs_dt_rois.tsv")), band="beta"
    )
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(1, 3, width="double", panel_height_in=2.2)
        for c_i, roi in enumerate(const.MOTOR_BETA_ROIS):
            for (measure, lock), d in where_rows(q, roi_group=roi).groupby(
                ["hemisphere_measure", "lock"]
            ):
                axes[0, c_i].errorbar(
                    d["mean_dt_s"],
                    d["mean_power_db"],
                    d["within_sem_power_db"],
                    capsize=1,
                    lw=0.8,
                    ls="-" if lock == "decision" else "--",
                    color="#e34948" if measure == "contra" else "#2a78d6",
                    label=f"{measure} {lock}",
                )
            axes[0, c_i].set(title=roi, xlabel="Mean decision time (s)", ylabel="Beta power (dB)")
        axes[0, 0].legend(fontsize=4)
        labels = list(rois["roi_group"] + " " + rois["hemisphere_measure"] + " " + rois["lock"])
        forest_ci_ax(
            axes[0, 2],
            rois,
            labels,
            "mean_slope",
            ref_label="fixed threshold",
            title="Slope on log decision time",
            xlabel="dB per log unit",
        )
        cap = (
            "Contralateral (red) and ipsilateral (blue) beta power relative to the chosen hand "
            "at estimated commitment ([-0.2, 0] s, solid) and at the press (dashed) across "
            "decision-time quintiles (error bars: within-participant SEM, Cousineau–Morey), "
            "and participant slopes on log decision time with speed and trial class as "
            "covariates (95% confidence intervals). A slope of zero is what a fixed "
            f"contralateral motor beta threshold predicts. {MARKER_NOTE}"
        )
        return style.save_panel(fig, out_dir, "panel_A7e_motor_beta_commit_vs_dt", caption=cap)


def panel_a7g_choice_commit_vs_dt(
    layout: Layout, naming_df: DF, out_dir: Path, press_s: float
) -> list[Path]:
    """Panel A7g: toward-chosen level of each "choice" component against decision time.

    One figure per component named "choice" in the main cell; none when nothing is named.
    (a) Fast and Slow per decision-time fifth within each block over the 0.5 s before
    estimated commitment; (b) each participant's slope on log decision time at commitment and
    at the press, their one-sample tests and the paired test.
    """
    cell = const.DEFAULT_STATE_SPACE_CELL
    tables = {
        key: load_table(layout.table("timecourses", f"toward_chosen_commit_{key}.tsv", cell))
        for key in ("vs_dt", "vs_dt_slopes", "dt_fifths")
    }
    reg = where_rows(tables["vs_dt"], speed_scope="all")
    if reg.empty:
        return []
    slopes_df = where_rows(tables["vs_dt_slopes"], speed_scope="all")
    named = reg[["band", "component"]].drop_duplicates()
    levels = ["commit_level", "press_level"]
    written: list[Path] = []
    for band, comp in named.itertuples(index=False):
        tests = where_rows(reg, band=band, component=comp).set_index("outcome")
        wide = where_rows(slopes_df, band=band, component=comp).pivot(
            index="subject", columns="outcome", values="beta_log_dt"
        )
        wide = wide.reindex(columns=levels).to_numpy(dtype=float)
        sym = style.BAND_SYMBOLS.get(band, band)
        with paper_style():
            fig = plt.figure(figsize=(120 / 25.4, 55 / 25.4))
            ax_a = fig.add_axes((0.09, 0.27, 0.48, 0.66))
            ax_b = fig.add_axes((0.72, 0.27, 0.26, 0.66))
            speed_bin_lines(ax_a, where_rows(tables["dt_fifths"], band=band, component=comp))
            ax_a.set(ylabel=f"{sym} PC{comp} toward chosen (a.u.)")
            ax_b.axhline(0.0, color=style.INK_MUTED, lw=0.6, ls="--")
            slope_pair_ax(ax_b, wide, tests, levels)
            letter(ax_a, "a")
            letter(ax_b, "b")
            legend_row(fig, [("Speed", speed_key())], y=0.04, x=0.09)
            harmonize_text(fig)
        commit_txt, press_txt, diff_txt = (
            format_test(tests.loc[out], "mean_beta_log_dt")
            for out in ("commit_level", "press_level", "commit_minus_press")
        )
        lo, hi = tests.loc["commit_level", ["ci95_low", "ci95_high"]].to_numpy(dtype=float)
        if lo > 0.0 or hi < 0.0:
            ci_txt = (
                f"The 95% confidence interval of the slope at estimated commitment ({lo:.2f} to "
                f"{hi:.2f}) excludes zero, the slope a fixed threshold predicts."
            )
        else:
            ci_txt = (
                f"The 95% confidence interval of the slope at estimated commitment ({lo:.2f} to "
                f"{hi:.2f}) includes zero; it excludes slopes below {lo:.2f} and above {hi:.2f}."
            )
        holm = (
            f'; p values are Holm-adjusted across the {len(named)} components named "choice"'
            if len(named) > 1
            else ""
        )
        lead = (
            f'{sym} PC{comp} "choice" ({style.STATE_SPACE_CELL_LABELS[cell]}), toward-chosen '
            "score: within each participant and block, the score minus the midpoint of the mean "
            "right-choice and mean left-choice scores, with the sign flipped on left-choice "
            "trials, so that positive values lie toward the chosen side. Windows: the 0.5 s "
            "before estimated commitment (button press minus the participant's simple reaction "
            f"time, {1000 * press_s:.0f} ms on average across participants) and the 0.5 s before "
            "the press. A fixed threshold on this component predicts a slope of zero on decision "
            "time at estimated commitment. (a) Mean toward-chosen score over the 0.5 s before "
            "estimated commitment in Fast (red) and Slow (purple) blocks, per decision-time "
            "fifth (go cue to estimated commitment) within each block, at the fifth's mean "
            "decision time in that block (Fast and Slow points offset by 12 ms). Error bars: "
            "within-participant 95% confidence intervals (Cousineau–Morey) across the ten fifth "
            "× block means; they show the spread of the means and are not a test per fifth. "
            "(b) Each participant's slope of the single-trial toward-chosen score on the "
            "logarithm of decision time (s), with block and trial class as covariates, at "
            "estimated commitment and at the press (grey dots, a line joins each participant's "
            "two slopes), and the mean across participants with its Student-t 95% confidence "
            "interval (black); dashed line: slope of zero. Slope at estimated commitment: "
            f"{commit_txt}; slope at the press: {press_txt}; commitment slope minus press slope "
            f"(paired t-test, bracket): {diff_txt}. {ci_txt} A slope whose confidence interval "
            "includes zero does not show that the level at commitment is constant, because no "
            "equivalence test is run. Asterisks: * p < 0.05, ** p < 0.01, *** p < 0.001; n.s. "
            'p ≥ 0.05. These tests were run only on the components named "choice" (two-sided '
            f"t-tests, α = 0.05){holm}."
        )
        stem = "panel_A7g_choice_commit_vs_dt"
        if len(named) > 1:
            stem = f"{stem}_{band}_pc{comp}"
        written.extend(finish_panel(fig, out_dir, stem, lead, naming_df, [(band, int(comp))]))
    return written


TOWARD_SPECS = (
    ("evidence_against_choice", "Errors, evidence against the choice", {"color": "black"}),
    ("correct", "Correct", {"color": "0.5"}),
    ("evidence_for_choice", "Errors, evidence for the choice", {"color": "0.72", "ls": "--"}),
)


def _test_text(r: pd.Series) -> str:
    """Mean, Student-t 95% CI, t and Holm-adjusted p of one ``toward_chosen_errors.tsv`` row."""
    p = f"{r['p_holm']:.3f}" if r["p_holm"] >= 0.001 else f"{r['p_holm']:.1e}"
    return (
        f"{r['mean']:.2f} (95% CI {r['ci95_low']:.2f} to {r['ci95_high']:.2f}), "
        f"t({int(r['n_subjects']) - 1}) = {r['t']:.2f}, p = {p}"
    )


def panel_a2i_toward_chosen_errors(
    layout: Layout, naming_df: DF, out_dir: Path, press_s: float
) -> list[Path]:
    """Panel A2i: toward-chosen score on errors by evidence direction ("choice" components).

    One panel per component named "choice" in the main cell; none when nothing is named.
    (a) time courses per trial set, (b) each participant's window value and the tests.
    """
    cell = const.DEFAULT_STATE_SPACE_CELL
    table = load_table(layout.table("timecourses", "toward_chosen_errors.tsv", cell))
    # A component with no participant in both trial sets has no curves to draw.
    table = table.loc[table["n_subjects"].gt(0)]
    if table.empty:
        return []
    against, correct, for_choice = (name for name, _, _ in TOWARD_SPECS)
    contrast = f"{against}_minus_{correct}"
    n_named = table[["band", "component"]].drop_duplicates().shape[0]
    path = layout.table("timecourses", "toward_chosen_error_curves.h5", cell)
    written: list[Path] = []
    with h5py.File(path, "r") as handle:
        for (band, comp), rows in table.groupby(["band", "component"], sort=False):
            row = rows.set_index("set_or_contrast")
            grp = handle[f"{band}/pc{comp}"]
            times = grp["times"][:]
            stack = np.stack([grp[f"curve_{name}"][:] for name, _, _ in TOWARD_SPECS], axis=1)
            half = np.stack([within_subject_error(stack[:, :, t]) for t in range(times.size)], 1)
            sym = style.BAND_SYMBOLS.get(band, band)
            with paper_style():
                fig = plt.figure(figsize=(89 / 25.4, 52 / 25.4))
                ax_a = fig.add_axes((0.13, 0.27, 0.56, 0.66))
                ax_b = fig.add_axes((0.80, 0.27, 0.17, 0.66))
                ax_a.axvspan(0.0, press_s, color=style.INK_MUTED, alpha=0.15, lw=0, zorder=0)
                ax_a.axhline(0.0, color="#cccccc", lw=0.6)
                top = blended_transform_factory(ax_a.transData, ax_a.transAxes)
                ax_a.plot(
                    const.A2_SCALAR_WINDOWS_S["pre_500ms"],
                    [0.98, 0.98],
                    color=LIGHT,
                    lw=2.0,
                    transform=top,
                    solid_capstyle="butt",
                )
                for (_, _, kw), mean, hw in zip(TOWARD_SPECS, np.nanmean(stack, axis=0), half):
                    ax_a.plot(times, mean, lw=1.1, **kw)
                    ax_a.fill_between(
                        times, mean - hw, mean + hw, color=kw["color"], alpha=0.14, lw=0
                    )
                ax_a.set(
                    xlim=const.TOWARD_CHOSEN_CURVE_WINDOW_S,
                    xticks=(-1.5, -1.0, -0.5, 0.0, 0.5),
                    xlabel="Time from estimated commitment (s)",
                    ylabel=f"{sym} PC{comp} toward chosen (a.u.)",
                )
                ax_a.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
                rng = np.random.default_rng(0)
                ax_b.axhline(0.0, color="#cccccc", lw=0.6)
                for x_pos, (name, _, kw) in enumerate(TOWARD_SPECS[:2]):
                    vals = grp[f"window_{name}"][:]
                    ax_b.scatter(
                        x_pos - 0.12 + rng.uniform(-0.1, 0.1, vals.size),
                        vals,
                        s=5,
                        color=GREY,
                        alpha=0.7,
                        lw=0,
                    )
                    r = row.loc[name]
                    ax_b.errorbar(
                        [x_pos + 0.2],
                        [r["mean"]],
                        yerr=[[r["mean"] - r["ci95_low"]], [r["ci95_high"] - r["mean"]]],
                        color=kw["color"],
                        marker="o",
                        ms=3.5,
                        elinewidth=0.9,
                        capsize=0,
                    )
                    ax_b.annotate(
                        significance_marker(r["p_holm"]),
                        (x_pos + 0.2, r["ci95_high"]),
                        xytext=(0, 2),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                    )
                y_top = ax_b.get_ylim()[1]
                ax_b.plot([0.2, 1.2], [y_top, y_top], color="black", lw=0.6, clip_on=False)
                ax_b.annotate(
                    significance_marker(row.loc[contrast, "p_holm"]),
                    (0.7, y_top),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    annotation_clip=False,
                )
                ax_b.set(xlim=(-0.4, 1.5), xticks=[0.0, 1.0], ylabel="Window mean (a.u.)")
                ax_b.set_xticklabels(["Evidence\nagainst", "Correct"])
                ax_b.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
                letter(ax_a, "a")
                letter(ax_b, "b")
                key = [({"lw": 1.1, **kw}, label) for _, label, kw in TOWARD_SPECS]
                legend_row(fig, [("Trials", key)], y=0.04, x=0.13)
                harmonize_text(fig)
            n_trials = grp[f"n_trials_{against}"][:]
            dts = {name: np.median(grp[f"median_dt_s_{name}"][:]) for name, _, _ in TOWARD_SPECS}
            a, c, d = row.loc[against], row.loc[correct], row.loc[contrast]
            n, n_out = int(a["n_subjects"]), int(a["n_subjects_excluded"])

            slower = (
                "; errors with evidence against the choice have a longer median decision time than "
                "correct trials"
                if dts[against] > dts[correct]
                else ""
            )
            holm = (
                f' p values are Holm-adjusted across the {n_named} components named "choice".'
                if n_named > 1
                else ""
            )
            lead = (
                f'{sym} PC{comp} "choice" ({style.STATE_SPACE_CELL_LABELS[cell]}): toward-chosen '
                "score on single trials, time 0 at estimated commitment (button press minus the "
                "participant's simple reaction time; grey strip: commitment to press, "
                f"{1000 * press_s:.0f} ms on average). For each participant and block (Fast, "
                "Slow), the midpoint is the mean of the right-choice mean and the left-choice "
                "mean over all trials; the toward-chosen score is the score minus that midpoint, "
                "with its sign flipped on left-choice trials, so positive values are toward the "
                "chosen side. Trials are sorted by the token lead at estimated commitment "
                "relative to the chosen side: errors where the tokens favoured the side not "
                "chosen (evidence against the choice, black), errors where they favoured the "
                "chosen side (evidence for the choice, light grey, dashed) and correct trials "
                "(mid grey); errors with tied tokens are not used. Each set's value is the mean "
                "of its right-choice and left-choice means in each block, averaged over the "
                "blocks. A component that follows the choice stays positive on errors with "
                "evidence against the choice; a component that follows the evidence turns "
                "negative on them. Participants with at least "
                f"{const.TOWARD_CHOSEN_MIN_TRIALS} errors with evidence against the choice, at "
                f"least one per chosen side, are included: n = {n} participants, {n_out} left "
                "out; errors with evidence against the choice per participant: median "
                f"{np.median(n_trials):g}, range {n_trials.min()} to {n_trials.max()}. Median "
                "decision time (go cue to estimated commitment; median over participants of "
                f"each participant's median): {dts[against]:.2f} s for errors with evidence "
                f"against the choice, {dts[for_choice]:.2f} s for errors with evidence for the "
                f"choice and {dts[correct]:.2f} s for correct trials{slower}. (a) Mean over "
                "participants. Bands: within-participant 95% confidence intervals "
                "(Cousineau–Morey) across the three trial sets. Light grey bar at the top: the "
                "window from 0.5 s before estimated commitment to estimated commitment. (b) Each "
                "participant's mean toward-chosen score in that window (grey, random horizontal "
                "spread) and the mean across participants with its Student-t 95% confidence "
                f"interval: errors with evidence against the choice {_test_text(a)}; correct trials "
                f"{_test_text(c)}; difference (errors with evidence against the choice minus correct "
                f"trials, paired) {_test_text(d)}. Asterisks above each interval: one-sample t-test "
                "against zero; above the bracket: the paired t-test; * p < 0.05, ** p < 0.01, "
                f"*** p < 0.001, n.s. p ≥ 0.05.{holm} The 95% confidence interval spans "
                f"{a['ci95_high'] - a['ci95_low']:.2f} units for errors with evidence against the "
                f"choice and {c['ci95_high'] - c['ci95_low']:.2f} units for correct trials."
            )
            stem = "panel_A2i_toward_chosen_errors"
            if n_named > 1:
                stem = f"{stem}_{band}_pc{comp}"
            written.extend(finish_panel(fig, out_dir, stem, lead, naming_df, [(band, comp)]))
    return written


# Camera of the 3D class paths: "urgency" runs left to right and "choice" upwards, so their
# plane faces the reader; the third component points into the page at a slight angle.
TRAJ_VIEW = {"elev": 12.0, "azim": -72.0}
# Dash and gap length of left-choice paths, in seconds of path time.
LEFT_DASH_S = 0.04
TRAJ_SIGN_NOTE = (
    "Principal component sign is arbitrary; each score is multiplied by −1 where needed so that "
    'the component named "urgency" rises before the press and, for the other components, a '
    "qualifying Right − Left difference is positive or else the mean slope before the press is "
    "nonnegative."
)


def panel_a2g_trajectories_3d(
    layout: Layout, naming_df: DF, out_dir: Path, *, cell: str
) -> list[Path]:
    """Panel A2g: six class paths in the "urgency" x "choice" x third-component space.

    One 3D plot per band of ``class_paths_3d_axes.tsv``; none when the table has no row.
    Plot axes: x "urgency", vertical "choice", depth the third component.
    """
    table = load_table(layout.table("trajectories", "class_paths_3d_axes.tsv", cell))
    written: list[Path] = []
    path = layout.table("trajectories", "class_paths_3d.h5", cell)
    with h5py.File(path, "r") as handle:
        for row in table.itertuples(index=False):
            band, sym = str(row.band), style.BAND_SYMBOLS.get(str(row.band), str(row.band))
            grp = handle[band]
            times = grp["times"][:]
            paths = grp["paths"][:][..., [0, 2, 1]]
            names = [n.decode() for n in grp["class_names"][:]]
            n_sub = grp["n_subjects"][:]
            j_commit = int(np.argmin(np.abs(times)))
            with paper_style():
                fig = plt.figure(figsize=(120 / 25.4, 105 / 25.4))
                ax = fig.add_axes((0.02, 0.13, 0.94, 0.85), projection="3d", computed_zorder=False)
                for name, xyz in zip(names, paths, strict=True):
                    cls, side = name.split("-")
                    rgb = to_rgb(style.CLASS_COLORS[cls])
                    fin = np.isfinite(xyz[:, 0])
                    pts, t_pts = xyz[fin], times[fin]
                    seg = np.stack([pts[:-1], pts[1:]], axis=1)
                    fade = np.linspace(0.25, 1.0, len(seg)) ** 1.2
                    keep = np.ones(len(seg), dtype=bool)
                    if side == "left":
                        keep = ((t_pts[:-1] - t_pts[0]) // LEFT_DASH_S) % 2 == 0
                    colors = [(*rgb, a) for a in fade[keep]]
                    ax.add_collection3d(Line3DCollection(seg[keep], colors=colors, linewidths=1.0))
                    marks = [(pts[-1], "D", 12)]
                    if fin[j_commit]:
                        marks.append((xyz[j_commit], "o", 14))
                    for point, marker, size in marks:
                        ax.scatter(
                            *point[:, None],
                            marker=marker,
                            s=size,
                            color=rgb,
                            edgecolors="white",
                            linewidths=0.4,
                            depthshade=False,
                            zorder=5,
                        )
                ax.scatter([0], [0], [0], marker="s", s=14, color=style.INK, depthshade=False)
                drawn = np.vstack([paths.reshape(-1, 3), np.zeros((1, 3))])
                lo, hi = np.nanmin(drawn, axis=0), np.nanmax(drawn, axis=0)
                pad = 0.03 * (hi - lo)
                ax.set(xlim=(lo[0] - pad[0], hi[0] + pad[0]), ylim=(lo[1] - pad[1], hi[1] + pad[1]))
                ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2])
                ax.set_xlabel(f"{sym} PC{row.urgency_component} · “urgency”")
                ax.set_ylabel(f"{sym} PC{row.third_component}")
                ax.set_zlabel(f"{sym} PC{row.choice_component} · “choice”")
                for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                    axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
                    axis.set_major_locator(MaxNLocator(nbins=3))
                ax.grid(False)
                ax.view_init(**TRAJ_VIEW)
                class_key = [
                    ({"color": style.CLASS_COLORS[c], "lw": 1.2}, c.capitalize())
                    for c in const.TRIAL_CLASSES
                ]
                side_key = [
                    ({"color": style.INK, "lw": 1.0, "ls": style.SIDE_LINESTYLES[sd]}, sd.title())
                    for sd in const.SIDE_LABELS
                ]
                marker_key = [
                    ({"color": style.INK, "lw": 0, "marker": m, "ms": 3.5}, label)
                    for m, label in (
                        ("s", "First token (origin)"),
                        ("o", "Estimated commitment"),
                        ("D", "Press"),
                    )
                ]
                legend_row(fig, [("Trial class", class_key), ("Chosen side", side_key)], y=0.07)
                legend_row(fig, [("Markers", marker_key)], y=0.03)
                harmonize_text(fig)
            n_lo, n_hi = int(n_sub.min()), int(n_sub.max())
            n_text = f"{n_lo}" if n_lo == n_hi else f"{n_lo} to {n_hi}"
            press_ms = 1000.0 * float(np.nanmean(grp["t_press_s"][:]))
            u, c, z = row.urgency_component, row.choice_component, row.third_component
            lead = (
                f'{sym} PC{u} "urgency", {sym} PC{c} "choice" and {sym} PC{z} '
                f"({style.STATE_SPACE_CELL_LABELS[cell]}); time zero is estimated commitment "
                "(button press minus the participant's simple reaction time). Each path is one "
                "trial class and chosen side: for each participant, the mean of the Fast-block and "
                "Slow-block class means (Fast and Slow pooled), then the mean across participants "
                f"({n_text} participants per path). A path starts at its class's first token, "
                f"which appears {1000 * const.FIRST_TOKEN_S:.0f} ms after the go cue; its time "
                "before estimated commitment is the class's mean decision time (go cue to "
                f"estimated commitment) minus {1000 * const.FIRST_TOKEN_S:.0f} ms. A path ends at "
                f"the press ({press_ms:.0f} ms after estimated commitment on average). "
                "Each path is shifted so that its first sample is the origin (black square); "
                "circles mark estimated commitment and diamonds the press. Before the shift, the "
                '"choice" coordinate is centred, at each time and for each trial class, on the '
                "mean of the right-choice and left-choice paths. All three coordinates are "
                f"smoothed with a {const.TRAJECTORY_SMOOTH_S:.1f} s moving average. Third axis: "
                "of the band's other replicated components, the one with the longest time inside "
                "the significant Right − Left or Fast − Slow clusters drawn in A2a between the "
                f"earliest first token and the latest press ({row.window_start_s:+.2f} to "
                f"{row.window_end_s:+.2f} s; ties go to the lower component number): {sym} PC{z}, "
                f"{1000 * row.third_cluster_time_s:.0f} ms. Colour: trial class; solid lines: "
                "right choices; dashed lines: left choices; each path fades from pale at the first "
                "token to solid at the press. The paths are descriptive; no statistical test is "
                "made on them."
            )
            stem = "panel_A2g_trajectories_3d" + (f"_{band}" if len(table) > 1 else "")
            written.extend(
                finish_panel(
                    fig,
                    out_dir,
                    stem,
                    lead,
                    naming_df,
                    [(band, int(u)), (band, int(c)), (band, int(z))],
                    sign_note=TRAJ_SIGN_NOTE,
                )
            )
    return written


def render_pr_b_panels(
    analysis_root: str | Path,
    steps_root: str | Path,
    *,
    subjects_dir: str | Path | None = None,
    surfaces: surface.CorticalSurfaces | None = None,
) -> list[Path]:
    """Re-render the PR-A panels with the final names, then the PR-B panels.

    Main cell only, except A2g, which is also drawn for each other full cell.
    """
    layout = Layout(analysis_root)
    cell = const.DEFAULT_STATE_SPACE_CELL
    written = render_pr_a_panels(
        analysis_root, steps_root, subjects_dir=subjects_dir, surfaces=surfaces
    )
    naming = load_table(layout.table("components", "naming_criteria.tsv"))
    out = layout.figures_dir(cell)
    steps = layout.steps_layout(cell, base_steps_root=steps_root)
    press_s = commit_to_press_s(steps)
    parcels = load_table(layout.table("components", "parcel_loadings.tsv"))
    sources = parcels["source"].astype(str).drop_duplicates().tolist()
    surfaces = surfaces or surface.load_fsaverage_surfaces(subjects_dir, sources)
    lat = layout.tables_dir(cell) / "lateralization"
    choice = load_table(lat / "frame_choice_clusters.tsv")
    errors = load_table(lat / "error_decoupling_180pairs.tsv")
    maps = load_table(lat / "commit_power_vs_dt_maps.tsv")
    maps = maps.loc[maps["cluster_p"] < const.FDR_ALPHA].assign(p_cluster=0.0, q_fdr=0.0)
    results = [
        panel_a1d_secondary_passers(naming, out),
        panel_a1e_visual_check_sheet(layout, steps, naming, out, surfaces),
        panel_a2c_separation_vs_level(layout, steps, naming, out),
        panel_a2i_toward_chosen_errors(layout, naming, out, press_s),
        panel_a2g_trajectories_3d(layout, naming, out, cell=cell),
        *(
            panel_a2g_trajectories_3d(
                layout,
                load_table(layout.table("components", "naming_criteria.tsv", other)),
                layout.figures_dir(other),
                cell=other,
            )
            for other in const.FULL_STATE_SPACE_CELLS
            if other != cell
            and layout.table("trajectories", "class_paths_3d_axes.tsv", other).is_file()
        ),
        panel_a5a_efilt_vs_spd(layout, naming, out, surfaces, sources),
        panel_a5b_lag_profiles_and_vif(layout, naming, out),
        panel_a7a_motor_choice(layout, naming, out),
        panel_a7b_visual_stimulus(layout, naming, out),
        _map_panel(
            [
                (
                    f"{b} chosen hand, {LOCK_TITLES['enter']}",
                    where_rows(choice, band=b, lock="enter", contrast="balanced_vs_zero"),
                    "pairs",
                    "mean_diff_db",
                )
                for b in const.BAND_NAMES
            ],
            surfaces,
            sources,
            out,
            "panel_A7c_wholecortex_180pair_maps",
            f"Spatiotemporal clusters of chosen-hand lateralization before and after the press "
            f"in 180 left/right parcel pairs per band. {LAT_DEF}",
        ),
        _map_panel(
            [
                (
                    f"{b} unchosen-lead errors",
                    where_rows(errors, band=b, lock="enter"),
                    "pairs",
                    "mean_diff_db",
                )
                for b in const.BAND_NAMES
            ],
            surfaces,
            sources,
            out,
            "panel_A7d_error_decoupling_map",
            "Chosen-hand lateralization on errors where the evidence favoured the unchosen side "
            "at the decision (at least 5 such errors per side). Positive values follow the "
            f"chosen hand; negative values follow the leading evidence. {LAT_DEF}",
        ),
        panel_a7e_motor_beta_commit_vs_dt(layout, naming, out),
        panel_a7g_choice_commit_vs_dt(layout, naming, out, press_s),
        _map_panel(
            [
                (
                    f"{b} {m}",
                    where_rows(maps, band=b, lock="decision", hemisphere_measure=m),
                    "unit_name",
                    "mean_slope",
                )
                for b in const.BAND_NAMES
                for m in ("unflipped", "contra", "ipsi", "contra_minus_ipsi")
            ],
            surfaces,
            sources,
            out,
            "panel_A7f_wholecortex_commit_vs_dt_map",
            "Slope of power at estimated commitment ([-0.2, 0] s) on log decision time, with "
            "speed and trial class as covariates, in 360 parcels (unflipped, chosen hand as an "
            "extra covariate) and in 180 pairs relative to the chosen hand (contralateral, "
            "ipsilateral, their difference). A slope of zero matches a fixed threshold.",
        ),
    ]
    return written + [p for r in results for p in r]


def main(argv: Sequence[str] | None = None) -> int:
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description="Render standalone PR-B state-space panels.")
    p.add_argument("--config", required=True, help="State-space analysis TOML.")
    cfg = StateSpaceAnalysisConfig.from_toml(p.parse_args(argv).config)
    for path in render_pr_b_panels(
        cfg.resolved_analysis_root, cfg.state_space.output_root, subjects_dir=cfg.subjects_dir
    ):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
