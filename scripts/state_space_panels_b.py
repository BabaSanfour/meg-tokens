"""Render the ten standalone PR-B state-space panels (main cell) from saved tables only."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pandas as pd
from state_space_panels_a import (
    CLUSTER_NOTE,
    MARKER_NOTE,
    VISUAL_CAVEAT,
    component_meta,
    draw_cluster_bars,
    finish_panel,
    forest_ci_ax,
    render_pr_a_panels,
    replicated_pairs,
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


def render_pr_b_panels(
    analysis_root: str | Path,
    steps_root: str | Path,
    *,
    subjects_dir: str | Path | None = None,
    surfaces: surface.CorticalSurfaces | None = None,
) -> list[Path]:
    """Re-render the PR-A panels with the final names, then the PR-B panels (main cell)."""
    layout = Layout(analysis_root)
    cell = const.DEFAULT_STATE_SPACE_CELL
    written = render_pr_a_panels(
        analysis_root, steps_root, subjects_dir=subjects_dir, surfaces=surfaces
    )
    naming = load_table(layout.table("components", "naming_criteria.tsv"))
    out = layout.figures_dir(cell)
    steps = layout.steps_layout(cell, base_steps_root=steps_root)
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
