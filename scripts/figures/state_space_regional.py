"""State-space figures for trajectory geometry, tonic baselines, feedback, and pre-press DT."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import h5py
from matplotlib.axes import Axes
import matplotlib.pyplot as plt
import numpy as np

from meg_tokens.core import constants as const
from meg_tokens.io import (
    StateSpaceAnalysisLayout as Layout,
    StateSpaceLayout as Steps,
    index_by_name,
    load_table,
)
from meg_tokens.reports import style
from behavior_figure1 import GREY, letter, significance_marker
from state_space import (
    DF,
    _component,
    _condition_curves,
    _draw_cluster_bars,
    _replicated_pairs,
    _where,
)
from state_space_dynamics import ROI_LABELS, _forest, _save_surface_map, _surface_rows

ROIS = {**ROI_LABELS, "operculum_control": "Operculum control", "frontal_theta": "Frontal theta"}
SENTINELS = {
    "veog": "Vertical EOG",
    "heog": "Horizontal EOG",
    "rim_65_100": "Occipital rim 65–100 Hz",
    "rim_110_140": "Occipital rim 110–140 Hz",
}
CCOL = {
    "fast_minus_slow": style.SPEED_COLORS[const.FAST_CONDITION],
    "right_minus_left": "#0072b2",
    "fast_vs_slow": style.SPEED_COLORS[const.FAST_CONDITION],
    "right_vs_left": "#0072b2",
}
BANDS, SYM = list(const.BAND_NAMES), style.BAND_SYMBOLS


def _sig_rows(df: DF, ucol: str, vcol: str, groups: Sequence[tuple[str, dict]]) -> list[tuple]:
    sig = df.loc[df["cluster_p"].lt(const.FDR_ALPHA) & df["cluster_q_fdr"].lt(const.FDR_ALPHA)]
    return [(lbl, _where(sig, **flt).set_index(ucol)[vcol]) for lbl, flt in groups]


def _ci_curve(ax: Axes, df: DF, vcol: str, **kw) -> None:
    if df.empty:
        return
    s = df.sort_values("time_s")
    t, y = s["time_s"].to_numpy(float), s[vcol].to_numpy(float)
    ax.plot(t, y, **kw)
    if {"ci95_low", "ci95_high"}.issubset(s):
        lo, hi = s["ci95_low"].to_numpy(float), s["ci95_high"].to_numpy(float)
        ax.fill_between(t, lo, hi, color=kw["color"], alpha=0.14, lw=0)


def _rlbl(df: DF, col: str) -> list[str]:
    return [f"{SYM[r.band]} {ROIS.get(getattr(r, col), getattr(r, col))}" for r in df.itertuples()]


def trajectory_speed_figure(layout: Layout, steps: Steps, out: Path) -> tuple[Path, Path]:
    """Press-locked top-4 trajectory speed time courses and scalar speed contrasts."""
    cl = _where(
        load_table(layout.table("geometry_stats", "speed_clusters.tsv")),
        space="top4",
        metric_source="condition_mean",
        sigma_ms=25.0,
    )
    sc = _where(
        load_table(layout.table("geometry_stats", "speed_scalars.tsv")),
        space="top4",
        sigma_ms=25.0,
        scalar_metric="auc",
    )
    bands = [b for b in BANDS if steps.geometry_band(band=b).exists()]
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(7.2, 3.6))
        gs = fig.add_gridspec(2, len(bands), height_ratios=[1.1, 1.0], hspace=0.55, wspace=0.3)
        bars = {k: CCOL[k] for k in ("fast_minus_slow", "right_minus_left")}
        fk, sk = style.SPEED_COLORS[const.FAST_CONDITION], style.SPEED_COLORS[const.SLOW_CONDITION]
        for i, band in enumerate(bands):
            ax = fig.add_subplot(gs[0, i])
            with h5py.File(steps.geometry_band(band=band), "r") as h:
                t = h["speed_times"][:]
                grps = index_by_name([str(s) for s in h["groups"].asstr()[:]])
                sp = h["condition_metrics/top4/speed_timecourse_sigma25ms"][:]
            fast = sp[:, [grps["fast-right"], grps["fast-left"]]].mean(1)
            slow = sp[:, [grps["slow-right"], grps["slow-left"]]].mean(1)
            c_f, c_s = {"color": fk, "lw": 1.1}, {"color": sk, "lw": 1.1}
            _condition_curves(ax, t, [(fast, c_f), (slow, c_s)])
            ax.axvline(0.0, color=GREY, ls="--", lw=0.7)
            _draw_cluster_bars(ax, _where(cl, band=band), bars)
            ax.set(title=SYM[band], xlabel="Time from press (s)")
            if i == 0:
                ax.set_ylabel("Speed (a.u./s)")
                letter(ax, "a")
        ax_f = fig.add_subplot(gs[1, :])
        lbls = [f"{SYM[r.band]} {r.contrast.replace('_', ' ')}" for r in sc.itertuples()]
        _forest(ax_f, sc, lbls, "mean_diff", sc["q_fdr"].lt(const.FDR_ALPHA))
        ax_f.set_xlabel("Speed AUC contrast (a.u.)")
        letter(ax_f, "b")
        return style.save_panel(fig, out, "trajectory_speed")


def trajectory_separation_figure(layout: Layout, steps: Steps, out: Path) -> tuple[Path, Path]:
    """Cross-validated squared separation time courses, scalar contrasts, and familywise AUC."""
    cl = _where(load_table(layout.table("geometry_stats", "separation_clusters.tsv")), space="top4")
    sc = _where(
        load_table(layout.table("geometry_stats", "separation_scalars.tsv")),
        space="top4",
        scalar_metric="cv_separation_sq_auc",
    )
    fw_p = layout.table("geometry_stats", "familywise_separation_auc.tsv")
    fw = load_table(fw_p) if fw_p.exists() else DF()
    bands = [b for b in BANDS if steps.geometry_band(band=b).exists()]
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(7.2, 3.8))
        gs = fig.add_gridspec(2, len(bands), height_ratios=[1.1, 1.0], hspace=0.55, wspace=0.3)
        bars = {k: CCOL[k] for k in ("fast_vs_slow", "right_vs_left")}
        for i, band in enumerate(bands):
            ax = fig.add_subplot(gs[0, i])
            with h5py.File(steps.geometry_band(band=band), "r") as h:
                t = h["times"][:]
                fs = h["pair_metrics/top4/fast_vs_slow/cv_separation_sq"][:]
                rl = h["pair_metrics/top4/right_vs_left/cv_separation_sq"][:]
            c_fs = {"color": CCOL["fast_vs_slow"], "lw": 1.1}
            c_rl = {"color": CCOL["right_vs_left"], "lw": 1.1}
            _condition_curves(ax, t, [(fs, c_fs), (rl, c_rl)])
            ax.axhline(0.0, color=GREY, ls=":", lw=0.6)
            ax.axvline(0.0, color=GREY, ls="--", lw=0.7)
            b_cl = _where(cl, band=band).rename(columns={"pair": "contrast"})
            _draw_cluster_bars(ax, b_cl, bars)
            ax.set(title=SYM[band], xlabel="Time from press (s)")
            if i == 0:
                ax.set_ylabel("CV sep² (a.u.²)")
                letter(ax, "a")
        mid = max(1, len(bands) // 2)
        ax_s = fig.add_subplot(gs[1, :mid])
        lbls = [f"{SYM[r.band]} {r.comparison.replace('_', ' ')}" for r in sc.itertuples()]
        _forest(ax_s, sc, lbls, "mean_diff", sc["q_fdr"].lt(const.FDR_ALPHA))
        ax_s.set_xlabel("CV sep² AUC difference (a.u.²·s)")
        letter(ax_s, "b")
        ax_fw = fig.add_subplot(gs[1, mid:])
        if not fw.empty:
            x = np.arange(len(bands))
            for ct, off in (("fast_vs_slow", -0.18), ("right_vs_left", 0.18)):
                sub = _where(fw, contrast=ct).set_index("band").reindex(bands)
                vals = sub["observed_auc"].to_numpy(float)
                ax_fw.bar(x + off, vals, 0.34, color=CCOL[ct], label=ct.replace("_", " "))
                for j, (v, pf) in enumerate(zip(vals, sub["p_fwer"].to_numpy(float))):
                    if np.isfinite(v) and np.isfinite(pf) and pf < const.FDR_ALPHA:
                        mk = significance_marker(pf)
                        ax_fw.text(j + off, v, mk, ha="center", va="bottom", fontsize=6)
            ax_fw.set(xticks=x, xticklabels=[SYM[b] for b in bands], ylabel="Single-trial AUC")
            ax_fw.legend(frameon=False, fontsize=5.5)
        letter(ax_fw, "c")
        return style.save_panel(fig, out, "trajectory_separation")


def trajectory_turn_times_figure(layout: Layout, out: Path) -> tuple[Path, Path]:
    """Hinge turn time against estimated commitment and turn-time contrasts."""
    flt = {"space": "top4", "window_tag": "narrow", "sigma_ms": 25.0, "shift_s": 0.0}
    vc = _where(load_table(layout.table("geometry_stats", "turn_time_vs_commitment.tsv")), **flt)
    sub_df = _where(load_table(layout.table("geometry_stats", "turn_time_subjects.tsv")), **flt)
    tt = _where(
        load_table(layout.table("geometry_stats", "turn_time_tests.tsv")),
        window_tag="narrow",
        sigma_ms=25.0,
    )
    tt = tt.loc[tt["n_subjects"].gt(0)]
    bands = [b for b in BANDS if b in set(vc["band"])]
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(7.2, 3.8))
        gs = fig.add_gridspec(2, len(bands), height_ratios=[1.1, 1.0], hspace=0.58, wspace=0.32)
        for i, band in enumerate(bands):
            ax = fig.add_subplot(gs[0, i])
            pts = _where(sub_df, band=band)
            x, y = pts["commit_rel_press_s"].to_numpy(float), pts["turn_time_s"].to_numpy(float)
            ax.scatter(x, y, s=10, color=style.INK, alpha=0.75)
            lo = min(np.nanmin(x), np.nanmin(y)) if x.size else -0.6
            hi = max(np.nanmax(x), np.nanmax(y)) if x.size else 0.0
            grid = np.linspace(lo, hi, 20)
            ax.plot(grid, grid, color=GREY, ls="--", lw=0.7)
            row = _where(vc, band=band).iloc[0]
            if np.isfinite(row["ols_slope"]) and np.isfinite(row["ols_intercept"]):
                y_fit = row["ols_intercept"] + row["ols_slope"] * grid
                ax.plot(grid, y_fit, color="#b2182b", lw=1.1)
            ax.set(title=f"{SYM[band]} (bd={row['frac_boundary']:.0%})", xlabel="Commit (s)")
            if i == 0:
                ax.set_ylabel("Turn time (s)")
                letter(ax, "a")
        mid, rn = max(1, len(bands) // 2), {"ci95_low_s": "ci95_low", "ci95_high_s": "ci95_high"}
        ax_d, vdf = fig.add_subplot(gs[1, :mid]), vc.rename(columns=rn)
        b_lbls = [SYM[b] for b in vdf["band"]]
        _forest(ax_d, vdf, b_lbls, "mean_delta_s", vdf["q_fdr"].lt(const.FDR_ALPHA))
        ax_d.set_xlabel("Turn − commitment (s)")
        letter(ax_d, "b")
        ax_t = fig.add_subplot(gs[1, mid:])
        if not tt.empty:
            tdf = tt.rename(columns=rn)
            lbls = [f"{r.band} {r.space} {r.contrast.replace('_', ' ')}" for r in tdf.itertuples()]
            _forest(ax_t, tdf, lbls, "mean_diff_s", tdf["q_fdr"].lt(const.FDR_ALPHA))
        ax_t.set_xlabel("Turn-time difference (s)")
        letter(ax_t, "c")
        return style.save_panel(fig, out, "trajectory_turn_times")


def tonic_baseline_figures(layout: Layout, out: Path, surfaces, sources) -> list[Path]:
    """Tonic Fast - Slow cortical maps and ROI/PC/spread summary."""
    reg = _where(load_table(layout.table("tonic", "regions.tsv")), filter_mode="all_runs")
    rows = _sig_rows(reg, "target", "mean_diff_log10", [(SYM[b], {"band": b}) for b in BANDS])
    lbl = "Tonic Fast − Slow (log10)"
    written = list(_save_surface_map(out, "tonic_baseline_maps", rows, surfaces, sources, lbl))
    rois = _where(load_table(layout.table("tonic", "rois.tsv")), filter_mode="all_runs")
    pcs = _where(load_table(layout.table("tonic", "pcs.tsv")), filter_mode="all_runs")
    subs = _where(
        load_table(layout.table("tonic", "subjects.tsv")), filter_mode="all_runs", target_type="pc"
    )
    with style.apply_paper_panel_style():
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), gridspec_kw={"wspace": 0.55})
        r_sig = rois["q_fdr"].lt(const.FDR_ALPHA)
        _forest(axes[0], rois, _rlbl(rois, "roi_group"), "mean_diff_log10", r_sig)
        axes[0].scatter(
            rois["order_adj_mean"], np.arange(len(rois)), marker="D", s=10, color="#b2182b"
        )
        axes[0].set(xlabel="Fast − Slow (log10)", title="Planned regions")
        letter(axes[0], "a")
        if not pcs.empty:
            p_lbl = [f"{SYM[r.band]} PC{int(r.component)}" for r in pcs.itertuples()]
            _forest(axes[1], pcs, p_lbl, "mean_diff_db", pcs["q_fdr"].lt(const.FDR_ALPHA))
            axes[1].scatter(
                pcs["order_adj_mean"], np.arange(len(pcs)), marker="D", s=10, color="#b2182b"
            )
        axes[1].set(xlabel="Fast − Slow (dB)", title="Replicated PCs")
        letter(axes[1], "b")
        if not subs.empty:
            x, y = subs["within_pair_diff"].to_numpy(float), np.abs(subs["diff"].to_numpy(float))
            axes[2].scatter(x, y, s=8, color=style.INK, alpha=0.6)
            hi = max(np.nanmax(x), np.nanmax(y), 0.1)
            axes[2].plot([0, hi], [0, hi], color=GREY, ls="--", lw=0.7)
        axes[2].set(
            xlabel="Within-speed |diff|", ylabel="Fast − Slow |diff|", title="Between vs within"
        )
        letter(axes[2], "c")
        written += list(style.save_panel(fig, out, "tonic_baseline_summary"))
    return written


def feedback_figures(layout: Layout, naming: DF, out: Path, surfaces, sources) -> list[Path]:
    """Feedback component curves, EOG-adjusted cortical maps, and planned ROI / sentinel panels."""
    written: list[Path] = []
    pc_cv = load_table(layout.table("feedback", "pc_error_vs_correct_curves.tsv"))
    pc_cl = load_table(layout.table("feedback", "pc_error_vs_correct_clusters.tsv"))
    ft_al = load_table(layout.table("feedback", "frontal_theta_vs_pc_corr.tsv"))
    pcs = _replicated_pairs(naming)
    with style.apply_paper_panel_style():
        nc = max(2, len(pcs) + 1)
        fig, axes = plt.subplots(1, nc, figsize=(7.2, 2.2), gridspec_kw={"wspace": 0.38})
        for i, (band, comp) in enumerate(pcs):
            ax, (title, _) = axes[i], _component(naming, band, comp)
            for lbl, col in (("error", "#b2182b"), ("correct", "#2166ac")):
                sub = _where(pc_cv, band=band, component=comp, condition_label=lbl)
                s = sub.sort_values("time_s")
                if not s.empty:
                    t, m = s["time_s"].to_numpy(float), s["mean_score"].to_numpy(float)
                    hw = s["within_ci95_half"].to_numpy(float)
                    ax.plot(t, m, color=col, lw=1.1, label=lbl.capitalize())
                    ax.fill_between(t, m - hw, m + hw, color=col, alpha=0.14, lw=0)
            ax.axvline(0.0, color=GREY, ls="--", lw=0.7)
            bcl = _where(pc_cl, band=band, component=comp)
            _draw_cluster_bars(ax, bcl, {"error_minus_correct": "#b2182b"})
            ax.set(title=title, xlabel="Time from feedback (s)")
            if i == 0:
                ax.set_ylabel("Score (a.u.)")
                letter(ax, "a")
        ax_al = axes[-1]
        if not ft_al.empty:
            al_lbl = [f"{SYM[r.pc_band]} PC{int(r.component)}" for r in ft_al.itertuples()]
            _forest(ax_al, ft_al, al_lbl, "mean_r", ft_al["q_fdr"].lt(const.FDR_ALPHA))
        ax_al.set(xlabel="r with frontal θ", title="Frontal θ alignment")
        letter(ax_al, "b")
        written += list(style.save_panel(fig, out, "feedback_components"))

    fmap = _where(
        load_table(layout.table("feedback", "regional_feedback_maps.tsv")), eog_adjusted=True
    )
    tn_lbl = {"error_minus_correct": "Err−Cor", "beta_spd": "β(spd)"}
    m_grps = [
        (f"{SYM[b]}\n{tn_lbl[t]}", {"band": b, "test_name": t}) for b in BANDS for t in tn_lbl
    ]
    rows = _sig_rows(fmap, "region_name", "mean_val", m_grps)
    flbl = "Feedback effect (dB)"
    written += list(_save_surface_map(out, "feedback_regional_maps", rows, surfaces, sources, flbl))

    rc = load_table(layout.table("feedback", "planned_roi_feedback_curves.tsv"))
    rs = load_table(layout.table("feedback", "planned_roi_feedback_summary.tsv"))
    r_ec = _where(rs, eog_adjusted=True, test_name="error_minus_correct")
    sent = load_table(layout.table("feedback", "sentinel_feedback_summary.tsv"))
    show = [
        ("theta", "frontal_theta"),
        ("theta", "ACC"),
        ("theta", "anterior_insula"),
        ("alpha", "visual"),
    ]
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(7.2, 4.0))
        gs = fig.add_gridspec(2, len(show), height_ratios=[1.0, 1.15], hspace=0.55, wspace=0.35)
        for i, (band, roi) in enumerate(show):
            ax = fig.add_subplot(gs[0, i])
            for ea, ls in ((False, "--"), (True, "-")):
                flt = {
                    "band": band,
                    "test_name": "error_minus_correct",
                    "roi_group": roi,
                    "eog_adjusted": ea,
                }
                _ci_curve(ax, _where(rc, **flt), "mean_val", color="#b2182b", ls=ls, lw=1.0)
            ax.axhline(0.0, color=GREY, ls=":", lw=0.6)
            ax.axvline(0.0, color=GREY, ls="--", lw=0.7)
            ax.set(title=f"{SYM[band]} {ROIS[roi]}", xlabel="Feedback (s)")
            if i == 0:
                ax.set_ylabel("Error − Correct (dB)")
                letter(ax, "a")
        ax_r = fig.add_subplot(gs[1, :2])
        _forest(ax_r, r_ec, _rlbl(r_ec, "roi_group"), "mean_val", r_ec["q_fdr"].lt(const.FDR_ALPHA))
        ax_r.set_xlabel("EOG-adjusted Error − Correct (dB)")
        letter(ax_r, "b")
        ax_s = fig.add_subplot(gs[1, 2:])
        s_lbl = [
            f"{SENTINELS.get(r.sentinel, r.sentinel)} ({r.test_name})" for r in sent.itertuples()
        ]
        _forest(ax_s, sent, s_lbl, "mean_val", sent["q_fdr"].lt(const.FDR_ALPHA))
        ax_s.set_xlabel("Sentinel feedback effect")
        letter(ax_s, "c")
        written += list(style.save_panel(fig, out, "feedback_planned_rois"))
    return written


def _surface_forest_curves(out: Path, stem: str, cfg: dict, surfaces, sources) -> tuple[Path, Path]:
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(7.2, 5.2))
        ratios = [*([0.65] * len(BANDS)), 1.4]
        gs = fig.add_gridspec(len(BANDS) + 1, 4, height_ratios=ratios, hspace=0.45, wspace=0.25)
        s_axes = [[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(len(BANDS))]
        _surface_rows(fig, s_axes, cfg["rows"], surfaces, sources, cfg["labels"][0])
        letter(s_axes[0][0], "a")
        ax_f, roi_df = fig.add_subplot(gs[-1, :2]), cfg["roi_df"]
        lbls = _rlbl(roi_df, cfg["roi_col"])
        _forest(ax_f, roi_df, lbls, cfg["vcol"], roi_df["q_fdr"].lt(const.FDR_ALPHA))
        ax_f.set_xlabel(cfg["labels"][1])
        letter(ax_f, "b")
        ax_c = fig.add_subplot(gs[-1, 2:])
        styles = ((False, "--"), (True, "-")) if cfg.get("split_eog") else ((None, "-"),)
        for ea, ls in styles:
            for roi, col in cfg["cv_rois"]:
                flt = {"band": cfg["cv_band"], "roi_group": roi}
                if ea is not None:
                    flt["eog_adjusted"] = ea
                lbl = ROIS[roi] if (ea is None or ea) else None
                _ci_curve(
                    ax_c,
                    _where(cfg["cv_df"], **flt),
                    cfg["vcol"],
                    color=col,
                    ls=ls,
                    lw=1.0,
                    label=lbl,
                )
        ax_c.axhline(0.0, color=GREY, ls=":", lw=0.6)
        ax_c.axvline(0.0, color=GREY, ls="--", lw=0.7)
        ax_c.set(xlabel=cfg["labels"][2], ylabel=cfg["labels"][3])
        ax_c.legend(frameon=False, fontsize=5.5)
        letter(ax_c, "c")
        return style.save_panel(fig, out, stem)


def prepress_and_decisive_figures(layout: Layout, out: Path, surfaces, sources) -> list[Path]:
    """Pre-press log(dt) regional figure and decisive-token Slow-error figure."""
    b_grps = [(SYM[b], {"band": b}) for b in BANDS]
    dt_sum = load_table(layout.table("prepress_dt", "regional_logdt_summary.tsv"))
    dt_reg = _where(dt_sum, target_type="region")
    dt_rois = (
        ("M1_S1", "#0072b2"),
        ("PMd", "#009e73"),
        ("pre_SMA", "#d55e00"),
        ("visual", "#5c2d91"),
    )
    dt_lbl = ("Slope on log DT (dB)", "Pre-press slope (dB)", "Press (s)", "β slope (dB)")
    dt_cfg = {
        "rows": _sig_rows(dt_reg, "target", "mean_beta_logdt", b_grps),
        "roi_df": _where(dt_sum, target_type="roi"),
        "roi_col": "target",
        "vcol": "mean_beta_logdt",
        "cv_df": load_table(layout.table("prepress_dt", "regional_logdt_roi_curves.tsv")),
        "cv_band": "beta",
        "cv_rois": dt_rois,
        "labels": dt_lbl,
    }
    out_p = list(_surface_forest_curves(out, "prepress_dt_regional", dt_cfg, surfaces, sources))
    d_map = load_table(layout.table("prepress_dt", "decisive_token_slow_errors_maps.tsv"))
    adj = {"contrast": "error_minus_correct_adjusted"}
    d_roi = _where(
        load_table(layout.table("prepress_dt", "decisive_token_slow_errors_rois.tsv")),
        eog_adjusted=True,
        **adj,
    )
    d_cv = _where(
        load_table(layout.table("prepress_dt", "decisive_token_slow_errors_roi_curves.tsv")), **adj
    )
    d_lbl = (
        "Slow Error − Correct (dB)",
        "Error − Correct (dB)",
        "Decisive token (s)",
        "θ Err−Cor (dB)",
    )
    d_cfg = {
        "rows": _sig_rows(d_map, "region_name", "mean_diff_db", b_grps),
        "roi_df": d_roi,
        "roi_col": "roi_group",
        "vcol": "mean_diff_db",
        "cv_df": d_cv,
        "cv_band": "theta",
        "cv_rois": (("ACC", "#b2182b"), ("anterior_insula", "#0072b2"), ("visual", "#009e73")),
        "labels": d_lbl,
        "split_eog": True,
    }
    out_p += list(
        _surface_forest_curves(out, "decisive_token_slow_errors", d_cfg, surfaces, sources)
    )
    return out_p


def render_regional_figures(
    layout: Layout, steps: Steps, naming: DF, out: Path, surfaces, sources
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
    if layout.table("prepress_dt", "regional_logdt_summary.tsv").exists():
        written += prepress_and_decisive_figures(layout, out, surfaces, sources)
    return written
