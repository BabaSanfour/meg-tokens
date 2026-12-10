"""Render all 12 standalone PR-A state-space panels from saved tables only."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import matplotlib
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, to_rgb
from matplotlib.patches import Ellipse
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np
import pandas as pd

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
Pair = tuple[str, int]
PanelOut = tuple[Path, Path]
LOCK_TITLES = {"decision": "Estimated commitment lock", "enter": "Button-press lock"}

SPEED_DEF = (
    "Before the button press, tokens move every 200 ms in both conditions; after the press, "
    "remaining tokens move every 20 ms in Fast blocks and every 170 ms in Slow blocks."
)
SIGN_NOTE = (
    "Principal-component sign is arbitrary; each component is shown with the sign that makes "
    '"urgency" rise before the button press.'
)
VISUAL_CAVEAT = (
    "Posterior alpha or visual-cortex components may respond to each token as a lateralised "
    "visual event rather than track the changing evidence signal."
)
INSULA_CAVEAT = (
    "Minimum-norm MEG can mislocalise buried anterior insula sources by ~3 cm at ~1/50 the "
    "amplitude of occipital sources (Hauk et al. 2011), so insular weights cannot be separated "
    "cleanly from adjacent frontal operculum."
)


def _where(df: DF, **eq: Any) -> DF:
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    for col, val in eq.items():
        mask &= df[col].eq(val)
    return df.loc[mask]


def _component_meta(naming_df: DF, band: str, comp: int) -> dict[str, Any]:
    sub = _where(naming_df, band=band, component=comp)
    label_tests = [
        (str(lbl), "" if pd.isna(t := getattr(r, "assigning_test", "")) else str(t))
        for r in _where(sub, gate_status="primary").itertuples(index=False)
        if pd.notna(lbl := getattr(r, "assigned_quoted_label", "")) and str(lbl)
    ]
    sym, lbls = style.BAND_SYMBOLS.get(band, band), " / ".join(f'"{x}"' for x, _ in label_tests)
    meta: dict[str, Any] = dict(
        band=band,
        component=comp,
        title=f"{sym} PC{comp} {lbls}" if lbls else f"{sym} PC{comp}",
        label_tests=label_tests,
        display_sign=1.0,
        visual_flag=(band == "alpha"),
        insula_flag=False,
        visual_check_status="pending",
        visual_check_note="",
        provisional=False,
    )
    if sub.empty:
        return meta
    first = sub.iloc[0]
    dis = _where(sub, visual_check_status="disagree") if "visual_check_status" in sub else sub[:0]
    if not dis.empty:
        ns = dis["visual_check_note"].dropna().astype(str) if "visual_check_note" in dis else ()
        vc_st, vc_nt = "disagree", "; ".join(n for n in dict.fromkeys(ns) if n)
    else:
        vc_st = str(first.get("visual_check_status", "pending"))
        vc_nt = "" if pd.isna(rn := first.get("visual_check_note", "")) else str(rn)
    cav = sub["caveat_note"] if "caveat_note" in sub else pd.Series(dtype=str)
    meta.update(
        display_sign=float(first.get("display_sign", 1.0)),
        visual_flag=band == "alpha" or bool(sub["visual_cortex_flag"].fillna(False).any()),
        insula_flag=bool(sub["insula_top5_flag"].fillna(False).any())
        or bool(cav.fillna("").astype(str).str.contains("insula", case=False).any()),
        visual_check_status=vc_st,
        visual_check_note=vc_nt,
        provisional=bool((sub["gate_status"] == "provisional_pending_a5_a7").any()),
    )
    return meta


def _df_titles(naming_df: DF, df: DF, suffix_col: str = "") -> list[str]:
    return [
        _component_meta(naming_df, str(r.band), int(r.component))["title"]
        + (f" ({getattr(r, suffix_col)})" if suffix_col else "")
        for r in df.itertuples(index=False)
    ]


def _build_caption(
    lead: str,
    naming_df: DF,
    shown: Sequence[Pair],
    *,
    include_speed_def: bool = True,
    extra: str = "",
) -> str:
    parts = [lead.strip()] + ([SPEED_DEF] if include_speed_def else [])
    any_vis = any_ins = any_prov = False
    for band, comp in dict.fromkeys(shown):
        m = _component_meta(naming_df, band, comp)
        any_vis, any_ins = any_vis or m["visual_flag"], any_ins or m["insula_flag"]
        any_prov = any_prov or m["provisional"]
        sym = style.BAND_SYMBOLS.get(band, band)
        for lbl, tst in m["label_tests"]:
            parts.append(
                f'{sym} PC{comp} "{lbl}" was assigned by naming test {tst}, fixed before the '
                "results were read; that test is not counted again as evidence for the name."
            )
        if m["visual_check_status"] == "disagree":
            reason = m["visual_check_note"] or "noted in naming_criteria.tsv"
            parts.append(
                f"Visual inspection disagreed with the naming test for {band} PC{comp} "
                f"({reason}); the naming test determined the reported label."
            )
    if any_prov:
        parts.append('The labels "choice" and "evidence" are not yet assigned.')
    parts.append(SIGN_NOTE)
    for ok, note in ((any_vis, VISUAL_CAVEAT), (any_ins, INSULA_CAVEAT), (bool(extra), extra)):
        if ok:
            parts.append(note.strip())
    return " ".join(parts)


def _finish(
    fig: Any,
    out_dir: Path,
    stem: str,
    lead: str,
    naming_df: DF,
    shown: Sequence[Pair],
    *,
    include_speed_def: bool = True,
    extra: str = "",
) -> PanelOut:
    cap = _build_caption(lead, naming_df, shown, include_speed_def=include_speed_def, extra=extra)
    return style.save_panel(fig, out_dir, stem, caption=cap)


def _replicated_pairs(naming_df: DF) -> list[Pair]:
    sub = _where(naming_df, replicated=True).drop_duplicates(["band", "component"])
    order = {b: i for i, b in enumerate(const.BAND_NAMES)}
    return sorted(
        [(str(r.band), int(r.component)) for r in sub.itertuples(index=False)],
        key=lambda item: (order.get(item[0], 99), item[1]),
    )


def _focus_urgency(naming_df: DF, pairs: Sequence[Pair]) -> Pair:
    urg = _where(naming_df, candidate_label="urgency", gate_status="primary")
    if not urg.empty:
        return str(urg.iloc[0]["band"]), int(urg.iloc[0]["component"])
    return pairs[0] if pairs else ("beta", 1)


def _resolve_cell_comp(
    rep_df: DF,
    band: str,
    base_comp: int,
    *,
    naming_df: DF | None = None,
    prefer_label: str | None = None,
) -> tuple[int, float, int] | None:
    if naming_df is not None and prefer_label:
        hit = _where(naming_df, band=band, candidate_label=prefer_label, gate_status="primary")
        if not hit.empty:
            return int(hit.iloc[0]["component"]), np.nan, 0
    sub = _where(rep_df, band=band, matched_idx=base_comp)
    if sub.empty:
        return None
    best = sub.sort_values("matched_abs_cos", ascending=False).iloc[0]
    return int(best["component"]), float(best["matched_abs_cos"]), int(best["rank_shift"])


def _mean_sem_band(
    ax: Axes,
    times: np.ndarray,
    vals: np.ndarray,
    *,
    color: str,
    ls: Any = "-",
    label: str | None = None,
) -> None:
    n_ok = np.sum(np.isfinite(vals), axis=0)
    with np.errstate(all="ignore"):
        mean, sd = np.nanmean(vals, axis=0), np.nanstd(vals, axis=0, ddof=1)
    sem = np.where(n_ok >= 2, sd / np.sqrt(np.maximum(n_ok, 1)), np.nan)
    ax.plot(times, mean, color=color, ls=ls, label=label)
    ax.fill_between(times, mean - sem, mean + sem, color=color, alpha=0.14, lw=0)


def _draw_cluster_bars(ax: Axes, clusters_df: DF, colors: dict[str, str]) -> None:
    if clusters_df.empty:
        return
    sig = clusters_df.loc[
        np.isfinite(clusters_df["q_fdr"])
        & (clusters_df["q_fdr"] < const.FDR_ALPHA)
        & np.isfinite(clusters_df["t_start_s"])
    ]
    if sig.empty:
        return
    ymin, ymax = ax.get_ylim()
    span = ymax - ymin if ymax > ymin else 1.0
    for row_i, (contrast, grp) in enumerate(sig.groupby("contrast")):
        y_bar, col = ymin + (0.04 + 0.035 * row_i) * span, colors.get(str(contrast), style.INK)
        for row in grp.itertuples(index=False):
            ax.plot([row.t_start_s, row.t_end_s], [y_bar, y_bar], color=col, lw=1.8)


def _forest_ci_ax(
    ax: Axes,
    df: DF,
    labels: Sequence[str],
    est_col: str,
    *,
    lo_col: str = "ci95_low",
    hi_col: str = "ci95_high",
    q_col: str = "q_fdr",
    color: str = style.INK,
    ref_x: float = 0.0,
    ref_label: str | None = None,
    title: str = "",
    xlabel: str = "",
) -> None:
    if df.empty:
        return
    est, q_vals = df[est_col].to_numpy(float), df[q_col].to_numpy(float)
    lo, hi = df[lo_col].to_numpy(float), df[hi_col].to_numpy(float)
    sig = np.isfinite(q_vals) & (q_vals < const.FDR_ALPHA)
    ax.axvline(ref_x, color=style.INK_MUTED, ls="--", lw=0.7)
    if ref_label and len(labels):
        ax.text(
            ref_x,
            -0.65,
            ref_label,
            ha="center",
            va="bottom",
            fontsize=5.8,
            color=style.INK_SECONDARY,
        )
    for idx, (val, l_v, h_v, is_sig) in enumerate(zip(est, lo, hi, sig, strict=True)):
        if not np.isfinite(val):
            continue
        if np.isfinite(l_v) and np.isfinite(h_v):
            ax.plot([l_v, h_v], [idx, idx], color=color, lw=1.1)
        fc = color if is_sig else style.SURFACE
        ax.scatter([val], [idx], color=fc, edgecolor=color, s=18, zorder=3)
    ax.set(yticks=np.arange(len(labels)), yticklabels=labels, title=title, xlabel=xlabel)
    ax.invert_yaxis()


def _render_lock_grid(
    steps: Steps,
    naming_df: DF,
    out_dir: Path,
    stem: str,
    lead: str,
    draw_lock: Any,
    *,
    xlabel_bottom: bool = False,
) -> PanelOut:
    pairs = _replicated_pairs(naming_df)
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(max(len(pairs), 1), 2, width="double", panel_height_in=1.15)
        for r_i, (band, comp) in enumerate(pairs):
            meta = _component_meta(naming_df, band, comp)
            pca_path = require_file(steps.pca_band(band=band), purpose="Step 2 pca.h5")
            with h5py.File(pca_path, "r") as handle:
                for c_i, lock in enumerate(("decision", "enter")):
                    ax = axes[r_i, c_i]
                    draw_lock(ax, handle, handle[f"projections/{lock}"], band, comp, lock, meta)
                    ax.axvline(0.0, color=style.INK_MUTED, ls=":", lw=0.7)
                    ax.set(
                        ylabel=meta["title"] if c_i == 0 else "",
                        title=LOCK_TITLES[lock] if r_i == 0 else "",
                        xlabel="Time (s)" if xlabel_bottom and r_i == len(pairs) - 1 else "",
                    )
        return _finish(fig, out_dir, stem, lead, naming_df, pairs)


def panel_a1a_replication_summary(
    layout: Layout, steps: Steps, naming_df: DF, out_dir: Path
) -> PanelOut:
    """Panel A1a: LOO and 200-split-half replication distributions across bands."""
    rep_df = load_table(layout.table("components", "replication_summary.tsv"))
    bands = [b for b in const.BAND_NAMES if not rep_df.empty and b in set(rep_df["band"])]
    rows = (
        ("loo/abs_cosines", "loo_med", (const.LOO_MEDIAN_MIN, const.LOO_MIN_MIN), "LOO |cos|"),
        (
            "split_half/abs_cosines",
            "sh_med",
            (const.SPLIT_HALF_MEDIAN_MIN, const.SPLIT_HALF_Q05_MIN),
            "Split-half |cos|",
        ),
    )
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(2, max(len(bands), 1), width="double", panel_height_in=1.4)
        for col_i, band in enumerate(bands):
            b_df = _where(rep_df, band=band).sort_values("component")
            rep_h5 = require_file(steps.pca_replication(band=band), purpose="Step 2 replication")
            with h5py.File(rep_h5, "r") as handle:
                arrs = {k: handle[k][:] for k, *_ in rows}
            hdr = f"{style.BAND_SYMBOLS.get(band, band)} (PR={float(b_df['pr'].iloc[0]):.1f})"
            for row_i, (h5_key, med_col, gates, ylabel) in enumerate(rows):
                ax, arr = axes[row_i, col_i], arrs.get(h5_key)
                for g_val in gates:
                    ax.axhline(g_val, color=style.INK_MUTED, ls="--", lw=0.6)
                for pos, row in enumerate(b_df.itertuples(index=False), 1):
                    if arr is not None and pos <= arr.shape[1]:
                        x_j = pos + np.linspace(-0.14, 0.14, arr.shape[0])
                        ax.scatter(
                            x_j, arr[:, pos - 1], s=3, color=style.INK_MUTED, alpha=0.35, lw=0
                        )
                    fc = style.INK if row.named else style.SURFACE
                    ax.scatter(
                        [pos],
                        [float(getattr(row, med_col))],
                        s=22,
                        color=fc,
                        edgecolor=style.INK,
                        zorder=4,
                    )
                ax.set(
                    ylim=(0.0, 1.05),
                    xticks=range(1, len(b_df) + 1),
                    xticklabels=[f"PC{int(c)}" for c in b_df["component"]],
                    ylabel=ylabel if col_i == 0 else "",
                    title=hdr if row_i == 0 else "",
                )
        return _finish(
            fig,
            out_dir,
            "panel_A1a_replication_summary",
            (
                "Leave-one-participant-out (top) and 200-split-half (bottom) absolute loading "
                "cosines across bands; filled markers pass both replication gates."
            ),
            naming_df,
            _replicated_pairs(naming_df),
            include_speed_def=False,
        )


def panel_a1b_anatomical_loadings(layout: Layout, naming_df: DF, out_dir: Path) -> PanelOut:
    """Panel A1b: 22-section Glasser squared weight share heatmap."""
    anat_df = load_table(layout.table("components", "anatomical_loadings.tsv"))
    pairs, sections = _replicated_pairs(naming_df), list(const.GLASSER_SECTIONS)
    mat = np.zeros((len(sections), max(len(pairs), 1)), dtype=float)
    for c_i, (band, comp) in enumerate(pairs):
        sub = _where(anat_df, band=band, component=comp)
        shares = dict(zip(sub["region_group"], sub["weight_sq_share"], strict=False))
        mat[:, c_i] = [float(shares.get(sec, 0.0)) for sec in sections]
    xlabels = [_component_meta(naming_df, b, c)["title"] for b, c in pairs]
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(1, 1, width="double", panel_height_in=4.2)
        ax = axes[0, 0]
        im = ax.imshow(mat, aspect="auto", cmap="Greys", vmin=0.0, vmax=max(float(mat.max()), 0.1))
        for div in (4.5, 7.5, 11.5, 17.5):
            ax.axhline(div, color=style.INK_SECONDARY, lw=0.6, ls=":")
        ax.set(
            yticks=range(len(sections)),
            xticks=range(len(xlabels)),
            title="Squared loading share across 22 Glasser cortical sections",
        )
        ax.set_yticklabels(sections, fontsize=5.8)
        ax.set_xticklabels(xlabels, rotation=35, ha="right", fontsize=5.8)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Weight squared share")
        return _finish(
            fig,
            out_dir,
            "panel_A1b_anatomical_loadings",
            (
                "Squared loading share across all 22 Glasser (2016) cortical sections for every "
                "replicated component; dotted lines mark visual (#1-5), sensorimotor/premotor (#6-8), "
                "insular/opercular (#12), and prefrontal (#19-22) divisions."
            ),
            naming_df,
            pairs,
            include_speed_def=False,
        )


def panel_a1c_cross_cell_cosines(layout: Layout, naming_df: DF, out_dir: Path) -> PanelOut:
    """Panel A1c: Cross-method Hungarian loading cosine matrix across available cells."""
    pairs = _replicated_pairs(naming_df)
    cell_frames = {
        c: df
        for c in const.STATE_SPACE_CELLS
        if (p := layout.table("components", "replication_summary.tsv", c)).is_file()
        and not (df := load_table(p)).empty
    }
    cells = list(cell_frames)
    mat = np.full((max(len(pairs), 1), max(len(cells), 1)), np.nan, dtype=float)
    shifts = np.zeros_like(mat, dtype=int)
    for c_i, cell in enumerate(cells):
        for r_i, (band, comp) in enumerate(pairs):
            if (match := _resolve_cell_comp(cell_frames[cell], band, comp)) is not None:
                _, mat[r_i, c_i], shifts[r_i, c_i] = match
    with style.apply_paper_panel_style():
        fig_h = max(2.2, 0.24 * len(pairs))
        fig, axes = style.figure_grid(1, 1, width="single", panel_height_in=fig_h)
        ax = axes[0, 0]
        im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        for r_i, c_i in np.argwhere(np.isfinite(mat)):
            sh = int(shifts[r_i, c_i])
            txt = f"{mat[r_i, c_i]:.2f}" + (f"\nΔ{sh:+d}" if sh else "")
            ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=5.2, color=style.SURFACE)
        ax.set(
            yticks=range(len(pairs)),
            yticklabels=[_component_meta(naming_df, b, c)["title"] for b, c in pairs],
            xticks=range(len(cells)),
            title="Cross-method loading |cos|",
        )
        ax.set_xticklabels(cells, rotation=30, ha="right")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="|cos|")
        return _finish(
            fig,
            out_dir,
            "panel_A1c_cross_cell_cosines",
            (
                "Hungarian-matched absolute loading cosines across preprocessing, source, and "
                "normalization cells relative to DSS × sLORETA; Δ denotes rank shifts."
            ),
            naming_df,
            pairs,
            include_speed_def=False,
        )


def panel_a1f_loading_brain_maps(
    layout: Layout,
    naming_df: DF,
    out_dir: Path,
    *,
    cell: str = const.DEFAULT_STATE_SPACE_CELL,
    surfaces: surface.CorticalSurfaces | None = None,
    subjects_dir: str | Path | None = None,
) -> PanelOut | None:
    """Panel A1f: Top-10% cortical loading brain maps from parcel_loadings.tsv."""
    parcel_df = load_table(layout.table("components", "parcel_loadings.tsv", cell))
    pairs = _replicated_pairs(naming_df)
    if not pairs or parcel_df.empty:
        return None
    sources = parcel_df["source"].astype(str).drop_duplicates().tolist()
    if surfaces is None:
        if subjects_dir is None or not Path(subjects_dir).is_dir():
            return None
        surfaces = surface.load_fsaverage_surfaces(subjects_dir, sources)
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(len(pairs), 5, width="double", panel_height_in=1.05)
        for r_i, (band, comp) in enumerate(pairs):
            sub = _where(parcel_df, band=band, component=comp)
            w_map = dict(zip(sub["source"].astype(str), sub["oriented_weight"], strict=False))
            vals = np.array([float(w_map.get(s, np.nan)) for s in sources], dtype=float)
            surface.render_loading_views(
                axes[r_i],
                surfaces,
                vals,
                top_fraction=0.10,
                title=_component_meta(naming_df, band, comp)["title"],
            )
        for c_i, c_title in enumerate(("LH lateral", "RH lateral", "LH medial", "RH medial"), 1):
            axes[0, c_i].set_title(c_title)
        sm = plt.cm.ScalarMappable(norm=Normalize(-1.0, 1.0), cmap=surface.LOADING_CMAP)
        fig.colorbar(
            sm,
            ax=axes.ravel().tolist(),
            orientation="horizontal",
            fraction=0.02,
            pad=0.02,
            label="Top 10% oriented loading weight (scaled per component)",
        )
        return _finish(
            fig,
            out_dir,
            "panel_A1f_loading_brain_maps",
            (
                f"Cortical surface maps of the top 10% HCP-MMP1 parcels by absolute loading weight "
                f"({cell}), shown across dorsal, lateral, and medial views in blue and red by sign "
                "(descriptive, no statistical test)."
            ),
            naming_df,
            pairs,
            include_speed_def=False,
        )


def panel_a2a_named_timecourses(
    layout: Layout, steps: Steps, naming_df: DF, out_dir: Path
) -> PanelOut:
    """Panel A2a: Commitment- and press-locked condition time courses with cluster bars."""
    cl_by_lock = {
        lk: load_table(layout.table("timecourses", f"lock-{lk}_clusters.tsv"))
        for lk in ("decision", "enter")
    }
    bar_colors = {"fast_minus_slow": style.SPEED_COLORS["Fast"], "right_minus_left": style.INK}

    def _draw(ax: Axes, handle: Any, grp: Any, band: str, comp: int, lock: str, meta: Any) -> None:
        f_idx, times = index_by_name(handle["fit_groups"]), grp["times"][:]
        sc = meta["display_sign"] * grp["fit_scores"][:, :, :, comp - 1]
        for sp_key in const.TASK_CONDITION_KEYS:
            sp_lbl = const.CONDITION_BY_KEY[sp_key]
            for side in const.SIDE_LABELS:
                _mean_sem_band(
                    ax,
                    times,
                    sc[:, f_idx[f"{sp_key}-{side}"]],
                    color=style.SPEED_COLORS[sp_lbl],
                    ls=style.SIDE_LINESTYLES[side],
                    label=f"{sp_lbl} {side}",
                )
        sub = _where(cl_by_lock[lock], band=band, component=comp)
        if not sub.empty:
            _draw_cluster_bars(ax, sub.loc[sub["contrast"].isin(bar_colors)], bar_colors)

    return _render_lock_grid(
        steps,
        naming_df,
        out_dir,
        "panel_A2a_named_timecourses",
        (
            "Participant-averaged component time courses (+/- SEM) across Fast (red) and Slow "
            "(blue) blocks and Right (solid) vs Left (dashed) choices, locked to estimated "
            "commitment (left) and button press (right); bottom bars show clusters with BH-adjusted p < 0.05."
        ),
        _draw,
        xlabel_bottom=True,
    )


def panel_a2b_quintiles_and_matched_dt(layout: Layout, naming_df: DF, out_dir: Path) -> PanelOut:
    """Panel A2b: Matched-DT Fast-Slow (M-1) and go/enter quintile slopes."""
    m1_df = load_table(layout.table("timecourses", "shared_quintile_fast_vs_slow.tsv"))
    qs_df = load_table(layout.table("timecourses", "quintile_slopes.tsv"))
    pairs = _replicated_pairs(naming_df)
    with style.apply_paper_panel_style():
        fig_h = max(2.4, 0.25 * len(pairs))
        fig, axes = style.figure_grid(1, 2, width="double", panel_height_in=fig_h)
        sub = _where(m1_df, lock="decision", window="commit_200ms")
        sub = m1_df if sub.empty else sub
        _forest_ci_ax(
            axes[0, 0],
            sub,
            _df_titles(naming_df, sub),
            "mean_diff",
            color=style.SPEED_COLORS["Fast"],
            title="Matched-DT Fast − Slow (M-1)",
            xlabel="Score difference (Fast − Slow)",
        )
        sub_q = _where(qs_df, lock="enter", speed="pooled", window="pre_200ms")
        sub_q = qs_df.head(len(pairs)) if sub_q.empty else sub_q
        _forest_ci_ax(
            axes[0, 1],
            sub_q,
            _df_titles(naming_df, sub_q),
            "mean_slope_per_s",
            title="Press-locked DT quintile slope",
            xlabel="Slope (score / s)",
        )
        return _finish(
            fig,
            out_dir,
            "panel_A2b_quintiles_and_matched_dt",
            (
                "Shared-quintile matched-decision-time Fast minus Slow contrast (M-1, left; "
                "independent urgency-versus-clock result outside the naming gate) and press-locked "
                "decision-time quintile slopes with 95% confidence intervals (right)."
            ),
            naming_df,
            pairs,
        )


def panel_a2c_class12_kcells(
    layout: Layout, steps: Steps, naming_df: DF, out_dir: Path
) -> PanelOut:
    """Panel A2c: Press-locked class12 curves and B1 k_cells scaling slopes."""
    k_df = load_table(layout.table("timecourses", "k_cells_scaling.tsv"))
    pairs = _replicated_pairs(naming_df)
    band, comp = _focus_urgency(naming_df, pairs)
    meta = _component_meta(naming_df, band, comp)
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(1, 2, width="double", panel_height_in=2.4)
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
                    axes[0, 0].plot(
                        times,
                        mean_c,
                        color=style.CLASS_COLORS[t_cls],
                        ls=style.SIDE_LINESTYLES[side],
                        label=f"{t_cls} {side}",
                    )
        axes[0, 0].axvline(0.0, color=style.INK_MUTED, ls=":", lw=0.7)
        axes[0, 0].set(
            title=f"{meta['title']} class trajectories", xlabel="Time relative to press (s)"
        )
        valid_k = k_df.loc[k_df["gate_status"] != "gate_unmet"] if not k_df.empty else k_df
        if not valid_k.empty:
            lbls = [
                f"{r.urgency_component} → {r.choice_component} ({r.gate_status})"
                for r in valid_k.itertuples(index=False)
            ]
            _forest_ci_ax(
                axes[0, 1],
                valid_k,
                lbls,
                "mean_slope",
                title="Separation vs urgency level",
                xlabel="Slope (95% CI)",
            )
        else:
            axes[0, 1].text(
                0.5,
                0.5,
                "No component passed",
                ha="center",
                va="center",
                transform=axes[0, 1].transAxes,
            )
            axes[0, 1].axis("off")
        return _finish(
            fig,
            out_dir,
            "panel_A2c_class12_kcells",
            (
                "Press-locked trial-class trajectories (left; Easy green, Ambiguous blue, Misleading "
                "orange; Right solid, Left dashed) and, at commitment, the slope of Right − Left "
                "separation on the urgency level across the six class-by-side cells (right; empty "
                "when no component passes the naming test, with no substitute)."
            ),
            naming_df,
            pairs,
        )


def panel_a2d_pc_error_decoupling(
    layout: Layout, steps: Steps, naming_df: DF, out_dir: Path
) -> PanelOut:
    """Panel A2d: Error-trial err_ev vs err_ch trajectories and decoupling clusters."""
    err_p = layout.table("timecourses", "error_decoupling.tsv")
    err_df = load_table(err_p)
    err_colors = {
        "err_ev_diff": style.CLASS_COLORS["ambiguous"],
        "err_ch_diff": style.OUTCOME_COLORS["error"],
        "err_ch_minus_err_ev": style.INK,
    }
    specs = (
        ("err_ev", "err-ev", style.CLASS_COLORS["ambiguous"], "Evidence side"),
        ("err_ch", "err-ch", style.OUTCOME_COLORS["error"], "Chosen side"),
    )

    def _draw(ax: Axes, _h: Any, grp: Any, band: str, comp: int, lock: str, meta: Any) -> None:
        times = grp["times"][:]
        for prefix, suf, col, lbl in specs:
            sc = meta["display_sign"] * grp[f"{prefix}_scores"][:, :, :, comp - 1].astype(float)
            if f"{prefix}_counts" in grp:
                sc = np.where(grp[f"{prefix}_counts"][:][:, :, None] >= 1, sc, np.nan)
            n_idx = index_by_name(grp[f"{prefix}_names"])
            diffs = [
                sc[:, n_idx[f"{sp}-{suf}_right"]] - sc[:, n_idx[f"{sp}-{suf}_left"]]
                for sp in const.TASK_CONDITION_KEYS
            ]
            with np.errstate(all="ignore"):
                diff = np.nanmean(diffs, axis=0)
            _mean_sem_band(ax, times, diff, color=col, label=lbl)
        ax.axhline(0.0, color=style.INK_MUTED, lw=0.6)
        sub = _where(err_df, band=band, component=comp, lock=lock)
        if not sub.empty and "subset" in sub:
            sub = _where(sub, subset="all_errors")
        _draw_cluster_bars(ax, sub, err_colors)

    return _render_lock_grid(
        steps,
        naming_df,
        out_dir,
        "panel_A2d_pc_error_decoupling",
        (
            "Error-trial Right minus Left contrasts aligned by evidence side (blue) and chosen "
            "side (red) on commitment and press locks; pre-press chosen-side error alignment is a "
            'gate-assignment fact for "choice" whereas evidence-side alignment is independent.'
        ),
        _draw,
    )


def panel_a2e_commitment_level_vs_dt(
    layout: Layout, naming_df: DF, out_dir: Path
) -> PanelOut | None:
    """Panel A2e: Commitment level and pre-token rise vs log(dt)."""
    t_tbl = "commit_level_vs_dt.tsv"
    reg_p = layout.table("timecourses", t_tbl)
    q_p = layout.table("timecourses", "commit_level_dt_quintiles.tsv")
    reg_df, q_df, pairs = load_table(reg_p), load_table(q_p), _replicated_pairs(naming_df)
    if reg_df.empty or not pairs:
        return None
    f_band, f_comp = _focus_urgency(naming_df, pairs)
    f_title = _component_meta(naming_df, f_band, f_comp)["title"]
    base = const.DEFAULT_STATE_SPACE_CELL
    fq = _where(q_df, band=f_band, component=f_comp)
    fq = fq.loc[fq["speed"].isin(const.TASK_CONDITIONS)] if not fq.empty else fq
    q_specs = (
        ("commit_level", f"{f_title}: level at commitment"),
        ("pretoken_to_commit_rise", f"{f_title}: rise to commitment"),
    )
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(2, 2, width="double", panel_height_in=2.1)
        for col_i, (out_name, title) in enumerate(q_specs):
            ax, sub_q = axes[0, col_i], _where(fq, outcome=out_name)
            for sp in const.TASK_CONDITIONS:
                sp_df = _where(sub_q, speed=sp).sort_values("quintile")
                if not sp_df.empty:
                    ax.errorbar(
                        sp_df["mean_dt_s"],
                        sp_df["mean_score"],
                        yerr=sp_df["within_sem_score"],
                        color=style.SPEED_COLORS[sp],
                        marker="o",
                        label=sp,
                    )
            if not sub_q.empty:
                q1 = float(_where(sub_q, quintile=1)["mean_score"].mean())
                ax.axhline(
                    q1, color=style.INK_MUTED, ls="--", lw=0.7, label="fixed-threshold prediction"
                )
            ax.set(title=title, xlabel="Decision time (s)", ylabel="Oriented score")
            ax.legend()
        all_reg = _where(reg_df, speed_scope="all")
        all_reg = all_reg.loc[
            all_reg["outcome"].isin(("commit_level", "pretoken_to_commit_rise", "press_level"))
        ]
        _forest_ci_ax(
            axes[1, 0],
            all_reg,
            _df_titles(naming_df, all_reg, "outcome"),
            "mean_beta_log_dt",
            ref_label="fixed-threshold prediction",
            title="Covariate-adjusted β_log(dt)",
            xlabel="Slope on log(dt)",
        )
        rob_specs = [
            (base, base, 0.0),
            (f"{base} (+0.1 s)", base, const.COMMITMENT_SHIFT_S),
            *((c, c, 0.0) for c in const.FULL_STATE_SPACE_CELLS if c != base),
        ]
        rob_rows: list[dict[str, Any]] = []
        for tag, cid, sh in rob_specs:
            p_c = layout.table("timecourses", t_tbl, cid, shift_s=sh)
            if not p_c.is_file():
                continue
            df_c = load_table(p_c)
            if df_c.empty:
                continue
            if cid == base:
                m = None
            else:
                rp = layout.table("components", "replication_summary.tsv", cid)
                np_c = layout.table("components", "naming_criteria.tsv", cid)
                m = _resolve_cell_comp(
                    load_table(rp) if rp.is_file() else pd.DataFrame(),
                    f_band,
                    f_comp,
                    prefer_label="urgency",
                    naming_df=load_table(np_c) if np_c.is_file() else pd.DataFrame(),
                )
            t_c = f_comp if cid == base else (m[0] if m else None)
            if t_c is not None:
                hit = _where(
                    df_c, band=f_band, component=t_c, outcome="commit_level", speed_scope="all"
                )
                if not hit.empty:
                    rob_rows.append({**hit.iloc[0].to_dict(), "tag": tag})
        if rob_rows:
            rob_df = pd.DataFrame(rob_rows)
            _forest_ci_ax(
                axes[1, 1],
                rob_df,
                rob_df["tag"].tolist(),
                "mean_beta_log_dt",
                ref_label="fixed-threshold prediction",
                title="+0.1 s shift & 2×2 cells",
                xlabel="Slope on log(dt)",
            )
        return _finish(
            fig,
            out_dir,
            "panel_A2e_commitment_level_vs_dt",
            (
                "Single-trial component score at estimated commitment (decision [-0.2, 0.0] s), "
                "pre-token-to-commitment rise (relative to go [-0.5, -0.2] s), and press-locked "
                "comparison (enter [-0.2, 0.0] s) across decision-time quintiles and "
                "covariate-adjusted per-participant OLS slopes on log(dt_ms / 1000) controlling "
                "speed and trial class. A flat slope of zero matches a fixed commitment threshold."
            ),
            naming_df,
            pairs,
        )


def _select_2d_pairs(naming_df: DF, band: str) -> list[tuple[int, int]]:
    sub = _where(naming_df, band=band, replicated=True)
    comps = sorted(sub["component"].astype(int).unique().tolist())
    if len(comps) < 2:
        return []
    prim = {
        str(r.candidate_label): int(r.component)
        for r in _where(sub, gate_status="primary").itertuples(index=False)
    }
    pairs_2d = [
        (prim[a], prim[b])
        for a, b in (("urgency", "choice"), ("evidence", "choice"))
        if a in prim and b in prim and prim[a] != prim[b]
    ]
    if not pairs_2d and {"urgency", "evidence"} <= prim.keys():
        if prim["urgency"] != prim["evidence"]:
            pairs_2d.append((prim["urgency"], prim["evidence"]))
    if not pairs_2d:
        first = prim.get("urgency", comps[0])
        pairs_2d.append((first, next(c for c in comps if c != first)))
    return pairs_2d


def _plot_traj_ax(
    ax: Any,
    l_grp: Any,
    band: str,
    c_pos: list[int],
    titles: list[str],
    sp_i: int,
    sp_key: str,
    lock: str,
    ndim: int,
) -> None:
    b_grp, times = l_grp[band], l_grp["times"][:]
    t_ft, t_cm, t_pr = (l_grp[f"class12_t_{k}_s"][:] for k in ("first_token", "commit", "press"))
    mean = b_grp["class12_mean"][:]
    lo = b_grp["class12_ci95_low"][:] if ndim == 2 else None
    hi = b_grp["class12_ci95_high"][:] if ndim == 2 else None
    all_pts: list[np.ndarray] = []
    for cname, c_i in index_by_name(l_grp["class12_names"]).items():
        if not cname.startswith(f"{sp_key}-"):
            continue
        _, t_cls, side = cname.split("-")
        t0 = t_ft[c_i] if np.isfinite(t_ft[c_i]) else times[0]
        t1 = t_pr[c_i] if np.isfinite(t_pr[c_i]) else times[-1]
        mask = (times >= t0) & (times <= t1)
        mask = mask if int(mask.sum()) >= 2 else np.ones(times.size, dtype=bool)
        pts = np.column_stack([mean[c_i, mask, ci] for ci in c_pos])
        col, rgb = style.CLASS_COLORS[t_cls], to_rgb(style.CLASS_COLORS[t_cls])
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        alphas = np.linspace(0.25, 1.0, max(len(segs), 1)) ** 1.2
        if side == "left" and len(segs) > 2:
            keep = np.arange(len(segs)) % 2 == 0
            segs, alphas = segs[keep], alphas[keep]
        rgba = [(*rgb, float(a)) for a in alphas]
        if ndim == 2:
            ax.add_collection(LineCollection(segs, colors=rgba, linewidths=1.1))
        else:
            if (fin := pts[np.all(np.isfinite(pts), axis=1)]).size:
                all_pts.append(fin)
            ax.add_collection3d(Line3DCollection(segs, colors=rgba, linewidths=1.0))
        marks = ((t_ft[c_i], "s", False), (t_cm[c_i], "o", True), (t_pr[c_i], "D", True))
        for t_mk, mk, ci_ok in marks:
            if not np.isfinite(t_mk):
                continue
            im = int(np.argmin(np.abs(times - t_mk)))
            pt = [float(mean[c_i, im, ci]) for ci in c_pos]
            kw = {"s": 16, "zorder": 4} if ndim == 2 else {"s": 14}
            ax.scatter(*([v] for v in pt), color=col, marker=mk, **kw)
            if ci_ok and lo is not None and hi is not None:
                wx = float(hi[c_i, im, c_pos[0]] - lo[c_i, im, c_pos[0]])
                wy = float(hi[c_i, im, c_pos[1]] - lo[c_i, im, c_pos[1]])
                if np.isfinite(wx) and np.isfinite(wy) and wx > 0 and wy > 0:
                    ax.add_patch(Ellipse((pt[0], pt[1]), wx, wy, fc=col, ec="none", alpha=0.12))
    if ndim == 2:
        ax.autoscale_view()
        ax.set(xlabel=titles[0], ylabel=titles[1] if sp_i == 0 else "")
    else:
        if all_pts:
            st = np.concatenate(all_pts, axis=0)
            ax.auto_scale_xyz(st[:, 0], st[:, 1], st[:, 2])
        ax.view_init(elev=16, azim=-66)
        ax.grid(False)
        for fn, t in zip((ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), titles):
            fn(t, fontsize=5.5)
    ax.set_title(f"{const.CONDITION_BY_KEY[sp_key]} ({lock})")


def _render_trajectories(
    layout: Layout, naming_df: DF, out_dir: Path, *, cell: str, ndim: int, stem: str, lead: str
) -> PanelOut | None:
    h5_path = require_file(
        layout.table("trajectories", "class12_trajectory_curves.h5", cell),
        purpose=f"{cell} trajectory curves",
    )
    specs: list[tuple[str, tuple[int, ...], str]] = []
    shown, rep_pairs = [], _replicated_pairs(naming_df)
    with h5py.File(h5_path, "r") as handle:
        locks = [lk for lk in const.TRAJECTORY_LOCKS if lk in handle]
        for band in const.BAND_NAMES:
            if not locks or band not in handle[locks[0]]:
                continue
            if ndim == 2:
                groups: list[tuple[int, ...]] = list(_select_2d_pairs(naming_df, band))
            else:
                rep = [c for b, c in rep_pairs if b == band]
                if len(rep) < 3:
                    continue
                b_p = _where(naming_df, band=band, gate_status="primary")
                prim = {str(r.candidate_label): int(r.component) for r in b_p.itertuples(False)}
                named = [prim[k] for k in const.COMPONENT_CANDIDATE_LABELS if k in prim]
                groups = [tuple(list(dict.fromkeys([*named, *rep]))[:3])]
            for comps in groups:
                specs.extend((band, comps, lk) for lk in locks)
                shown.extend((band, c) for c in comps)
        if not specs:
            return None
        with style.apply_paper_panel_style():
            fig, axes = (
                style.figure_grid(len(specs), 2, width="double", panel_height_in=1.6)
                if ndim == 2
                else (plt.figure(figsize=(style.WIDTH_DOUBLE_IN, 2.0 * len(specs))), None)
            )
            for r_i, (band, comps, lock) in enumerate(specs):
                titles = [_component_meta(naming_df, band, c)["title"] for c in comps]
                c_pos = [c - 1 for c in comps]
                for sp_i, sp_key in enumerate(const.TASK_CONDITION_KEYS):
                    ax = (
                        axes[r_i, sp_i]
                        if ndim == 2
                        else fig.add_subplot(len(specs), 2, r_i * 2 + sp_i + 1, projection="3d")
                    )
                    _plot_traj_ax(ax, handle[lock], band, c_pos, titles, sp_i, sp_key, lock, ndim)
            return _finish(fig, out_dir, stem, lead, naming_df, shown)


def panel_a2f_trajectory_planes_2d(
    layout: Layout,
    naming_df: DF,
    out_dir: Path,
    *,
    cell: str = const.DEFAULT_STATE_SPACE_CELL,
) -> PanelOut | None:
    """Panel A2f: Descriptive 2D named-pair trajectory planes with 95% CIs."""
    return _render_trajectories(
        layout,
        naming_df,
        out_dir,
        cell=cell,
        ndim=2,
        stem="panel_A2f_trajectory_planes_2d",
        lead=(
            f"Descriptive 2D state-space trajectory planes ({cell}, no statistical test) from "
            "first token (square) through estimated commitment (circle, 95% participant CI "
            "ellipse) to button press (diamond, 95% CI ellipse) on commitment and press locks."
        ),
    )


def panel_a2g_trajectories_3d(
    layout: Layout, naming_df: DF, out_dir: Path, *, cell: str = const.DEFAULT_STATE_SPACE_CELL
) -> PanelOut | None:
    """Panel A2g: Descriptive 3D trajectories of named / top-3 replicated PCs."""
    return _render_trajectories(
        layout,
        naming_df,
        out_dir,
        cell=cell,
        ndim=3,
        stem="panel_A2g_trajectories_3d",
        lead=(
            f"Descriptive 3D state-space trajectories ({cell}, no statistical test) of the "
            "named or top three replicated components per band from first token (square) "
            "through estimated commitment (circle) to button press (diamond)."
        ),
    )


def panel_a3_projected_variance_by_lock(layout: Layout, naming_df: DF, out_dir: Path) -> PanelOut:
    """Panel A3: Shared press-basis grand-average projected variance ratio across locks."""
    paths = [
        layout.table("variance", "projected_variance_by_lock.tsv", c)
        for c in const.STATE_SPACE_CELLS
    ]
    frames = [df for p in paths if p.is_file() and not (df := load_table(p)).empty]
    var_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    lock_order = ("enter_fit", *const.PROJECT_LOCKS)
    x_pos = list(range(len(lock_order)))
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(1, 2, width="double", panel_height_in=2.1)
        if not var_df.empty:
            rep_var = _where(var_df, subset="replicated")
            base_df = _where(rep_var, cell=const.DEFAULT_STATE_SPACE_CELL)
            for band in const.BAND_NAMES:
                sub = _where(base_df, band=band).groupby("lock")["ga_pvr"].first()
                if not sub.empty:
                    vals = [float(sub.get(lk, np.nan)) for lk in lock_order]
                    axes[0, 0].plot(x_pos, vals, marker="o", label=style.BAND_SYMBOLS[band])
            for cell, grp in rep_var.groupby("cell"):
                means = grp.groupby("lock")["ratio_to_fit"].mean()
                vals = [float(means.get(lk, np.nan)) for lk in lock_order]
                axes[0, 1].plot(x_pos, vals, marker="o", label=str(cell))
            axes[0, 1].axhline(1.0, color=style.INK_MUTED, ls="--", lw=0.7)
            for ax, ylabel, title in (
                (axes[0, 0], "Grand-average variance ratio", "Replicated subspace across locks"),
                (axes[0, 1], "Ratio to enter_fit", "Cross-cell variance retention"),
            ):
                ax.set(xticks=x_pos, ylabel=ylabel, title=title)
                ax.set_xticklabels(lock_order, rotation=20)
                ax.legend()
        return _finish(
            fig,
            out_dir,
            "panel_A3_projected_variance_by_lock",
            (
                "Grand-average variance explained by the press-fit PCA basis projected onto go, "
                "decision, enter, and feedback locks (left) and ratio relative to the enter_fit "
                "window across available robustness cells (right)."
            ),
            naming_df,
            _replicated_pairs(naming_df),
            include_speed_def=False,
        )


def render_pr_a_panels(
    analysis_root: str | Path,
    steps_root: str | Path,
    *,
    subjects_dir: str | Path | None = None,
    surfaces: surface.CorticalSurfaces | None = None,
    cells: Sequence[str] | None = None,
) -> list[Path]:
    """Render all 12 PR-A standalone panels and 2×2 supplement trajectory/brain-map panels."""
    layout, base = Layout(analysis_root), const.DEFAULT_STATE_SPACE_CELL
    naming_df = load_table(layout.table("components", "naming_criteria.tsv", base))
    steps, out_dir = layout.steps_layout(base, base_steps_root=steps_root), layout.figures_dir(base)
    base_res = (
        panel_a1a_replication_summary(layout, steps, naming_df, out_dir),
        panel_a1b_anatomical_loadings(layout, naming_df, out_dir),
        panel_a1c_cross_cell_cosines(layout, naming_df, out_dir),
        panel_a2a_named_timecourses(layout, steps, naming_df, out_dir),
        panel_a2b_quintiles_and_matched_dt(layout, naming_df, out_dir),
        panel_a2c_class12_kcells(layout, steps, naming_df, out_dir),
        panel_a2d_pc_error_decoupling(layout, steps, naming_df, out_dir),
        panel_a2e_commitment_level_vs_dt(layout, naming_df, out_dir),
        panel_a3_projected_variance_by_lock(layout, naming_df, out_dir),
    )
    written = [p for r in base_res if r is not None for p in r]
    pool = cells if cells is not None else const.FULL_STATE_SPACE_CELLS
    for cell in (base, *(c for c in pool if c != base)):
        p_nam = layout.table("components", "naming_criteria.tsv", cell)
        c_nam = naming_df if cell == base else (load_table(p_nam) if p_nam.is_file() else None)
        if c_nam is None or c_nam.empty:
            continue
        c_out = layout.figures_dir(cell)
        cell_res = (
            panel_a1f_loading_brain_maps(
                layout, c_nam, c_out, cell=cell, surfaces=surfaces, subjects_dir=subjects_dir
            ),
            panel_a2f_trajectory_planes_2d(layout, c_nam, c_out, cell=cell),
            panel_a2g_trajectories_3d(layout, c_nam, c_out, cell=cell),
        )
        written.extend(p for r in cell_res if r is not None for p in r)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description="Render standalone PR-A state-space panels.")
    p.add_argument("--config", help="State-space TOML configuration file.")
    p.add_argument("--analysis-root", dest="analysis_root")
    p.add_argument("--state-space-root", "--steps-root", dest="steps_root")
    p.add_argument("--subjects-dir", dest="subjects_dir")
    p.add_argument("--cells", nargs="+", choices=const.STATE_SPACE_CELLS)
    args = p.parse_args(argv)
    a_root, s_root, subj = args.analysis_root, args.steps_root, args.subjects_dir
    if args.config:
        cfg = StateSpaceAnalysisConfig.from_toml(args.config)
        a_root = a_root or str(cfg.resolved_analysis_root)
        s_root = s_root or str(cfg.state_space.output_root)
        subj = subj or str(cfg.state_space.bids_root.parent / "IRM")
    if not a_root or not s_root:
        p.error("Provide --config or both --analysis-root and --state-space-root.")
    for path in render_pr_a_panels(a_root, s_root, subjects_dir=subj, cells=args.cells):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
