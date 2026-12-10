"""Render all 12 standalone PR-A state-space panels from saved tables only."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import h5py
import matplotlib
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize, to_rgb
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
    'Principal component sign is arbitrary. Components that pass the "urgency" rise test '
    "are shown rising before the press. Otherwise a qualifying Right − Left difference "
    "is shown positive, or the component's mean pre-press slope is shown nonnegative."
)
CLUSTER_NOTE = (
    "Bars mark intervals with a cluster permutation p value below 0.05 and a "
    "Benjamini–Hochberg adjusted component p value below 0.05."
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


def _focus_urgency(naming_df: DF) -> Pair | None:
    urg = _where(naming_df, candidate_label="urgency", gate_status="primary")
    if not urg.empty:
        return str(urg.iloc[0]["band"]), int(urg.iloc[0]["component"])
    return None


def _resolve_cell_comp(
    rep_df: DF,
    band: str,
    base_comp: int,
) -> pd.Series | None:
    sub = _where(rep_df, band=band, component=base_comp)
    return None if sub.empty else sub.iloc[0]


def _mean_sem_band(
    ax: Axes,
    times: np.ndarray,
    vals: np.ndarray,
    *,
    color: str,
    ls: Any = "-",
    label: str | None = None,
) -> None:
    if not vals.size:
        return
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
        & (clusters_df["p_cluster"] < const.FDR_ALPHA)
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
            for c_i, lock in enumerate(("decision", "enter")):
                ax = axes[r_i, c_i]
                draw_lock(ax, band, comp, lock, meta)
                ax.axvline(0.0, color=style.INK_MUTED, ls=":", lw=0.7)
                ax.set(
                    ylabel=meta["title"] if c_i == 0 else "",
                    title=LOCK_TITLES[lock] if r_i == 0 else "",
                    xlabel="Time (s)" if xlabel_bottom and r_i == len(pairs) - 1 else "",
                )
        return _finish(fig, out_dir, stem, lead, naming_df, pairs)


def panel_a1a_replication_summary(
    layout: Layout, steps_root: str | Path, naming_df: DF, out_dir: Path
) -> PanelOut:
    """Panel A1a: 200-split-half replication per band for each of the 2 × 2 method cells."""
    cells, bands = const.FULL_STATE_SPACE_CELLS, const.BAND_NAMES
    gates = (const.SPLIT_HALF_MEDIAN_MIN, const.SPLIT_HALF_Q05_MIN)
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(len(cells), len(bands), width="double", panel_height_in=1.6)
        fig.get_layout_engine().set(w_pad=0.08, h_pad=0.1)
        fig.supylabel("Split-half |cos|", fontsize=plt.rcParams["axes.labelsize"])
        for row_i, cell in enumerate(cells):
            steps = layout.steps_layout(cell, base_steps_root=steps_root)
            cell_sum = load_table(steps.pca_summary())
            cell_label = style.STATE_SPACE_CELL_LABELS[cell]
            for col_i, band in enumerate(bands):
                b_df = _where(cell_sum, band=band).sort_values("component")
                rep_h5 = require_file(
                    steps.pca_replication(band=band), purpose=f"{cell} Step 2 replication"
                )
                with h5py.File(rep_h5, "r") as handle:
                    arr = handle["split_half/abs_cosines"][:]
                ax = axes[row_i, col_i]
                for g_val in gates:
                    ax.axhline(g_val, color=style.INK_MUTED, ls="--", lw=0.6)
                for pos, row in enumerate(b_df.itertuples(index=False), 1):
                    x_j = pos + np.linspace(-0.14, 0.14, arr.shape[0])
                    ax.scatter(x_j, arr[:, pos - 1], s=3, color=style.INK_MUTED, alpha=0.35, lw=0)
                    ax.scatter(
                        [pos],
                        [row.split_half_median_abs_cos],
                        s=22,
                        color=style.INK if row.split_half_pass else style.SURFACE,
                        edgecolor=style.INK,
                        zorder=4,
                    )
                pr = float(b_df["participation_ratio"].iloc[0])
                ax.text(
                    0.03,
                    0.04,
                    f"PR {pr:.1f}",
                    ha="left",
                    va="bottom",
                    color=style.INK_SECONDARY,
                    transform=ax.transAxes,
                )
                if row_i == 0:
                    ax.annotate(
                        style.BAND_SYMBOLS.get(band, band),
                        (0.5, 1.0),
                        xycoords="axes fraction",
                        xytext=(0.0, 14.0),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=plt.rcParams["axes.titlesize"],
                        fontweight="bold",
                    )
                ax.set(
                    ylim=(0.0, 1.05),
                    xticks=range(1, len(b_df) + 1),
                    xticklabels=[f"PC{int(c)}" for c in b_df["component"]],
                    title=cell_label if col_i == 0 else "",
                )
                ax.label_outer()
        return _finish(
            fig,
            out_dir,
            "panel_A1a_replication_summary",
            (
                "Split-half replication of the four leading principal components (PCs) in each "
                "band. Columns: frequency bands, named above the top row. Rows, each named "
                "above its first panel: the four combinations of cleaning (DSS, denoising source "
                "separation; ICA, independent component analysis) and source method (sLORETA, "
                "standardized low-resolution electromagnetic tomography; LCMV, linearly "
                "constrained minimum variance beamformer); the top row, DSS × sLORETA, is the "
                "main analysis. Each row's PC1-PC4 are that method's own components, ranked by "
                "its own fit, so the same PC number can denote different components in "
                "different rows; panel A1c matches components across methods. In each of 200 "
                "random splits, the 32 participants were divided into two groups of 16, the PCA "
                "was refitted on each group's mean, and each refitted component was matched to "
                "the full-sample component of that method. Grey dots: absolute cosine between "
                "the two groups' matched loading vectors, one dot per split. Large markers: "
                "median over the 200 splits. Dashed lines: the two pass thresholds, median >= "
                f"{const.SPLIT_HALF_MEDIAN_MIN:.2f} and 5th percentile >= "
                f"{const.SPLIT_HALF_Q05_MIN:.2f}. A component is replicated when it meets both; "
                "filled markers are replicated components, open markers are not. PR (bottom left "
                "of each panel): participation ratio of that method's fit, the effective number "
                "of dimensions, (sum of component variances)^2 / (sum of squared component "
                "variances) over all components of the band's grand-average PCA."
            ),
            naming_df,
            _replicated_pairs(naming_df),
            include_speed_def=False,
        )


def panel_a1b_anatomical_loadings(layout: Layout, naming_df: DF, out_dir: Path) -> PanelOut:
    """Panel A1b: weight per region of each Glasser section, relative to the cortex average."""
    anat_df = load_table(layout.table("components", "anatomical_loadings.tsv"))
    pairs, sections = _replicated_pairs(naming_df), list(const.GLASSER_SECTIONS)
    n_parcels = np.array([len(const.GLASSER_SECTIONS[sec]) for sec in sections], dtype=float)
    mat = np.zeros((len(sections), max(len(pairs), 1)), dtype=float)
    for c_i, (band, comp) in enumerate(pairs):
        sub = _where(anat_df, band=band, component=comp)
        shares = dict(zip(sub["region_group"], sub["weight_sq_share"], strict=False))
        mat[:, c_i] = [float(shares.get(sec, 0.0)) for sec in sections]
    mat /= (n_parcels / n_parcels.sum())[:, None]
    xlabels = [_component_meta(naming_df, b, c)["title"] for b, c in pairs]
    # Section groups in the order of const.GLASSER_SECTIONS: (name, number of sections).
    groups = (
        ("Visual", 5),
        ("Sensorimotor\nand premotor", 3),
        ("Opercular, auditory\nand insular", 4),
        ("Temporal, parietal and\nposterior cingulate", 6),
        ("Prefrontal", 4),
    )
    ends = np.cumsum([n for _, n in groups])
    label = "Weight per region, relative to the cortex average (1 = average)"
    with style.apply_paper_panel_style():
        fig, ax = plt.subplots(figsize=(style.WIDTH_DOUBLE_IN, 4.2), layout="constrained")
        # Doubling scale from the cortex average (1, white) up; values below 1 stay white.
        norm = LogNorm(vmin=1.0, vmax=max(float(mat.max()), 2.0))
        im = ax.imshow(mat, aspect="auto", cmap="Blues", norm=norm)
        for end in ends[:-1]:
            ax.axhline(end - 0.5, color=style.INK_SECONDARY, lw=0.6, ls=":")
        for (name, n), end in zip(groups, ends, strict=True):
            ax.text(
                1.01,
                end - (n + 1) / 2,
                name,
                ha="left",
                va="center",
                color=style.INK_SECONDARY,
                transform=ax.get_yaxis_transform(),
            )
        ax.set(yticks=range(len(sections)), xticks=range(len(xlabels)), title=label)
        ax.set_yticklabels(sections)
        ax.set_xticklabels(xlabels, rotation=35, ha="right")
        cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="× cortex average")
        ticks = [t for t in (1, 2, 4, 8, 16) if t <= norm.vmax]
        cbar.set_ticks(ticks, labels=[str(t) for t in ticks])
        cbar.minorticks_off()
        return _finish(
            fig,
            out_dir,
            "panel_A1b_anatomical_loadings",
            (
                "For every replicated component (columns), the mean squared loading of the "
                "regions in each of 22 Glasser cortical sections (rows; 1 to 15 regions per "
                "hemisphere, left and right hemispheres pooled), divided by the mean squared "
                "loading over all 360 regions. A value of 1 means the regions of that section "
                "carry, on average, the same weight as an average cortical region; 4 means four "
                "times that weight. The colour scale is logarithmic: each doubling of the value "
                "(1, 2, 4, 8) adds the same step of colour, and values at or below 1 are white. "
                "Dotted lines separate five groups of sections, named at the "
                "right: visual; sensorimotor and premotor; opercular, auditory and insular; "
                "temporal, parietal and posterior cingulate; prefrontal."
            ),
            naming_df,
            pairs,
            include_speed_def=False,
        )


def panel_a1c_cross_cell_cosines(
    layout: Layout, naming_df: DF, out_dir: Path, cells: Sequence[str]
) -> PanelOut:
    """Panel A1c: loading |cos| of each main-cell component with its match in every other cell."""
    pairs = _replicated_pairs(naming_df)
    cell_frames = {
        c: df
        for c in cells
        if c != const.DEFAULT_STATE_SPACE_CELL
        and (p := layout.table("components", "replication_summary.tsv", c)).is_file()
        and not (df := load_table(p)).empty
    }
    # The other 2 × 2 methods first, then the two checks (stable sort keeps the run order).
    cells = sorted(cell_frames, key=lambda c: c not in const.FULL_STATE_SPACE_CELLS)
    mat = np.full((max(len(pairs), 1), max(len(cells), 1)), np.nan, dtype=float)
    for c_i, cell in enumerate(cells):
        for r_i, (band, comp) in enumerate(pairs):
            if (match := _resolve_cell_comp(cell_frames[cell], band, comp)) is not None:
                mat[r_i, c_i] = float(match["matched_abs_cos"])
    with style.apply_paper_panel_style():
        fig_h = max(2.2, 0.24 * len(pairs))
        fig, axes = style.figure_grid(1, 1, width="single", panel_height_in=fig_h)
        ax = axes[0, 0]
        im = ax.imshow(mat, aspect="auto", cmap="Blues", vmin=0.5, vmax=1.0)
        for r_i, c_i in np.argwhere(np.isfinite(mat)):
            # On "Blues", white text reads better than black above |cos| 0.85.
            ax.text(
                c_i,
                r_i,
                f"{mat[r_i, c_i]:.2f}",
                ha="center",
                va="center",
                color=style.SURFACE if mat[r_i, c_i] > 0.85 else style.INK,
            )
        n_full = sum(c in const.FULL_STATE_SPACE_CELLS for c in cells)
        if 0 < n_full < len(cells):
            ax.axvline(n_full - 0.5, color=style.SURFACE, lw=3)
        ax.set(
            yticks=range(len(pairs)),
            yticklabels=[_component_meta(naming_df, b, c)["title"] for b, c in pairs],
            xticks=range(len(cells)),
            title="Loading |cos| with the main analysis",
        )
        ax.set_xticklabels(
            [style.STATE_SPACE_CELL_LABELS[c] for c in cells], rotation=30, ha="right"
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, extend="min")
        cbar.set_label("|cos| (values below 0.5 in the lightest colour)")
        return _finish(
            fig,
            out_dir,
            "panel_A1c_cross_cell_cosines",
            (
                "Rows: the replicated components of the main analysis (DSS × sLORETA). Each "
                "value is the absolute cosine (sign ignored) between a component's loadings "
                "over the 360 regions and those of its matched component in the analysis of "
                "that column; components are matched one to one by the Hungarian algorithm on "
                "absolute cosine. Left of the white line: the other cleaning × source-method "
                "combinations. Right of it: two checks of the main analysis, with the task's "
                "evoked responses (go cue, token jumps, press, feedback) removed before "
                "band-pass filtering (Evoked removed), and with log10 power centred per "
                "participant instead of dB relative to each run's pre-go reference (log10 "
                "power). Values below 0.5 take the lightest colour. The matched component can "
                "have a different PC number in another analysis (rank_shift in "
                "replication_summary.tsv). DSS, denoising source separation; ICA, independent "
                "component analysis; sLORETA, standardized low-resolution electromagnetic "
                "tomography; LCMV, linearly constrained minimum variance beamformer."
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
            raise FileNotFoundError(
                f"A1f requires the fsaverage subjects directory: {subjects_dir}"
            )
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
            dorsal = axes[r_i, 0]
            for x, hemisphere in ((0.05, "L"), (0.95, "R")):
                dorsal.text(x, 0.08, hemisphere, ha="center", transform=dorsal.transAxes)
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
                f"({style.STATE_SPACE_CELL_LABELS[cell]}), shown across dorsal, lateral, and "
                "medial views in blue and red by sign (descriptive, no statistical test)."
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

    def _draw(ax: Axes, band: str, comp: int, lock: str, meta: Any) -> None:
        pca_path = require_file(steps.pca_band(band=band), purpose="Step 2 pca.h5")
        with h5py.File(pca_path, "r") as handle:
            grp = handle[f"projections/{lock}"]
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
        naming_df,
        out_dir,
        "panel_A2a_named_timecourses",
        (
            "Mean component scores with one standard error across participants. Fast is red, "
            "Slow is purple, Right is solid and Left is dashed. The left panels align time to "
            f"estimated commitment. The right panels align time to the button press. {CLUSTER_NOTE}"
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
        sub = _where(m1_df, lock="decision", window="pre_500ms")
        _forest_ci_ax(
            axes[0, 0],
            sub,
            _df_titles(naming_df, sub),
            "mean_diff",
            color=style.SPEED_COLORS["Fast"],
            title="Matched-DT Fast − Slow (M-1)",
            xlabel="Score difference (Fast − Slow)",
        )
        sub_q = _where(qs_df, speed="pooled", window="pre_500ms").sort_values(
            ["band", "component", "lock"]
        )
        _forest_ci_ax(
            axes[0, 1],
            sub_q,
            _df_titles(
                naming_df, sub_q.replace({"lock": {"go": "go cue", "enter": "press"}}), "lock"
            ),
            "mean_slope_per_s",
            title="Decision-time quintile slopes by lock",
            xlabel="Slope (score / s)",
        )
        return _finish(
            fig,
            out_dir,
            "panel_A2b_quintiles_and_matched_dt",
            (
                "Fast minus Slow after matching decision-time quintiles, from 0.5 s before "
                "estimated commitment to estimated commitment (left). Slopes across decision-time "
                "quintiles in the 0.5 s before the go cue and before the press (right). "
                "Bars show 95% confidence intervals across participants."
            ),
            naming_df,
            pairs,
        )


def panel_a2c_class12_kcells(
    layout: Layout, steps: Steps, naming_df: DF, out_dir: Path
) -> PanelOut:
    """Panel A2c: Press-locked class12 curves and B1 k_cells scaling slopes."""
    k_df = load_table(layout.table("timecourses", "k_cells_scaling.tsv"))
    named = load_table(layout.table("timecourses", "k_cells_named_pair.tsv"))
    pairs = _replicated_pairs(naming_df)
    focus = _focus_urgency(naming_df)
    with style.apply_paper_panel_style():
        fig, axes = style.figure_grid(1, 3, width="double", panel_height_in=2.4)
        classes, candidates, named_ax = axes[0]
        if focus is not None:
            band, comp = focus
            meta = _component_meta(naming_df, band, comp)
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
                        label=f"{t_cls} {side}",
                    )
            classes.axvline(0.0, color=style.INK_MUTED, ls=":", lw=0.7)
            classes.set(title=meta["title"], xlabel="Time relative to press (s)")
        else:
            classes.text(
                0.5, 0.5, 'No component named "urgency"', ha="center", transform=classes.transAxes
            )
            classes.set_axis_off()
        if not k_df.empty:
            slopes = k_df.pivot(
                index="urgency_component", columns="choice_component", values="mean_slope"
            )
            values = slopes.to_numpy(float)
            lim = float(np.max(np.abs(values[np.isfinite(values)]), initial=0.0)) or 1.0
            im = candidates.imshow(values, cmap="RdBu_r", vmin=-lim, vmax=lim)
            candidates.set(
                xticks=range(len(slopes.columns)),
                yticks=range(len(slopes.index)),
                xlabel="Right − Left component",
                ylabel="Mean level component",
                title="Replicated pairs",
            )
            candidates.set_xticklabels(slopes.columns, rotation=90)
            candidates.set_yticklabels(slopes.index)
            fig.colorbar(im, ax=candidates, label="Mean slope", shrink=0.55)
        else:
            candidates.set_axis_off()
        valid_k = named.loc[named["gate_status"] != "gate_unmet"]
        if not valid_k.empty:
            lbls = [
                f"{r.urgency_component} → {r.choice_component}"
                for r in valid_k.itertuples(index=False)
            ]
            _forest_ci_ax(
                named_ax,
                valid_k,
                lbls,
                "mean_slope",
                title="“Choice” separation and “urgency” level",
                xlabel="Slope (95% CI)",
            )
        else:
            named_ax.text(
                0.5,
                0.5,
                "No named pair",
                ha="center",
                va="center",
                transform=named_ax.transAxes,
            )
            named_ax.set_axis_off()
        return _finish(
            fig,
            out_dir,
            "panel_A2c_class12_kcells",
            (
                "Press-locked scores for the “urgency” component (left, when named). Easy is "
                "green, Ambiguous is blue and Misleading is orange. Right is solid and Left is "
                "dashed. The middle panel shows the slope of Right − Left separation on mean "
                "score at estimated commitment across the six speed × trial-class cells, "
                "for each replicated component pair. The right panel shows the slope for the "
                "named pair when both names have been assigned."
            ),
            naming_df,
            pairs,
        )


def panel_a2d_pc_error_decoupling(
    layout: Layout, naming_df: DF, out_dir: Path, *, cell: str
) -> PanelOut:
    """Panel A2d: Plot the participant curves used in the error cluster tests."""
    err_df = load_table(layout.table("timecourses", "error_decoupling.tsv", cell))
    err_df = _where(err_df, subset="all_errors")
    err_colors = {
        "err_ev_diff": style.CLASS_COLORS["ambiguous"],
        "err_ch_diff": style.OUTCOME_COLORS["error"],
        "err_ch_minus_err_ev": style.INK,
    }
    specs = (
        ("err_ev_diff", "Evidence side"),
        ("err_ch_diff", "Chosen side"),
    )

    def _draw(ax: Axes, band: str, comp: int, lock: str, _meta: Any) -> None:
        grp = handle[f"{lock}/{band}/pc{comp}"]
        times = grp["times"][:]
        for contrast, label in specs:
            _mean_sem_band(ax, times, grp[contrast][:], color=err_colors[contrast], label=label)
        ax.axhline(0.0, color=style.INK_MUTED, lw=0.6)
        _draw_cluster_bars(ax, _where(err_df, band=band, component=comp, lock=lock), err_colors)

    path = layout.table("timecourses", "error_decoupling_curves.h5", cell)
    with h5py.File(path, "r") as handle:
        return _render_lock_grid(
            naming_df,
            out_dir,
            "panel_A2d_pc_error_decoupling",
            (
                "Error-trial Right minus Left contrasts grouped by the side favoured by the "
                "evidence signal (blue) or the side chosen (red). Curves use the participants "
                "included in each test. Time is aligned to estimated commitment or the button "
                f"press. {CLUSTER_NOTE}"
            ),
            _draw,
        )


def panel_a2e_commitment_level_vs_dt(
    layout: Layout, naming_df: DF, out_dir: Path, cells: Sequence[str]
) -> PanelOut | None:
    """Panel A2e: Commitment level and pre-token rise vs log(dt)."""
    t_tbl = "commit_level_vs_dt.tsv"
    reg_p = layout.table("timecourses", t_tbl)
    q_p = layout.table("timecourses", "commit_level_dt_quintiles.tsv")
    reg_df, q_df, pairs = load_table(reg_p), load_table(q_p), _replicated_pairs(naming_df)
    if reg_df.empty or not pairs:
        return None
    focus = _focus_urgency(naming_df)
    base = const.DEFAULT_STATE_SPACE_CELL
    q_specs = {
        "commit_level": "Level at estimated commitment",
        "pretoken_to_commit_rise": "Rise to estimated commitment",
        "press_level": "Level at the press",
    }
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(style.WIDTH_DOUBLE_IN, 5.4), layout="constrained")
        mosaic = [
            [
                "commit_level",
                "commit_level",
                "pretoken_to_commit_rise",
                "pretoken_to_commit_rise",
                "press_level",
                "press_level",
            ],
            ["regression", "regression", "regression", "robustness", "robustness", "robustness"],
        ]
        axes = fig.subplot_mosaic(mosaic)
        fq = q_df.iloc[:0] if focus is None else _where(q_df, band=focus[0], component=focus[1])
        for out_name, title in q_specs.items():
            ax, sub_q = axes[out_name], _where(fq, outcome=out_name)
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
            ax.set(title=title, xlabel="Decision time (s)", ylabel="Oriented score")
            if focus is None:
                ax.text(
                    0.5, 0.5, 'No component named "urgency"', ha="center", transform=ax.transAxes
                )
                ax.set_axis_off()
            elif ax.lines:
                ax.legend(title=_component_meta(naming_df, *focus)["title"])
        all_reg = _where(reg_df, speed_scope="all")
        all_reg = all_reg.loc[
            all_reg["outcome"].isin(("commit_level", "pretoken_to_commit_rise", "press_level"))
        ]
        _forest_ci_ax(
            axes["regression"],
            all_reg,
            _df_titles(naming_df, all_reg, "outcome"),
            "mean_beta_log_dt",
            ref_label="fixed-threshold prediction",
            title="Covariate-adjusted β_log(dt)",
            xlabel="Slope on log(dt)",
        )
        rob_specs = [
            (style.STATE_SPACE_CELL_LABELS[base], base, 0.0),
            (f"{style.STATE_SPACE_CELL_LABELS[base]} (+0.1 s)", base, const.COMMITMENT_SHIFT_S),
            *(
                (style.STATE_SPACE_CELL_LABELS[c], c, 0.0)
                for c in cells
                if c in const.FULL_STATE_SPACE_CELLS and c != base
            ),
        ]
        rob_rows: list[dict[str, Any]] = []
        unavailable = []
        for tag, cid, sh in rob_specs:
            if focus is None:
                break
            f_band, f_comp = focus
            p_c = layout.table("timecourses", t_tbl, cid, shift_s=sh)
            if not p_c.is_file():
                continue
            df_c = load_table(p_c)
            match_sign = 1.0
            if cid == base:
                matched = f_comp
            else:
                rp = layout.table("components", "replication_summary.tsv", cid)
                match = _resolve_cell_comp(
                    load_table(rp) if rp.is_file() else pd.DataFrame(),
                    f_band,
                    f_comp,
                )
                if match is None:
                    unavailable.append(tag)
                    continue
                matched, match_sign = int(match["matched_idx"]), float(match["matched_sign"])
            hit = _where(
                df_c, band=f_band, component=matched, outcome="commit_level", speed_scope="all"
            )
            if hit.empty:
                unavailable.append(tag)
                continue
            row = hit.iloc[0].to_dict()
            factor = _component_meta(naming_df, *focus)["display_sign"]
            factor *= match_sign * float(row["display_sign"])
            if factor < 0:
                row["mean_beta_log_dt"] *= -1
                row["ci95_low"], row["ci95_high"] = -row["ci95_high"], -row["ci95_low"]
            rob_rows.append({**row, "tag": f"{tag} (PC{matched})"})
        if rob_rows:
            rob_df = pd.DataFrame(rob_rows)
            _forest_ci_ax(
                axes["robustness"],
                rob_df,
                rob_df["tag"].tolist(),
                "mean_beta_log_dt",
                ref_label="fixed-threshold prediction",
                title="+0.1 s shift & 2×2 cells",
                xlabel="Slope on log(dt)",
            )
        else:
            axes["robustness"].set_axis_off()
        extra = ""
        if focus is None:
            extra = 'Quintile curves require a component named "urgency".'
        elif unavailable:
            extra = (
                "No tested slope was available for the loading-matched component in "
                f"{', '.join(unavailable)}."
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
            extra=extra,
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
    provisional = sub["gate_status"].eq("provisional_pending_a5_a7").any()
    if not pairs_2d and "urgency" in prim and provisional:
        first = prim["urgency"]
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
    view: tuple[int, int],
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
        mask = (times >= t_ft[c_i]) & (times <= t_pr[c_i])
        if mask.sum() < 2:
            continue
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
        ax.view_init(elev=view[0], azim=view[1])
        ax.grid(False)
        for fn, t in zip((ax.set_xlabel, ax.set_ylabel, ax.set_zlabel), titles):
            fn(t)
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
        locks = const.TRAJECTORY_LOCKS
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
                named = list(dict.fromkeys(named))
                groups = [tuple(named if len(named) == 3 else rep[:3])]
            for comps in groups:
                specs.extend((band, comps, lk) for lk in locks)
                shown.extend((band, c) for c in comps)
        if not specs:
            with style.apply_paper_panel_style():
                fig, axes = style.figure_grid(1, 1, width="double", panel_height_in=1.6)
                ax = axes[0, 0]
                ax.text(
                    0.5,
                    0.5,
                    "No component set met the criteria for this view",
                    ha="center",
                    transform=ax.transAxes,
                )
                ax.set_axis_off()
                return _finish(
                    fig,
                    out_dir,
                    stem,
                    "No component set met the criteria for this view.",
                    naming_df,
                    [],
                )
        with style.apply_paper_panel_style():
            fig, axes = (
                style.figure_grid(len(specs), 2, width="double", panel_height_in=1.6)
                if ndim == 2
                else (plt.figure(figsize=(style.WIDTH_DOUBLE_IN, 2.0 * len(specs))), None)
            )
            for r_i, (band, comps, lock) in enumerate(specs):
                titles = [_component_meta(naming_df, band, c)["title"] for c in comps]
                c_pos = [c - 1 for c in comps]
                view = (16, -66)
                if ndim == 3 and (planes := _select_2d_pairs(naming_df, band)):
                    plane = planes[0]
                    if all(c in comps for c in plane):
                        axes_in_plane = tuple(sorted(comps.index(c) for c in plane))
                        view = {(0, 1): (80, -66), (0, 2): (10, -90), (1, 2): (10, 0)}[
                            axes_in_plane
                        ]
                for sp_i, sp_key in enumerate(const.TASK_CONDITION_KEYS):
                    ax = (
                        axes[r_i, sp_i]
                        if ndim == 2
                        else fig.add_subplot(len(specs), 2, r_i * 2 + sp_i + 1, projection="3d")
                    )
                    _plot_traj_ax(
                        ax, handle[lock], band, c_pos, titles, sp_i, sp_key, lock, ndim, view
                    )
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
            "Descriptive 2D state-space trajectory planes "
            f"({style.STATE_SPACE_CELL_LABELS[cell]}, no statistical test) from "
            "first token (square) through estimated commitment (circle) to the button press "
            "(diamond). Ellipse width and height show the 95% confidence interval of the mean "
            "across participants on each axis, at estimated commitment and at the press. "
            'When only "urgency" has a name, the other axis is the highest-ranked remaining '
            "replicated component."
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
            "Descriptive 3D state-space trajectories "
            f"({style.STATE_SPACE_CELL_LABELS[cell]}, no statistical test) of the "
            "named or top three replicated components per band from first token (square) "
            "through estimated commitment (circle) to button press (diamond)."
        ),
    )


def panel_a3_projected_variance_by_lock(
    layout: Layout, naming_df: DF, out_dir: Path, cells: Sequence[str]
) -> PanelOut:
    """Panel A3: Shared press-basis grand-average projected variance ratio across locks."""
    paths = [layout.table("variance", "projected_variance_by_lock.tsv", c) for c in cells]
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
                axes[0, 1].plot(
                    x_pos, vals, marker="o", label=style.STATE_SPACE_CELL_LABELS[str(cell)]
                )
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
    """Render standalone panels for the requested analysis cells."""
    layout, base = Layout(analysis_root), const.DEFAULT_STATE_SPACE_CELL
    if layout.output_root.resolve().is_relative_to(Path(steps_root).resolve()):
        raise ValueError("Panel output root is inside the locked state-space inputs")
    pool = (
        tuple(cells)
        if cells is not None
        else tuple(
            c
            for c in const.STATE_SPACE_CELLS
            if c == base or layout.table("components", "naming_criteria.tsv", c).is_file()
        )
    )
    written = []
    for cell in pool:
        c_nam = load_table(layout.table("components", "naming_criteria.tsv", cell))
        c_out = layout.figures_dir(cell)
        cell_res = [panel_a2d_pc_error_decoupling(layout, c_nam, c_out, cell=cell)]
        if cell == base:
            steps = layout.steps_layout(base, base_steps_root=steps_root)
            cell_res.extend(
                (
                    panel_a1a_replication_summary(layout, steps_root, c_nam, c_out),
                    panel_a1b_anatomical_loadings(layout, c_nam, c_out),
                    panel_a1c_cross_cell_cosines(layout, c_nam, c_out, pool),
                    panel_a2a_named_timecourses(layout, steps, c_nam, c_out),
                    panel_a2b_quintiles_and_matched_dt(layout, c_nam, c_out),
                    panel_a2c_class12_kcells(layout, steps, c_nam, c_out),
                    panel_a2e_commitment_level_vs_dt(layout, c_nam, c_out, pool),
                    panel_a3_projected_variance_by_lock(layout, c_nam, c_out, pool),
                )
            )
        if cell in const.FULL_STATE_SPACE_CELLS:
            cell_res.extend(
                (
                    panel_a1f_loading_brain_maps(
                        layout,
                        c_nam,
                        c_out,
                        cell=cell,
                        surfaces=surfaces,
                        subjects_dir=subjects_dir,
                    ),
                    panel_a2f_trajectory_planes_2d(layout, c_nam, c_out, cell=cell),
                    panel_a2g_trajectories_3d(layout, c_nam, c_out, cell=cell),
                )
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
        if a_root is not None:
            cfg = replace(cfg, analysis_root=Path(a_root))
        a_root = str(cfg.resolved_analysis_root)
        s_root = s_root or str(cfg.state_space.output_root)
        subj = subj or str(cfg.state_space.bids_root.parent / "IRM")
    if not a_root or not s_root:
        p.error("Provide --config or both --analysis-root and --state-space-root.")
    for path in render_pr_a_panels(a_root, s_root, subjects_dir=subj, cells=args.cells):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
