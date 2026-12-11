"""Render the standalone A1-A3 state-space panels from saved tables only."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from coco_pipe.dim_reduction import window_mask
import h5py
import matplotlib
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, MultipleLocator
from matplotlib.transforms import ScaledTranslation, blended_transform_factory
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
from behavior_figure1 import (
    GREY,
    NATURE_WIDTH_IN,
    harmonize_text,
    legend_row,
    letter,
    paper_style,
    significance_marker,
)
from behavior_figures import within_subject_error

DF = pd.DataFrame
Pair = tuple[str, int]
PanelOut = tuple[Path, Path]

SPEED_DEF = (
    "Before the button press, tokens move every 200 ms in both conditions; after the press, "
    "remaining tokens move every 20 ms in Fast blocks and every 170 ms in Slow blocks."
)
SIGN_NOTE = (
    'Principal component sign is arbitrary. Components that pass the "urgency" rise test '
    "are shown rising before the press. Otherwise a qualifying Right − Left difference "
    "is shown positive, or the component's mean pre-press slope is shown nonnegative."
)
URGENCY_SIGN_NOTE = (
    "Principal component sign is arbitrary; the score is multiplied by −1 where needed so that "
    'the component named "urgency" rises before the press.'
)
# Plain caption sentence for each naming test, keyed by the code naming_criteria.tsv stores.
NAMING_TEST_SENTENCES = {
    const.ASSIGNING_TESTS["urgency"]: (
        '{name} was named "urgency" because its score rose over the 1 s before the press in all '
        "12 trial classes (slope different from zero in each class, Benjamini–Hochberg-adjusted, "
        "same sign in all 12), and its rise differed by less than half of its mean rise between "
        "Right and Left choices and between Easy and Misleading trials (largest end of the 90% "
        "confidence interval of each difference across participants; correct trials matched on "
        "decision time); these tests are not counted again as evidence for the name."
    ),
    const.ASSIGNING_TESTS["choice"]: (
        '{name} was named "choice" because, over the 0.5 s before the press, its score differed '
        "between Right and Left choices, differed in the same direction between error trials "
        "ending in a Right and a Left press, and followed the motor β lateralization (activity "
        "opposite the chosen hand minus activity on the same side); these tests are not counted "
        "again as evidence for the name."
    ),
    const.ASSIGNING_TESTS["evidence"]: (
        '{name} was named "evidence" because the success probability or the low-pass filtered '
        "evidence signal predicted its single-trial score over the 0.8 s before estimated "
        "commitment on held-out trials (mean cross-validated R² above 0; one-sided t and "
        "Wilcoxon tests, Benjamini–Hochberg-adjusted); this test is not counted again as "
        "evidence for the name."
    ),
}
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
FAST_SLOW_TABLE = "shared_quintile_fast_vs_slow.tsv"
FAST_SLOW_BINS_TABLE = "shared_quintile_fast_vs_slow_bins.tsv"
COMMIT_DT_TABLE = "commit_level_vs_dt.tsv"
COMMIT_DT_SLOPES_TABLE = "commit_level_vs_dt_slopes.tsv"
RISE_WINDOW = "pre_500ms_minus_pre_go"
SLOPE_LABEL = "Slope on log\ndecision time (a.u.)"
# First token, about 214 ms after the go cue (docs/behavior.md).
FIRST_TOKEN_S = 0.214


def _where(df: DF, **eq: Any) -> DF:
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    for col, val in eq.items():
        mask &= df[col].eq(val)
    return df.loc[mask]


def _component_meta(naming_df: DF, band: str, comp: int) -> dict[str, Any]:
    sub = _where(naming_df, band=band, component=comp)
    sym = style.BAND_SYMBOLS.get(band, band)
    label_tests = [
        (str(lbl), NAMING_TEST_SENTENCES[r.assigning_test].format(name=f"{sym} PC{comp}"))
        for r in _where(sub, gate_status="primary").itertuples(index=False)
        if pd.notna(lbl := getattr(r, "assigned_quoted_label", "")) and str(lbl)
    ]
    lbls = " / ".join(f'"{x}"' for x, _ in label_tests)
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
    )
    return meta


def _build_caption(
    lead: str,
    naming_df: DF,
    shown: Sequence[Pair],
    *,
    include_speed_def: bool = True,
    extra: str = "",
    sign_note: str = SIGN_NOTE,
) -> str:
    parts = [lead.strip()] + ([SPEED_DEF] if include_speed_def else [])
    any_vis = any_ins = False
    for band, comp in dict.fromkeys(shown):
        m = _component_meta(naming_df, band, comp)
        any_vis, any_ins = any_vis or m["visual_flag"], any_ins or m["insula_flag"]
        parts.extend(sentence for _, sentence in m["label_tests"])
        if m["visual_check_status"] == "disagree":
            reason = m["visual_check_note"] or "noted in naming_criteria.tsv"
            parts.append(
                f"Visual inspection disagreed with the naming test for {band} PC{comp} "
                f"({reason}); the naming test determined the reported label."
            )
    parts.append(sign_note)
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
    sign_note: str = SIGN_NOTE,
) -> PanelOut:
    cap = _build_caption(
        lead,
        naming_df,
        shown,
        include_speed_def=include_speed_def,
        extra=extra,
        sign_note=sign_note,
    )
    return style.save_panel(fig, out_dir, stem, caption=cap)


def _replicated_pairs(naming_df: DF) -> list[Pair]:
    sub = _where(naming_df, replicated=True).drop_duplicates(["band", "component"])
    order = {b: i for i, b in enumerate(const.BAND_NAMES)}
    return sorted(
        [(str(r.band), int(r.component)) for r in sub.itertuples(index=False)],
        key=lambda item: (order.get(item[0], 99), item[1]),
    )


def _resolve_cell_comp(
    rep_df: DF,
    band: str,
    base_comp: int,
) -> pd.Series | None:
    sub = _where(rep_df, band=band, component=base_comp)
    return None if sub.empty else sub.iloc[0]


def _condition_curves(
    ax: Axes, times: np.ndarray, curves: Sequence[tuple[np.ndarray, dict]]
) -> None:
    """Mean curves with within-participant 95% CI bands (Cousineau–Morey) across the curves.

    Each curve is a (participants × time) array with its line keywords (color, ls, label).
    """
    stack = np.stack([vals for vals, _ in curves], axis=1)
    half = np.array([within_subject_error(stack[:, :, t]) for t in range(stack.shape[2])]).T
    with np.errstate(all="ignore"):
        means = np.nanmean(stack, axis=0)
    for mean, hw, (_, kw) in zip(means, half, curves, strict=True):
        ax.plot(times, mean, **kw)
        ax.fill_between(times, mean - hw, mean + hw, color=kw["color"], alpha=0.14, lw=0)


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
    # One fixed row per contrast, in the order of ``colors``.
    for row_i, (contrast, col) in enumerate(colors.items()):
        y_bar = ymin + (0.04 + 0.035 * row_i) * span
        for row in sig.loc[sig["contrast"] == contrast].itertuples(index=False):
            ax.plot([row.t_start_s, row.t_end_s], [y_bar, y_bar], color=col, lw=1.8)


def _commit_to_press_s(steps: Steps) -> float:
    """Mean over participants of the motor baseline (estimated commitment to press), in s."""
    summary = load_table(require_file(steps.trial_summary(), purpose="Step 1 trial summary"))
    per_subject = [
        load_table(steps.trial_table(subject=sub, lock="decision"))["motor_baseline_ms"].mean()
        for sub in _where(summary, lock="decision")["subject"].astype(str)
    ]
    return float(np.mean(per_subject)) / 1000.0


def _render_component_grid(
    naming_df: DF,
    out_dir: Path,
    stem: str,
    lead: str,
    draw: Any,
    key: Sequence[Any],
    *,
    xticks: Sequence[float],
    press_s: float | None = None,
) -> PanelOut:
    """One small plot per replicated component, 5 per row, dotted line at time 0.

    press_s, when given, shades commitment to press (time 0 at estimated commitment).
    """
    pairs = _replicated_pairs(naming_df)
    n_cols = 5
    n_rows = max(-(-len(pairs) // n_cols), 1)
    with style.apply_paper_panel_style():
        fig, axes = plt.subplots(
            n_rows, n_cols, sharex=True, figsize=(style.WIDTH_DOUBLE_IN, 1.2 * n_rows + 0.6)
        )
        axes = np.atleast_2d(axes)
        for ax in axes.ravel()[len(pairs) :]:
            ax.set_axis_off()
        for ax, (band, comp) in zip(axes.ravel(), pairs):
            if press_s is not None:
                ax.axvspan(0.0, press_s, color=style.INK_MUTED, alpha=0.15, lw=0, zorder=0)
            ax.axvline(0.0, color=style.INK_MUTED, ls=":", lw=0.7)
            draw(ax, band, comp, _component_meta(naming_df, band, comp))
            ax.set_title(_component_meta(naming_df, band, comp)["title"], loc="left")
            ax.set_xticks(xticks)
            # Whole-number y ticks in steps of 1, 2, 5 or 10, three to five per panel.
            ax.yaxis.set_major_locator(
                MaxNLocator(nbins=5, steps=(1, 2, 5, 10), integer=True, min_n_ticks=3)
            )
        fig.supxlabel("Time (s)", fontsize=plt.rcParams["axes.labelsize"])
        fig.supylabel("Score (a.u.)", fontsize=plt.rcParams["axes.labelsize"])
        handles = list(key)
        if press_s is not None:
            handles.append(
                Patch(color=style.INK_MUTED, alpha=0.15, lw=0, label="Commitment to press")
            )
        fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False)
        return _finish(fig, out_dir, stem, lead, naming_df, pairs)


def _letter(fig: Any, ax: Axes, text: str, x: float | None = None) -> None:
    """7 pt bold lowercase panel letter, level with the axes top.

    x=None puts the letter at the (sub)figure's left edge; a number is a fraction of the axes
    width (negative: left of the axes).
    """
    x_transform = fig.transSubfigure if x is None else ax.transAxes
    transform = blended_transform_factory(x_transform, ax.transAxes)
    ann = fig.text(0.0 if x is None else x, 1.0, text, transform=transform)
    ann.set(fontsize=7, fontweight="bold", va="bottom", ha="left", in_layout=False)


def _row_colorbar(sub: Any, ax: Axes, im: Any, label: str) -> Any:
    """Colour bar 0.08 in wide, 0.06 in right of ax, as tall as ax (same size for b and c)."""
    fig = sub.figure
    # x in inches from the axes' right edge, y in axes fractions.
    x_inches = fig.dpi_scale_trans + ScaledTranslation(1, 0, ax.transAxes)
    cax = ax.inset_axes(
        (0.06, 0.0, 0.08, 1.0), transform=blended_transform_factory(x_inches, ax.transAxes)
    )
    return sub.colorbar(im, cax=cax, label=label)


def _draw_a1a(sub: Any, layout: Layout, steps_root: str | Path) -> np.ndarray:
    """A1a: 200-split-half replication per band (columns) for each 2 × 2 method (rows)."""
    cells, bands = const.FULL_STATE_SPACE_CELLS, const.BAND_NAMES
    gates = (const.SPLIT_HALF_MEDIAN_MIN, const.SPLIT_HALF_Q05_MIN)
    axes = sub.subplots(len(cells), len(bands), squeeze=False)
    sub.supylabel("Split-half |cos|", fontsize=plt.rcParams["axes.labelsize"])
    for row_i, cell in enumerate(cells):
        steps = layout.steps_layout(cell, base_steps_root=steps_root)
        cell_sum = load_table(steps.pca_summary())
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
                yticks=(0.0, 0.5, 1.0),
                xticks=range(1, len(b_df) + 1),
                xticklabels=[f"PC{int(c)}" for c in b_df["component"]],
                title=style.STATE_SPACE_CELL_LABELS[cell] if col_i == 0 else "",
            )
            ax.label_outer()
    return axes


def _a1c_matrix(
    layout: Layout, pairs: Sequence[Pair], cells: Sequence[str]
) -> tuple[list[str], np.ndarray]:
    """|cos| of each main-cell component (rows) with its match in every other cell (columns)."""
    cell_frames = {
        c: df
        for c in cells
        if c != const.DEFAULT_STATE_SPACE_CELL
        and (p := layout.table("components", "replication_summary.tsv", c)).is_file()
        and not (df := load_table(p)).empty
    }
    # The other 2 × 2 methods first, then the two checks (stable sort keeps the run order).
    others = sorted(cell_frames, key=lambda c: c not in const.FULL_STATE_SPACE_CELLS)
    mat = np.full((max(len(pairs), 1), max(len(others), 1)), np.nan, dtype=float)
    for c_i, cell in enumerate(others):
        for r_i, (band, comp) in enumerate(pairs):
            if (match := _resolve_cell_comp(cell_frames[cell], band, comp)) is not None:
                mat[r_i, c_i] = float(match["matched_abs_cos"])
    return others, mat


def _draw_a1c(
    sub: Any,
    ax: Axes,
    naming_df: DF,
    pairs: Sequence[Pair],
    others: Sequence[str],
    mat: np.ndarray,
) -> None:
    """A1c: agreement of the main analysis's components (rows) with each other analysis."""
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
    n_full = sum(c in const.FULL_STATE_SPACE_CELLS for c in others)
    if 0 < n_full < len(others):
        ax.axvline(n_full - 0.5, color=style.SURFACE, lw=3)
    ax.set(
        yticks=range(len(pairs)),
        yticklabels=[_component_meta(naming_df, b, c)["title"] for b, c in pairs],
        xticks=range(len(others)),
        title="Loading |cos| with the main analysis",
    )
    ax.set_xticklabels(
        [style.STATE_SPACE_CELL_LABELS[c] for c in others],
        rotation=30,
        ha="right",
        rotation_mode="anchor",
    )
    _row_colorbar(sub, ax, im, "|cos|")


def _draw_a1b(sub: Any, ax: Axes, layout: Layout, naming_df: DF, pairs: Sequence[Pair]) -> None:
    """A1b: weight per region of each Glasser section, relative to the cortex average."""
    anat_df = load_table(layout.table("components", "anatomical_loadings.tsv"))
    sections = list(const.GLASSER_SECTIONS)
    n_parcels = np.array([len(const.GLASSER_SECTIONS[sec]) for sec in sections], dtype=float)
    # Rows: components, in the same order as A1c; columns: sections.
    mat = np.zeros((max(len(pairs), 1), len(sections)), dtype=float)
    for r_i, (band, comp) in enumerate(pairs):
        sub_df = _where(anat_df, band=band, component=comp)
        shares = dict(zip(sub_df["region_group"], sub_df["weight_sq_share"], strict=False))
        mat[r_i] = [float(shares.get(sec, 0.0)) for sec in sections]
    mat /= n_parcels / n_parcels.sum()
    # Five section groups, in the order of const.GLASSER_SECTIONS: (name, number of sections).
    groups = (
        ("Visual", 5),
        ("Sensorimotor,\npremotor", 3),
        ("Opercular,\nauditory,\ninsular", 4),
        ("Temporal,\nparietal, post.\ncingulate", 6),
        ("Prefrontal", 4),
    )
    ends = np.cumsum([n for _, n in groups])
    # Doubling scale from the cortex average (1, white) up; values below 1 stay white.
    norm = LogNorm(vmin=1.0, vmax=max(float(mat.max()), 2.0))
    im = ax.imshow(mat, aspect="auto", cmap="Blues", norm=norm)
    for end in ends[:-1]:
        ax.axvline(end - 0.5, color=style.INK_SECONDARY, lw=0.6, ls=":")
    ax.set(xticks=range(len(sections)), title="Weight per region vs cortex average")
    ax.set_xticklabels(
        [style.GLASSER_SECTION_LABELS[sec] for sec in sections],
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    ax.tick_params(axis="y", labelleft=False)
    # Group names go below the section names: offset by the height of the tick labels.
    renderer = sub.figure.canvas.get_renderer()
    below_pt = ax.xaxis.get_tightbbox(renderer).height * 72 / sub.figure.dpi + 4
    for (name, n), end in zip(groups, ends, strict=True):
        ax.annotate(
            name,
            xy=(end - (n + 1) / 2, 0),
            xycoords=ax.get_xaxis_transform(),
            xytext=(0, -below_pt),
            textcoords="offset points",
            ha="center",
            va="top",
            color=style.INK_SECONDARY,
        )
    cbar = _row_colorbar(sub, ax, im, "× cortex average")
    ticks = [t for t in (1, 2, 4, 8, 16) if t <= norm.vmax]
    cbar.set_ticks(ticks, labels=[str(t) for t in ticks])
    cbar.minorticks_off()


def panel_a1_components(
    layout: Layout,
    steps_root: str | Path,
    naming_df: DF,
    out_dir: Path,
    cells: Sequence[str],
) -> PanelOut:
    """Supplementary figure: (a) replication, (b) agreement across analyses, (c) anatomy."""
    pairs = _replicated_pairs(naming_df)
    others, cos_mat = _a1c_matrix(layout, pairs, cells)
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(style.WIDTH_DOUBLE_IN, 7.6))
        fig.get_layout_engine().set(w_pad=0.08, h_pad=0.1)
        top, bottom = fig.subfigures(2, 1, height_ratios=(1.0, 0.9))
        axes_a = _draw_a1a(top, layout, steps_root)
        # b and c share their rows: one row per replicated component, in the same order.
        ax_b, ax_c = bottom.subplots(1, 2, sharey=True, width_ratios=(1.0, 3.0))
        _draw_a1c(bottom, ax_b, naming_df, pairs, others, cos_mat)
        _draw_a1b(bottom, ax_c, layout, naming_df, pairs)
        _letter(fig, axes_a[0, 0], "a")
        _letter(bottom, ax_b, "b")
        _letter(bottom, ax_c, "c", x=-0.04)
        return _finish(
            fig,
            out_dir,
            "panel_A1_components",
            (
                "Reliability and anatomy of the principal components (PCs) of the band-power "
                "PCA. DSS, denoising source separation; ICA, independent component analysis; "
                "sLORETA, standardized low-resolution electromagnetic tomography; LCMV, "
                "linearly constrained minimum variance beamformer; DSS × sLORETA is the main "
                "analysis. "
                "(a) Split-half replication of the four leading PCs in each band (columns) for "
                "each combination of cleaning and source method (rows); each row's PC1-PC4 "
                "are that method's own components. Grey dots: absolute cosine between the "
                "loadings of two random halves of 16 participants, one dot per split (200 "
                "splits). Large markers: median; filled = replicated (median >= "
                f"{const.SPLIT_HALF_MEDIAN_MIN:.2f} and 5th percentile >= "
                f"{const.SPLIT_HALF_Q05_MIN:.2f}, dashed lines), open = not replicated. PR: "
                "participation ratio, the effective number of dimensions of that band's PCA. "
                "(b) Rows: the replicated components of the main analysis. Each value is the "
                "absolute cosine between a component's loadings over the 360 regions and those "
                "of its matched component (Hungarian matching on absolute cosine) in the "
                "analysis of that column. Left of the white line: the other cleaning × "
                "source-method combinations; right of it: the main analysis with the task's "
                "evoked responses removed (Evoked removed) and with log10 power instead of dB "
                "(log10 power). Values below 0.5 take the lightest colour. "
                "(c) Rows: the same components as in b. For each of 22 Glasser cortical "
                "sections (columns; 1 to 15 regions per hemisphere, left and right hemispheres "
                "pooled): the mean squared loading of the section's regions divided by the "
                "mean squared loading over all 360 regions; 1 = an average cortical region, "
                "4 = four times that weight. Logarithmic colour scale (1, 2, 4, 8); values at "
                "or below 1 are white. Dotted lines separate five groups of sections, named "
                "below the section names. Section "
                "abbreviations: MT+, MT+ complex and neighbouring visual areas; somatomotor, "
                "somatosensory and motor; MCC, mid cingulate cortex; FOP, frontal opercular; "
                "TPOJ, temporo-parieto-occipital junction; ACC, anterior cingulate cortex; "
                "mPFC, medial prefrontal cortex; DLPFC, dorsolateral prefrontal cortex; assoc., "
                "association; post., posterior; sup., superior; inf., inferior."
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
    """Supplementary figure: top-10% loading maps of the replicated components, two columns."""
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
    # Left column one row longer than the right; the colour bar takes the right's free row.
    n_rows, n_views = len(pairs) // 2 + 1, len(surface.VIEWS)
    with style.apply_paper_panel_style():
        fig = plt.figure(figsize=(style.WIDTH_DOUBLE_IN, 0.55 * n_rows + 0.3))
        # One grid, so every brain has the same size; the middle column holds the right labels.
        grid = fig.subplots(
            n_rows, 2 * n_views + 1, width_ratios=(1,) * n_views + (0.6,) + (1,) * n_views
        )
        for ax in grid.ravel():
            ax.set_axis_off()
        columns = ((grid[:, :n_views], pairs[:n_rows]), (grid[:, n_views + 1 :], pairs[n_rows:]))
        for axes, chunk in columns:
            for ax, (hemi, medial) in zip(axes[0], surface.VIEWS, strict=True):
                side = "Left" if hemi == "lh" else "Right"
                ax.set_title(
                    f"{side} {'medial' if medial else 'lateral'}",
                    color=style.INK,
                    fontweight="bold",
                )
            for r_i, (band, comp) in enumerate(chunk):
                sub_df = _where(parcel_df, band=band, component=comp)
                w_map = dict(
                    zip(sub_df["source"].astype(str), sub_df["oriented_weight"], strict=False)
                )
                vals = np.array([float(w_map.get(s, np.nan)) for s in sources], dtype=float)
                surface.render_loading_views(axes[r_i], surfaces, vals, top_fraction=0.10)
                label = axes[r_i, 0].text(
                    -0.05,
                    0.5,
                    _component_meta(naming_df, band, comp)["title"],
                    ha="right",
                    va="center",
                    fontsize=plt.rcParams["ytick.labelsize"],
                    transform=axes[r_i, 0].transAxes,
                )
                # Right-column labels sit in the middle grid column, outside the layout.
                label.set_in_layout(axes is columns[0][0])
        # Colour bar across the two middle views of the right column's first free row.
        free = columns[1][0][len(columns[1][1]), 1]
        cax = free.inset_axes((0.0, 0.45, 2.0, 0.15))
        cax.set_in_layout(False)
        sm = plt.cm.ScalarMappable(norm=Normalize(-1.0, 1.0), cmap=surface.LOADING_CMAP)
        cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", label="Scaled loading")
        cbar.set_ticks((-1.0, 0.0, 1.0))
        return _finish(
            fig,
            out_dir,
            "panel_A1f_loading_brain_maps",
            (
                "Cortical maps of the replicated components of the main analysis "
                f"({style.STATE_SPACE_CELL_LABELS[cell]}), one row per component, on the "
                "inflated fsaverage surface seen from the lateral and medial sides of each "
                "hemisphere (light grey: gyri; dark grey: sulci). Coloured: the 10% of the 360 "
                "HCP-MMP1 regions with the largest absolute loading on that component; the colour "
                "is the loading divided by the largest absolute loading among them (blue "
                "negative, red positive). Descriptive maps, no statistical test."
            ),
            naming_df,
            pairs,
            include_speed_def=False,
        )


def panel_a2a_named_timecourses(
    layout: Layout, steps: Steps, naming_df: DF, out_dir: Path, press_s: float
) -> PanelOut:
    """Panel A2a: commitment-locked condition time courses with cluster bars."""
    clusters = load_table(layout.table("timecourses", "lock-decision_clusters.tsv"))
    bar_colors = {"fast_minus_slow": style.INK_MUTED, "right_minus_left": style.INK}
    conditions = [
        (key, const.CONDITION_BY_KEY[key], side)
        for key in const.TASK_CONDITION_KEYS
        for side in const.SIDE_LABELS
    ]

    def _draw(ax: Axes, band: str, comp: int, meta: Any) -> None:
        pca_path = require_file(steps.pca_band(band=band), purpose="Step 2 pca.h5")
        with h5py.File(pca_path, "r") as handle:
            grp = handle["projections/decision"]
            f_idx, times = index_by_name(handle["fit_groups"]), grp["times"][:]
            sc = meta["display_sign"] * grp["fit_scores"][:, :, :, comp - 1]
        curves = [
            (
                sc[:, f_idx[f"{key}-{side}"]],
                {"color": style.SPEED_COLORS[label], "ls": style.SIDE_LINESTYLES[side]},
            )
            for key, label, side in conditions
        ]
        _condition_curves(ax, times, curves)
        sub = _where(clusters, band=band, component=comp)
        if not sub.empty:
            _draw_cluster_bars(ax, sub.loc[sub["contrast"].isin(bar_colors)], bar_colors)

    key = [
        Line2D(
            [],
            [],
            color=style.SPEED_COLORS[label],
            ls=style.SIDE_LINESTYLES[side],
            label=f"{label} {side}",
        )
        for _, label, side in conditions
    ] + [
        Line2D(
            [],
            [],
            color=bar_colors["fast_minus_slow"],
            lw=3.5,
            solid_capstyle="butt",
            label="Fast − Slow",
        ),
        Line2D(
            [],
            [],
            color=bar_colors["right_minus_left"],
            lw=3.5,
            solid_capstyle="butt",
            label="Right − Left",
        ),
    ]
    return _render_component_grid(
        naming_df,
        out_dir,
        "panel_A2a_named_timecourses",
        (
            "Mean scores of the replicated components of the main analysis, time 0 at estimated "
            "commitment (button press minus the participant's simple reaction time; grey: "
            f"commitment to press, {1000 * press_s:.0f} ms on average across participants). Fast "
            "is red, Slow is purple; Right is solid, Left is dashed. Bands: within-participant "
            "95% confidence intervals (Cousineau–Morey) across the four conditions. Bars below "
            f"the curves: Fast − Slow (grey) and Right − Left (black). {CLUSTER_NOTE}"
        ),
        _draw,
        key,
        xticks=(-1.0, 0.0, 1.0, 2.0),
        press_s=press_s,
    )


def _matched_bin_lines(ax: Axes, bins_df: DF) -> np.ndarray:
    """Fast and Slow means per matched decision-time bin, within-participant 95% CI bars.

    Uses the participants with a value in every bin for both blocks; x is each bin's mean
    decision time. Returns their values, shape (participants, speed, bin).
    """
    scores = bins_df.pivot(index="subject", columns=["speed", "bin"], values="mean_score")
    scores = scores.dropna()
    stack = np.stack([scores[sp].to_numpy() for sp in const.TASK_CONDITIONS], axis=1)
    half = within_subject_error(stack.reshape(len(scores), -1)).reshape(stack.shape[1:])
    in_stack = bins_df["subject"].isin(scores.index)
    bin_dt = bins_df.loc[in_stack].groupby("bin")["mean_dt_s"].mean().to_numpy()
    for sp_i, (speed, offset) in enumerate(zip(const.TASK_CONDITIONS, (-0.012, 0.012))):
        ax.errorbar(
            bin_dt + offset,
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


def _test_text(row: Any, mean_col: str) -> str:
    """Mean, Student-t 95% CI, t, degrees of freedom, p (``p_holm``) and n of one test row."""
    n = int(row["n_subjects"])
    p_val = f"{row['p_holm']:.3f}" if row["p_holm"] >= 0.001 else f"{row['p_holm']:.1e}"
    return (
        f"{row[mean_col]:.2f} (95% CI {row['ci95_low']:.2f} to {row['ci95_high']:.2f}), "
        f"t({n - 1}) = {row['t']:.2f}, p = {p_val}, n = {n} participants"
    )


def _speed_key() -> list[tuple[dict[str, Any], str]]:
    return [({"color": style.SPEED_COLORS[sp], "lw": 1.2}, sp) for sp in const.TASK_CONDITIONS]


def panel_a2b_matched_dt_fast_slow(
    layout: Layout, naming_df: DF, out_dir: Path, press_s: float, *, cell: str
) -> list[Path]:
    """Panel A2b: the component named "urgency" before estimated commitment and the press.

    One figure per component named "urgency" in the cell; none when nothing is named.
    (a) Fast and Slow per matched decision-time bin over the 0.5 s before estimated
    commitment; (b) each participant's Fast - Slow and its test; (c) as (a) over the 0.5 s
    before the press; (d) each participant's slope on log decision time at commitment and at
    the press, their one-sample tests and the paired test.
    """
    test = _where(
        load_table(layout.table("timecourses", FAST_SLOW_TABLE, cell)),
        lock="decision",
        window="pre_500ms",
    )
    if test.empty:
        return []
    bins_df = _where(
        load_table(layout.table("timecourses", FAST_SLOW_BINS_TABLE, cell)), window="pre_500ms"
    )
    reg = _where(load_table(layout.table("timecourses", COMMIT_DT_TABLE, cell)), speed_scope="all")
    slopes_df = _where(
        load_table(layout.table("timecourses", COMMIT_DT_SLOPES_TABLE, cell)), speed_scope="all"
    )
    levels = ["commit_level", "press_level"]
    written: list[Path] = []
    for row in test.itertuples(index=False):
        band, comp = str(row.band), int(row.component)
        sub = _where(bins_df, band=band, component=comp)
        tests = _where(reg, band=band, component=comp).set_index("outcome")
        wide = _where(slopes_df, band=band, component=comp).pivot(
            index="subject", columns="outcome", values="beta_log_dt"
        )
        wide = wide.reindex(columns=levels).to_numpy(dtype=float)
        sym = style.BAND_SYMBOLS.get(band, band)
        with paper_style():
            fig = plt.figure(figsize=(NATURE_WIDTH_IN, 55 / 25.4))
            ax_a = fig.add_axes((0.065, 0.27, 0.24, 0.66))
            ax_b = fig.add_axes((0.36, 0.27, 0.05, 0.66))
            ax_c = fig.add_axes((0.475, 0.27, 0.24, 0.66))
            ax_d = fig.add_axes((0.80, 0.27, 0.18, 0.66))
            stack = _matched_bin_lines(ax_a, _where(sub, lock="decision"))
            _matched_bin_lines(ax_c, _where(sub, lock="enter"))
            y_lim = (
                min(ax_a.get_ylim()[0], ax_c.get_ylim()[0]),
                max(ax_a.get_ylim()[1], ax_c.get_ylim()[1]),
            )
            for ax in (ax_a, ax_c):
                ax.set(ylim=y_lim, ylabel=f"{sym} PC{comp} score (a.u.)")
            diffs = stack[:, 0].mean(axis=1) - stack[:, 1].mean(axis=1)
            x_jit = np.random.default_rng(0).uniform(-0.25, 0.25, diffs.size)
            ax_b.axhline(0.0, color="#cccccc", lw=0.6)
            ax_b.scatter(x_jit, diffs, s=5, color=GREY, alpha=0.7, lw=0)
            ci = [[row.mean_diff - row.ci95_low], [row.ci95_high - row.mean_diff]]
            ax_b.errorbar(
                [0.62],
                [row.mean_diff],
                yerr=ci,
                color="black",
                marker="o",
                ms=3.5,
                elinewidth=0.9,
                capsize=0,
            )
            ax_b.annotate(
                significance_marker(row.p_holm),
                (0.62, row.ci95_high),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
            )
            ax_b.set(xlim=(-0.4, 0.9), xticks=[], ylabel="Fast − Slow (a.u.)")
            ax_b.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax_b.spines["bottom"].set_visible(False)
            ax_d.axhline(0.0, color="#cccccc", lw=0.6)
            ax_d.plot([0.0, 1.0], wide.T, color=GREY, lw=0.4, alpha=0.6, marker="o", ms=2.2, mew=0)
            for x_m, level in zip((-0.3, 1.3), levels):
                t_row = tests.loc[level]
                mean = t_row["mean_beta_log_dt"]
                ax_d.errorbar(
                    [x_m],
                    [mean],
                    yerr=[[mean - t_row["ci95_low"]], [t_row["ci95_high"] - mean]],
                    color="black",
                    marker="o",
                    ms=3.5,
                    elinewidth=0.9,
                    capsize=0,
                )
                ax_d.annotate(
                    significance_marker(t_row["p_holm"]),
                    (x_m, t_row["ci95_high"]),
                    xytext=(0, 2),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                )
            y_lo, y_hi = ax_d.get_ylim()
            span = y_hi - y_lo
            top = max(np.nanmax(wide), tests.loc[levels, "ci95_high"].max()) + 0.12 * span
            ax_d.plot(
                [0.0, 0.0, 1.0, 1.0],
                [top - 0.03 * span, top, top, top - 0.03 * span],
                color="black",
                lw=0.6,
            )
            ax_d.text(
                0.5,
                top,
                significance_marker(tests.loc["commit_minus_press", "p_holm"]),
                ha="center",
                va="bottom",
            )
            ax_d.set(
                ylim=(y_lo, top + 0.15 * span),
                xlim=(-0.6, 1.6),
                xticks=[0.0, 1.0],
                xticklabels=["Commitment", "Press"],
                ylabel=SLOPE_LABEL,
            )
            ax_d.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            for ax, name in zip((ax_a, ax_b, ax_c, ax_d), "abcd"):
                letter(ax, name)
            legend_row(fig, [("Speed", _speed_key())], y=0.04, x=0.065)
            harmonize_text(fig)
        n_fs, n_out = int(row.n_subjects), int(row.n_subjects_excluded)
        fs_txt = _test_text(row._asdict(), "mean_diff")
        commit_txt, press_txt, diff_txt = (
            _test_text(tests.loc[out], "mean_beta_log_dt")
            for out in ("commit_level", "press_level", "commit_minus_press")
        )
        holm = (
            f'; p values are Holm-adjusted across the {len(test)} components named "urgency"'
            if len(test) > 1
            else ""
        )
        left_out = (
            f" {n_out} participants without both blocks in every bin are left out." if n_out else ""
        )
        lead = (
            f'{sym} PC{comp} "urgency" ({style.STATE_SPACE_CELL_LABELS[cell]}). Windows: the '
            "0.5 s before estimated commitment and the 0.5 s before the button press. Estimated "
            "commitment is the press minus the participant's simple reaction time "
            f"({1000 * press_s:.0f} ms on average across participants), so a window placed a "
            "fixed time before the press samples a steeper part of the rise on short decisions. "
            "Bins: within each participant, trials whose decision time (go cue to estimated "
            "commitment) lies in the range shared by Fast and Slow blocks are split into five "
            "equal-count bins. (a) Mean score over the 0.5 s before estimated commitment in Fast "
            "(red) and Slow (purple) blocks, per bin, at the bin's mean decision time (Fast and "
            "Slow points offset by 12 ms). Error bars: within-participant 95% confidence "
            "intervals (Cousineau–Morey) across the ten bin × block means; they show the spread "
            "of the means and are not a test per bin. (b) Each participant's Fast − Slow score "
            "averaged over the five bins (grey, random horizontal spread) and the mean across "
            "participants with its Student-t 95% confidence interval (black): "
            f"{fs_txt}; {int(row.n_positive)} of {n_fs} have "
            f"Fast > Slow.{left_out} (c) As (a), over the 0.5 s before the press, with bins "
            "formed in the same way; same y range as (a). (d) Each participant's slope of the "
            "single-trial score on the logarithm of decision time (s), with block and trial "
            "class as covariates, at estimated commitment and at the press (grey dots, a line "
            "joins each participant's two slopes), and the mean across participants with its "
            f"Student-t 95% confidence interval (black). Slope at estimated commitment: "
            f"{commit_txt}; slope at the press: {press_txt}; commitment slope minus press slope "
            f"(paired t-test, bracket): {diff_txt}. Asterisks: * p < 0.05, ** p < 0.01, "
            "*** p < 0.001; n.s. "
            'p ≥ 0.05. These tests were run only on the component named "urgency" (two-sided '
            f"t-tests, α = 0.05){holm}."
        )
        stem = "panel_A2b_matched_dt_fast_slow"
        if len(test) > 1:
            stem = f"{stem}_{band}_pc{comp}"
        written.extend(
            _finish(
                fig,
                out_dir,
                stem,
                lead,
                naming_df,
                [(band, comp)],
                sign_note=URGENCY_SIGN_NOTE,
            )
        )
    return written


def panel_a2h_quintile_timecourses(
    layout: Layout, steps: Steps, naming_df: DF, out_dir: Path, lock: str
) -> PanelOut:
    """Panel A2h: mean scores per fifth of decision time, on the go cue or the press."""
    clusters = load_table(layout.table("timecourses", f"lock-{lock}_clusters.tsv"))
    bar_colors = {"q5_minus_q1_pooled": style.INK}
    stem, window, xticks, zero = {
        "go": (
            "panel_A2h_quintiles_go",
            const.WINDOWS["go"],
            (-0.5, 0.0, 0.5, 1.0),
            "time 0 at the go cue (thin vertical line: first token, "
            f"{1000 * FIRST_TOKEN_S:.0f} ms after the go cue)",
        ),
        "enter": (
            "panel_A2h_quintiles_press",
            (const.WINDOWS["enter"][0], 0.5),
            (-1.0, -0.5, 0.0, 0.5),
            "time 0 at the button press. Clusters were tested up to "
            f"{const.WINDOWS['enter'][1]:.1f} s after the press; the plot ends at 0.5 s",
        ),
    }[lock]
    fifths = range(1, const.QUINTILE_COUNT + 1)
    colors = matplotlib.colormaps["Blues"](np.linspace(0.35, 1.0, const.QUINTILE_COUNT))
    # Decision time per fifth is the same in every band file.
    pca_path = require_file(steps.pca_band(band=const.BAND_NAMES[0]), purpose="Step 2 pca.h5")
    with h5py.File(pca_path, "r") as handle:
        grp = handle[f"projections/{lock}"]
        q_idx, dt_ms = index_by_name(grp["quintile_names"]), grp["quintile_dt_ms"][:]
    dt_s = [
        np.nanmean(0.5 * (dt_ms[:, q_idx[f"fast-q{k}"]] + dt_ms[:, q_idx[f"slow-q{k}"]])) / 1000
        for k in fifths
    ]

    def _draw(ax: Axes, band: str, comp: int, meta: Any) -> None:
        pca_path = require_file(steps.pca_band(band=band), purpose="Step 2 pca.h5")
        with h5py.File(pca_path, "r") as handle:
            grp = handle[f"projections/{lock}"]
            q_idx, times = index_by_name(grp["quintile_names"]), grp["times"][:]
            sc = meta["display_sign"] * grp["quintile_scores"][:, :, :, comp - 1]
        keep = window_mask(times, window, tol=const.WINDOW_TOL_S)
        for k, color in zip(fifths, colors, strict=True):
            pooled = 0.5 * (sc[:, q_idx[f"fast-q{k}"], keep] + sc[:, q_idx[f"slow-q{k}"], keep])
            ax.plot(times[keep], np.nanmean(pooled, axis=0), color=color)
        if lock == "go":
            ax.axvline(FIRST_TOKEN_S, color=style.INK_MUTED, lw=0.5)
        _draw_cluster_bars(ax, _where(clusters, band=band, component=comp), bar_colors)
        ax.set_xlim(window)

    key = [
        Line2D([], [], color=color, label=f"Fifth {k}: {dt:.2f} s")
        for k, color, dt in zip(fifths, colors, dt_s, strict=True)
    ] + [
        Line2D(
            [],
            [],
            color=bar_colors["q5_minus_q1_pooled"],
            lw=3.5,
            solid_capstyle="butt",
            label="Slowest − fastest fifth",
        )
    ]
    return _render_component_grid(
        naming_df,
        out_dir,
        stem,
        (
            f"Mean scores of the replicated components of the main analysis, {zero}. Trials "
            "are split into fifths of decision time (go cue to button press) within each block "
            "(Fast, Slow) and the two blocks averaged. Curves run from the fastest fifth (light) "
            "to the slowest fifth (dark); the key gives each fifth's mean decision time across "
            "participants. Bars below the curves: slowest minus fastest fifth. "
            f"{CLUSTER_NOTE}"
        ),
        _draw,
        key,
        xticks=xticks,
    )


def panel_a2e_commitment_checks(
    layout: Layout, naming_df: DF, out_dir: Path, cells: Sequence[str]
) -> list[Path]:
    """Panel A2e: rise to estimated commitment, and the slopes in other analyses.

    One figure per component named "urgency" in the main cell; none when nothing is named.
    (a) rise from before the go cue to estimated commitment per matched decision-time bin,
    Fast and Slow; (b) slopes on log decision time at commitment, at the press and their
    difference: main cell, main cell with commitment 0.1 s later, and each other cell's
    components named "urgency", for the tables present; the caption names the rows drawn.
    """
    base = const.DEFAULT_STATE_SPACE_CELL
    named = _where(
        load_table(layout.table("timecourses", COMMIT_DT_TABLE, base)),
        outcome="commit_level",
        speed_scope="all",
    )
    if named.empty:
        return []
    rise = _where(
        load_table(layout.table("timecourses", FAST_SLOW_BINS_TABLE, base)), window=RISE_WINDOW
    )
    sources = [
        (base, 0.0),
        (base, const.COMMITMENT_SHIFT_S),
        *((c, 0.0) for c in cells if c in const.FAST_SLOW_CELLS and c != base),
    ]
    tables = {
        (c, sh): _where(load_table(path), speed_scope="all")
        for c, sh in sources
        if (path := layout.table("timecourses", COMMIT_DT_TABLE, c, shift_s=sh)).is_file()
    }
    measures = (
        ("commit_level", "Commitment", style.INK),
        ("press_level", "Press", GREY),
        ("commit_minus_press", "Commitment − press", style.SURFACE),
    )
    written: list[Path] = []
    for row in named.itertuples(index=False):
        band, comp = str(row.band), int(row.component)
        sym = style.BAND_SYMBOLS.get(band, band)
        groups: list[tuple[str, DF]] = []
        for (c, sh), df_c in tables.items():
            pairs = df_c[["band", "component"]].drop_duplicates().itertuples(index=False)
            for b_c, k_c in [(band, comp)] if c == base else pairs:
                rows_c = _where(df_c, band=b_c, component=k_c).set_index("outcome")
                tag = f"{style.STATE_SPACE_CELL_LABELS[c]} {style.BAND_SYMBOLS.get(b_c, b_c)}"
                tag = f"{tag} PC{k_c}" + ("\ncommitment 0.1 s later" if sh else "")
                groups.append((tag, rows_c))
        drawn = [key for key, df_c in tables.items() if key[0] != base and not df_c.empty]
        rows_txt = "Rows: this analysis"
        if (base, const.COMMITMENT_SHIFT_S) in tables:
            rows_txt += (
                "; the same with estimated commitment placed 0.1 s later (the commitment window "
                "ends 0.1 s closer to the press; the press window is unchanged)"
            )
        if drawn:
            names = ", ".join(style.STATE_SPACE_CELL_LABELS[c] for c, _ in drawn)
            rows_txt += f'; and the components named "urgency" in {names}'
        with paper_style():
            fig = plt.figure(figsize=(NATURE_WIDTH_IN, 70 / 25.4))
            ax_a = fig.add_axes((0.07, 0.25, 0.30, 0.68))
            ax_b = fig.add_axes((0.66, 0.25, 0.32, 0.68))
            _matched_bin_lines(ax_a, _where(rise, band=band, component=comp))
            ax_a.set(ylabel=f"Rise in {sym} PC{comp} score (a.u.)")
            ax_b.axvline(0.0, color=style.INK_MUTED, ls="--", lw=0.6)
            for g_i, (_, rows_c) in enumerate(groups):
                for m_i, (out_name, _, face) in enumerate(measures):
                    y_m, r_m = g_i + 0.22 * (m_i - 1), rows_c.loc[out_name]
                    ax_b.plot([r_m["ci95_low"], r_m["ci95_high"]], [y_m, y_m], color=style.INK)
                    ax_b.plot(
                        [r_m["mean_beta_log_dt"]],
                        [y_m],
                        marker="o",
                        ms=3.5,
                        mfc=face,
                        mec=style.INK,
                        lw=0,
                    )
            ax_b.set(
                yticks=np.arange(len(groups)),
                yticklabels=[tag for tag, _ in groups],
                ylim=(len(groups) - 0.5, -0.5),
                xlabel="Slope on log decision time (a.u.)",
            )
            letter(ax_a, "a")
            letter(ax_b, "b", top_ax=ax_a)
            slope_key = [
                ({"color": face, "mec": style.INK, "marker": "o", "ms": 3.5, "lw": 0}, label)
                for _, label, face in measures
            ]
            legend_row(fig, [("Speed", _speed_key()), ("Slope", slope_key)], y=0.04, x=0.07)
            harmonize_text(fig)
        lead = (
            f'{sym} PC{comp} "urgency" ({style.STATE_SPACE_CELL_LABELS[base]}). (a) Rise to '
            "estimated commitment (button press minus the participant's simple reaction time): "
            "each trial's mean score over the 0.5 s before estimated commitment minus its mean "
            "from 0.5 to 0.2 s before the go cue, in Fast (red) and Slow (purple) blocks, per "
            "bin, at the bin's mean decision time (Fast and Slow points offset by 12 ms). Bins: "
            "within each participant, trials whose decision time (go cue to estimated "
            "commitment) lies in the range shared by Fast and Slow blocks are split into five "
            "equal-count bins. Error bars: within-participant 95% confidence intervals "
            "(Cousineau–Morey) across the ten bin × block means; they are not a test per bin. "
            "(b) Mean across participants of each participant's slope of the single-trial score "
            "on the logarithm of decision time (s), with block and trial class as covariates, "
            "over the 0.5 s before estimated commitment (black), over the 0.5 s before the "
            "press (grey) and the paired difference, commitment slope minus press slope "
            f"(white), with Student-t 95% confidence intervals. {rows_txt}. Dashed line: slope "
            "of zero."
        )
        stem = "panel_A2e_commitment_checks"
        if len(named) > 1:
            stem = f"{stem}_{band}_pc{comp}"
        written.extend(
            _finish(
                fig,
                out_dir,
                stem,
                lead,
                naming_df,
                [(band, comp)],
                sign_note=URGENCY_SIGN_NOTE,
            )
        )
    return written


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
        raise ValueError("Panel output root is inside the state-space inputs")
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
    steps = layout.steps_layout(base, base_steps_root=steps_root)
    press_s = _commit_to_press_s(steps)
    for cell in pool:
        c_nam = load_table(layout.table("components", "naming_criteria.tsv", cell))
        c_out = layout.figures_dir(cell)
        cell_res: list[PanelOut | None] = []
        if cell == base:
            cell_res.extend(
                (
                    panel_a1_components(layout, steps_root, c_nam, c_out, pool),
                    panel_a2a_named_timecourses(layout, steps, c_nam, c_out, press_s),
                    *(
                        panel_a2h_quintile_timecourses(layout, steps, c_nam, c_out, lock)
                        for lock in const.QUINTILE_LOCKS
                    ),
                    panel_a2e_commitment_checks(layout, c_nam, c_out, pool),
                    panel_a3_projected_variance_by_lock(layout, c_nam, c_out, pool),
                )
            )
        if cell in const.FAST_SLOW_CELLS:
            cell_res.append(
                panel_a2b_matched_dt_fast_slow(layout, c_nam, c_out, press_s, cell=cell)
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
    p = argparse.ArgumentParser(description="Render standalone A1-A3 state-space panels.")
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
