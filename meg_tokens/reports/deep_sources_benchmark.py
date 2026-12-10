"""Publication figures for the deep-source simulation benchmark."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from meg_tokens.core.constants import (
    BANDS,
    DEEP_BENCHMARK_MOMENT_NAM,
    DEEP_LENIENT_RULE,
    DEEP_SIM_MOMENTS_NAM,
    DEEP_STRICT_RULE,
    DEEP_STRUCTURE_GROUPS,
    DEEP_TARGET_STRUCTURES,
    DEEP_THRESHOLD_ATOL,
    FIGURE_FORMATS,
    GAMMA_MAP_ALPHAS,
    MOMENT_MATCH_ATOL,
    NEAREST_CORTEX_TARGETS,
    OMITTED_CONTROL_STRUCTURES,
    SOURCE_METHODS,
    STREAMS,
    VOLUME_LABELS,
)
from meg_tokens.reports import style

_VOLUME_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(VOLUME_LABELS)}
_METHOD_COLORS: dict[str, str] = {"sloreta": "#1f77b4", "lcmv": "#2ca02c"}
_GROUP_STYLES: tuple[tuple[str, str, float, float, int], ...] = (
    ("#1f77b4", "-o", 1.8, 5.5, 3),
    ("#ff7f0e", "-o", 2.4, 7.0, 3),
    ("#2ca02c", ":^", 1.8, 5.5, 4),
)
_OMITTED_SERIES_COLORS: tuple[tuple[str, str], ...] = (
    ("#1f77b4", "#6baed6"),
    ("#ff7f0e", "#fdae6b"),
)


@contextmanager
def _benchmark_style() -> Iterator[None]:
    """Apply publication rcParams while preserving manual subplot spacing."""
    with style.apply_publication_style(), plt.rc_context({"figure.constrained_layout.use": False}):
        yield


def _marker_handle(marker: str, label: str, **kwargs: Any) -> Line2D:
    return Line2D([0], [0], marker=marker, linestyle="None", label=label, **kwargs)


def _style_structure_barh_ax(
    ax: Axes,
    *,
    xlabel: str,
    title: str,
    y_fontsize: float = 8.0,
    title_fontsize: float | None = None,
    title_pad: float | None = None,
) -> None:
    ax.set_yticks(np.arange(len(DEEP_TARGET_STRUCTURES)))
    ax.set_yticklabels(DEEP_TARGET_STRUCTURES, fontsize=y_fontsize)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    kw = {k: v for k, v in (("fontsize", title_fontsize), ("pad", title_pad)) if v is not None}
    ax.set_title(title, **kw)
    ax.grid(axis="x", alpha=0.3)


def _auc_ylim(values: Sequence[float]) -> tuple[float, float]:
    finite = [float(val) for val in values if np.isfinite(val)]
    if not finite:
        return (0.0, 1.02)
    low = max(0.0, min(0.45, float(np.floor((min(finite) - 0.02) / 0.05) * 0.05)))
    return (low, 1.02)


def _plot_localisation_panel(
    ax: Axes,
    benchmark_rows: Mapping[tuple[str, str, str, str], Mapping[str, Any]],
    band: str,
    metric_key: str,
    *,
    strict_val: float,
    strict_label: str,
    lenient_val: float,
    lenient_label: str,
    xlabel: str,
    title: str,
    xlim: tuple[float, float] | None = None,
) -> None:
    y_pos = np.arange(len(DEEP_TARGET_STRUCTURES))
    ax.axvline(strict_val, color="crimson", linestyle="--", label=strict_label)
    ax.axvline(lenient_val, color="darkorange", linestyle=":", label=lenient_label)
    for offset, method in zip((-0.18, 0.18), SOURCE_METHODS):
        color = _METHOD_COLORS[method]
        dss_vals = [
            float(benchmark_rows[(s, method, "dss", band)][metric_key])
            for s in DEEP_TARGET_STRUCTURES
        ]
        ica_vals = [
            float(benchmark_rows[(s, method, "ica", band)][metric_key])
            for s in DEEP_TARGET_STRUCTURES
        ]
        ax.barh(
            y_pos + offset, dss_vals, height=0.34, color=color, alpha=0.78,
            label=f"{method.upper()} DSS",
        )
        ax.plot(
            ica_vals, y_pos + offset, marker="o", markersize=4.5, markerfacecolor=style.SURFACE,
            markeredgecolor=color, markeredgewidth=1.4, linestyle="None",
            label=f"{method.upper()} ICA",
        )
    _style_structure_barh_ax(ax, xlabel=xlabel, title=title, title_pad=38)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False, fontsize=7.2,
    )


def plot_cortex_only_null(
    benchmark_records: Sequence[Mapping[str, Any]],
    table1_rows: Sequence[Mapping[str, Any]],
) -> Figure:
    """Plot cortex-only null leakage gain across bands, methods, and streams."""
    min_valid = int(DEEP_STRICT_RULE["c2_min_valid_gain"])
    n_bands = len(BANDS)
    t1_map = {(r["structure"], r["method"], r["stream"], r["band"]): r for r in table1_rows}
    ne_kw: dict[str, Any] = {"markerfacecolor": "none", "markeredgewidth": 1.3, "markersize": 5.5}

    with _benchmark_style():
        fig, axes = plt.subplots(
            n_bands, len(SOURCE_METHODS),
            figsize=(16.5, max(11, 4.8 * n_bands)), sharey=True, squeeze=False,
        )
        for r_idx, band in enumerate(BANDS):
            for c_idx, method in enumerate(SOURCE_METHODS):
                ax = axes[r_idx, c_idx]
                ax.axvline(
                    float(DEEP_STRICT_RULE["c2_leakage_gain_med"]), color="crimson",
                    linestyle="--", linewidth=1.3,
                    label=f"Strict C2 ({DEEP_STRICT_RULE['c2_leakage_gain_med']:.2f})",
                )
                ax.axvline(
                    float(DEEP_LENIENT_RULE["c2_leakage_gain_med"]), color="darkorange",
                    linestyle=":", linewidth=1.3,
                    label=f"Lenient C2 ({DEEP_LENIENT_RULE['c2_leakage_gain_med']:.2f})",
                )
                panel_has_not_evaluable = False
                stream_labeled: set[str] = set()
                for s_offset, stream in zip((-0.16, 0.16), STREAMS):
                    color = style.STREAM_COLORS[stream]
                    sub_recs = [
                        rec for rec in benchmark_records
                        if rec["stream"] == stream and rec["band"] == band
                    ]
                    for y_idx, struct_name in enumerate(DEEP_TARGET_STRUCTURES):
                        v_idx = _VOLUME_INDEX[struct_name]
                        gains = [
                            float(rec["null"][method]["leakage_gain"][v_idx])
                            for rec in sub_recs
                            if np.isfinite(rec["null"][method]["leakage_gain"][v_idx])
                        ]
                        n_valid = int(t1_map[(struct_name, method, stream, band)]["n_valid_gain"])
                        if gains:
                            lbl = (
                                style.STREAM_LABELS[stream]
                                if stream not in stream_labeled
                                else None
                            )
                            ax.scatter(
                                gains, np.full(len(gains), y_idx + s_offset),
                                s=14, alpha=0.55, color=color, label=lbl,
                            )
                            stream_labeled.add(stream)
                            if n_valid >= min_valid:
                                med_kw: dict[str, Any] = {
                                    "marker": "D", "markersize": 4.5, "color": style.INK,
                                }
                            else:
                                med_kw = {"marker": "o", "markeredgecolor": color, **ne_kw}
                            ax.plot(
                                [float(np.median(gains))], [y_idx + s_offset],
                                linestyle="None", **med_kw,
                            )
                        if n_valid < min_valid or not gains:
                            panel_has_not_evaluable = True
                _style_structure_barh_ax(
                    ax,
                    xlabel="Leakage gain $g_S$",
                    title=f"{band.capitalize()} — {method.upper()}",
                )
                for y_idx, struct_name in enumerate(DEEP_TARGET_STRUCTURES):
                    row_dss = t1_map[(struct_name, method, "dss", band)]
                    row_ica = t1_map[(struct_name, method, "ica", band)]
                    n_dss = int(row_dss["n_valid_gain"])
                    n_ica = int(row_ica["n_valid_gain"])
                    if n_dss < min_valid or n_ica < min_valid:
                        ann = f"not evaluable (n < {min_valid}: dss={n_dss}, ica={n_ica})"
                        ann_color = style.INK_SECONDARY
                    else:
                        ann = (
                            f"DSS {row_dss['null_db_med']:+.2f} dB "
                            f"(fb={row_dss['n_fallback_abs_denom']})"
                        )
                        ann_color = style.INK
                    ax.text(
                        1.02, y_idx, ann, transform=ax.get_yaxis_transform(),
                        va="center", fontsize=6.3, color=ann_color,
                    )
                if r_idx == 0 and c_idx == 0:
                    handles, _ = ax.get_legend_handles_labels()
                    handles.extend([
                        _marker_handle(
                            "D", f"Median (n >= {min_valid})", color=style.INK, markersize=4.5,
                        ),
                        _marker_handle(
                            "o", f"not evaluable (n < {min_valid})",
                            markeredgecolor=style.INK, **ne_kw,
                        ),
                    ])
                    ax.legend(handles=handles, loc="lower right", fontsize=7.5)
                elif panel_has_not_evaluable:
                    handles_ne = [
                        _marker_handle(
                            "o",
                            f"{style.STREAM_LABELS[stream]}: not evaluable (n < {min_valid})",
                            markeredgecolor=style.STREAM_COLORS[stream],
                            **ne_kw,
                        )
                        for stream in STREAMS
                    ]
                    ax.legend(handles=handles_ne, loc="lower right", fontsize=7.2, framealpha=0.9)
        fig.suptitle(
            "Cortex-Only Null Leakage Gain "
            "(DSS & ICA; right margin shows DSS median null shift and abs-denom fallbacks)",
            fontsize=12.5,
        )
        fig.subplots_adjust(left=0.16, right=0.79, top=0.92, bottom=0.05, wspace=0.56, hspace=0.26)
    return fig


def plot_detection_curves(table2_rows: Sequence[Mapping[str, Any]]) -> Figure:
    """Plot detection ROC-AUC sensitivity curves across dipole moments and bands."""
    groups = list(DEEP_STRUCTURE_GROUPS.items())
    moments = list(DEEP_SIM_MOMENTS_NAM)
    n_bands = len(BANDS)
    centroid_df = pd.DataFrame([row for row in table2_rows if row["locus"] == "centroid"])
    series_spec = (
        ("cohort_auc_db", "-o", None, "cohort AUC"),
        ("single_win_auc_db_med", "--s", 0.75, "SW dB med"),
        ("single_win_auc_db_q25", ":^", 0.6, "SW dB Q25"),
    )
    series_keys = [key for key, *_ in series_spec]
    all_vals: list[float] = []

    with _benchmark_style():
        fig, axes = plt.subplots(
            len(groups), n_bands,
            figsize=(max(13, 4.2 * n_bands), 11), sharex=True, sharey=True, squeeze=False,
        )
        for g_idx, (group_title, group_structs) in enumerate(groups):
            for b_idx, band in enumerate(BANDS):
                ax = axes[g_idx, b_idx]
                ax.axvline(DEEP_BENCHMARK_MOMENT_NAM, color="gray", linestyle=":", linewidth=1.2)
                for rule_key, col, ls, lw in (
                    ("c1_cohort_auc", "crimson", "--", 1.0),
                    ("c1_sw_auc_med", "darkorange", "--", 0.9),
                    ("c1_sw_auc_q25", "goldenrod", ":", 0.9),
                ):
                    ax.axhline(
                        float(DEEP_STRICT_RULE[rule_key]), color=col, linestyle=ls, linewidth=lw
                    )
                group_df = centroid_df[
                    centroid_df["structure"].isin(group_structs) & (centroid_df["band"] == band)
                ]
                for method in SOURCE_METHODS:
                    color = _METHOD_COLORS[method]
                    m_med = (
                        group_df[group_df["method"] == method]
                        .groupby("moment_nam")[series_keys]
                        .median()
                    )
                    for key, fmt, alpha_val, lbl in series_spec:
                        vals = [float(m_med[key].get(mom, float("nan"))) for mom in moments]
                        all_vals.extend(vals)
                        kw: dict[str, Any] = {"alpha": alpha_val} if alpha_val is not None else {}
                        ax.plot(
                            moments, vals, fmt, color=color,
                            label=f"{method.upper()} {lbl}", **kw,
                        )
                if g_idx == 0:
                    r_med = group_df.groupby("moment_nam")["inj_sensor_power_ratio_med"].median()
                    ratio_labels = [f"{float(r_med.get(mom, float('nan'))):.2g}" for mom in moments]
                    ax_top = ax.twiny()
                    ax_top.set_xlim(ax.get_xlim())
                    ax_top.set_xticks(moments)
                    ax_top.set_xticklabels(ratio_labels, fontsize=7.5)
                    ax_top.set_xlabel(
                        r"Median sensor power ratio $\rho_{\mathrm{sensor}}$", fontsize=8,
                    )
                ax.set_xticks(moments)
                ax.set_title(f"{group_title} — {band.capitalize()}", fontsize=9.5)
                ax.grid(alpha=0.3)
                if b_idx == 0:
                    ax.set_ylabel("ROC-AUC")
                if g_idx == len(groups) - 1:
                    ax.set_xlabel("Injected dipole moment (nAm)")
                if g_idx == 0 and b_idx == n_bands - 1:
                    ax.legend(
                        loc="lower right", fontsize=6.8,
                        title="Group med (DSS & ICA)", title_fontsize=7.0,
                    )
        axes[0, 0].set_ylim(*_auc_ylim(all_vals))
        fig.suptitle(
            f"Detection Sensitivity Across {int(moments[0])}–{int(moments[-1])} nAm\n"
            "Curves show group medians pooled over DSS & ICA; "
            "reference lines show per-structure, per-stream strict C1 thresholds "
            f"({DEEP_STRICT_RULE['c1_cohort_auc']:.2f}, "
            f"{DEEP_STRICT_RULE['c1_sw_auc_med']:.2f}, "
            f"{DEEP_STRICT_RULE['c1_sw_auc_q25']:.2f})",
            fontsize=12,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return fig


def plot_localisation_and_spillover(
    band: str,
    table2_rows: Sequence[Mapping[str, Any]],
    spillover_med: Mapping[tuple[str, str, str, float], np.ndarray],
    *,
    n_subjects: int | None = None,
) -> Figure:
    """Plot localisation error, peak-in-target counts, and spillover heatmaps for one band."""
    benchmark_rows = {
        (r["structure"], r["method"], r["stream"], r["band"]): r
        for r in table2_rows
        if r["locus"] == "centroid"
        and r["band"] == band
        and abs(float(r["moment_nam"]) - DEEP_BENCHMARK_MOMENT_NAM) < MOMENT_MATCH_ATOL
    }
    n_all = (
        int(n_subjects)
        if n_subjects is not None
        else max(int(row["n_subjects"]) for row in benchmark_rows.values())
    )
    order_idx = [_VOLUME_INDEX[struct] for struct in DEEP_TARGET_STRUCTURES]
    c4_thresh = float(DEEP_STRICT_RULE["c4_max_incoming_fpr"]) + DEEP_THRESHOLD_ATOL
    band_title = band.capitalize()

    with _benchmark_style():
        fig, axes = plt.subplots(2, 3, figsize=(22, 12.5))
        _plot_localisation_panel(
            axes[0, 0], benchmark_rows, band, "dle_excess_mm_med",
            strict_val=float(DEEP_STRICT_RULE["c3_dle_mm_med"]),
            strict_label=f"Strict C3 ({DEEP_STRICT_RULE['c3_dle_mm_med']:g} mm)",
            lenient_val=float(DEEP_LENIENT_RULE["c3_dle_mm_med"]),
            lenient_label=f"Lenient C3 ({DEEP_LENIENT_RULE['c3_dle_mm_med']:g} mm)",
            xlabel="Median excess-power DLE (mm)",
            title=f"{DEEP_BENCHMARK_MOMENT_NAM:g} nAm {band_title} (DSS & ICA): Excess-Power DLE",
        )
        _plot_localisation_panel(
            axes[1, 0], benchmark_rows, band, "peak_in_target_n",
            strict_val=float(DEEP_STRICT_RULE["c3_min_peak_in_target_n"]),
            strict_label=f"Strict C3 ({int(DEEP_STRICT_RULE['c3_min_peak_in_target_n'])}/{n_all})",
            lenient_val=float(DEEP_LENIENT_RULE["c3_min_peak_in_target_n"]),
            lenient_label=(
                f"Lenient C3 ({int(DEEP_LENIENT_RULE['c3_min_peak_in_target_n'])}/{n_all})"
            ),
            xlabel="Peak-in-target count (participants)",
            title=f"{DEEP_BENCHMARK_MOMENT_NAM:g} nAm {band_title} (DSS & ICA): Peak Inside Target",
            xlim=(-0.8, 33.0),
        )
        for r_idx, method in enumerate(SOURCE_METHODS):
            for c_off, stream in enumerate(STREAMS):
                ax_hm = axes[r_idx, 1 + c_off]
                sp_key = (method, stream, band, DEEP_BENCHMARK_MOMENT_NAM)
                mat_ord = spillover_med[sp_key][np.ix_(order_idx, order_idx)]
                im = ax_hm.imshow(mat_ord, vmin=0.0, vmax=1.0, cmap="magma_r", aspect="auto")
                ys, xs = np.nonzero((mat_ord > c4_thresh) & ~np.eye(mat_ord.shape[0], dtype=bool))
                if xs.size:
                    ax_hm.plot(xs, ys, marker="x", markersize=4, color="cyan", linestyle="None")
                ax_hm.set_xticks(range(len(DEEP_TARGET_STRUCTURES)))
                ax_hm.set_xticklabels(DEEP_TARGET_STRUCTURES, rotation=90, fontsize=6.2)
                ax_hm.set_yticks(range(len(DEEP_TARGET_STRUCTURES)))
                ax_hm.set_yticklabels(DEEP_TARGET_STRUCTURES, fontsize=6.2)
                ax_hm.set_xlabel("Measured structure")
                ax_hm.set_ylabel("Injected structure")
                ax_hm.set_title(
                    f"{DEEP_BENCHMARK_MOMENT_NAM:g} nAm {band_title} {stream.upper()} "
                    f"Spillover FPR — {method.upper()} "
                    f"(x > {DEEP_STRICT_RULE['c4_max_incoming_fpr']:.2f})",
                    fontsize=9.5,
                )
                fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
        fig.suptitle(
            f"Localisation Error & Deep-to-Deep Spillover at {DEEP_BENCHMARK_MOMENT_NAM:g} nAm "
            f"— {band_title} (DSS & ICA)",
            fontsize=13,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), h_pad=2.0)
    return fig


def plot_gamma_map_evoked(table4_rows: Sequence[Mapping[str, Any]]) -> Figure:
    """Plot Gamma-MAP averaged button-press evoked summary (right hand)."""
    y_pos = np.arange(len(DEEP_TARGET_STRUCTURES))
    moments = list(DEEP_SIM_MOMENTS_NAM)
    rows_bench = {
        r["structure"]: r
        for r in table4_rows
        if r["hand"] == "right"
        and r["stream"] == "dss"
        and abs(float(r["alpha"]) - GAMMA_MAP_ALPHAS[0]) < MOMENT_MATCH_ATOL
        and abs(float(r["moment_nam"]) - DEEP_BENCHMARK_MOMENT_NAM) < MOMENT_MATCH_ATOL
    }
    t4_df = pd.DataFrame(table4_rows)
    t4_right = t4_df[t4_df["hand"] == "right"]

    with _benchmark_style():
        fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(16, 6))
        ax_a.barh(
            y_pos - 0.18, [rows_bench[s]["null_active_frac"] for s in DEEP_TARGET_STRUCTURES],
            height=0.34, color="#d62728", alpha=0.8, label="Null active frac",
        )
        ax_a.barh(
            y_pos + 0.18, [rows_bench[s]["converged_frac"] for s in DEEP_TARGET_STRUCTURES],
            height=0.34, color="#1f77b4", alpha=0.8,
            label=f"Converged frac ({DEEP_BENCHMARK_MOMENT_NAM:g} nAm)",
        )
        _style_structure_barh_ax(
            ax_a, xlabel="Fraction of participants",
            title="(A) Null Active & Convergence (DSS, alpha=0.5)",
            y_fontsize=7.5, title_fontsize=10.0, title_pad=24,
        )
        ax_a.set_xlim(0.0, 1.05)
        ax_a.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=7.0,
        )

        auc_vals: list[float] = []
        for (group_name, group_structs), (color, ls_p5, lw_p5, ms_p5, z_p5) in zip(
            DEEP_STRUCTURE_GROUPS.items(), _GROUP_STYLES,
        ):
            for alpha_val, ls, lw, ms, zord in (
                (GAMMA_MAP_ALPHAS[0], ls_p5, lw_p5, ms_p5, z_p5),
                (GAMMA_MAP_ALPHAS[1], "--s", 1.6, 5.0, 3),
            ):
                sub4 = t4_right[
                    t4_right["structure"].isin(group_structs)
                    & np.isclose(t4_right["alpha"], alpha_val, atol=MOMENT_MATCH_ATOL)
                ]
                med4 = sub4.groupby("moment_nam")["cohort_auc_energy"].median()
                aucs = [float(med4.get(mom, float("nan"))) for mom in moments]
                if any(np.isfinite(aucs)):
                    auc_vals.extend(aucs)
                    ax_b.plot(
                        moments, aucs, ls, color=color, linewidth=lw, markersize=ms,
                        zorder=zord, label=f"{group_name} a={alpha_val:g}",
                    )
        ax_b.set_xticks(moments)
        ax_b.set_ylim(*_auc_ylim(auc_vals))
        ax_b.set_xlabel("Injected moment (nAm)")
        ax_b.set_ylabel("Cohort ROC-AUC (energy)")
        ax_b.set_title("(B) Evoked Detection (DSS & ICA group med)", fontsize=10.0, pad=12)
        ax_b.legend(loc="upper left", fontsize=7.5)
        ax_b.grid(alpha=0.3)

        ax_c.barh(
            y_pos, [rows_bench[s]["dle_all_mm_med"] for s in DEEP_TARGET_STRUCTURES],
            height=0.6, color="#9467bd", alpha=0.75,
        )
        _style_structure_barh_ax(
            ax_c, xlabel="Median DLE overall (mm)",
            title=(
                f"(C) {DEEP_BENCHMARK_MOMENT_NAM:g} nAm DLE & Active-in-Target\n(DSS, alpha=0.5)"
            ),
            y_fontsize=7.5, title_fontsize=10.0, title_pad=10,
        )
        for y_idx, struct in enumerate(DEEP_TARGET_STRUCTURES):
            ax_c.text(
                1.02, y_idx, f"act={rows_bench[struct]['active_in_target_frac']:.2f}",
                transform=ax_c.get_yaxis_transform(), va="center", fontsize=6.5,
            )
        fig.suptitle("Gamma-MAP Averaged Button-Press Evoked Summary (Right Hand)", fontsize=12.5)
        fig.subplots_adjust(left=0.14, right=0.92, top=0.84, bottom=0.12, wspace=0.45)
    return fig


def plot_omitted_and_nearest_controls(
    band: str,
    table5_rows: Sequence[Mapping[str, Any]],
) -> Figure:
    """Plot omitted-structure attribution and nearest-cortex confusion controls for one band."""
    y_pos = np.arange(len(DEEP_TARGET_STRUCTURES))
    t5_df = pd.DataFrame(table5_rows)
    t5_band = t5_df[t5_df["band"] == band]
    omit_med = (
        t5_band[t5_band["control_type"] == "omitted_structure"]
        .groupby(["injected_locus", "stream", "target_structure"])["fpr_at_p95"]
        .median()
    )
    near_df = t5_band[t5_band["control_type"].isin(["nearest_cortex", "nearest_cortex_true_deep"])]
    near_med = (
        near_df.groupby(["control_type", "target_structure", "stream"])["fpr_at_p95"].median()
    )
    near_m_med = near_df.groupby(["control_type", "target_structure", "stream", "method"])[
        "fpr_at_p95"
    ].median()

    series_a = [
        (
            -0.30 + 0.20 * (2 * i + j), locus, stream, _OMITTED_SERIES_COLORS[i][j],
            "///" if j else None,
            f"{locus.replace('Cerebellum-White-Matter', 'Cb-WM')} ({stream.upper()})",
        )
        for i, locus in enumerate(OMITTED_CONTROL_STRUCTURES)
        for j, stream in enumerate(STREAMS)
    ]
    groups_b = [(target, stream) for target in NEAREST_CORTEX_TARGETS for stream in STREAMS]
    x_pos_b = np.arange(len(groups_b))
    band_title = band.capitalize()

    with _benchmark_style():
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.5, 6.8))
        for offset, locus, stream, color, hatch, lbl in series_a:
            vals = [
                float(omit_med.get((locus, stream, s), float("nan")))
                for s in DEEP_TARGET_STRUCTURES
            ]
            ax_a.barh(
                y_pos + offset, vals, height=0.19, color=color, alpha=0.85, hatch=hatch,
                edgecolor="#333333" if hatch else None, linewidth=0.4 if hatch else 0.0, label=lbl,
            )
        _style_structure_barh_ax(
            ax_a, xlabel="Median FPR at p95 (across sLORETA & LCMV)",
            title=(
                f"(A) Omitted-Structure Attribution — {band_title}\n"
                "(DSS & ICA; median over sLORETA & LCMV)"
            ),
            y_fontsize=7.2, title_fontsize=9.5, title_pad=28,
        )
        ax_a.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False, fontsize=6.8,
        )

        for offset, ctrl_type, lbl, color in (
            (-0.18, "nearest_cortex", "Nearest cortex", "#d62728"),
            (0.18, "nearest_cortex_true_deep", "True deep", "#2ca02c"),
        ):
            med_vals = []
            for g_idx, (target, stream) in enumerate(groups_b):
                med_vals.append(float(near_med.get((ctrl_type, target, stream), float("nan"))))
                for method, marker in zip(SOURCE_METHODS, ("o", "^")):
                    m_med = float(near_m_med.get((ctrl_type, target, stream, method), float("nan")))
                    ax_b.plot(
                        [g_idx + offset], [m_med], marker=marker, markersize=5.0,
                        markerfacecolor=style.SURFACE, markeredgecolor=style.INK,
                        markeredgewidth=1.0, linestyle="None", zorder=5,
                    )
            ax_b.bar(x_pos_b + offset, med_vals, width=0.34, color=color, alpha=0.80, label=lbl)
        ax_b.set_xticks(x_pos_b)
        ax_b.set_xticklabels(
            [f"{target}\n({stream.upper()})" for target, stream in groups_b], fontsize=8.0,
        )
        handles_b, _ = ax_b.get_legend_handles_labels()
        mk_kw: dict[str, Any] = {
            "markerfacecolor": style.SURFACE, "markeredgecolor": style.INK, "markersize": 5.0,
        }
        handles_b.extend([
            _marker_handle("o", "sLORETA", **mk_kw),
            _marker_handle("^", "LCMV", **mk_kw),
        ])
        ax_b.legend(handles=handles_b, fontsize=7.5, loc="upper left")
        ax_b.set_ylabel("FPR at p95")
        ax_b.set_title(
            f"(B) Nearest-Cortex vs True Deep — {band_title}\n(DSS & ICA; bars = method median)",
            fontsize=10,
        )
        ax_b.grid(axis="y", alpha=0.3)

        fig.suptitle(
            f"Omitted and Nearest-Cortex Controls — {band_title} "
            f"({DEEP_BENCHMARK_MOMENT_NAM:g} nAm, DSS & ICA)",
            fontsize=13,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return fig


def build_benchmark_figures(
    benchmark_records: Sequence[Mapping[str, Any]],
    table1_rows: Sequence[Mapping[str, Any]],
    table2_rows: Sequence[Mapping[str, Any]],
    spillover_med: Mapping[tuple[str, str, str, float], np.ndarray],
    table4_rows: Sequence[Mapping[str, Any]],
    table5_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Figure]:
    """Build all benchmark figures and return ``{stem: Figure}``."""
    n_subjects = len({rec["subject"] for rec in benchmark_records})
    figures: dict[str, Figure] = {
        "fig1_cortex_only_null": plot_cortex_only_null(benchmark_records, table1_rows),
        "fig2_detection_curves": plot_detection_curves(table2_rows),
    }
    for band in BANDS:
        figures[f"fig3_{band}_localisation_and_spillover"] = plot_localisation_and_spillover(
            band, table2_rows, spillover_med, n_subjects=n_subjects,
        )
    figures["fig4_gamma_map_evoked"] = plot_gamma_map_evoked(table4_rows)
    for band in BANDS:
        figures[f"fig5_{band}_omitted_and_nearest_controls"] = plot_omitted_and_nearest_controls(
            band, table5_rows,
        )
    return figures


def save_benchmark_figures(
    figures: Mapping[str, Figure],
    report_dir: str | Path,
    *,
    formats: Sequence[str] = FIGURE_FORMATS,
    close: bool = True,
) -> list[Path]:
    """Atomically save benchmark figures in every configured format."""
    out_dir = Path(report_dir)
    outputs: list[Path] = []
    for stem, fig in figures.items():
        for ext in formats:
            outputs.append(style.save_figure(fig, out_dir / f"{stem}{ext}"))
        if close:
            plt.close(fig)
    return outputs
