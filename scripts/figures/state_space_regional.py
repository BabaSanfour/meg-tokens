"""State-space figures of token responses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from coco_pipe.viz.base import (
    key_row,
    plot_curves,
    plot_error_points,
    plot_heatmap,
    plot_line,
    plot_references,
)
from coco_pipe.viz.surface import CORTICAL_VIEWS
from matplotlib.ticker import MaxNLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from meg_tokens.core import constants as const
from meg_tokens.io import (
    StateSpaceAnalysisLayout as Layout,
)
from meg_tokens.reports import state_space as ss_plot, style, surface


def _band_groups() -> dict[str, dict[str, str]]:
    """One labelled group of map rows per frequency band."""
    return {style.BAND_SYMBOLS[band]: {"band": band} for band in const.BAND_NAMES}


def _regional_token_slopes(layout: Layout, table: str) -> pd.DataFrame:
    return ss_plot.load_rows(
        layout.table("token_kernels", f"{table}.tsv"), representation="roi_pair"
    ).sort_values("lag_s")


def token_response_figure(layout: Layout, out: Path) -> tuple[Path, Path]:
    """Alpha and beta token slope by region: power opposite minus on the side of the token.

    The regression also contains the chosen hand and the token lead. (a) Curves of tokens before
    estimated commitment with their clusters against zero; (b) every planned region in each period,
    with its clusters outlined.
    """
    curves = _regional_token_slopes(layout, "regional_kernels_summary")
    clusters = ss_plot.load_rows(layout.table("token_kernels", "planned_roi_clusters.tsv"))
    bands, periods = ss_plot.CURVE_BANDS, const.CHOICE_EVIDENCE_PERIODS
    rois, measure = list(const.PLANNED_ROI_STEMS), "token slope"
    slopes = {
        (band, period): ss_plot.filter_rows(curves, band=band, period=period)
        .pivot(index="target", columns="lag_s", values="mean_beta")
        .reindex(rois)
        for band in bands
        for period in periods
    }
    limit = max(t.abs().fillna(0.0).to_numpy().max(initial=0.0) for t in slopes.values()) or 1.0
    with style.meg_style():
        fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 125 / 25.4), layout="none")
        grid = ss_plot.band_region_axes(
            fig, measure, left=0.085, right=0.985, bottom=0.535, top=0.955, wspace=0.34
        )
        panels = [
            (ax, {"band": band, "target": roi})
            for row, band in zip(grid, bands, strict=True)
            for ax, roi in zip(row, ss_plot.CURVE_ROIS, strict=True)
        ]
        for ax, terms in panels:
            plot_curves(
                ss_plot.filter_rows(curves, **terms),
                "lag_s",
                "mean_beta",
                {"pre": {"color": style.CURVE_COLOR}},
                by="period",
                intervals=ss_plot.cluster_intervals(
                    ss_plot.filter_rows(clusters, **terms), ["pre"]
                ),
                interval_colors={"pre": style.INK},
                linewidth=1.2,
                ax=ax,
                **style.CI_BAND,
                **style.EVENT_AND_ZERO,
            )
        for ax in grid[-1]:
            ax.set_xlabel("Time from token (s)")
        lower = fig.subplots(
            1,
            len(slopes),
            sharex=True,
            sharey=True,
            gridspec_kw={
                "left": 0.14, "right": 0.9, "bottom": 0.1, "top": 0.385, "wspace": 0.14,
            },
        )  # fmt: skip
        for ax, ((band, period), table) in zip(lower, slopes.items(), strict=True):
            tests = ss_plot.filter_rows(clusters, band=band, contrast=period, passed=True)
            plot_heatmap(
                table,
                y_labels=[style.ROI_LABELS[roi] for roi in rois],
                x_range=const.TOKEN_KERNEL_WINDOW_S,
                row_intervals=[
                    ss_plot.filter_rows(tests, target=roi)[["t_start_s", "t_end_s"]].to_numpy()
                    for roi in rois
                ],
                cmap=style.LOADING_CMAP,
                vmin=-limit,
                vmax=limit,
                colorbar=False,
                xlabel=f"{style.BAND_SYMBOLS[band]}, time from\ntoken (s)",
                ax=ax,
            )
            plot_references(ax, 0.0, style=style.EVENT_LINE)
            ax.set_title(style.CHOICE_EVIDENCE_PERIOD_LABELS[period], loc="center")
        cax = fig.add_axes((0.915, 0.1, 0.012, 0.285))
        fig.colorbar(lower[0].images[0], cax=cax, label=f"{measure} (dB)")
        style.letter(grid[0, 0], "a")
        style.letter(lower[0], "b")
        return style.save_panel(fig, out, "token_response")


def token_response_eye_check_figure(layout: Layout, out: Path) -> tuple[Path, Path]:
    """Eye movements after a token, and the token response with and without them in the regression.

    Tokens before estimated commitment. (a) Token slope of the two eye signals; (b) curves of
    ``token_response_figure`` from the regression with and without the eye signals.
    """
    signals = ss_plot.load_rows(layout.table("token_kernels", "sentinel_kernels.tsv"), period="pre")
    with_eye, without_eye = (
        ss_plot.filter_rows(_regional_token_slopes(layout, table), period="pre")
        for table in ("regional_kernels_summary", "planned_roi_without_eye")
    )
    with style.meg_style():
        fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 75 / 25.4), layout="none")
        eyes = fig.subplots(
            2,
            1,
            sharex=True,
            sharey=True,
            gridspec_kw={"left": 0.085, "right": 0.245, "bottom": 0.16, "top": 0.9, "hspace": 0.16},
        )
        for ax, name, label in zip(eyes, ("heog", "veog"), ("Horizontal", "Vertical"), strict=True):
            values = ["mean_beta", "ci95_low", "ci95_high"]
            plot_curves(
                signals.assign(**(signals[values] * 1e6)),
                "lag_s",
                "mean_beta",
                {name: {"color": style.CURVE_COLOR}},
                by="sentinel",
                linewidth=1.2,
                ylabel=f"{label} eye\ntoken slope (µV)",
                ax=ax,
                **style.CI_BAND,
                **style.EVENT_AND_ZERO,
            )
        grid = ss_plot.band_region_axes(
            fig, "token slope", left=0.36, right=0.985, bottom=0.16, top=0.9
        )
        for row, band in zip(grid, ss_plot.CURVE_BANDS, strict=True):
            for ax, roi in zip(row, ss_plot.CURVE_ROIS, strict=True):
                plot_curves(
                    ss_plot.filter_rows(with_eye, band=band),
                    "lag_s",
                    "mean_beta",
                    {roi: {"color": style.CURVE_COLOR, "label": "With eye signals"}},
                    by="target",
                    linewidth=1.2,
                    ax=ax,
                    **style.CI_BAND,
                    **style.EVENT_AND_ZERO,
                )
                rows = ss_plot.filter_rows(without_eye, band=band, target=roi)
                plot_line(
                    rows["lag_s"],
                    rows["mean_beta"],
                    label="Without eye signals",
                    color=style.INK,
                    linestyle="--",
                    linewidth=1.2,
                    ax=ax,
                )
        for ax in (eyes[-1], *grid[-1]):
            ax.set_xlabel("Time from token (s)")
        fig.legend(
            *grid[0, 0].get_legend_handles_labels(),
            loc="lower center",
            bbox_to_anchor=(0.6725, 0.91),
            ncols=2,
        )
        style.letter(eyes[0], "a")
        style.letter(grid[0, 0], "b", eyes[0])
        return style.save_panel(fig, out, "token_response_eye_check")


def choice_evidence_periods_figure(
    layout: Layout, naming: pd.DataFrame, out: Path
) -> tuple[Path, ...]:
    """Response to tokens and to the token lead before and after estimated commitment.

    One row per component named "choice", "evidence" or "movement": (a) slope of the score on the
    current token in each period, by time from the token, and its change from before commitment to
    after the press in Slow blocks; (b) slope on the token lead before it, averaged over 0 to 0.5 s. Draws nothing when no component carries such a name.
    """
    named = ss_plot.filter_rows(naming, gate_status="primary")
    ce_named = named.loc[named["candidate_label"].isin(("choice", "evidence"))]
    pairs = ss_plot.replicated_pairs(ce_named) if not ce_named.empty else []
    if not pairs:
        return ()
    curves = ss_plot.load_rows(
        layout.table("token_kernels", "regional_kernels_summary.tsv"), representation="pc"
    )
    clusters = ss_plot.load_rows(layout.table("token_kernels", "pc_kernels_clusters.tsv"))
    leads = ss_plot.load_rows(layout.table("token_kernels", "pc_lead_slopes.tsv"))
    periods = const.CHOICE_EVIDENCE_PERIODS
    columns = (*periods, "pre_slow_minus_after_press_slow")
    labels = [style.CHOICE_EVIDENCE_PERIOD_LABELS[column] for column in columns]
    with style.meg_style():
        fig, axes = plt.subplots(
            len(pairs),
            len(columns) + 1,
            figsize=(style.WIDTH_DOUBLE_IN, 1.05 * len(pairs) + 0.5),
            sharex="col",
            squeeze=False,
            width_ratios=[1.0] * len(columns) + [1.2],
        )
        for (band, comp), row in zip(pairs, axes, strict=True):
            name = ss_plot.component_name(band, comp)
            terms = {"band": band, "component": comp}
            for ax, period in zip(row, columns):
                ax.sharey(row[0])
                plot_curves(
                    ss_plot.filter_rows(curves, **terms),
                    "lag_s",
                    "mean_beta",
                    {period: {"color": style.CURVE_COLOR}},
                    by="period",
                    intervals=ss_plot.cluster_intervals(
                        ss_plot.filter_rows(clusters, **terms), [period]
                    ),
                    interval_colors={period: style.INK},
                    linewidth=None,
                    ax=ax,
                    **style.CI_BAND,
                    **style.EVENT_AND_ZERO,
                )
            for ax in row[1 : len(columns)]:
                ax.tick_params(labelleft=False)
            lead = ss_plot.filter_rows(leads, **terms).set_index("period").loc[list(periods)]
            plot_error_points(
                np.arange(len(periods)),
                lead["mean"],
                yerr=ss_plot.ci_errors(lead, "mean"),
                color=style.INK,
                capsize=0,
                reference_y=0.0,
                reference_style={**style.ZERO_LINE, "zorder": 0},
                ax=row[-1],
            )
            for ax in row:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            row[0].set_ylabel(f"{name}\ntoken slope (a.u.)")
            row[-1].set_ylabel(f"{name}\nlead slope (a.u.)")
        for ax, label in zip(axes[0], labels):
            ax.set_title(label, loc="center")
        for ax in axes[-1, :-1]:
            ax.set_xlabel("Time from token (s)")
        axes[-1, -1].set(
            xlim=(-0.5, len(periods) - 0.5),
            xticks=range(len(periods)),
            xticklabels=labels[: len(periods)],
        )
        plt.setp(axes[-1, -1].get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        fig.align_ylabels(axes)
        style.letter(axes[0, 0], "a")
        style.letter(axes[0, -1], "b")
        return style.save_panel(fig, out, "choice_evidence_periods")


def _after_error_tables(
    layout: Layout, names: Sequence[str], **rows: Any
) -> tuple[dict[str, pd.DataFrame], float]:
    """Rows of the after-error tables on one axis, and the time of the next go cue on it.

    The axis is the time from the feedback. Samples and clusters around the next go cue are placed
    at the median time between the two events.
    """
    pairs = ss_plot.load_rows(layout.table("after_error", "pairs.tsv"))
    go_s = round(float(pairs["feedback_to_go_s"].iloc[0]), 2)
    tables = {}
    for name in names:
        table = ss_plot.load_rows(layout.table("after_error", f"{name}.tsv"), **rows)
        at = table.columns.intersection(["time_s", "t_start_s", "t_end_s"])
        table.loc[table["lock"].eq("go"), at] += go_s
        tables[name] = table
    return tables, go_s


def _label_after_error_axis(ax, go_s: float) -> None:
    ax.set_xticks([*np.arange(0, 2.1, 0.5), go_s], ["0", "0.5", "1", "1.5", "2", "Next\ngo cue"])
    ax.set_xlabel("Time from feedback (s)")


def theta_after_error_figure(layout: Layout, out: Path, surfaces, sources) -> tuple[Path, Path]:
    """One component and its cortical map after errors, up to the go cue of the next trial.

    (a) Scores after errors and after correct trials in Fast and in Slow; (b) their difference with
    its clusters; (c) the difference of power in every parcel, in two windows after the feedback.
    """
    band, component = const.AFTER_ERROR_COMPONENT
    tables, go_s = _after_error_tables(
        layout, ("scores", "differences", "clusters"), band=band, component=component
    )
    maps = ss_plot.load_rows(layout.table("after_error", "maps.tsv"))
    name, outcomes = ss_plot.component_name(band, component), style.OUTCOME_LINESTYLES
    shared = {"linewidth": style.PATH_LINE_WIDTH, **style.CI_BAND}
    with style.meg_style():
        fig = plt.figure(figsize=(style.NATURE_WIDTH_IN, 137 / 25.4), layout="none")
        top = fig.subplots(
            1,
            2,
            gridspec_kw={"left": 0.07, "right": 0.985, "bottom": 0.47, "top": 0.91, "wspace": 0.24},
        )
        for ax, measure in zip(top, ("", "error − correct "), strict=True):
            plot_references(ax, 0.0, 0.0, style=style.EVENT_LINE, y_style=style.ZERO_LINE)
            plot_references(ax, go_s, style=style.EVENT_LINE)
            ax.set_ylabel(f"{name} {measure}(a.u.)")
        # One call per event, so that no line crosses the time without data between them.
        for lock in const.AFTER_ERROR_WINDOWS_S:
            for speed, color in style.SPEED_COLORS.items():
                plot_curves(
                    ss_plot.filter_rows(tables["scores"], lock=lock, level=speed),
                    "time_s",
                    "mean_score",
                    {k: {"color": color, "linestyle": dash} for k, dash in outcomes.items()},
                    by="outcome",
                    ax=top[0],
                    **shared,
                )
            plot_curves(
                ss_plot.filter_rows(tables["differences"], lock=lock),
                "time_s",
                "mean_diff",
                {speed: {"color": color} for speed, color in style.SPEED_COLORS.items()},
                by="level",
                intervals=ss_plot.cluster_intervals(
                    ss_plot.filter_rows(tables["clusters"], lock=lock),
                    reversed(style.SPEED_COLORS),
                    "level",
                ),
                linestyle=style.DIFFERENCE_LINESTYLE,
                ax=top[1],
                **shared,
            )
        for ax in top:
            ax.margins(x=0, y=0.1)
            ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
            _label_after_error_axis(ax, go_s)
        views = fig.subplots(
            2,
            len(CORTICAL_VIEWS),
            gridspec_kw={
                "left": 0.11, "right": 0.88, "bottom": 0.01, "top": 0.34,
                "wspace": 0.03, "hspace": 0.03,
            },
        )  # fmt: skip
        rows = {
            f"{start:g}–{end:g} s": ss_plot.filter_rows(
                maps, window_start_s=start, window_end_s=end
            ).set_index("target")["mean_diff_db"]
            for start, end in const.AFTER_ERROR_WINDOWS_S["feedback"]
        }
        label = f"{style.BAND_SYMBOLS[band]} error − correct (dB)"
        surface.plot_parcel_maps(views, rows, surfaces, sources, label)
        for ax, letter in zip((*top, views[0, 0]), "abc", strict=True):
            style.letter(ax, letter)
        ink = {"color": style.INK, "lw": style.PATH_LINE_WIDTH}
        dashes = {**outcomes, "error − correct": style.DIFFERENCE_LINESTYLE}
        key_row(
            fig,
            {speed: {**ink, "color": color} for speed, color in style.SPEED_COLORS.items()}
            | {k.capitalize(): {**ink, "ls": dash} for k, dash in dashes.items()},
            loc="upper center",
            handlelength=2.5,
        )
        return style.save_panel(fig, out, "theta_after_error")


def components_after_error_figure(layout: Layout, out: Path) -> tuple[Path, Path]:
    """Error minus correct of every replicated component up to the next go cue, both blocks."""
    tables, go_s = _after_error_tables(layout, ("differences", "clusters"), level=const.BOTH_BLOCKS)
    effects = tables["differences"].pivot(
        index=["band", "component"], columns="time_s", values="cohens_dz"
    )
    # A regular time axis leaves the time without data between the two events blank.
    effects.columns = effects.columns.to_numpy().round(2)
    step = effects.columns.to_series().diff().min()
    times = np.arange(0.0, go_s + step / 2, step).round(2)
    effects = effects.reindex(const.BAND_NAMES, level="band").reindex(columns=times)
    clusters = ss_plot.filter_rows(tables["clusters"], passed=True)
    limit = effects.abs().max(axis=None)
    with style.meg_style():
        fig, ax = plt.subplots(
            figsize=(4.7, 3.9),
            gridspec_kw={"left": 0.14, "right": 0.85, "bottom": 0.13, "top": 0.98},
            layout="none",
        )
        plot_heatmap(
            effects,
            y_labels=[ss_plot.component_name(*pair) for pair in effects.index],
            x_range=(0.0, go_s),
            row_intervals=[
                ss_plot.filter_rows(clusters, band=band, component=component)[
                    ["t_start_s", "t_end_s"]
                ].to_numpy()
                for band, component in effects.index
            ],
            cmap=style.LOADING_CMAP,
            vmin=-limit,
            vmax=limit,
            colorbar=False,
            ax=ax,
        )
        _label_after_error_axis(ax, go_s)
        cax = fig.add_axes((0.87, 0.3, 0.018, 0.5))
        fig.colorbar(ax.images[0], cax=cax, label="Error − correct ($d_z$)")
        return style.save_panel(fig, out, "components_after_error")


def _plot_forest(
    ax,
    df: pd.DataFrame,
    labels: Mapping[str, str],
    key_col: str,
    color: str,
    *,
    val_col: str = "mean_beta",
    ci: bool = True,
) -> None:
    """One dot per row of ``labels``, with its interval or a line from zero; filled if q < 0.05."""
    ax.axvline(0.0, color=style.INK_GREY, ls=":", lw=0.6)
    rows = df.set_index(key_col).reindex(list(labels))
    y, values = np.arange(len(rows)), rows[val_col]
    if ci:
        ax.hlines(y, rows["ci95_low"], rows["ci95_high"], color=color, lw=0.9)
    else:
        ax.hlines(y, 0.0, values, color=color, lw=0.9, alpha=0.65)
    faces = np.where(rows["q_fdr"].lt(const.FDR_ALPHA), color, "white")
    ax.scatter(values, y, s=14, facecolors=faces, edgecolors=color, lw=0.8, zorder=3)
    ax.set(yticks=y, yticklabels=labels.values())
    ax.set_ylim(max(len(rows) - 0.45, 0.55), -0.55)


def previous_hand_carryover_figure(
    layout: Layout, out: Path, surfaces, sources
) -> tuple[Path, Path]:
    """Power before the go cue after a right minus a left press, by hemisphere.

    (a) Maps of left minus right power, (b) the same by region, (c) the relation of M1/S1 beta
    lateralization with the next choice, (d) eye and muscle signals.
    """
    start, end = const.PRETRIAL_PRIMARY_WINDOW_S
    table, sentinels = (
        ss_plot.load_rows(
            layout.table("previous_hand", f"{name}.tsv"), window_start_s=start, window_end_s=end
        )
        for name in ("carryover_and_choice", "sentinels")
    )
    by_kind = dict(tuple(table.groupby("representation")))
    colors, n_bands = style.PRETRIAL_CONTRAST_COLORS, len(const.BAND_NAMES)
    ratios = [*([0.62] * n_bands), 0.2, 2.8, 1.15, 1.85]
    with style.meg_style():
        fig = plt.figure(figsize=(7.2, sum(ratios)))
        gs = fig.add_gridspec(len(ratios), 20, height_ratios=ratios)
        views = np.array(
            [
                [fig.add_subplot(gs[row, 5 * column : 5 * column + 5]) for column in range(4)]
                for row in range(n_bands)
            ]
        )
        maps = ss_plot.cluster_map_rows(by_kind["pair_180"], "target", "mean_beta", _band_groups())
        surface.plot_parcel_maps(views, maps, surfaces, sources, "Previous-hand carryover (dB)")
        forests = [fig.add_subplot(gs[n_bands + 1, 4 * i : 4 * i + 4]) for i in range(n_bands)]
        labels = {roi: style.ROI_LABELS[roi] for roi in const.REGIONAL_ROI_STEMS}
        for ax, band in zip(forests, const.BAND_NAMES, strict=True):
            rows = ss_plot.filter_rows(by_kind["roi_pair"], band=band)
            _plot_forest(ax, rows, labels, "target", colors["prev_hand"])
            ax.set_title(style.BAND_SYMBOLS[band])
            ax.tick_params(axis="y", labelleft=ax is forests[0])
        forests[n_bands // 2].set_xlabel("Previous Right − Left hand, L − R power (dB)")
        choice = fig.add_subplot(gs[n_bands + 2, :])
        rows = by_kind["choice_firth"]
        _plot_forest(choice, rows, style.CHOICE_SUBSET_LABELS, "subset", colors["right_choice"])
        choice.set_xlabel(
            "Right choice on the same trial: log-odds per SD of M1/S1 β power (left − right)"
        )
        signals = fig.add_subplot(gs[n_bands + 3, :])
        _plot_forest(
            signals,
            sentinels,
            style.PRETRIAL_SENTINEL_LABELS,
            "sentinel",
            colors["prev_hand"],
            val_col="cohens_dz",
            ci=False,
        )
        signals.set(xlabel=r"Effect size (Cohen's $d_z$)", title="Eye and muscle signals")
        for ax, letter in zip((views[0, 0], forests[0], choice, signals), "abcd", strict=True):
            style.letter(ax, letter)
        return style.save_panel(fig, out, "previous_hand_carryover")


def _overlay_expanded_bounds(
    ax, prof: pd.DataFrame, conf: pd.DataFrame, py: pd.Series, pred: str, tgt: str
) -> None:
    """Overlay expanded-bounds urgency-rate scatter and dotted OLS line on ``ax``."""
    exp_cfg = const.INDIVIDUAL_DIFFS_EXPANDED_CONFIG
    exp = ss_plot.filter_rows(conf, fit_configuration=exp_cfg, predictor=pred, target=tgt)
    exp_x = ss_plot.filter_rows(
        prof, fit_configuration=exp_cfg, measure_kind="predictor", measure=pred
    ).set_index("subject")["value"]
    joined = pd.concat([exp_x.rename("x"), py.rename("y")], axis=1).dropna()
    if exp.empty or not bool(exp["available"].iloc[0]) or len(joined) < 2:
        return
    ex = joined["x"].to_numpy(dtype=float)
    ax.scatter(
        ex,
        joined["y"].to_numpy(dtype=float),
        s=11,
        marker="^",
        facecolors="none",
        edgecolors=style.SSM_RULE_COLORS["urgency"],
        lw=0.7,
    )
    er = exp.iloc[0]
    if np.isfinite(er["slope"]) and np.isfinite(er["intercept"]):
        egrid = np.linspace(float(ex.min()), float(ex.max()), 20)
        ax.plot(
            egrid,
            float(er["intercept"]) + float(er["slope"]) * egrid,
            color=style.SSM_RULE_COLORS["urgency"],
            lw=0.85,
            ls=":",
        )


def _draw_responder_cell(
    ax,
    prof: pd.DataFrame,
    conf: pd.DataFrame,
    pred: str,
    tgt: str,
    *,
    is_bottom: bool,
    is_left: bool,
) -> None:
    """Plot one predictor x target scatter cell with precomputed OLS line and LOO influence."""
    orig = ss_plot.filter_rows(conf, fit_configuration="original", predictor=pred, target=tgt)
    if orig.empty or not bool(orig["available"].iloc[0]):
        reason = "" if orig.empty else str(orig["unavailable_reason"].iloc[0])
        msg = style.INDIVIDUAL_UNAVAILABLE_LABELS.get(reason, "Unavailable")
        ax.text(
            0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, color=style.INK_MUTED
        )
        ax.set(xticks=[], yticks=[])
        if is_bottom:
            ax.set_xlabel(style.INDIVIDUAL_PREDICTOR_LABELS[pred])
        if is_left:
            ax.set_ylabel(
                f"{style.INDIVIDUAL_TARGET_LABELS[tgt]}\n{style.INDIVIDUAL_TARGET_UNITS[tgt]}"
            )
        return
    row = orig.iloc[0]
    px = ss_plot.filter_rows(
        prof, fit_configuration="original", measure_kind="predictor", measure=pred
    ).set_index("subject")["value"]
    py = ss_plot.filter_rows(
        prof, fit_configuration="original", measure_kind="target", measure=tgt
    ).set_index("subject")["value"]
    joined = pd.concat([px.rename("x"), py.rename("y")], axis=1).dropna()
    xv, yv = joined["x"].to_numpy(dtype=float), joined["y"].to_numpy(dtype=float)
    sig = np.isfinite(row["q_fdr"]) and float(row["q_fdr"]) < 0.05
    color = style.FIT_LINE_COLOR if sig else style.INK_SECONDARY
    ax.scatter(xv, yv, s=11, color=style.INK, alpha=0.8)
    if xv.size >= 2 and np.isfinite(row["slope"]) and np.isfinite(row["intercept"]):
        grid = np.linspace(float(xv.min()), float(xv.max()), 20)
        ax.plot(
            grid,
            float(row["intercept"]) + float(row["slope"]) * grid,
            color=color,
            lw=1.1,
            ls="-" if sig else "--",
        )
    if pred == "urgency_rate":
        _overlay_expanded_bounds(ax, prof, conf, py, pred, tgt)
    ax.set_title(
        f"slope {row['slope']:.2g} [{row['slope_ci95_low']:.2g}, {row['slope_ci95_high']:.2g}], "
        f"adjusted p = {row['q_fdr']:.2g}",
        color=color,
    )
    if is_bottom:
        ax.set_xlabel(style.INDIVIDUAL_PREDICTOR_LABELS[pred])
    if is_left:
        band = str(row["band"]) if pd.notna(row["band"]) else ""
        comp = row["component"]
        tag = f"{style.BAND_SYMBOLS[band]} PC{int(comp)}, " if band and pd.notna(comp) else ""
        ax.set_ylabel(
            f"{style.INDIVIDUAL_TARGET_LABELS[tgt]}\n{tag}{style.INDIVIDUAL_TARGET_UNITS[tgt]}"
        )


def responder_associations_figure(layout: Layout, out: Path) -> tuple[Path, Path]:
    """Confirmatory 4 x 3 scatter grid of neural targets vs behavioural predictors."""
    prof = ss_plot.load_rows(layout.table("individual_diffs", "individual_neural_profile.tsv"))
    conf = ss_plot.load_rows(layout.table("individual_diffs", "confirmatory_correlations.tsv"))
    n_rows = len(const.INDIVIDUAL_DIFFS_TARGETS)
    n_cols = len(const.INDIVIDUAL_DIFFS_PREDICTORS)
    with style.meg_style():
        fig = plt.figure(figsize=(7.2, 6.2))
        gs = fig.add_gridspec(n_rows, n_cols)
        for r_i, tgt in enumerate(const.INDIVIDUAL_DIFFS_TARGETS):
            for c_i, pred in enumerate(const.INDIVIDUAL_DIFFS_PREDICTORS):
                ax = fig.add_subplot(gs[r_i, c_i])
                _draw_responder_cell(
                    ax,
                    prof,
                    conf,
                    pred,
                    tgt,
                    is_bottom=r_i == n_rows - 1,
                    is_left=c_i == 0,
                )
                if c_i == 0:
                    style.letter(ax, chr(ord("a") + r_i))
        return style.save_panel(fig, out, "responder_associations")


def pretrial_responder_maps_figures(layout: Layout, out: Path, surfaces, sources) -> list[Path]:
    """Whole-cortex slope maps on the predictors, one figure per participant measure."""
    maps = ss_plot.load_rows(layout.table("individual_diffs", "regional_pretrial_correlations.tsv"))
    groups = {
        f"{style.BAND_SYMBOLS[band]}\n{style.INDIVIDUAL_PREDICTOR_SHORT[pred]}": {
            "band": band,
            "predictor": pred,
        }
        for pred in const.INDIVIDUAL_DIFFS_PREDICTORS
        for band in const.BAND_NAMES
    }
    written: list[Path] = []
    for rep, stem, label in (
        ("region_360", "pretrial_responder_maps_baseline", "Run-baseline power: slope t"),
        ("pair_180", "pretrial_responder_maps_kernel_drop", "Token-kernel drop: slope t"),
    ):
        rep_maps = ss_plot.filter_rows(maps, representation=rep)
        if not rep_maps.empty:
            rows = ss_plot.cluster_map_rows(rep_maps, "target", "t", groups)
            written += surface.save_surface_map(out, stem, rows, surfaces, sources, label)
    return written


def render_regional_figures(
    layout: Layout, naming: pd.DataFrame, out: Path, surfaces, sources
) -> list[Path]:
    """Render token-response figures."""
    written: list[Path] = []
    if layout.table("token_kernels", "regional_kernels_summary.tsv").exists():
        written += list(token_response_figure(layout, out))
    if layout.table("token_kernels", "sentinel_kernels.tsv").exists():
        written += list(token_response_eye_check_figure(layout, out))
    if layout.table("token_kernels", "pc_lead_slopes.tsv").exists():
        written += list(choice_evidence_periods_figure(layout, naming, out))
    if layout.table("after_error", "differences.tsv").exists():
        written += list(theta_after_error_figure(layout, out, surfaces, sources))
        written += list(components_after_error_figure(layout, out))
    if layout.table("previous_hand", "carryover_and_choice.tsv").exists():
        written += list(previous_hand_carryover_figure(layout, out, surfaces, sources))
    if layout.table("individual_diffs", "confirmatory_correlations.tsv").exists():
        written += list(responder_associations_figure(layout, out))
    if layout.table("individual_diffs", "regional_pretrial_correlations.tsv").exists():
        written += pretrial_responder_maps_figures(layout, out, surfaces, sources)
    return written
