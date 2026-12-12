"""Whole-cortex, paired-hemisphere, component, and sentinel token-sensitivity kernels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import (
    attach_cluster_p,
    cluster_p_adjust,
    grouped_p_adjust,
    window_mask,
)
import numpy as np
import pandas as pd

from meg_tokens.analysis.lateralization import (
    cluster_rows,
    curve_table,
    one_sample_table,
    roi_columns,
    roi_means,
)
from meg_tokens.analysis.trials import join_stage1_token_times, nearest_samples
from meg_tokens.behavior.math.inference import (
    finite_mean,
    ols_beta,
    root_mean_square,
    within_participant_ci95,
)
from meg_tokens.behavior.math.probability import TOTAL_TOKENS
from meg_tokens.behavior.schema import parse_token_directions
from meg_tokens.core import constants as const


def _following_columns(
    e_all: np.ndarray, d_signed: np.ndarray, k: int, is_fast: bool, end_s: float
) -> list[float]:
    """Signed directions of following tokens inside the window plus Fast-burst net sum."""
    indiv: list[float] = []
    burst_net = 0.0
    limit = e_all[k] + end_s + const.WINDOW_TOL_S
    for j in range(k + 1, TOTAL_TOKENS):
        if e_all[j] > limit:
            break
        if is_fast and e_all[j] > 0.0:
            burst_net += float(d_signed[j])
        else:
            indiv.append(float(d_signed[j]))
    cap = const.TOKEN_KERNEL_MAX_FOLLOWING_SLOTS
    if len(indiv) > cap:
        raise ValueError(f"Found {len(indiv)} following tokens in window; cap is {cap}.")
    indiv.extend([0.0] * (cap - len(indiv)))
    return [*indiv, burst_net]


def prepare_token_events(
    trials: pd.DataFrame,
    behavior_by_run: Mapping[tuple[str, int], pd.DataFrame],
    times: np.ndarray,
    *,
    shift_s: float = 0.0,
) -> dict[str, Any]:
    """Build focal token events, periods, and following-token design on the press clock."""
    joined = join_stage1_token_times(trials, behavior_by_run)
    usable = (
        trials.eval(const.ELIGIBLE_QUERY).to_numpy(dtype=bool)
        & trials["condition"].isin(const.TASK_CONDITIONS).to_numpy(dtype=bool)
        & trials["choice_side"].isin(const.SIDE_NAMES).to_numpy(dtype=bool)
        & trials["design_time_alignment_valid"].astype(bool).to_numpy(dtype=bool)
        & (~trials["token_log_short"].astype(bool)).to_numpy(dtype=bool)
        & np.isfinite(pd.to_numeric(trials["motor_baseline_ms"], errors="coerce").to_numpy(float))
        & joined["tTime"].notna().to_numpy(dtype=bool)
        & np.isfinite(joined["tEnterTarget"].to_numpy(dtype=float))
    )
    step = float(np.median(np.diff(times)))
    start, end = const.TOKEN_KERNEL_WINDOW_S
    lags = np.round(start + np.arange(round((end - start) / step) + 1) * step, 6)
    t_min, t_max, tol = float(times[0]), float(times[-1]), const.WINDOW_TOL_S

    trial_rows: list[int] = []
    token_s: list[float] = []
    design_rows: list[list[float]] = []
    period_flags: dict[str, list[bool]] = {p: [] for p in const.TOKEN_KERNEL_PERIODS}
    n_epoch_excluded = 0
    for row_idx in np.flatnonzero(usable):
        row = joined.iloc[row_idx]
        dirs_raw = parse_token_directions(row["token_directions"])
        t_time = row["tTime"]
        if len(dirs_raw) != TOTAL_TOKENS or len(t_time) != TOTAL_TOKENS:
            continue
        d_signed = np.where(np.asarray(dirs_raw) == 1, 1.0, -1.0)
        e_all = (np.asarray(t_time, dtype=float) - float(row["tEnterTarget"])) / 1000.0
        is_fast = str(row["condition"]) == const.FAST_CONDITION
        hand_sign = 1.0 if int(row["choice_side"]) == 1 else -1.0
        commit_rel = -float(row["motor_baseline_ms"]) / 1000.0 + float(shift_s)
        lead_before = np.concatenate([[0.0], np.cumsum(d_signed[:-1])])
        for k in range(TOTAL_TOKENS):
            e_k = float(e_all[k])
            if is_fast and e_k > 0.0:
                continue
            if e_k + start < t_min - tol or e_k + end > t_max + tol:
                n_epoch_excluded += 1
                continue
            follow = _following_columns(e_all, d_signed, k, is_fast, end)
            trial_rows.append(int(row_idx))
            token_s.append(e_k)
            design_rows.append(
                [float(d_signed[k]), hand_sign, float(lead_before[k]), float(is_fast), *follow]
            )
            period_flags["pre"].append(e_k < commit_rel)
            period_flags["post"].append(e_k >= commit_rel)
            period_flags["post_premove"].append(
                commit_rel <= e_k <= -const.TOKEN_KERNEL_PREMOVE_MARGIN_S
            )
            period_flags["after_press_slow"].append((not is_fast) and (e_k > 0.0))

    n_cols = 4 + const.TOKEN_KERNEL_MAX_FOLLOWING_SLOTS + 1
    design = np.asarray(design_rows, dtype=float) if design_rows else np.empty((0, n_cols))
    return {
        "trial_row": np.asarray(trial_rows, dtype=int),
        "token_s": np.asarray(token_s, dtype=float),
        "lags": lags,
        "design": design,
        "periods": {p: np.asarray(flags, dtype=bool) for p, flags in period_flags.items()},
        "start_s": float(times[0]),
        "step_s": step,
        "edge": tol / step,
        "n_epoch_excluded": n_epoch_excluded,
    }


def subtract_press_mean(values: np.ndarray, trials: pd.DataFrame) -> np.ndarray:
    """Subtract each speed x chosen-hand press-locked mean across primary-eligible trials."""
    arr = np.asarray(values, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    for query in const.FIT_GROUP_QUERIES.values():
        mask = trials.eval(query).to_numpy(dtype=bool)
        if mask.any():
            out[mask] = arr[mask] - finite_mean(arr[mask], axis=0)
    return out


def prepare_eye_covariates(
    sentinels: Mapping[str, np.ndarray],
    trials: pd.DataFrame,
    events: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Press-corrected per-token VEOG/HEOG RMS and lag-matched signed HEOG/VEOG."""
    n_events, n_lags = len(events["trial_row"]), len(events["lags"])
    if n_events == 0:
        return {"rms": np.empty((0, 2)), "signed": np.empty((0, n_lags, 2))}
    sampling = {
        "start_s": events["start_s"],
        "step_s": events["step_s"],
        "wanted_s": events["token_s"][:, None] + events["lags"][None, :],
        "edge": events["edge"],
    }
    corr = {
        name: subtract_press_mean(sentinels[name], trials)
        for name in const.TOKEN_KERNEL_EYE_CHANNELS
    }
    tok = {name: nearest_samples(corr[name][events["trial_row"]], **sampling) for name in corr}
    return {
        "rms": root_mean_square([tok["veog"], tok["heog"]]),
        "signed": np.stack([tok["heog"], tok["veog"]], axis=-1),
    }


def _drop_constant_nuisance(predictors: np.ndarray) -> np.ndarray:
    """Keep focal column 0 and every nuisance column with non-zero spread."""
    keep = [0] + [j for j in range(1, predictors.shape[1]) if np.ptp(predictors[:, j]) > 0.0]
    return predictors[:, keep]


def _fit_period_ols(
    y_tokens: np.ndarray,
    base_design: np.ndarray,
    eye_rms: np.ndarray | None = None,
    eye_signed: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Fit focal token slope across lags with complete-window filtering and rank check."""
    n_lags, n_targets = y_tokens.shape[1], y_tokens.shape[2]
    complete = np.isfinite(y_tokens).all(axis=(1, 2)) & np.isfinite(base_design).all(axis=1)
    if eye_rms is not None and eye_signed is not None:
        complete &= np.isfinite(eye_rms).all(axis=1) & np.isfinite(eye_signed).all(axis=(1, 2))
    n_retained = int(complete.sum())
    n_excluded = int((~complete).sum())
    if n_retained < 3:
        return np.full((n_lags, n_targets), np.nan, dtype=float), n_retained, n_excluded
    y_ok, x_ok = y_tokens[complete], base_design[complete]
    if eye_rms is None or eye_signed is None:
        return ols_beta(y_ok, _drop_constant_nuisance(x_ok)), n_retained, n_excluded
    static = np.column_stack([x_ok, eye_rms[complete]])
    signed_ok = eye_signed[complete]
    betas = np.empty((n_lags, n_targets), dtype=float)
    for lag_i in range(n_lags):
        pred = _drop_constant_nuisance(np.column_stack([static, signed_ok[:, lag_i, :]]))
        betas[lag_i] = ols_beta(y_ok[:, lag_i, :], pred)
    return betas, n_retained, n_excluded


def subject_token_kernels(
    values: np.ndarray,
    trials: pd.DataFrame,
    events: Mapping[str, Any],
    *,
    eye_covariates: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Press-correct ``values`` ``(trials, times, targets)`` and fit period token kernels."""
    corrected = subtract_press_mean(values, trials)
    n_lags, n_targets = len(events["lags"]), corrected.shape[2]
    betas: dict[str, np.ndarray] = {}
    n_events: dict[str, int] = {}
    n_corr_excluded: dict[str, int] = {}
    for period in const.TOKEN_KERNEL_PERIODS:
        p_mask = events["periods"][period]
        if not p_mask.any():
            betas[period] = np.full((n_lags, n_targets), np.nan, dtype=float)
            n_events[period] = 0
            n_corr_excluded[period] = 0
            continue
        sampling = {
            "start_s": events["start_s"],
            "step_s": events["step_s"],
            "wanted_s": events["token_s"][p_mask, None] + events["lags"][None, :],
            "edge": events["edge"],
        }
        y_tok = nearest_samples(corrected[events["trial_row"][p_mask]], **sampling)
        rms = eye_covariates["rms"][p_mask] if eye_covariates is not None else None
        signed = eye_covariates["signed"][p_mask] if eye_covariates is not None else None
        b_arr, n_ret, n_exc = _fit_period_ols(y_tok, events["design"][p_mask], rms, signed)
        betas[period], n_events[period], n_corr_excluded[period] = b_arr, n_ret, n_exc
    return {
        "betas": betas,
        "n_events": n_events,
        "n_correction_excluded": n_corr_excluded,
        "n_epoch_excluded": int(events["n_epoch_excluded"]),
    }


def _period_contrasts(betas: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Build the five token-kernel contrasts from the four period arrays."""
    return {
        "pre": betas["pre"],
        "post_premove": betas["post_premove"],
        "after_press_slow": betas["after_press_slow"],
        "pre_minus_post": betas["pre"] - betas["post"],
        "pre_minus_post_premove": betas["pre"] - betas["post_premove"],
    }


def _period_curves(
    betas: Mapping[str, np.ndarray],
    res: Mapping[str, Any],
    lags: np.ndarray,
    targets: Sequence[str],
    prefix: Mapping[str, Any],
    *,
    target_col: str = "target",
) -> pd.DataFrame:
    """Period curves with within-participant 95% CIs across the four token periods."""
    stack = np.stack([betas[p] for p in const.TOKEN_KERNEL_PERIODS], axis=1)
    n_ep = int(np.sum(res["n_epoch_excluded"]))
    rows: list[pd.DataFrame] = []
    for t_i, target in enumerate(targets):
        vals = stack[..., t_i]
        half = within_participant_ci95(vals)
        mean = finite_mean(vals, axis=0)
        for p_i, period in enumerate(const.TOKEN_KERNEL_PERIODS):
            rows.append(
                pd.DataFrame(
                    {
                        **prefix,
                        target_col: target,
                        "period": period,
                        "lag_s": lags,
                        "n_subjects": np.isfinite(vals[:, p_i]).sum(axis=0).astype(int),
                        "mean_n_events": float(np.mean(res["n_events"][period])),
                        "n_epoch_excluded": n_ep,
                        "n_correction_excluded": int(np.sum(res["n_correction_excluded"][period])),
                        "mean_beta": mean[p_i],
                        "ci95_low": mean[p_i] - half[p_i],
                        "ci95_high": mean[p_i] + half[p_i],
                    }
                )
            )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _contrast_and_drop_frames(
    betas: Mapping[str, np.ndarray],
    res: Mapping[str, Any],
    lags: np.ndarray,
    drop_mask: np.ndarray,
    targets: Sequence[str],
    prefix: Mapping[str, Any],
    *,
    include_curves: bool,
) -> tuple[list[pd.DataFrame], pd.DataFrame, np.ndarray]:
    """Contrast curves (when requested) and 0-0.5 s ``pre_minus_post_premove`` scalar table."""
    contrasts = _period_contrasts(betas)
    n_ep = int(np.sum(res["n_epoch_excluded"]))
    n_corr = int(
        np.sum(res["n_correction_excluded"]["pre"])
        + np.sum(res["n_correction_excluded"]["post_premove"])
    )
    curves: list[pd.DataFrame] = []
    if include_curves:
        for cname in ("pre_minus_post", "pre_minus_post_premove"):
            for t_i, target in enumerate(targets):
                head = {**prefix, "target": target, "period": "", "contrast": cname}
                frame = curve_table(contrasts[cname][..., t_i], lags, head, "mean_beta")
                curves.append(
                    frame.rename(columns={"time_s": "lag_s"}).assign(
                        n_epoch_excluded=n_ep, n_correction_excluded=n_corr
                    )
                )
    w0, w1 = const.TOKEN_KERNEL_DROP_WINDOW_S
    drop_val = finite_mean(contrasts["pre_minus_post_premove"][:, drop_mask, :], axis=1)
    head = {
        **prefix,
        "period": "",
        "contrast": "pre_minus_post_premove",
        "window_start_s": w0,
        "window_end_s": w1,
    }
    scalar = one_sample_table(drop_val, targets, head, "mean_beta", "target").assign(
        n_epoch_excluded=n_ep, n_correction_excluded=n_corr
    )
    return curves, scalar, drop_val


def _participant_drop_rows(
    subjects: Sequence[str],
    band: str,
    representation: str,
    targets: Sequence[str],
    drop_arr: np.ndarray,
    res: Mapping[str, Any],
) -> pd.DataFrame:
    """Per-participant 0-0.5 s ``pre - post_premove`` kernel drop rows."""
    w0, w1 = const.TOKEN_KERNEL_DROP_WINDOW_S
    n_sub, n_tgt = drop_arr.shape
    return pd.DataFrame(
        {
            "subject": np.repeat(subjects, n_tgt),
            "band": band,
            "representation": representation,
            "target": np.tile(list(targets), n_sub),
            "value": drop_arr.ravel(),
            "n_pre": np.repeat(np.asarray(res["n_events"]["pre"], dtype=int), n_tgt),
            "n_post": np.repeat(np.asarray(res["n_events"]["post_premove"], dtype=int), n_tgt),
            "window_start_s": w0,
            "window_end_s": w1,
        }
    )


def _pc_kernel_outputs(
    pc_by_band: Mapping[str, Mapping[str, Any]],
    lags: np.ndarray,
    drop_mask: np.ndarray,
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    cluster_kw: Mapping[str, Any],
) -> tuple[pd.DataFrame, list[pd.DataFrame], list[pd.DataFrame]]:
    """Replicated component temporal clusters, period/contrast curves, and 0-0.5 s drop."""
    cl_rows: list[dict[str, Any]] = []
    curves: list[pd.DataFrame] = []
    scalars: list[pd.DataFrame] = []
    for band, comps in replicated.items():
        if not comps or band not in pc_by_band:
            continue
        res = pc_by_band[band]
        idx = [c - 1 for c in comps]
        signs = np.array([display_signs.get((band, c), 1.0) for c in comps], dtype=float)
        betas = {p: res["betas"][p][..., idx] * signs for p in const.TOKEN_KERNEL_PERIODS}
        contrasts = _period_contrasts(betas)
        labels = [f"PC{c}" for c in comps]
        prefix = {"band": band, "representation": "pc", "model": const.TOKEN_KERNEL_MODEL}
        for c_i, comp in enumerate(comps):
            for cname, arr in contrasts.items():
                head = {
                    "band": band,
                    "component": comp,
                    "contrast": cname,
                    "model": const.TOKEN_KERNEL_MODEL,
                }
                cl_rows += cluster_rows(arr[..., c_i], lags, head, **cluster_kw)
        curves.append(_period_curves(betas, res, lags, labels, prefix).assign(contrast=""))
        c_frames, sc_df, _ = _contrast_and_drop_frames(
            betas, res, lags, drop_mask, labels, prefix, include_curves=True
        )
        curves.extend(c_frames)
        scalars.append(sc_df)
    pc_clusters = (
        cluster_p_adjust(
            pd.DataFrame(cl_rows).rename(columns={"mean_diff": "mean_beta"}),
            ["band", "component"],
            ["contrast", "model"],
        )
        if cl_rows
        else pd.DataFrame()
    )
    return pc_clusters, curves, scalars


def token_kernel_tables(
    by_band: Mapping[str, Mapping[str, Any]],
    sentinel_res: Mapping[str, Any],
    lags: np.ndarray,
    subjects: Sequence[str],
    sources: Sequence[str],
    stems: Sequence[str],
    adj_360: Any,
    adj_180: Any,
    stream: str,
    *,
    pc_by_band: Mapping[str, Mapping[str, Any]] | None = None,
    replicated: Mapping[str, Sequence[int]] | None = None,
    display_signs: Mapping[tuple[str, int], float] | None = None,
    seed: int = const.TOKEN_KERNEL_SEED,
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS,
    n_jobs: int = 1,
) -> dict[str, pd.DataFrame]:
    """Group token-sensitivity kernel clusters, summaries, participant drops, and sentinels."""
    cluster_kw = {
        "seed_seq": np.random.SeedSequence(seed),
        "n_jobs": n_jobs,
        "n_permutations": n_permutations,
    }
    drop_mask = window_mask(lags, const.TOKEN_KERNEL_DROP_WINDOW_S, tol=const.WINDOW_TOL_S)
    rois = {
        name: cols
        for name, cols in roi_columns(stems, const.REGIONAL_ROI_STEMS).items()
        if cols.size
    }
    roi_names, half = list(rois), len(sources) // 2
    reg_clusters: list[dict[str, Any]] = []
    curves: list[pd.DataFrame] = []
    scalars: list[pd.DataFrame] = []
    drops: list[pd.DataFrame] = []

    for band, res in by_band.items():
        b_360 = res["betas"]
        b_180 = {p: arr[..., :half] - arr[..., half:] for p, arr in b_360.items()}
        b_roi = {p: roi_means(arr, rois) for p, arr in b_180.items()}
        for rep, betas, labels, adj in (
            ("region_360", b_360, sources, adj_360),
            ("pair_180", b_180, stems, adj_180),
        ):
            prefix = {"band": band, "representation": rep, "model": const.TOKEN_KERNEL_MODEL}
            for cname, arr in _period_contrasts(betas).items():
                reg_clusters += cluster_rows(
                    arr,
                    lags,
                    {**prefix, "contrast": cname},
                    adjacency=adj,
                    space_labels=labels,
                    **cluster_kw,
                )
            _, sc_df, drop_val = _contrast_and_drop_frames(
                betas, res, lags, drop_mask, labels, prefix, include_curves=False
            )
            scalars.append(sc_df)
            drops.append(_participant_drop_rows(subjects, band, rep, labels, drop_val, res))
        roi_prefix = {"band": band, "representation": "roi_pair", "model": const.TOKEN_KERNEL_MODEL}
        curves.append(_period_curves(b_roi, res, lags, roi_names, roi_prefix).assign(contrast=""))
        c_frames, sc_roi, roi_drop = _contrast_and_drop_frames(
            b_roi, res, lags, drop_mask, roi_names, roi_prefix, include_curves=True
        )
        curves.extend(c_frames)
        scalars.append(sc_roi)
        drops.append(_participant_drop_rows(subjects, band, "roi_pair", roi_names, roi_drop, res))

    pc_clusters = pd.DataFrame()
    if pc_by_band and replicated:
        pc_clusters, pc_curves, pc_scalars = _pc_kernel_outputs(
            pc_by_band, lags, drop_mask, replicated, display_signs or {}, cluster_kw
        )
        curves.extend(pc_curves)
        scalars.extend(pc_scalars)

    clusters_df = cluster_p_adjust(
        pd.DataFrame(reg_clusters).rename(columns={"mean_diff": "mean_beta"}),
        ["band"],
        ["representation", "contrast", "model"],
    )
    scalars_df = pd.concat(scalars, ignore_index=True)
    spatial = scalars_df["representation"].isin(("region_360", "pair_180"))
    sp_df = grouped_p_adjust(
        scalars_df.loc[spatial], ["band", "representation", "model"], q_col="q_fdr"
    )
    drop_cl = clusters_df.loc[clusters_df["contrast"].eq("pre_minus_post_premove")]
    sp_df = attach_cluster_p(sp_df, drop_cl, "target", ["band", "representation", "model"])
    non_sp = grouped_p_adjust(scalars_df.loc[~spatial], ["representation", "model"], q_col="q_fdr")
    sentinel_df = _period_curves(
        sentinel_res["betas"],
        sentinel_res,
        lags,
        const.SENTINEL_NAMES,
        {"stream": stream},
        target_col="sentinel",
    )
    return {
        "regional_kernels_clusters": clusters_df,
        "pc_kernels_clusters": pc_clusters,
        "regional_kernels_summary": pd.concat([*curves, sp_df, non_sp], ignore_index=True),
        "participant_kernel_drop": pd.concat(drops, ignore_index=True),
        "sentinel_kernels": sentinel_df,
    }


__all__ = [
    "prepare_eye_covariates",
    "prepare_token_events",
    "subject_token_kernels",
    "subtract_press_mean",
    "token_kernel_tables",
]
