"""Whole-cortex regional power analyses: tonic baselines, feedback responses, and pre-press DT."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import (
    attach_cluster_p,
    cluster_p_adjust,
    grouped_p_adjust,
    project_basis,
    window_mask,
)
import numpy as np
import pandas as pd
from scipy import stats

from meg_tokens.analysis.lateralization import (
    cluster_rows,
    curve_table,
    fit_log_dt_slope,
    one_sample_table,
    pc_alignment_table,
    roi_columns,
)
from meg_tokens.analysis.state_space_stats import block_order_adjusted_summary
from meg_tokens.analysis.trials import join_stage1_token_times
from meg_tokens.behavior.math.inference import within_participant_ci95
from meg_tokens.behavior.math.probability import decisive_token_index
from meg_tokens.behavior.schema import parse_token_directions
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name

_ORDER_SUMMARY_KEYS = ("mean", "ci95_low", "ci95_high", "t", "p")
DECISIVE_CONTRAST_KEYS = (
    (False, "error_minus_correct_unadjusted"),
    (False, "error_minus_correct_adjusted"),
    (True, "error_minus_correct_adjusted"),
)
_ROI_GROUPS = {
    **const.PLANNED_ROI_STEMS,
    "operculum_control": const.OPERCULUM_CONTROL_STEMS,
}
_ROI_MAP = {stem: name for name, stems in _ROI_GROUPS.items() for stem in stems}

_PREPRESS_SUMMARY_COLUMNS = [
    "band",
    "target",
    "target_type",
    "roi_group",
    "window_s",
    "n_subjects",
    "mean_beta_logdt",
    "ci95_low",
    "ci95_high",
    "t",
    "p",
    "q_fdr",
    "cohens_dz",
    "cluster_p",
    "cluster_q_fdr",
]


def rois_360(sources: Sequence[str], *, frontal_theta: bool = False) -> dict[str, np.ndarray]:
    """Bilateral 360-parcel indices for planned cortical regions plus operculum control."""
    stems = [source.split("_")[1] for source in sources]
    regions = {
        **roi_columns(stems),
        "operculum_control": np.flatnonzero(np.isin(stems, const.OPERCULUM_CONTROL_STEMS)),
    }
    if not frontal_theta:
        return regions
    frontal = np.flatnonzero(np.isin(stems, const.FRONTAL_THETA_ROI_STEMS))
    return {"frontal_theta": frontal, **regions}


def _nanmean(values: np.ndarray, axis: int) -> np.ndarray:
    """NaN-safe mean that returns NaN instead of warning on all-NaN slices."""
    count = np.isfinite(values).sum(axis=axis)
    denom = np.where(count > 0, count, np.nan)
    return np.nansum(values, axis=axis) / denom


def _solve_ols_slope(
    design: np.ndarray,
    predictors: np.ndarray,
    mask: np.ndarray,
    target: np.ndarray,
    *,
    min_grp: int = 0,
) -> np.ndarray:
    """Return the first predictor's OLS slope on ``target`` for rows in ``mask``."""
    n_obs = int(mask.sum())
    design_sub = design[mask]
    if min_grp:
        n_zero = int((predictors[mask, 0] == 0).sum())
        n_one = int((predictors[mask, 0] == 1).sum())
        if min(n_zero, n_one) < min_grp:
            return np.full(target.shape[1:], np.nan)
    if n_obs <= design_sub.shape[1] + 1:
        return np.full(target.shape[1:], np.nan)
    rank_full = np.linalg.matrix_rank(design_sub)
    rank_reduced = np.linalg.matrix_rank(np.delete(design_sub, 1, axis=1))
    if rank_full == rank_reduced:
        return np.full(target.shape[1:], np.nan)
    flat_target = target.reshape(n_obs, -1)
    coef = np.linalg.lstsq(design_sub, flat_target, rcond=None)[0][1]
    return coef.reshape(target.shape[1:])


def _ols_beta(y: np.ndarray, x: np.ndarray, *, min_grp: int = 0) -> np.ndarray:
    """Fit OLS with intercept on ``y`` (2D or 3D) and return the first predictor's slope."""
    is_2d = y.ndim == 2
    predictors = x[:, None] if x.ndim == 1 else x
    y3 = y[:, None, :] if is_2d else y
    x_ok = np.isfinite(predictors).all(axis=1)
    design = np.column_stack([np.ones(len(predictors)), predictors])
    all_finite = x_ok & np.isfinite(y3).all(axis=(1, 2))
    if all_finite.sum() == x_ok.sum():
        out = _solve_ols_slope(design, predictors, all_finite, y3[all_finite], min_grp=min_grp)
    else:
        rows = []
        for t_idx in range(y3.shape[1]):
            mask = x_ok & np.isfinite(y3[:, t_idx]).all(axis=1)
            rows.append(
                _solve_ols_slope(design, predictors, mask, y3[mask, t_idx], min_grp=min_grp)
            )
        out = np.stack(rows)
    return out[0] if is_2d else out


def _eog_rms(traces: Sequence[np.ndarray], win_mask: np.ndarray) -> np.ndarray:
    """Per-trial RMS across ``win_mask`` for a sequence of EOG sentinel arrays."""
    return np.column_stack([np.sqrt(_nanmean(trace[:, win_mask] ** 2, axis=1)) for trace in traces])


def _spatiotemporal_clusters(
    by_band: Mapping[str, np.ndarray],
    times: np.ndarray,
    extra: dict[str, Any],
    mean_col: str,
    sources: Sequence[str],
    adj_360: Any,
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
) -> pd.DataFrame:
    """Run 3D spatiotemporal cluster tests per band and BH-adjust across bands."""
    rows: list[dict[str, Any]] = []
    for band, arr in by_band.items():
        prefix = {"band": band, **extra}
        rows += cluster_rows(
            arr, times, prefix, seed_seq, n_jobs, adjacency=adj_360, space_labels=sources
        )
    df = pd.DataFrame(rows).rename(columns={"mean_diff": mean_col})
    if df.empty:
        return df
    return cluster_p_adjust(df, ["band"])


def _tonic_subject_diffs(
    values: np.ndarray, splits: Sequence[tuple[str, np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_subjects, n_features = len(splits), values.shape[1]
    diffs = np.full((n_subjects, n_features), np.nan)
    within_sd = np.full((n_subjects, n_features), np.nan)
    within_pair = np.full((n_subjects, n_features), np.nan)
    for idx, (_, fast_idx, slow_idx) in enumerate(splits):
        fast_vals, slow_vals = values[fast_idx], values[slow_idx]
        diffs[idx] = fast_vals.mean(axis=0) - slow_vals.mean(axis=0)
        dof = max(len(fast_idx) - 1, 0) + max(len(slow_idx) - 1, 0)
        if dof > 0:
            ss_fast = ((fast_vals - fast_vals.mean(axis=0)) ** 2).sum(axis=0)
            ss_slow = ((slow_vals - slow_vals.mean(axis=0)) ** 2).sum(axis=0)
            within_sd[idx] = np.sqrt((ss_fast + ss_slow) / dof)
        pair_diffs = [
            np.abs(group_vals[i_run] - group_vals[j_run])
            for group_vals in (fast_vals, slow_vals)
            for i_run in range(len(group_vals))
            for j_run in range(i_run + 1, len(group_vals))
        ]
        if pair_diffs:
            within_pair[idx] = np.mean(pair_diffs, axis=0)
    return diffs, within_sd, within_pair


def _tonic_run_perm_p(
    values: np.ndarray,
    splits: Sequence[tuple[str, np.ndarray, np.ndarray]],
    diffs: np.ndarray,
    seed_seq: np.random.SeedSequence,
) -> np.ndarray:
    n_features = values.shape[1]
    n_valid = np.isfinite(diffs).sum(axis=0)
    valid_feat = n_valid >= 2
    if not valid_feat.any():
        return np.full(n_features, np.nan)
    n_perm = const.CLUSTER_N_PERMUTATIONS
    rng = np.random.default_rng(seed_seq.spawn(1)[0])
    sum_perm = np.zeros((n_perm, n_features))
    sum_sq_perm = np.zeros((n_perm, n_features))
    for idx, (_, fast_idx, slow_idx) in enumerate(splits):
        weights = np.r_[
            np.full(len(fast_idx), 1.0 / len(fast_idx)),
            np.full(len(slow_idx), -1.0 / len(slow_idx)),
        ]
        weight_mat = np.broadcast_to(weights, (n_perm, weights.size))
        run_vals = values[np.r_[fast_idx, slow_idx]]
        safe_vals = np.where(np.isfinite(diffs[idx])[None, :], run_vals, 0.0)
        draws = rng.permuted(weight_mat, axis=1) @ safe_vals
        sum_perm = sum_perm + draws
        sum_sq_perm = sum_sq_perm + draws * draws
    n_use = np.where(valid_feat, n_valid, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_perm = sum_perm / n_use
        var_perm = np.maximum((sum_sq_perm - n_use * mean_perm**2) / (n_use - 1.0), 0.0)
        t_perm = np.where(
            var_perm > 0,
            mean_perm / np.sqrt(var_perm / n_use),
            np.where(mean_perm == 0, 0.0, np.inf),
        )
        t_obs = _nanmean(diffs, axis=0) / (np.nanstd(diffs, axis=0, ddof=1) / np.sqrt(n_use))
    hits = np.sum(np.abs(t_perm) >= np.abs(t_obs), axis=0)
    return np.where(valid_feat & np.isfinite(t_obs), (1.0 + hits) / (n_perm + 1.0), np.nan)


def _evaluate_tonic_target(
    values: np.ndarray,
    splits: Sequence[tuple[str, np.ndarray, np.ndarray]],
    targets: Sequence[Any],
    prefix: dict[str, Any],
    target_col: str,
    mean_col: str,
    first_condition: Mapping[str, str],
    seed_seq: np.random.SeedSequence,
    *,
    add_roi_group: bool = False,
    subject_target_type: str | None = None,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame | None]:
    """Compute participant Fast - Slow run diffs, run-label permutation, and block-order fit."""
    subjects = [sub for sub, _, _ in splits]
    diffs, within_sd, within_pair = _tonic_subject_diffs(values, splits)
    excess = np.abs(diffs) - within_pair
    p_perm = _tonic_run_perm_p(values, splits, diffs, seed_seq)
    table = one_sample_table(diffs, targets, prefix, mean_col, target_col).rename(
        columns={"t": "t_paired", "p": "p_paired"}
    )
    if add_roi_group:
        roi_groups = [_ROI_MAP.get(str(target).split("_")[1], "") for target in targets]
        table.insert(table.columns.get_loc(target_col) + 1, "roi_group", roi_groups)
    with np.errstate(invalid="ignore", divide="ignore"):
        exceeds_test = stats.ttest_1samp(
            excess, 0.0, axis=0, nan_policy="omit", alternative="greater"
        )
    order_df = pd.DataFrame(
        [
            block_order_adjusted_summary(diffs[:, col_idx], subjects, first_condition)
            for col_idx in range(values.shape[1])
        ]
    )
    table["p_run_perm"] = p_perm
    table["mean_within_speed_sd"] = _nanmean(within_sd, axis=0)
    table["mean_abs_diff_minus_within_pair"] = _nanmean(excess, axis=0)
    table["p_exceeds_within"] = np.asarray(exceeds_test.pvalue, dtype=float)
    for key in _ORDER_SUMMARY_KEYS:
        table[f"order_adj_{key}"] = order_df[key].to_numpy(dtype=float)

    subject_df: pd.DataFrame | None = None
    if subject_target_type is not None:
        n_subjects, n_features = len(splits), values.shape[1]
        first_conds = [first_condition[sub] for sub in subjects]
        subject_df = pd.DataFrame(
            {
                "band": prefix["band"],
                "target_type": subject_target_type,
                "filter_mode": prefix["filter_mode"],
                "target": np.repeat([str(target) for target in targets], n_subjects),
                "subject": np.tile(subjects, n_features),
                "first_condition": np.tile(first_conds, n_features),
                "diff": diffs.T.ravel(),
                "within_speed_sd": within_sd.T.ravel(),
                "within_pair_diff": within_pair.T.ravel(),
                "abs_diff_minus_within_pair": excess.T.ravel(),
            }
        )
    return diffs, table, subject_df


def _adjust_tonic_frames(frames: list[pd.DataFrame], group_cols: list[str]) -> pd.DataFrame:
    """Concatenate tonic frames and BH-adjust both run-permutation and block-order p-values."""
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = grouped_p_adjust(df, group_cols, p_col="p_run_perm", q_col="q_fdr")
    return grouped_p_adjust(df, group_cols, p_col="order_adj_p", q_col="order_adj_q_fdr")


def _tonic_mode_splits(
    subjects_col: np.ndarray, conditions_col: np.ndarray, keep: np.ndarray
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    splits: list[tuple[str, np.ndarray, np.ndarray]] = []
    for sub in dict.fromkeys(subjects_col[keep]):
        fast_idx = np.flatnonzero(
            keep & (subjects_col == sub) & (conditions_col == const.FAST_CONDITION)
        )
        slow_idx = np.flatnonzero(
            keep & (subjects_col == sub) & (conditions_col == const.SLOW_CONDITION)
        )
        if fast_idx.size and slow_idx.size:
            splits.append((sub, fast_idx, slow_idx))
    return splits


def _tonic_band_step(
    y_reg: np.ndarray,
    splits: Sequence[tuple[str, np.ndarray, np.ndarray]],
    prefix: dict[str, Any],
    sources: Sequence[str],
    rois: Mapping[str, np.ndarray],
    pc_spec: tuple[list[int], list[int], np.ndarray, np.ndarray] | None,
    first_condition: Mapping[str, str],
    adj_360: Any,
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
) -> tuple[
    list[dict[str, Any]], pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[pd.DataFrame]
]:
    diffs, reg_df, _ = _evaluate_tonic_target(
        y_reg,
        splits,
        sources,
        prefix,
        "target",
        "mean_diff_log10",
        first_condition,
        seed_seq,
        add_roi_group=True,
    )
    cl_rows = cluster_rows(
        diffs,
        None,
        {"band": prefix["band"], "filter_mode": prefix["filter_mode"]},
        seed_seq,
        n_jobs,
        adjacency=adj_360,
        space_labels=sources,
    )
    y_roi = np.column_stack([_nanmean(y_reg[:, cols], axis=1) for cols in rois.values()])
    _, roi_df, roi_sub_df = _evaluate_tonic_target(
        y_roi,
        splits,
        list(rois),
        prefix,
        "roi_group",
        "mean_diff_log10",
        first_condition,
        seed_seq,
        subject_target_type="roi",
    )
    sub_frames = [roi_sub_df] if roi_sub_df is not None else []
    pc_df: pd.DataFrame | None = None
    if pc_spec is not None:
        comps, src_idx, weights, signs = pc_spec
        y_pc = project_basis(10.0 * y_reg[:, src_idx], weights, np.zeros(len(src_idx))) * signs
        _, pc_df, pc_sub_df = _evaluate_tonic_target(
            y_pc,
            splits,
            comps,
            prefix,
            "component",
            "mean_diff_db",
            first_condition,
            seed_seq,
            subject_target_type="pc",
        )
        if pc_sub_df is not None:
            sub_frames.append(pc_sub_df)
    return cl_rows, reg_df, roi_df, pc_df, sub_frames


def _tonic_pc_specs(
    bands: Sequence[str],
    source_pos: Mapping[str, int],
    components: Mapping[str, np.ndarray],
    sources_by_band: Mapping[str, Sequence[str]],
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
) -> dict[str, tuple[list[int], list[int], np.ndarray, np.ndarray]]:
    return {
        band: (
            list(replicated[band]),
            [source_pos[str(src)] for src in sources_by_band[band]],
            np.asarray(components[band], dtype=float)[[c - 1 for c in replicated[band]]],
            np.array([display_signs.get((band, c), 1.0) for c in replicated[band]]),
        )
        for band in bands
        if replicated.get(band)
    }


def tonic_baseline_tables(
    run_baselines: Mapping[str, Any],
    components: Mapping[str, np.ndarray],
    sources_by_band: Mapping[str, Sequence[str]],
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    first_condition: Mapping[str, str],
    adj_360: Any,
    seed: int = const.TONIC_SEED,
    n_jobs: int = 1,
) -> dict[str, pd.DataFrame]:
    """Run-level tonic Fast - Slow log10(B_run) on regions, ROIs, and replicated PCs."""
    b_lin = np.asarray(run_baselines["b_run_linear"], dtype=float)
    positive = b_lin > 0
    log_b = np.where(positive, np.log10(np.where(positive, b_lin, 1.0)), np.nan)
    subjects_col = np.asarray(run_baselines["subject"], dtype=str)
    conditions_col = np.asarray(run_baselines["condition"], dtype=str)
    n_go_col = np.asarray(run_baselines["n_go_trials"], dtype=int)
    bands = [str(band) for band in run_baselines["bands"]]
    sources = [str(source) for source in run_baselines["sources"]]
    rois = rois_360(sources)
    pc_specs = _tonic_pc_specs(
        bands, index_by_name(sources), components, sources_by_band, replicated, display_signs
    )
    seed_seq = np.random.SeedSequence(seed)
    n_below_min = int((n_go_col < const.RUN_BASELINE_MIN_TRIALS).sum())

    cluster_rows_all: list[dict[str, Any]] = []
    region_frames: list[pd.DataFrame] = []
    roi_frames: list[pd.DataFrame] = []
    pc_frames: list[pd.DataFrame] = []
    subject_frames: list[pd.DataFrame] = []
    for mode, min_go in (("all_runs", 0), ("min_10_go_trials", const.RUN_BASELINE_MIN_TRIALS)):
        keep = np.isin(conditions_col, const.TASK_CONDITIONS) & (n_go_col >= min_go)
        splits = _tonic_mode_splits(subjects_col, conditions_col, keep)
        for band_idx, band in enumerate(bands):
            prefix = {
                "band": band,
                "filter_mode": mode,
                "n_runs_total": int(keep.sum()),
                "n_runs_below_10": n_below_min,
            }
            cl_rows, reg_df, roi_df, pc_df, sub_frames = _tonic_band_step(
                log_b[:, band_idx, :],
                splits,
                prefix,
                sources,
                rois,
                pc_specs.get(band),
                first_condition,
                adj_360,
                seed_seq,
                n_jobs,
            )
            cluster_rows_all.extend(cl_rows)
            region_frames.append(reg_df)
            roi_frames.append(roi_df)
            if pc_df is not None:
                pc_frames.append(pc_df)
            subject_frames.extend(sub_frames)

    clusters_df = pd.DataFrame(cluster_rows_all).rename(columns={"mean_diff": "mean_diff_log10"})
    if not clusters_df.empty:
        clusters_df = cluster_p_adjust(clusters_df, ["band"], ["filter_mode"])
    regions_df = attach_cluster_p(
        _adjust_tonic_frames(region_frames, ["band", "filter_mode"]),
        clusters_df,
        "target",
        ["band", "filter_mode"],
    )
    return {
        "clusters": clusters_df,
        "regions": regions_df,
        "rois": _adjust_tonic_frames(roi_frames, ["band", "filter_mode"]),
        "pcs": _adjust_tonic_frames(pc_frames, ["filter_mode"]),
        "subjects": pd.concat(subject_frames, ignore_index=True)
        if subject_frames
        else pd.DataFrame(),
    }


def subject_feedback_prep(
    trials: pd.DataFrame,
    times: np.ndarray,
    sentinels: Mapping[str, np.ndarray],
    spd: np.ndarray,
    *,
    shift_s: float = 0.0,
) -> dict[str, Any]:
    """Trial masks, EOG covariates, and sentinel scalars/betas on the feedback lock."""
    w_curve = window_mask(times, const.FEEDBACK_CURVE_WINDOW_S, tol=const.WINDOW_TOL_S)
    w_cluster = window_mask(times, const.FEEDBACK_CLUSTER_WINDOW_S, tol=const.WINDOW_TOL_S)
    w_scalar = window_mask(times, const.FEEDBACK_SCALAR_WINDOW_S, tol=const.WINDOW_TOL_S)
    eog_traces = [sentinels["veog"], sentinels["heog"]]
    eog_cov = _eog_rms(eog_traces, w_cluster)
    cond_ok = trials["condition"].isin(const.TASK_CONDITIONS).to_numpy(dtype=bool)
    eligible = trials.eval(const.ELIGIBLE_QUERY).to_numpy(dtype=bool) & cond_ok
    eligible = eligible & trials["isCorrect"].notna().to_numpy(dtype=bool)
    is_err = (~trials["isCorrect"].fillna(True).astype(bool)).to_numpy(dtype=bool)
    err_eligible = (
        eligible & is_err & (trials["dt_ms"].to_numpy(dtype=float) > 0) & np.isfinite(spd)
    )

    x6_base = is_err[eligible].astype(float)[:, None]
    log_dt = np.log(trials.loc[err_eligible, "dt_ms"].to_numpy(dtype=float) / 1000.0)
    is_fast = trials.loc[err_eligible, "condition"].eq(const.FAST_CONDITION).to_numpy(dtype=float)
    x2_base = np.column_stack([spd[err_eligible], log_dt, is_fast])

    rim_scalar = [
        _nanmean(sentinels[key][:, w_scalar], axis=1) for key in ("rim_65_100", "rim_110_140")
    ]
    y_sentinels = np.column_stack([_eog_rms(eog_traces, w_scalar), *rim_scalar])
    sentinel_betas = {"beta_spd": _ols_beta(y_sentinels[err_eligible], x2_base)}
    if not shift_s:
        sentinel_betas["error_minus_correct"] = _ols_beta(y_sentinels[eligible], x6_base)

    return {
        "w_cv": w_curve,
        "t_cv": times[w_curve],
        "el": eligible,
        "err_el": err_eligible,
        "shift_s": float(shift_s),
        "el_err": eligible & is_err,
        "el_cor": eligible & ~is_err,
        "x6_base": x6_base,
        "x6_eog": np.column_stack([x6_base, eog_cov[eligible]]),
        "x2_base": x2_base,
        "x2_eog": np.column_stack([x2_base, eog_cov[err_eligible]]),
        "sentinels": sentinel_betas,
    }


def subject_feedback_band(
    power: np.ndarray,
    prep: Mapping[str, Any],
    rois_fb: Mapping[str, np.ndarray],
    basis: tuple[np.ndarray, np.ndarray, Sequence[int]] | None = None,
) -> dict[str, np.ndarray]:
    """One participant and band's feedback OLS betas, ROI curves, and Error/Correct PCs."""
    p_curve = power[:, :, prep["w_cv"]]
    t_curve = prep["t_cv"]
    eligible = prep["el"]
    err_eligible = prep["err_el"]
    w_cluster = window_mask(t_curve, const.FEEDBACK_CLUSTER_WINDOW_S, tol=const.WINDOW_TOL_S)
    p_cluster = np.swapaxes(p_curve[:, :, w_cluster], 1, 2)
    roi_curve = np.stack([_nanmean(p_curve[:, cols], axis=1) for cols in rois_fb.values()], axis=-1)

    out: dict[str, np.ndarray] = {
        "x2_adj": _ols_beta(p_cluster[err_eligible], prep["x2_eog"]).astype(np.float32),
        "roi_x2_unadj": _ols_beta(roi_curve[err_eligible], prep["x2_base"]).astype(np.float32),
        "roi_x2_adj": _ols_beta(roi_curve[err_eligible], prep["x2_eog"]).astype(np.float32),
    }
    if not prep["shift_s"]:
        out["x6_adj"] = _ols_beta(p_cluster[eligible], prep["x6_eog"]).astype(np.float32)
        out["roi_x6_unadj"] = _ols_beta(roi_curve[eligible], prep["x6_base"]).astype(np.float32)
        out["roi_x6_adj"] = _ols_beta(roi_curve[eligible], prep["x6_eog"]).astype(np.float32)
        if basis is not None:
            components, mean_vec, src_idx = basis
            empty = np.full((t_curve.size, len(src_idx)), np.nan)
            means = [
                _nanmean(p_curve[mask], axis=0).T[:, src_idx] if mask.any() else empty
                for mask in (prep["el_err"], prep["el_cor"])
            ]
            out["pc_ec"] = project_basis(np.stack(means), components, mean_vec).astype(np.float32)
    return out


def _feedback_region_roi_tables(
    by_band: Mapping[str, Mapping[str, np.ndarray]],
    tests: Sequence[tuple[str, str, str, str]],
    t_cv: np.ndarray,
    t_cl: np.ndarray,
    sc_mask: np.ndarray,
    sc_cl_mask: np.ndarray,
    window_label: str,
    sources: Sequence[str],
    rois_fb: Sequence[str],
    adj_360: Any,
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    map_frames: list[pd.DataFrame] = []
    roi_frames: list[pd.DataFrame] = []
    curve_frames: list[pd.DataFrame] = []
    for test_name, key, cluster_col, table_key in tests:
        band_arrays = {band: data[f"{key}_adj"] for band, data in by_band.items()}
        cl_df = _spatiotemporal_clusters(
            band_arrays,
            t_cl,
            {"eog_adjusted": True},
            cluster_col,
            sources,
            adj_360,
            seed_seq,
            n_jobs,
        )
        out[table_key] = cl_df
        for band, data in by_band.items():
            map_prefix = {
                "band": band,
                "test_name": test_name,
                "eog_adjusted": True,
                "window_s": window_label,
            }
            map_df = one_sample_table(
                _nanmean(data[f"{key}_adj"][:, sc_cl_mask, :], axis=1),
                sources,
                map_prefix,
                "mean_val",
                "region_name",
                include_ci=False,
                apply_fdr=True,
            )
            map_frames.append(attach_cluster_p(map_df, cl_df, "region_name", ["band"]))
            for eog_adjusted, suffix in ((False, "unadj"), (True, "adj")):
                arr = data[f"roi_{key}_{suffix}"]
                prefix = {"band": band, "test_name": test_name, "eog_adjusted": eog_adjusted}
                roi_frames.append(
                    one_sample_table(
                        _nanmean(arr[:, sc_mask, :], axis=1),
                        rois_fb,
                        {**prefix, "window_s": window_label},
                        "mean_val",
                        "roi_group",
                    )
                )
                for roi_idx, roi_name in enumerate(rois_fb):
                    curve_frames.append(
                        curve_table(
                            arr[..., roi_idx], t_cv, {**prefix, "roi_group": roi_name}, "mean_val"
                        )
                    )
    out["regional_feedback_maps"] = pd.concat(map_frames, ignore_index=True)
    out["planned_roi_feedback_summary"] = grouped_p_adjust(
        pd.concat(roi_frames, ignore_index=True),
        ["test_name", "eog_adjusted"],
        p_col="p",
        q_col="q_fdr",
    )
    out["planned_roi_feedback_curves"] = pd.concat(curve_frames, ignore_index=True)
    return out


def _feedback_pc_tables(
    by_band: Mapping[str, Mapping[str, np.ndarray]],
    t_cv: np.ndarray,
    cl_mask: np.ndarray,
    t_cl: np.ndarray,
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
) -> dict[str, pd.DataFrame]:
    pc_cluster_rows: list[dict[str, Any]] = []
    pc_curve_frames: list[pd.DataFrame] = []
    pc_diff: dict[tuple[str, str], np.ndarray] = {}
    for band, comps in replicated.items():
        ec = by_band[band]["pc_ec"]
        pc_diff["error_minus_correct", band] = (ec[:, 0] - ec[:, 1])[:, cl_mask, :]
        for comp in comps:
            signed_ec = display_signs.get((band, comp), 1.0) * ec[..., comp - 1]
            diff = signed_ec[:, 0] - signed_ec[:, 1]
            within_ci = within_participant_ci95(signed_ec)
            cl_prefix = {"band": band, "component": comp, "contrast": "error_minus_correct"}
            pc_cluster_rows += cluster_rows(diff[:, cl_mask], t_cl, cl_prefix, seed_seq, n_jobs)
            nan_ci = np.full(t_cv.size, np.nan)
            triplets = (
                ("error", signed_ec[:, 0], within_ci[0]),
                ("correct", signed_ec[:, 1], within_ci[1]),
                ("error_minus_correct", diff, nan_ci),
            )
            for label, arr, ci_half in triplets:
                cv_prefix = {"band": band, "component": comp, "condition_label": label}
                pc_curve_frames.append(
                    curve_table(arr, t_cv, cv_prefix, "mean_score").assign(within_ci95_half=ci_half)
                )
    pc_cl_df = pd.DataFrame(pc_cluster_rows)
    frontal_theta: dict[tuple[str, str, str], np.ndarray] = {}
    if "theta" in by_band:
        frontal_theta["error_minus_correct", "theta", "frontal_theta"] = by_band["theta"][
            "roi_x6_unadj"
        ][:, cl_mask, 0]
    return {
        "pc_error_vs_correct_clusters": (
            cluster_p_adjust(pc_cl_df, ["band", "component"]) if not pc_cl_df.empty else pc_cl_df
        ),
        "pc_error_vs_correct_curves": (
            pd.concat(pc_curve_frames, ignore_index=True) if pc_curve_frames else pd.DataFrame()
        ),
        "frontal_theta_vs_pc_corr": pc_alignment_table(
            frontal_theta, pc_diff, replicated, display_signs, lock="feedback"
        ),
    }


def feedback_tables(
    by_band: Mapping[str, Mapping[str, np.ndarray]],
    sentinels: Mapping[str, np.ndarray],
    t_cv: np.ndarray,
    sources: Sequence[str],
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    adj_360: Any,
    stream: str,
    seed: int = const.FEEDBACK_SEED,
    n_jobs: int = 1,
    *,
    shift_s: float = 0.0,
) -> dict[str, pd.DataFrame]:
    """Feedback PCs, 360-region EOG-adjusted clusters/maps, planned ROIs, PC corr, sentinels."""
    seed_seq = np.random.SeedSequence(seed)
    cl_mask = window_mask(t_cv, const.FEEDBACK_CLUSTER_WINDOW_S, tol=const.WINDOW_TOL_S)
    sc_mask = window_mask(t_cv, const.FEEDBACK_SCALAR_WINDOW_S, tol=const.WINDOW_TOL_S)
    t_cl = t_cv[cl_mask]
    rois_fb = list(rois_360(sources, frontal_theta=True))
    sc_cl_mask = window_mask(t_cl, const.FEEDBACK_SCALAR_WINDOW_S, tol=const.WINDOW_TOL_S)
    window_label = "{:.2f}_{:.2f}s".format(*const.FEEDBACK_SCALAR_WINDOW_S)
    tests = [("beta_spd", "x2", "mean_beta_spd", "regional_error_surprise_spd_clusters")]
    if not shift_s:
        tests.insert(
            0, ("error_minus_correct", "x6", "mean_diff_db", "regional_error_vs_correct_clusters")
        )
    out = _feedback_region_roi_tables(
        by_band,
        tests,
        t_cv,
        t_cl,
        sc_mask,
        sc_cl_mask,
        window_label,
        sources,
        rois_fb,
        adj_360,
        seed_seq,
        n_jobs,
    )
    sentinel_frames = [
        one_sample_table(
            arr,
            const.SENTINEL_NAMES,
            {"stream": stream, "window_s": window_label, "test_name": test_name},
            "mean_val",
            "sentinel",
        )
        for test_name, arr in sentinels.items()
    ]
    out["sentinel_feedback_summary"] = grouped_p_adjust(
        pd.concat(sentinel_frames, ignore_index=True), ["test_name"], p_col="p", q_col="q_fdr"
    )
    if not shift_s:
        out.update(
            _feedback_pc_tables(
                by_band, t_cv, cl_mask, t_cl, replicated, display_signs, seed_seq, n_jobs
            )
        )
    return out


def subject_prepress_dt_band(
    power: np.ndarray, times: np.ndarray, meta: pd.DataFrame
) -> np.ndarray:
    """One participant and band's pre-press [-1, 0] s log(dt) slope across 360 regions."""
    w_prepress = window_mask(times, const.PREPRESS_DT_WINDOW_S, tol=const.WINDOW_TOL_S)
    y = np.swapaxes(power[meta.index][:, :, w_prepress], 1, 2)
    slope = fit_log_dt_slope(y.reshape(len(meta), -1), meta, include_speed=True, include_side=True)
    return np.asarray(slope, dtype=np.float32).reshape(y.shape[1:])


def prepress_dt_tables(
    by_band: Mapping[str, np.ndarray],
    times: np.ndarray,
    sources: Sequence[str],
    adj_360: Any,
    seed: int = const.PREPRESS_DT_SEED,
    n_jobs: int = 1,
) -> dict[str, pd.DataFrame]:
    """Pre-press [-1, 0] s log(dt) 3D clusters, [-0.5, 0] s ROI/region summary, and ROI curves."""
    seed_seq = np.random.SeedSequence(seed)
    clusters_df = _spatiotemporal_clusters(
        by_band, times, {}, "mean_beta_logdt", sources, adj_360, seed_seq, n_jobs
    )
    w_scalar = window_mask(times, const.LEVEL_WINDOW_S, tol=const.WINDOW_TOL_S)
    window_label = "{:.2f}_{:.2f}s".format(*const.LEVEL_WINDOW_S)
    rois = rois_360(sources)
    roi_groups_by_source = [_ROI_MAP.get(source.split("_")[1], "") for source in sources]

    region_frames: list[pd.DataFrame] = []
    roi_frames: list[pd.DataFrame] = []
    curve_frames: list[pd.DataFrame] = []
    for band, arr in by_band.items():
        scalar = _nanmean(arr[:, w_scalar, :], axis=1)
        reg_prefix = {"band": band, "target_type": "region", "window_s": window_label}
        reg_df = one_sample_table(
            scalar,
            sources,
            reg_prefix,
            "mean_beta_logdt",
            "target",
            include_ci=True,
            apply_fdr=True,
        ).assign(roi_group=roi_groups_by_source)
        region_frames.append(attach_cluster_p(reg_df, clusters_df, "target", ["band"]))

        roi_scalar = np.column_stack([_nanmean(scalar[:, cols], axis=1) for cols in rois.values()])
        roi_prefix = {"band": band, "target_type": "roi", "window_s": window_label}
        roi_frames.append(
            one_sample_table(roi_scalar, list(rois), roi_prefix, "mean_beta_logdt", "target")
        )
        for roi_name, cols in rois.items():
            curve_frames.append(
                curve_table(
                    _nanmean(arr[..., cols], axis=-1),
                    times,
                    {"band": band, "roi_group": roi_name},
                    "mean_beta_logdt",
                )
            )

    roi_df = grouped_p_adjust(
        pd.concat(roi_frames, ignore_index=True), (), p_col="p", q_col="q_fdr"
    )
    roi_df = roi_df.assign(roi_group=roi_df["target"], cluster_p=np.nan, cluster_q_fdr=np.nan)
    summary_parts = [roi_df[_PREPRESS_SUMMARY_COLUMNS]]
    summary_parts.extend(frame[_PREPRESS_SUMMARY_COLUMNS] for frame in region_frames)
    return {
        "clusters": clusters_df,
        "summary": pd.concat(summary_parts, ignore_index=True),
        "roi_curves": pd.concat(curve_frames, ignore_index=True),
    }


def _retime_to_decisive_token(
    arr_nt: np.ndarray, dec_times: np.ndarray, delta_t: np.ndarray, t_dec: np.ndarray
) -> np.ndarray:
    """Shift enter-locked arrays by ``delta_t`` onto the decisive-token grid ``t_dec``."""
    step = float(np.median(np.diff(dec_times)))
    t_in = t_dec[None, :] + delta_t[:, None]
    in_bounds = (t_in >= dec_times[0] - const.WINDOW_TOL_S) & (
        t_in <= dec_times[-1] + const.WINDOW_TOL_S
    )
    idx = np.clip(np.rint((t_in - dec_times[0]) / step).astype(int), 0, dec_times.size - 1)
    sampled = arr_nt[np.arange(len(delta_t))[:, None], idx]
    mask = in_bounds if arr_nt.ndim == 2 else in_bounds[..., None]
    return np.where(mask, sampled, np.nan)


def _decisive_unsettled_trials(
    trials: pd.DataFrame, behavior_by_run: Mapping[tuple[str, int], pd.DataFrame]
) -> tuple[np.ndarray, np.ndarray, int]:
    joined = join_stage1_token_times(trials, behavior_by_run)
    token_times_col = joined["tTime"].tolist()
    enter_times_col = joined["tEnterTarget"].to_numpy(dtype=float)
    slow_mask = (
        trials.eval(const.ELIGIBLE_QUERY).to_numpy(dtype=bool)
        & trials["condition"].eq(const.SLOW_CONDITION).to_numpy(dtype=bool)
        & trials["design_time_alignment_valid"].astype(bool).to_numpy(dtype=bool)
        & (~trials["token_log_short"].astype(bool)).to_numpy(dtype=bool)
        & trials["isCorrect"].notna().to_numpy(dtype=bool)
        & (trials["dt_ms"].to_numpy(dtype=float) > 0)
        & trials["spd"].notna().to_numpy(dtype=bool)
    )
    rows: list[int] = []
    deltas: list[float] = []
    settled = 0
    for idx in np.flatnonzero(slow_mask):
        t_time, t_enter = token_times_col[idx], enter_times_col[idx]
        if t_time is None or not np.isfinite(t_enter):
            continue
        k_dec = decisive_token_index(
            parse_token_directions(str(trials.iloc[idx]["token_directions"]))
        )
        dt_dec = (float(t_time[k_dec - 1]) - t_enter) / 1000.0
        if dt_dec <= 0.0:
            settled += 1
        else:
            rows.append(int(idx))
            deltas.append(dt_dec)
    return np.asarray(rows, dtype=int), np.asarray(deltas, dtype=float), settled


def subject_decisive_prep(
    trials: pd.DataFrame,
    dec_times: np.ndarray,
    sentinels: Mapping[str, np.ndarray],
    behavior_by_run: Mapping[tuple[str, int], pd.DataFrame],
) -> dict[str, Any]:
    """Join per-run behaviour ``tTime``/``tEnterTarget`` and build decisive-token designs."""
    t_start, t_end = const.DECISIVE_TOKEN_WINDOW_S
    step = float(np.median(np.diff(dec_times)))
    n_steps = int(round((t_end - t_start) / step))
    t_dec = np.round(t_start + np.arange(n_steps + 1, dtype=float) * step, 6)
    w_post = window_mask(t_dec, const.DECISIVE_TOKEN_SCALAR_WINDOW_S, tol=const.WINDOW_TOL_S)
    rows_arr, deltas_arr, settled = _decisive_unsettled_trials(trials, behavior_by_run)
    base: dict[str, Any] = {
        "t_dec": t_dec,
        "w_post": w_post,
        "rows": rows_arr,
        "delta_t": deltas_arr,
        "settled_excluded": settled,
    }
    if not rows_arr.size:
        return {**base, "usable": False, "n_err": 0, "n_cor": 0}

    sub_trials = trials.iloc[rows_arr]
    is_err = (~sub_trials["isCorrect"].astype(bool)).to_numpy(dtype=float)
    retimed_eog = [
        _retime_to_decisive_token(sentinels[key][rows_arr], dec_times, deltas_arr, t_dec)
        for key in ("veog", "heog")
    ]
    eog = _eog_rms(retimed_eog, w_post)
    ok_post = np.isfinite(eog).all(axis=1)
    n_err = int(((is_err == 1) & ok_post).sum())
    n_cor = int(((is_err == 0) & ok_post).sum())
    log_dt = np.log(sub_trials["dt_ms"].to_numpy(dtype=float) / 1000.0)
    x_cov = np.column_stack([is_err, sub_trials["spd"].to_numpy(dtype=float), log_dt])
    designs = dict(
        zip(
            DECISIVE_CONTRAST_KEYS,
            (is_err[:, None], x_cov, np.column_stack([x_cov, eog])),
            strict=True,
        )
    )
    return {
        **base,
        "usable": min(n_err, n_cor) >= const.DECISIVE_TOKEN_MIN_TRIALS,
        "n_err": n_err,
        "n_cor": n_cor,
        "designs": designs,
    }


def subject_decisive_band(
    power: np.ndarray,
    dec_times: np.ndarray,
    prep: Mapping[str, Any],
    rois: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """One participant and band's decisive-token Slow-error 3D betas, maps, and ROI curves."""
    t_dec = prep["t_dec"]
    w_post = prep["w_post"]
    min_trials = const.DECISIVE_TOKEN_MIN_TRIALS
    if not prep["usable"]:
        roi_curves = {
            key: np.full((t_dec.size, len(rois)), np.nan, dtype=np.float32)
            for key in DECISIVE_CONTRAST_KEYS
        }
        roi_scalars = {
            key: np.full(len(rois), np.nan, dtype=np.float32) for key in DECISIVE_CONTRAST_KEYS
        }
        return {
            "adj_3d": np.full((t_dec.size, power.shape[1]), np.nan, dtype=np.float32),
            "adj_map": np.full(power.shape[1], np.nan, dtype=np.float32),
            "roi_curves": roi_curves,
            "roi_scalars": roi_scalars,
        }

    p_enter = np.swapaxes(power[prep["rows"]], 1, 2)
    p_dec = _retime_to_decisive_token(p_enter, dec_times, prep["delta_t"], t_dec)
    roi_dec = np.stack([_nanmean(p_dec[..., cols], axis=-1) for cols in rois.values()], axis=-1)
    p_post = _nanmean(p_dec[:, w_post, :], axis=1)
    roi_post = _nanmean(roi_dec[:, w_post, :], axis=1)
    x_eog = prep["designs"][True, "error_minus_correct_adjusted"]
    return {
        "adj_3d": _ols_beta(p_dec, x_eog, min_grp=min_trials).astype(np.float32),
        "adj_map": _ols_beta(p_post, x_eog, min_grp=min_trials).astype(np.float32),
        "roi_curves": {
            key: _ols_beta(roi_dec, design, min_grp=min_trials).astype(np.float32)
            for key, design in prep["designs"].items()
        },
        "roi_scalars": {
            key: _ols_beta(roi_post, design, min_grp=min_trials).astype(np.float32)
            for key, design in prep["designs"].items()
        },
    }


def _decisive_meta_counts(counts: pd.DataFrame) -> dict[str, float]:
    included = counts.loc[counts["usable"]]
    count_specs = (
        ("mean_unsettled_errors", "n_err"),
        ("mean_unsettled_correct", "n_cor"),
        ("mean_settled_excluded", "settled_excluded"),
    )
    return {
        out_col: (float(included[in_col].mean()) if len(included) else np.nan)
        for out_col, in_col in count_specs
    }


def decisive_token_tables(
    by_band: Mapping[str, Mapping[str, Any]],
    counts: pd.DataFrame,
    t_dec: np.ndarray,
    sources: Sequence[str],
    adj_360: Any,
    seed: int = const.DECISIVE_TOKEN_SEED,
    n_jobs: int = 1,
) -> dict[str, pd.DataFrame]:
    """Decisive-token Slow-error 3D clusters, [0, +0.5] s maps and ROIs, and ROI curves."""
    meta_counts = _decisive_meta_counts(counts)
    adj_prefix = {"eog_adjusted": True, "contrast": "error_minus_correct_adjusted"}
    seed_seq = np.random.SeedSequence(seed)
    clusters_df = _spatiotemporal_clusters(
        {band: data["adj_3d"] for band, data in by_band.items()},
        t_dec,
        {**adj_prefix, **meta_counts},
        "mean_diff_db",
        sources,
        adj_360,
        seed_seq,
        n_jobs,
    )
    window_label = "{:.2f}_{:.2f}s".format(*const.DECISIVE_TOKEN_SCALAR_WINDOW_S)
    rois = list(rois_360(sources))
    map_frames: list[pd.DataFrame] = []
    roi_frames: list[pd.DataFrame] = []
    curve_frames: list[pd.DataFrame] = []

    for band, data in by_band.items():
        map_df = one_sample_table(
            data["adj_map"],
            sources,
            {"band": band, **adj_prefix, "window_s": window_label},
            "mean_diff_db",
            "region_name",
            include_ci=False,
            apply_fdr=True,
        )
        map_frames.append(attach_cluster_p(map_df, clusters_df, "region_name", ["band"]))
        for (eog_adjusted, contrast), scalars in data["roi_scalars"].items():
            prefix = {"band": band, "eog_adjusted": eog_adjusted, "contrast": contrast}
            roi_frames.append(
                one_sample_table(
                    scalars,
                    rois,
                    {**prefix, "window_s": window_label, **meta_counts},
                    "mean_diff_db",
                    "roi_group",
                )
            )
            for roi_idx, roi_name in enumerate(rois):
                curve_arr = data["roi_curves"][eog_adjusted, contrast][..., roi_idx]
                curve_frames.append(
                    curve_table(curve_arr, t_dec, {**prefix, "roi_group": roi_name}, "mean_diff_db")
                )

    return {
        "clusters": clusters_df,
        "maps": pd.concat(map_frames, ignore_index=True),
        "rois": grouped_p_adjust(
            pd.concat(roi_frames, ignore_index=True),
            ["eog_adjusted", "contrast"],
            p_col="p",
            q_col="q_fdr",
        ),
        "roi_curves": pd.concat(curve_frames, ignore_index=True),
    }


__all__ = [
    "DECISIVE_CONTRAST_KEYS",
    "decisive_token_tables",
    "feedback_tables",
    "prepress_dt_tables",
    "rois_360",
    "subject_decisive_band",
    "subject_decisive_prep",
    "subject_feedback_band",
    "subject_feedback_prep",
    "subject_prepress_dt_band",
    "tonic_baseline_tables",
]
