"""Commitment-locked vs press-locked timing lag regression across regions and components."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from coco_pipe.dim_reduction import (
    attach_cluster_p,
    cluster_p_adjust,
    grouped_p_adjust,
    leave_one_out_lag,
    permutation_covariate_cluster_table,
)
import numpy as np
import pandas as pd

from meg_tokens.analysis.lateralization import pair_difference, roi_columns, roi_means, roi_tags
from meg_tokens.analysis.trials import shift_time_window
from meg_tokens.behavior.math.inference import finite_mean, ols_slope_summary
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name
from meg_tokens.meg.band_power import decimate_complete


@dataclass(frozen=True)
class TimingInputs:
    """Metadata, reliability thresholds, and optional shift-0 masks for timing regressions."""

    subjects: Sequence[str]
    sources: Sequence[str]
    stems: Sequence[str]
    adj_360: Any
    adj_180: Any
    replicated: Mapping[str, Sequence[int]] = field(default_factory=dict)
    display_signs: Mapping[tuple[str, int], float] = field(default_factory=dict)
    seed: int = const.COMMITMENT_TIMING_SEED
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS
    min_valid: int = const.COMMITMENT_TIMING_MIN_VALID
    min_median_r: float = const.COMMITMENT_TIMING_MIN_MEDIAN_R
    enter_reliability: Mapping[tuple[Any, ...], bool] | None = None
    pc_enter_reliability: Mapping[tuple[Any, ...], bool] | None = None


@dataclass(frozen=True)
class _TargetGroup:
    """Description of one band/representation target set for lag regression."""

    band: str
    representation: str
    target_col: str
    targets: Sequence[Any]
    adjacency: Any = None
    save_participant_lags: bool = False


def hand_motor_baselines_s(trials: pd.DataFrame) -> np.ndarray:
    """Participant right-hand and left-hand motor baselines in seconds: shape ``(2,)``."""
    out = np.full(len(const.COMMITMENT_TIMING_HANDS), np.nan, dtype=float)
    for idx, hand in enumerate(const.COMMITMENT_TIMING_HANDS):
        code = const.SIDE_CODE_BY_LABEL[hand]
        vals = pd.to_numeric(
            trials.loc[trials["choice_side"].eq(code), "motor_baseline_ms"], errors="coerce"
        ).dropna()
        if not vals.empty:
            out[idx] = float(vals.iloc[0]) / 1000.0
    return out


def participant_timing_curves(power: np.ndarray, trials: pd.DataFrame) -> dict[str, np.ndarray]:
    """Original (uncorrected) Fast/Slow-balanced curves by hand for 360 parcels and 180 pairs.

    ``pair_180`` is oriented contralateral minus ipsilateral for each hand (``L - R`` for right
    hand, ``R - L`` for left hand). Returns arrays of shape ``(2, n_times, n_targets)``.
    """
    power_tx = np.swapaxes(power, 1, 2)
    n_times = power_tx.shape[1]
    n_src = power_tx.shape[2]
    reg_hands = np.full((2, n_times, n_src), np.nan, dtype=float)
    for h_i, hand in enumerate(const.COMMITMENT_TIMING_HANDS):
        speed_means = []
        for speed_key in const.TASK_CONDITION_KEYS:
            mask = trials.eval(const.FIT_GROUP_QUERIES[f"{speed_key}-{hand}"]).to_numpy(dtype=bool)
            if mask.any():
                speed_means.append(finite_mean(power_tx[mask], axis=0))
            else:
                speed_means.append(np.full((n_times, n_src), np.nan, dtype=float))
        reg_hands[h_i] = 0.5 * (speed_means[0] + speed_means[1])
    hand_signs = np.array([1.0, -1.0], dtype=float)[:, None, None]
    pair_180 = pair_difference(reg_hands, axis=-1) * hand_signs
    return {
        "region_360": reg_hands.astype(np.float32),
        "pair_180": pair_180.astype(np.float32),
    }


def pc_timing_curves(
    projections: Mapping[str, Mapping[str, Mapping[str, Any]]],
    bands: Sequence[str],
    locks: Sequence[str],
    *,
    shift_s: float = 0.0,
) -> dict[tuple[str, str], np.ndarray]:
    """Decimated Fast/Slow-balanced Step 2 component curves by hand: ``(N, 2, T, K)``."""
    out: dict[tuple[str, str], np.ndarray] = {}
    for lock in locks:
        if lock not in projections:
            continue
        for band in bands:
            if band not in projections[lock]:
                continue
            entry = projections[lock][band]
            scores = entry["fit_scores"]
            f_idx = index_by_name(entry["fit_names"])
            hand_curves = np.stack(
                [
                    0.5 * (scores[:, f_idx[f"fast-{hand}"]] + scores[:, f_idx[f"slow-{hand}"]])
                    for hand in const.COMMITMENT_TIMING_HANDS
                ],
                axis=1,
            )
            dec = decimate_complete(hand_curves, axis=2, item_axes=(0, 1))[0].astype(np.float32)
            _, keep = shift_time_window(
                entry["times"],
                shift_s if lock == "decision" else 0.0,
                decimate_factor=const.LATERALIZATION_DECIMATE_FACTOR,
            )
            out[band, lock] = dec[:, :, keep, :]
    return out


def _lag_diagnostics(
    lag_res: Mapping[str, np.ndarray], min_valid: int, min_median_r: float
) -> dict[str, np.ndarray]:
    """Per-target validity counts, median peak correlation, and reliability mask."""
    peak_r = lag_res["peak_correlation"]
    has_fin = np.isfinite(peak_r).any(axis=0)
    med_r = np.full(peak_r.shape[1], np.nan, dtype=float)
    if has_fin.any():
        med_r[has_fin] = np.nanmedian(peak_r[:, has_fin], axis=0)
    n_valid = lag_res["valid"].sum(axis=0).astype(int)
    reliable = (n_valid >= int(min_valid)) & np.isfinite(med_r) & (med_r >= float(min_median_r))
    return {
        "n_valid": n_valid,
        "n_edge": lag_res["at_edge"].sum(axis=0).astype(int),
        "n_tied": lag_res["tied"].sum(axis=0).astype(int),
        "median_peak_correlation": med_r,
        "reliable": reliable,
    }


def _nan_slope_row(n_subjects: int, null_slope: float) -> dict[str, float]:
    """Build an empty OLS slope summary row for unreliable targets."""
    keys = (
        "slope",
        "intercept",
        "slope_ci95_low",
        "slope_ci95_high",
        "intercept_ci95_low",
        "intercept_ci95_high",
        "r_value",
        "t",
        "p",
    )
    return {
        "n_subjects": n_subjects,
        "null_slope": float(null_slope),
        **dict.fromkeys(keys, np.nan),
    }


def _participant_lag_rows(
    subjects: Sequence[str],
    baselines_s: np.ndarray,
    lag_res: Mapping[str, np.ndarray],
    prefix: Mapping[str, Any],
    group: _TargetGroup,
) -> pd.DataFrame:
    """Tidy participant-level lag and peak-correlation rows."""
    n_sub = lag_res["lags"].shape[0]
    n_tgt = lag_res["lags"].shape[1]
    w0 = const.COMMITMENT_TIMING_WINDOW_S[0]
    w1 = const.COMMITMENT_TIMING_WINDOW_S[1]
    return pd.DataFrame(
        {
            "subject": np.repeat(subjects, n_tgt),
            **prefix,
            group.target_col: np.tile(list(group.targets), n_sub),
            "motor_baseline_s": np.repeat(baselines_s, n_tgt),
            "lag_s": lag_res["lags"].ravel(),
            "peak_correlation": lag_res["peak_correlation"].ravel(),
            "is_valid": lag_res["valid"].ravel(),
            "at_edge": lag_res["at_edge"].ravel(),
            "is_tied": lag_res["tied"].ravel(),
            "window_start_s": w0,
            "window_end_s": w1,
        }
    )


def _regression_rows_for_targets(
    x: np.ndarray,
    y_valid: np.ndarray,
    diag: Mapping[str, np.ndarray],
    reliable: np.ndarray,
    group: _TargetGroup,
    prefix: Mapping[str, Any],
    null_slope: float,
) -> list[dict[str, Any]]:
    """OLS slope summaries across targets; unreliable targets keep counts with NaN stats."""
    w0 = const.COMMITMENT_TIMING_WINDOW_S[0]
    w1 = const.COMMITMENT_TIMING_WINDOW_S[1]
    rows: list[dict[str, Any]] = []
    for u, target in enumerate(group.targets):
        col = y_valid[:, u]
        ok = np.isfinite(x) & np.isfinite(col)
        n_ok = int(ok.sum())
        fit = (
            ols_slope_summary(x, col, null_slope=null_slope)
            if reliable[u]
            else _nan_slope_row(n_ok, null_slope)
        )
        mean_x = float(np.mean(x[ok])) if n_ok else np.nan
        mean_y = float(np.mean(col[ok])) if n_ok else np.nan
        rows.append(
            {
                **prefix,
                group.target_col: target,
                **fit,
                "mean_baseline_s": mean_x,
                "mean_lag_s": mean_y,
                "median_peak_correlation": float(diag["median_peak_correlation"][u]),
                "n_valid": int(diag["n_valid"][u]),
                "n_edge": int(diag["n_edge"][u]),
                "n_tied": int(diag["n_tied"][u]),
                "reliable": bool(reliable[u]),
                "window_start_s": w0,
                "window_end_s": w1,
            }
        )
    return rows


def _hand_diff_rows(
    lock: str,
    lag_store: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
    diag_store: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
    baselines_s: np.ndarray,
    reliable: np.ndarray,
    group: _TargetGroup,
) -> list[dict[str, Any]]:
    """Descriptive Right minus Left lag on Right minus Left baseline regression rows."""
    r_res = lag_store[lock, "right"]
    l_res = lag_store[lock, "left"]
    both_ok = r_res["valid"] & l_res["valid"]
    y_diff = np.where(both_ok, r_res["lags"] - l_res["lags"], np.nan)
    x_diff = baselines_s[:, 0] - baselines_s[:, 1]
    diff_diag = {
        "median_peak_correlation": np.minimum(
            diag_store[lock, "right"]["median_peak_correlation"],
            diag_store[lock, "left"]["median_peak_correlation"],
        ),
        "n_valid": both_ok.sum(axis=0).astype(int),
        "n_edge": (r_res["at_edge"] | l_res["at_edge"]).sum(axis=0).astype(int),
        "n_tied": (r_res["tied"] | l_res["tied"]).sum(axis=0).astype(int),
    }
    prefix = {
        "band": group.band,
        "lock": lock,
        "hand": "right_minus_left",
        **({} if group.target_col == "component" else {"representation": group.representation}),
    }
    return _regression_rows_for_targets(x_diff, y_diff, diff_diag, reliable, group, prefix, 0.0)


def _spatial_covariate_clusters(
    y_valid: np.ndarray,
    x_hand: np.ndarray,
    null_slope: float,
    reliable: np.ndarray,
    prefix: Mapping[str, Any],
    group: _TargetGroup,
    seed_seq: np.random.SeedSequence,
    n_permutations: int,
) -> list[dict[str, Any]]:
    """Run primary spatial covariate-cluster permutation and attach ``roi_tags``."""
    cl_df = permutation_covariate_cluster_table(
        y_valid,
        x_hand,
        adjacency=group.adjacency,
        space_labels=[str(t) for t in group.targets],
        null_slope=null_slope,
        valid_mask=reliable,
        cluster_forming_p=const.CLUSTER_FORMING_ALPHA,
        n_permutations=n_permutations,
        random_state=int(seed_seq.spawn(1)[0].generate_state(1)[0]),
    )
    cl_df["roi_tags"] = roi_tags(cl_df["regions"])
    head_cl = {**prefix, "null_slope": float(null_slope)}
    return [{**head_cl, **row} for row in cl_df.to_dict("records")]


def _resolve_shared_mask(
    locks: Sequence[str],
    diag_store: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
    inputs: TimingInputs,
    group: _TargetGroup,
) -> dict[str, np.ndarray]:
    """Enter-lock reliability mask per hand (from shift-0 lookup when enter is absent)."""
    primary = const.COMMITMENT_TIMING_PRIMARY_LOCK
    if primary in locks:
        shared = {
            hand: diag_store[primary, hand]["reliable"] for hand in const.COMMITMENT_TIMING_HANDS
        }
    else:
        lookup = (
            inputs.pc_enter_reliability
            if group.target_col == "component"
            else inputs.enter_reliability
        )
        if lookup is not None:
            shared = {}
            for hand in const.COMMITMENT_TIMING_HANDS:
                if group.target_col == "component":
                    keys = [(group.band, int(t), hand) for t in group.targets]
                else:
                    keys = [(group.band, group.representation, str(t), hand) for t in group.targets]
                shared[hand] = np.array([bool(lookup.get(k, False)) for k in keys], dtype=bool)
        else:
            shared = {
                hand: diag_store[locks[0], hand]["reliable"]
                for hand in const.COMMITMENT_TIMING_HANDS
            }
    shared["right_minus_left"] = shared["right"] & shared["left"]
    return shared


def _compute_group_lags(
    curves_by_lock: Mapping[str, np.ndarray],
    times: Mapping[str, np.ndarray],
    locks: Sequence[str],
    inputs: TimingInputs,
    group: _TargetGroup,
) -> tuple[
    dict[tuple[str, str], dict[str, np.ndarray]],
    dict[tuple[str, str], dict[str, np.ndarray]],
    dict[str, np.ndarray],
]:
    """Compute leave-one-out lags, diagnostics, and shared reliability masks for one group."""
    lag_store: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    diag_store: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for lock in locks:
        for h_i, hand in enumerate(const.COMMITMENT_TIMING_HANDS):
            res = leave_one_out_lag(
                curves_by_lock[lock][:, h_i],
                times[lock],
                window=const.COMMITMENT_TIMING_WINDOW_S,
                max_lag_s=const.COMMITMENT_TIMING_MAX_LAG_S,
            )
            lag_store[lock, hand] = res
            diag_store[lock, hand] = _lag_diagnostics(res, inputs.min_valid, inputs.min_median_r)
    shared = _resolve_shared_mask(locks, diag_store, inputs, group)
    return lag_store, diag_store, shared


def _regress_group_lags(
    locks: Sequence[str],
    lag_store: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
    diag_store: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
    shared_mask: Mapping[str, np.ndarray],
    baselines_s: np.ndarray,
    inputs: TimingInputs,
    group: _TargetGroup,
    seed_seq: np.random.SeedSequence,
) -> dict[str, list[Any]]:
    """Run OLS lag regressions, hand differences, and primary spatial clusters for one group."""
    reg_rows: list[dict[str, Any]] = []
    cl_rows: list[dict[str, Any]] = []
    part_frames: list[pd.DataFrame] = []
    for lock in locks:
        is_primary = lock == const.COMMITMENT_TIMING_PRIMARY_LOCK
        for h_i, hand in enumerate(const.COMMITMENT_TIMING_HANDS):
            res = lag_store[lock, hand]
            diag = diag_store[lock, hand]
            rel = shared_mask[hand]
            y_valid = np.where(res["valid"], res["lags"], np.nan)
            x_hand = baselines_s[:, h_i]
            if group.save_participant_lags:
                head = {
                    "band": group.band,
                    "representation": group.representation,
                    "lock": lock,
                    "hand": hand,
                }
                part_frames.append(_participant_lag_rows(inputs.subjects, x_hand, res, head, group))
            prefix = {
                "band": group.band,
                "lock": lock,
                "hand": hand,
                **(
                    {}
                    if group.target_col == "component"
                    else {"representation": group.representation}
                ),
            }
            for null_slope in const.COMMITMENT_TIMING_NULL_SLOPES[lock]:
                reg_rows += _regression_rows_for_targets(
                    x_hand, y_valid, diag, rel, group, prefix, null_slope
                )
                if is_primary and group.adjacency is not None:
                    cl_rows += _spatial_covariate_clusters(
                        y_valid,
                        x_hand,
                        null_slope,
                        rel,
                        prefix,
                        group,
                        seed_seq,
                        inputs.n_permutations,
                    )
        reg_rows += _hand_diff_rows(
            lock, lag_store, diag_store, baselines_s, shared_mask["right_minus_left"], group
        )
    return {"reg_rows": reg_rows, "cl_rows": cl_rows, "part_frames": part_frames}


def _adjust_regional_timing(
    reg_df: pd.DataFrame, cl_rows: list[dict[str, Any]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply primary BH families to regional timing slopes and spatial clusters."""
    clusters_df = (
        cluster_p_adjust(pd.DataFrame(cl_rows), ["band"], ["representation", "hand", "null_slope"])
        if cl_rows
        else pd.DataFrame()
    )
    primary = reg_df["lock"].eq(const.COMMITMENT_TIMING_PRIMARY_LOCK) & reg_df["hand"].isin(
        const.COMMITMENT_TIMING_HANDS
    )
    spatial = primary & reg_df["representation"].isin(("region_360", "pair_180"))
    roi_pri = primary & reg_df["representation"].eq("roi_pair")
    parts: list[pd.DataFrame] = []
    if spatial.any():
        sp_df = grouped_p_adjust(
            reg_df.loc[spatial], ["band", "representation", "hand", "null_slope"], q_col="q_fdr"
        )
        sp_df = attach_cluster_p(
            sp_df, clusters_df, "target", ["band", "representation", "hand", "null_slope"]
        )
        parts.append(sp_df)
    if roi_pri.any():
        parts.append(
            grouped_p_adjust(
                reg_df.loc[roi_pri], ["representation", "hand", "null_slope"], q_col="q_fdr"
            ).assign(cluster_p=np.nan, cluster_q_fdr=np.nan)
        )
    if (~primary).any():
        parts.append(
            reg_df.loc[~primary].assign(q_fdr=np.nan, cluster_p=np.nan, cluster_q_fdr=np.nan)
        )
    return pd.concat(parts, ignore_index=True), clusters_df


def _pc_timing_outputs(
    pc_curves: Mapping[tuple[str, str], np.ndarray],
    times: Mapping[str, np.ndarray],
    baselines_s: np.ndarray,
    inputs: TimingInputs,
    seed_seq: np.random.SeedSequence,
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Replicated component lag regressions with primary BH adjustment and participant lags."""
    pc_rows: list[dict[str, Any]] = []
    part_frames: list[pd.DataFrame] = []
    for band, comps in inputs.replicated.items():
        if not comps:
            continue
        locks = [lk for lk in const.COMMITMENT_TIMING_LOCKS if (band, lk) in pc_curves]
        if not locks:
            continue
        idx = [c - 1 for c in comps]
        s_vec = np.array([inputs.display_signs.get((band, c), 1.0) for c in comps], dtype=float)
        by_lk = {lk: pc_curves[band, lk][..., idx] * s_vec for lk in locks}
        group = _TargetGroup(
            band=band,
            representation="pc",
            target_col="component",
            targets=[int(c) for c in comps],
            save_participant_lags=True,
        )
        lag_store, diag_store, shared = _compute_group_lags(by_lk, times, locks, inputs, group)
        part = _regress_group_lags(
            locks, lag_store, diag_store, shared, baselines_s, inputs, group, seed_seq
        )
        pc_rows += part["reg_rows"]
        part_frames += part["part_frames"]
    if not pc_rows:
        return pd.DataFrame(), part_frames
    raw = pd.DataFrame(pc_rows)
    pri = raw["lock"].eq(const.COMMITMENT_TIMING_PRIMARY_LOCK) & raw["hand"].isin(
        const.COMMITMENT_TIMING_HANDS
    )
    parts = []
    if pri.any():
        parts.append(grouped_p_adjust(raw.loc[pri], ["hand", "null_slope"], q_col="q_fdr"))
    if (~pri).any():
        parts.append(raw.loc[~pri].assign(q_fdr=np.nan))
    return pd.concat(parts, ignore_index=True), part_frames


def commitment_timing_tables(
    regional_curves: Mapping[tuple[str, str], Mapping[str, np.ndarray]],
    times: Mapping[str, np.ndarray],
    baselines_s: np.ndarray,
    inputs: TimingInputs,
    *,
    pc_curves: Mapping[tuple[str, str], np.ndarray] | None = None,
) -> dict[str, pd.DataFrame]:
    """Lag-vs-baseline regressions, primary spatial clusters, and participant lags."""
    rois = {k: v for k, v in roi_columns(inputs.stems, const.REGIONAL_ROI_STEMS).items() if v.size}
    roi_names = list(rois)
    seed_seq = np.random.SeedSequence(inputs.seed)
    reg_rows: list[dict[str, Any]] = []
    cl_rows: list[dict[str, Any]] = []
    part_frames: list[pd.DataFrame] = []
    for band in dict.fromkeys(band for band, _ in regional_curves):
        locks = [lk for lk in const.COMMITMENT_TIMING_LOCKS if (band, lk) in regional_curves]
        by_rep = {
            "region_360": {lk: regional_curves[band, lk]["region_360"] for lk in locks},
            "pair_180": {lk: regional_curves[band, lk]["pair_180"] for lk in locks},
            "roi_pair": {
                lk: roi_means(regional_curves[band, lk]["pair_180"], rois) for lk in locks
            },
        }
        groups = (
            _TargetGroup(band, "region_360", "target", inputs.sources, inputs.adj_360, False),
            _TargetGroup(band, "pair_180", "target", inputs.stems, inputs.adj_180, False),
            _TargetGroup(band, "roi_pair", "target", roi_names, None, True),
        )
        for group in groups:
            lag_store, diag_store, shared = _compute_group_lags(
                by_rep[group.representation], times, locks, inputs, group
            )
            part = _regress_group_lags(
                locks, lag_store, diag_store, shared, baselines_s, inputs, group, seed_seq
            )
            reg_rows += part["reg_rows"]
            cl_rows += part["cl_rows"]
            part_frames += part["part_frames"]

    pcs_df = pd.DataFrame()
    if pc_curves and inputs.replicated:
        pcs_df, pc_parts = _pc_timing_outputs(pc_curves, times, baselines_s, inputs, seed_seq)
        part_frames += pc_parts
    regional_df, clusters_df = _adjust_regional_timing(pd.DataFrame(reg_rows), cl_rows)
    part_df = pd.concat(part_frames, ignore_index=True) if part_frames else pd.DataFrame()
    if "component" in part_df:
        part_df["component"] = part_df["component"].astype("Int64")
    if "target" in part_df:
        part_df["target"] = part_df["target"].fillna("")
    return {
        "lag_regression_regional": regional_df,
        "lag_regression_clusters": clusters_df,
        "lag_regression_pcs": pcs_df,
        "participant_lags": part_df,
    }


__all__ = [
    "TimingInputs",
    "commitment_timing_tables",
    "hand_motor_baselines_s",
    "participant_timing_curves",
    "pc_timing_curves",
]
