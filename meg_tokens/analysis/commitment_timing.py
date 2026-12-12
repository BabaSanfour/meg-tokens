"""Commitment-locked vs press-locked timing lag regression across regions and components."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import (
    attach_cluster_p,
    cluster_p_adjust,
    grouped_p_adjust,
    leave_one_out_lag,
    ols_slope_summary,
    permutation_covariate_cluster_table,
    window_mask,
)
import numpy as np
import pandas as pd

from meg_tokens.analysis.lateralization import roi_columns, roi_means, roi_tags
from meg_tokens.behavior.math.inference import finite_mean
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name
from meg_tokens.meg.band_power import decimate_complete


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
    n_times, n_src = power_tx.shape[1], power_tx.shape[2]
    half = n_src // 2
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
    right_ci = reg_hands[0, :, :half] - reg_hands[0, :, half:]
    left_ci = reg_hands[1, :, half:] - reg_hands[1, :, :half]
    return {
        "region_360": reg_hands.astype(np.float32),
        "pair_180": np.stack([right_ci, left_ci], axis=0).astype(np.float32),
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
            if shift_s and lock == "decision":
                rel = entry["times"][:: const.LATERALIZATION_DECIMATE_FACTOR] - shift_s
                keep = window_mask(rel, const.COMMITMENT_SHIFT_WINDOW_S, tol=const.WINDOW_TOL_S)
                dec = dec[:, :, keep, :]
            out[band, lock] = dec
    return out


def _lag_diagnostics(
    lag_res: Mapping[str, np.ndarray], min_valid: int, min_median_r: float
) -> dict[str, np.ndarray]:
    """Per-target validity counts, median peak correlation, and reliability mask."""
    peak_r = lag_res["peak_correlation"]
    n_targets = peak_r.shape[1]
    med_r = np.full(n_targets, np.nan, dtype=float)
    for col in range(n_targets):
        fin = peak_r[np.isfinite(peak_r[:, col]), col]
        if fin.size:
            med_r[col] = float(np.median(fin))
    n_valid = lag_res["valid"].sum(axis=0).astype(int)
    reliable = (n_valid >= int(min_valid)) & np.isfinite(med_r) & (med_r >= float(min_median_r))
    return {
        "n_valid": n_valid,
        "n_edge": lag_res["at_edge"].sum(axis=0).astype(int),
        "n_tied": lag_res["tied"].sum(axis=0).astype(int),
        "median_peak_correlation": med_r,
        "reliable": reliable,
    }


def _participant_lag_rows(
    subjects: Sequence[str],
    baselines_s: np.ndarray,
    lag_res: Mapping[str, np.ndarray],
    prefix: Mapping[str, Any],
    targets: Sequence[str],
) -> pd.DataFrame:
    """Tidy participant-level lag and peak-correlation rows."""
    n_sub, n_tgt = lag_res["lags"].shape
    w0, w1 = const.COMMITMENT_TIMING_WINDOW_S
    return pd.DataFrame(
        {
            "subject": np.repeat(subjects, n_tgt),
            **prefix,
            "target": np.tile(list(targets), n_sub),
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
    targets: Sequence[Any],
    target_col: str,
    prefix: Mapping[str, Any],
    null_slope: float,
) -> list[dict[str, Any]]:
    """OLS slope summaries across targets; unreliable targets keep counts with NaN stats."""
    w0, w1 = const.COMMITMENT_TIMING_WINDOW_S
    rows: list[dict[str, Any]] = []
    for u, target in enumerate(targets):
        if reliable[u]:
            fit = ols_slope_summary(x, y_valid[:, u], null_slope=null_slope)
        else:
            fit = ols_slope_summary(np.empty(0), np.empty(0), null_slope=null_slope)
            fit["n_subjects"] = int(np.isfinite(y_valid[:, u]).sum())
        rows.append(
            {
                **prefix,
                target_col: target,
                **fit,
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
    targets: Sequence[Any],
    target_col: str,
    band: str,
    representation: str,
) -> list[dict[str, Any]]:
    """Descriptive Right minus Left lag on Right minus Left baseline regression rows."""
    r_res, l_res = lag_store[lock, "right"], lag_store[lock, "left"]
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
        "band": band,
        "lock": lock,
        "hand": "right_minus_left",
        **({} if target_col == "component" else {"representation": representation}),
    }
    return _regression_rows_for_targets(
        x_diff, y_diff, diff_diag, reliable, targets, target_col, prefix, 0.0
    )


def _spatial_covariate_clusters(
    y_valid: np.ndarray,
    x_hand: np.ndarray,
    adjacency: Any,
    targets: Sequence[Any],
    null_slope: float,
    reliable: np.ndarray,
    prefix: Mapping[str, Any],
    seed_seq: np.random.SeedSequence,
    n_permutations: int,
) -> list[dict[str, Any]]:
    """Run primary spatial covariate-cluster permutation and attach ``roi_tags``."""
    cl_df = permutation_covariate_cluster_table(
        y_valid,
        x_hand,
        adjacency=adjacency,
        space_labels=[str(t) for t in targets],
        null_slope=null_slope,
        valid_mask=reliable,
        cluster_forming_p=const.CLUSTER_FORMING_ALPHA,
        n_permutations=n_permutations,
        random_state=int(seed_seq.spawn(1)[0].generate_state(1)[0]),
    )
    cl_df["roi_tags"] = roi_tags(cl_df["regions"])
    head_cl = {**prefix, "null_slope": float(null_slope)}
    return [{**head_cl, **row} for row in cl_df.to_dict("records")]


def _fit_target_group(
    curves_by_lock: Mapping[str, np.ndarray],
    times: Mapping[str, np.ndarray],
    baselines_s: np.ndarray,
    subjects: Sequence[str],
    targets: Sequence[Any],
    *,
    band: str,
    representation: str,
    target_col: str,
    adjacency: Any,
    seed_seq: np.random.SeedSequence,
    n_permutations: int,
    min_valid: int,
    min_median_r: float,
    save_participant_lags: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[pd.DataFrame]]:
    """Compute lags, shared reliability mask, regressions, and primary spatial clusters."""
    locks = [lk for lk in const.COMMITMENT_TIMING_LOCKS if lk in curves_by_lock]
    ref_lock = (
        const.COMMITMENT_TIMING_PRIMARY_LOCK
        if const.COMMITMENT_TIMING_PRIMARY_LOCK in locks
        else locks[0]
    )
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
            diag_store[lock, hand] = _lag_diagnostics(res, min_valid, min_median_r)
    shared_mask = {
        hand: diag_store[ref_lock, hand]["reliable"] for hand in const.COMMITMENT_TIMING_HANDS
    }
    shared_mask["right_minus_left"] = shared_mask["right"] & shared_mask["left"]

    reg_rows: list[dict[str, Any]] = []
    cl_rows: list[dict[str, Any]] = []
    part_frames: list[pd.DataFrame] = []
    for lock in locks:
        is_primary = lock == const.COMMITMENT_TIMING_PRIMARY_LOCK
        for h_i, hand in enumerate(const.COMMITMENT_TIMING_HANDS):
            res, diag, rel = lag_store[lock, hand], diag_store[lock, hand], shared_mask[hand]
            y_valid = np.where(res["valid"], res["lags"], np.nan)
            x_hand = baselines_s[:, h_i]
            if save_participant_lags:
                head = {"band": band, "representation": representation, "lock": lock, "hand": hand}
                part_frames.append(_participant_lag_rows(subjects, x_hand, res, head, targets))
            prefix = {
                "band": band,
                "lock": lock,
                "hand": hand,
                **({} if target_col == "component" else {"representation": representation}),
            }
            for null_slope in const.COMMITMENT_TIMING_NULL_SLOPES[lock]:
                reg_rows += _regression_rows_for_targets(
                    x_hand, y_valid, diag, rel, targets, target_col, prefix, null_slope
                )
                if is_primary and adjacency is not None:
                    cl_rows += _spatial_covariate_clusters(
                        y_valid,
                        x_hand,
                        adjacency,
                        targets,
                        null_slope,
                        rel,
                        prefix,
                        seed_seq,
                        n_permutations,
                    )
        reg_rows += _hand_diff_rows(
            lock,
            lag_store,
            diag_store,
            baselines_s,
            shared_mask["right_minus_left"],
            targets,
            target_col,
            band,
            representation,
        )
    return reg_rows, cl_rows, part_frames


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
    subjects: Sequence[str],
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    common: Mapping[str, Any],
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Replicated component lag regressions with primary BH adjustment and participant lags."""
    pc_rows: list[dict[str, Any]] = []
    part_frames: list[pd.DataFrame] = []
    for band, comps in replicated.items():
        if not comps:
            continue
        locks = [lk for lk in const.COMMITMENT_TIMING_LOCKS if (band, lk) in pc_curves]
        if not locks:
            continue
        idx = [c - 1 for c in comps]
        s_vec = np.array([display_signs.get((band, c), 1.0) for c in comps], dtype=float)
        by_lk = {lk: pc_curves[band, lk][..., idx] * s_vec for lk in locks}
        r_list, _, p_list = _fit_target_group(
            by_lk,
            times,
            baselines_s,
            subjects,
            [int(c) for c in comps],
            band=band,
            representation="pc",
            target_col="component",
            adjacency=None,
            save_participant_lags=True,
            **common,
        )
        pc_rows += r_list
        part_frames += [df.assign(target=df["target"].map(lambda c: f"PC{c}")) for df in p_list]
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
    subjects: Sequence[str],
    sources: Sequence[str],
    stems: Sequence[str],
    adj_360: Any,
    adj_180: Any,
    *,
    pc_curves: Mapping[tuple[str, str], np.ndarray] | None = None,
    replicated: Mapping[str, Sequence[int]] | None = None,
    display_signs: Mapping[tuple[str, int], float] | None = None,
    seed: int = const.COMMITMENT_TIMING_SEED,
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS,
    min_valid: int = const.COMMITMENT_TIMING_MIN_VALID,
    min_median_r: float = const.COMMITMENT_TIMING_MIN_MEDIAN_R,
) -> dict[str, pd.DataFrame]:
    """Lag-vs-baseline regressions, primary spatial clusters, and participant lags."""
    rois = {k: v for k, v in roi_columns(stems, const.REGIONAL_ROI_STEMS).items() if v.size}
    roi_names = list(rois)
    reg_rows: list[dict[str, Any]] = []
    cl_rows: list[dict[str, Any]] = []
    part_frames: list[pd.DataFrame] = []
    common = {
        "seed_seq": np.random.SeedSequence(seed),
        "n_permutations": n_permutations,
        "min_valid": min_valid,
        "min_median_r": min_median_r,
    }
    for band in dict.fromkeys(band for band, _ in regional_curves):
        locks = [lk for lk in const.COMMITMENT_TIMING_LOCKS if (band, lk) in regional_curves]
        by_rep = {
            "region_360": {lk: regional_curves[band, lk]["region_360"] for lk in locks},
            "pair_180": {lk: regional_curves[band, lk]["pair_180"] for lk in locks},
            "roi_pair": {
                lk: roi_means(regional_curves[band, lk]["pair_180"], rois) for lk in locks
            },
        }
        for rep, labels, adj, save_lags in (
            ("region_360", sources, adj_360, False),
            ("pair_180", stems, adj_180, False),
            ("roi_pair", roi_names, None, True),
        ):
            r_list, c_list, p_list = _fit_target_group(
                by_rep[rep],
                times,
                baselines_s,
                subjects,
                labels,
                band=band,
                representation=rep,
                target_col="target",
                adjacency=adj,
                save_participant_lags=save_lags,
                **common,
            )
            reg_rows += r_list
            cl_rows += c_list
            part_frames += p_list

    pcs_df = pd.DataFrame()
    if pc_curves and replicated:
        pcs_df, pc_parts = _pc_timing_outputs(
            pc_curves, times, baselines_s, subjects, replicated, display_signs or {}, common
        )
        part_frames += pc_parts
    regional_df, clusters_df = _adjust_regional_timing(pd.DataFrame(reg_rows), cl_rows)
    return {
        "lag_regression_regional": regional_df,
        "lag_regression_clusters": clusters_df,
        "lag_regression_pcs": pcs_df,
        "participant_lags": pd.concat(part_frames, ignore_index=True)
        if part_frames
        else pd.DataFrame(),
    }


__all__ = [
    "commitment_timing_tables",
    "hand_motor_baselines_s",
    "participant_timing_curves",
    "pc_timing_curves",
]
