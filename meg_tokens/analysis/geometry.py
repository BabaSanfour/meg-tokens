"""Step 3: per-participant trajectory geometry via ``coco-pipe``.

Implements the locked geometry specification in ``PCA_DECISIONS.md``:
- Trials with any non-finite projection inside the analysis window are left out
  once on load so every geometry measure uses the exact same finite trials at
  every time point; condition means use ``np.mean`` and any remaining NaN raises.
- Zero-phase Gaussian smoothing (default sigma = 25 ms; checks 10 and 50 ms)
  before speed, turn time, and exploratory curvature/turning angle/tortuosity.
- Unsmoothed trajectories for condition separation (centroid main; Mahalanobis
  via ``coco-pipe`` ``trajectory_separation(..., method="mahalanobis")``).
- Noise control via equalized trial counts (mean over 50 fixed-seed stratified
  subsamples down to the smaller condition's count) plus a cross-validated
  split-half check.
- Turn time via two-segment continuous piecewise-linear hinge fit over
  [-1.0, +0.13] s around the press (break point searched from -0.9 to +0.03 s
  at 10 ms steps), with checks on [-1.0, +0.30] s and speed-masked angular speed.
- Exploratory metrics only: curvature, turning angle, tortuosity. Distance from
  the centre is never computed.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
from coco_pipe.dim_reduction import (
    smooth_trajectory,
    trajectory_curvature,
    trajectory_separation,
    trajectory_speed,
    trajectory_tortuosity,
    trajectory_turn_time,
    trajectory_turning_angle,
)
from coco_pipe.dim_reduction.evaluation import TrajectoryResult

from meg_tokens.analysis.pca import window_mask


DEFAULT_PAIR_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("fast-right_vs_slow-right", ("fast-right",), ("slow-right",)),
    ("fast-left_vs_slow-left", ("fast-left",), ("slow-left",)),
    ("fast-right_vs_fast-left", ("fast-right",), ("fast-left",)),
    ("slow-right_vs_slow-left", ("slow-right",), ("slow-left",)),
    ("fast_vs_slow", ("fast-right", "fast-left"), ("slow-right", "slow-left")),
    ("right_vs_left", ("fast-right", "slow-right"), ("fast-left", "slow-left")),
)


def _select_trials(
    groups: Mapping[str, np.ndarray], names: Sequence[str]
) -> np.ndarray:
    parts = [np.asarray(groups[name], dtype=int) for name in names if name in groups and len(groups[name]) > 0]
    if not parts:
        return np.array([], dtype=int)
    return np.sort(np.concatenate(parts))


def _summarize_curve(
    curve: np.ndarray, times: np.ndarray, window: tuple[float, float]
) -> tuple[float, float, float, float]:
    """Return (window_mean, peak, peak_time, auc) over ``window``, NaN-safe."""
    mask = window_mask(times, window)
    sub = np.asarray(curve, dtype=float)[mask]
    t_sub = times[mask]
    if sub.size == 0 or not np.all(np.isfinite(sub)):
        return float("nan"), float("nan"), float("nan"), float("nan")
    peak_idx = int(np.argmax(sub))
    return (
        float(np.mean(sub)),
        float(sub[peak_idx]),
        float(t_sub[peak_idx]),
        float(np.trapezoid(sub, t_sub)),
    )


def _angular_speed_turn_time(
    traj: np.ndarray,
    times: np.ndarray,
    *,
    window: tuple[float, float],
    min_speed_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Peak speed-masked angular speed ``kappa * speed`` (rad/s) inside ``window``.

    Computes curvature with ``coco_pipe.dim_reduction.trajectory_curvature(...,
    method="gradient")`` and multiplies by the matching gradient speed.
    """
    arr = np.asarray(traj, dtype=np.float64)
    times_arr = np.asarray(times, dtype=np.float64)
    mask = window_mask(times_arr, window)
    if int(mask.sum()) < 3:
        raise ValueError(f"Turn window {window} contains fewer than 3 samples")
    sub = arr[..., mask, :]
    t_sub = times_arr[mask]
    dt = float(np.median(np.diff(t_sub)))
    curv = trajectory_curvature(sub, method="gradient")
    speed = np.linalg.norm(np.gradient(sub, dt, axis=-2), axis=-1)
    omega = curv * speed

    lead_shape = arr.shape[:-2]
    flat_sub = sub.reshape(-1, t_sub.size, arr.shape[-1])
    flat_spd = speed.reshape(-1, t_sub.size)
    flat_om = omega.reshape(-1, t_sub.size)
    turn_time = np.full(flat_sub.shape[0], np.nan, dtype=np.float64)
    peak_omega = np.full(flat_sub.shape[0], np.nan, dtype=np.float64)
    for idx in range(flat_sub.shape[0]):
        if not np.all(np.isfinite(flat_sub[idx])):
            continue
        spd_i = flat_spd[idx]
        peak_spd = float(np.max(spd_i))
        if peak_spd <= 0.0:
            continue
        valid = (spd_i >= min_speed_fraction * peak_spd) & np.isfinite(flat_om[idx])
        if not np.any(valid):
            continue
        masked = np.where(valid, flat_om[idx], -np.inf)
        best = int(np.argmax(masked))
        turn_time[idx] = float(t_sub[best])
        peak_omega[idx] = float(flat_om[idx, best])
    return turn_time.reshape(lead_shape), peak_omega.reshape(lead_shape)


def _equalized_pair_metrics(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    times: np.ndarray,
    *,
    smooth_sigma_s: float,
    equalize_trials: bool,
    n_draws: int,
    rng: np.random.Generator,
    n_split_halves: int = 20,
) -> dict[str, np.ndarray | int]:
    """Compute equal-N speed (smoothed), equal-N centroid separation (unsmoothed),
    and cross-validated split-half squared speed and separation for one pair."""
    if not np.all(np.isfinite(scores_a)) or not np.all(np.isfinite(scores_b)):
        raise ValueError("Non-finite projection in pair scores after trial filtering")
    n_a, n_b = scores_a.shape[0], scores_b.shape[0]
    n_times = times.size
    m = min(n_a, n_b)
    out: dict[str, np.ndarray | int] = {"n_a": n_a, "n_b": n_b, "n_matched": m}

    if m < 1:
        nan_t = np.full(n_times, np.nan, dtype=np.float64)
        nan_s = np.full(n_times - 1, np.nan, dtype=np.float64)
        out.update(
            {
                "speed_a": nan_s,
                "speed_b": nan_s.copy(),
                "centroid_separation": nan_t,
                "cv_speed_sq_a": nan_s.copy(),
                "cv_speed_sq_b": nan_s.copy(),
                "cv_separation_sq": nan_t.copy(),
            }
        )
        return out

    if equalize_trials and (n_a != n_b):
        draws = n_draws
        means_a = np.empty((draws, n_times, scores_a.shape[-1]), dtype=np.float64)
        means_b = np.empty((draws, n_times, scores_b.shape[-1]), dtype=np.float64)
        for d in range(draws):
            idx_a = rng.choice(n_a, size=m, replace=False) if n_a > m else np.arange(n_a)
            idx_b = rng.choice(n_b, size=m, replace=False) if n_b > m else np.arange(n_b)
            means_a[d] = np.mean(scores_a[idx_a], axis=0)
            means_b[d] = np.mean(scores_b[idx_b], axis=0)
    else:
        means_a = np.mean(scores_a, axis=0, dtype=np.float64)[None]
        means_b = np.mean(scores_b, axis=0, dtype=np.float64)[None]

    # Separation on UNSMOOTHED means (PCA_DECISIONS.md).
    sep_draws = np.linalg.norm(means_a - means_b, axis=-1)  # (draws, n_times)
    centroid_sep = np.mean(sep_draws, axis=0)

    # Speed on SMOOTHED means.
    sm_a = smooth_trajectory(means_a, sigma=smooth_sigma_s, time=times)
    sm_b = smooth_trajectory(means_b, sigma=smooth_sigma_s, time=times)
    speed_a = np.mean(trajectory_speed(sm_a, time=times), axis=0)
    speed_b = np.mean(trajectory_speed(sm_b, time=times), axis=0)

    # Split-half cross-validated squared separation (unsmoothed) & squared speed (smoothed).
    dt_arr = np.diff(times)
    if n_a >= 2 and n_b >= 2:
        ha_len, hb_len = n_a // 2, n_b // 2
        d_dim = scores_a.shape[-1]
        ma1_all = np.empty((n_split_halves, n_times, d_dim), dtype=np.float64)
        ma2_all = np.empty((n_split_halves, n_times, d_dim), dtype=np.float64)
        mb1_all = np.empty((n_split_halves, n_times, d_dim), dtype=np.float64)
        mb2_all = np.empty((n_split_halves, n_times, d_dim), dtype=np.float64)
        for h_idx in range(n_split_halves):
            pa = rng.permutation(n_a)
            pb = rng.permutation(n_b)
            ma1_all[h_idx] = np.mean(scores_a[pa[:ha_len]], axis=0, dtype=np.float64)
            ma2_all[h_idx] = np.mean(scores_a[pa[ha_len:]], axis=0, dtype=np.float64)
            mb1_all[h_idx] = np.mean(scores_b[pb[:hb_len]], axis=0, dtype=np.float64)
            mb2_all[h_idx] = np.mean(scores_b[pb[hb_len:]], axis=0, dtype=np.float64)
        cv_sep_sq = np.mean(
            np.sum((ma1_all - mb1_all) * (ma2_all - mb2_all), axis=-1), axis=0
        )

        sa1 = smooth_trajectory(ma1_all, sigma=smooth_sigma_s, time=times)
        sa2 = smooth_trajectory(ma2_all, sigma=smooth_sigma_s, time=times)
        sb1 = smooth_trajectory(mb1_all, sigma=smooth_sigma_s, time=times)
        sb2 = smooth_trajectory(mb2_all, sigma=smooth_sigma_s, time=times)
        va1 = np.diff(sa1, axis=-2) / dt_arr[None, :, None]
        va2 = np.diff(sa2, axis=-2) / dt_arr[None, :, None]
        vb1 = np.diff(sb1, axis=-2) / dt_arr[None, :, None]
        vb2 = np.diff(sb2, axis=-2) / dt_arr[None, :, None]
        cv_speed_sq_a = np.mean(np.sum(va1 * va2, axis=-1), axis=0)
        cv_speed_sq_b = np.mean(np.sum(vb1 * vb2, axis=-1), axis=0)
    else:
        cv_sep_sq = np.full(n_times, np.nan, dtype=np.float64)
        cv_speed_sq_a = np.full(n_times - 1, np.nan, dtype=np.float64)
        cv_speed_sq_b = np.full(n_times - 1, np.nan, dtype=np.float64)

    out.update(
        {
            "speed_a": speed_a,
            "speed_b": speed_b,
            "centroid_separation": centroid_sep,
            "cv_speed_sq_a": cv_speed_sq_a,
            "cv_speed_sq_b": cv_speed_sq_b,
            "cv_separation_sq": cv_sep_sq,
        }
    )
    return out


def compute_band_geometry(
    single_trial_scores: Sequence[np.ndarray],
    trial_groups: Sequence[Mapping[str, np.ndarray]],
    subjects: Sequence[str],
    group_names: Sequence[str],
    times: np.ndarray,
    *,
    summary_window_s: tuple[float, float] = (-1.25, 1.2),
    smooth_sigma_ms: float = 25.0,
    smooth_checks_ms: Sequence[float] = (10.0, 50.0),
    equalize_trials: bool = True,
    equalize_draws: int = 50,
    equalize_seed: int = 0,
    turn_window_s: tuple[float, float] = (-1.0, 0.13),
    turn_margin_s: float = 0.10,
    turn_step_ms: float = 10.0,
    turn_wide_window_s: tuple[float, float] = (-1.0, 0.30),
    angular_min_speed_fraction: float = 0.25,
    top_k: int = 4,
    pair_specs: Sequence[tuple[str, tuple[str, ...], tuple[str, ...]]] | None = None,
) -> dict[str, object]:
    """Compute per-participant trajectory geometry for one frequency band.

    All selected trials in ``trial_groups`` must be finite across ``times``;
    any non-finite entry raises ``ValueError``.

    Parameters
    ----------
    single_trial_scores
        Sequence (one per participant) of arrays with shape
        ``(n_trials, n_times, n_components >= top_k)``.
    trial_groups
        Sequence (one per participant) of ``group_name -> trial index array``
        mappings for the fit condition groups (already filtered to finite trials).
    subjects
        Participant identifiers.
    group_names
        Ordered condition-group names present in ``trial_groups``.
    times
        1D timestamp vector in seconds matching axis 1 of each score array.
    """
    n_subjects = len(subjects)
    n_groups = len(group_names)
    times_arr = np.asarray(times, dtype=np.float64)
    n_times = times_arr.size
    speed_times = times_arr[:-1]
    k_dims = min(top_k, min(arr.shape[-1] for arr in single_trial_scores))
    spaces: list[tuple[str, slice]] = [("top4", slice(0, k_dims))] + [
        (f"pc{i + 1}", slice(i, i + 1)) for i in range(k_dims)
    ]
    sigmas_ms = [float(smooth_sigma_ms)] + [
        float(s) for s in smooth_checks_ms if abs(float(s) - float(smooth_sigma_ms)) > 1e-9
    ]

    # Resolve pairwise contrasts applicable to the current group_names.
    group_set = set(group_names)
    if pair_specs is None:
        active_pairs = [
            (name, a, b)
            for name, a, b in DEFAULT_PAIR_SPECS
            if all(g in group_set for g in a) and all(g in group_set for g in b)
        ]
        if not active_pairs:
            raise ValueError(
                f"None of DEFAULT_PAIR_SPECS match group_names={list(group_names)!r}; "
                "pass explicit pair_specs."
            )
    else:
        active_pairs = list(pair_specs)
        for pair_name, a, b in active_pairs:
            if not a or not b:
                raise ValueError(f"Pair spec {pair_name!r} must have non-empty group lists")
            unknown = sorted((set(a) | set(b)) - group_set)
            if unknown:
                raise ValueError(
                    f"Unknown group name(s) {unknown} in pair spec {pair_name!r}; "
                    f"available groups: {list(group_names)!r}"
                )

    # Full-trial per-participant condition means in top-k space: (n_sub, n_groups, n_times, k_dims)
    cond_means = np.empty((n_subjects, n_groups, n_times, k_dims), dtype=np.float64)
    cond_counts = np.zeros((n_subjects, n_groups), dtype=np.int32)
    for s_idx in range(n_subjects):
        scores_sub = np.asarray(single_trial_scores[s_idx][..., :k_dims], dtype=np.float64)
        for g_idx, g_name in enumerate(group_names):
            rows = np.asarray(trial_groups[s_idx].get(g_name, ()), dtype=int)
            cond_counts[s_idx, g_idx] = rows.size
            if rows.size == 0:
                raise ValueError(
                    f"Condition group {g_name!r} for subject {subjects[s_idx]!r} has 0 "
                    "finite trials in the analysis window"
                )
            selected = scores_sub[rows]
            if not np.all(np.isfinite(selected)):
                raise ValueError(
                    f"Non-finite projection in selected trials for subject "
                    f"{subjects[s_idx]!r}, group {g_name!r}"
                )
            cond_means[s_idx, g_idx] = np.mean(selected, axis=0)
    if not np.all(np.isfinite(cond_means)):
        raise ValueError("Non-finite condition mean computed in geometry")

    # 1. Per-condition smoothed speed & turn time across all spaces and smoothing sigmas.
    condition_metrics: dict[str, dict[str, np.ndarray]] = {}
    turn_step_s = float(turn_step_ms) / 1000.0
    for space_name, slc in spaces:
        space_out: dict[str, np.ndarray] = {}
        grid_space = cond_means[..., slc]
        is_multidim = grid_space.shape[-1] >= 2

        for sigma_ms in sigmas_ms:
            tag = f"sigma{int(round(sigma_ms))}ms"
            sm_grid = smooth_trajectory(
                grid_space, sigma=sigma_ms / 1000.0, time=times_arr
            )
            spd = trajectory_speed(sm_grid, time=times_arr)  # (n_sub, n_groups, n_times - 1)
            if not np.all(np.isfinite(spd)):
                raise ValueError(f"Non-finite speed in space={space_name!r}, {tag}")
            spd_mean = np.empty((n_subjects, n_groups), dtype=np.float64)
            spd_peak = np.empty((n_subjects, n_groups), dtype=np.float64)
            spd_peak_t = np.empty((n_subjects, n_groups), dtype=np.float64)
            spd_auc = np.empty((n_subjects, n_groups), dtype=np.float64)
            for s_idx in range(n_subjects):
                for g_idx in range(n_groups):
                    m_val, p_val, pt_val, auc_val = _summarize_curve(
                        spd[s_idx, g_idx], speed_times, summary_window_s
                    )
                    spd_mean[s_idx, g_idx] = m_val
                    spd_peak[s_idx, g_idx] = p_val
                    spd_peak_t[s_idx, g_idx] = pt_val
                    spd_auc[s_idx, g_idx] = auc_val

            tau_main, det_main = trajectory_turn_time(
                sm_grid,
                times_arr,
                window=turn_window_s,
                margin=turn_margin_s,
                step=turn_step_s,
            )
            if not np.all(np.isfinite(tau_main)):
                raise ValueError(f"Non-finite turn_time in space={space_name!r}, {tag}")
            space_out[f"speed_timecourse_{tag}"] = spd
            space_out[f"speed_mean_{tag}"] = spd_mean
            space_out[f"speed_peak_{tag}"] = spd_peak
            space_out[f"speed_peak_time_{tag}"] = spd_peak_t
            space_out[f"speed_auc_{tag}"] = spd_auc
            space_out[f"turn_time_hinge_{tag}"] = tau_main
            space_out[f"turn_angle_hinge_{tag}"] = det_main["turn_angle"]
            space_out[f"turn_r2_hinge_{tag}"] = det_main["r2"]

            # Wider-window hinge check & angular-speed check at main sigma.
            if abs(sigma_ms - smooth_sigma_ms) <= 1e-9:
                tau_wide, det_wide = trajectory_turn_time(
                    sm_grid,
                    times_arr,
                    window=turn_wide_window_s,
                    margin=turn_margin_s,
                    step=turn_step_s,
                )
                space_out["turn_time_hinge_wide"] = tau_wide
                space_out["turn_angle_hinge_wide"] = det_wide["turn_angle"]
                space_out["turn_r2_hinge_wide"] = det_wide["r2"]

                if is_multidim:
                    tau_ang, peak_ang = _angular_speed_turn_time(
                        sm_grid,
                        times_arr,
                        window=turn_window_s,
                        min_speed_fraction=angular_min_speed_fraction,
                    )
                    space_out["turn_time_angular_speed"] = tau_ang
                    space_out["peak_angular_speed"] = peak_ang

                    # Exploratory-only metrics on smoothed 4D trajectories (NO distance_from_center).
                    tr_res = TrajectoryResult.from_grid(
                        sm_grid, times_arr, list(subjects), list(group_names)
                    ).slice_time(summary_window_s[0], summary_window_s[1])
                    curv = trajectory_curvature(tr_res.trajectories, method="cosine")
                    tang = trajectory_turning_angle(tr_res.trajectories)
                    tort = trajectory_tortuosity(tr_res.trajectories)
                    space_out["exploratory_mean_curvature"] = np.mean(curv, axis=-1).reshape(
                        n_subjects, n_groups
                    )
                    space_out["exploratory_mean_turning_angle"] = np.mean(tang, axis=-1).reshape(
                        n_subjects, n_groups
                    )
                    space_out["exploratory_tortuosity"] = tort.reshape(n_subjects, n_groups)

        condition_metrics[space_name] = space_out

    # 2. Equalized trial-count pairwise speed & separation (centroid main, Mahalanobis check,
    #    plus cross-validated split-half check).
    pair_metrics: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    main_sigma_s = float(smooth_sigma_ms) / 1000.0
    for space_name, slc in spaces:
        pair_metrics[space_name] = {}
        for p_idx, (pair_name, groups_a, groups_b) in enumerate(active_pairs):
            speed_a_all = np.full((n_subjects, n_times - 1), np.nan)
            speed_b_all = np.full((n_subjects, n_times - 1), np.nan)
            centroid_all = np.full((n_subjects, n_times), np.nan)
            mahal_all = np.full((n_subjects, n_times), np.nan)
            cv_sep_all = np.full((n_subjects, n_times), np.nan)
            cv_va_all = np.full((n_subjects, n_times - 1), np.nan)
            cv_vb_all = np.full((n_subjects, n_times - 1), np.nan)
            n_a_all = np.zeros(n_subjects, dtype=np.int32)
            n_b_all = np.zeros(n_subjects, dtype=np.int32)
            n_matched_all = np.zeros(n_subjects, dtype=np.int32)
            centroid_peak = np.full(n_subjects, np.nan)
            centroid_peak_t = np.full(n_subjects, np.nan)
            centroid_auc = np.full(n_subjects, np.nan)
            mahal_peak = np.full(n_subjects, np.nan)
            mahal_peak_t = np.full(n_subjects, np.nan)
            mahal_auc = np.full(n_subjects, np.nan)

            for s_idx in range(n_subjects):
                rng = np.random.default_rng(equalize_seed + 1009 * p_idx + 37 * s_idx)
                rows_a = _select_trials(trial_groups[s_idx], groups_a)
                rows_b = _select_trials(trial_groups[s_idx], groups_b)
                scores_sub = np.asarray(single_trial_scores[s_idx][..., slc], dtype=np.float64)
                sa = scores_sub[rows_a]
                sb = scores_sub[rows_b]

                eq = _equalized_pair_metrics(
                    sa,
                    sb,
                    times_arr,
                    smooth_sigma_s=main_sigma_s,
                    equalize_trials=equalize_trials,
                    n_draws=equalize_draws,
                    rng=rng,
                )
                n_a_all[s_idx] = int(eq["n_a"])
                n_b_all[s_idx] = int(eq["n_b"])
                n_matched_all[s_idx] = int(eq["n_matched"])
                speed_a_all[s_idx] = eq["speed_a"]
                speed_b_all[s_idx] = eq["speed_b"]
                centroid_all[s_idx] = eq["centroid_separation"]
                cv_sep_all[s_idx] = eq["cv_separation_sq"]
                cv_va_all[s_idx] = eq["cv_speed_sq_a"]
                cv_vb_all[s_idx] = eq["cv_speed_sq_b"]

                if not np.all(np.isfinite(centroid_all[s_idx])):
                    raise ValueError(
                        f"Non-finite centroid separation in space={space_name!r}, "
                        f"pair={pair_name!r}, subject={subjects[s_idx]!r}"
                    )
                _, c_pk, c_pt, c_auc = _summarize_curve(
                    centroid_all[s_idx], times_arr, summary_window_s
                )
                centroid_peak[s_idx], centroid_peak_t[s_idx], centroid_auc[s_idx] = (
                    c_pk,
                    c_pt,
                    c_auc,
                )

                # Mahalanobis check on UNSMOOTHED single-trial projections via coco-pipe directly.
                if sa.shape[0] >= 2 and sb.shape[0] >= 2:
                    stacked = np.concatenate([sa, sb], axis=0)
                    labels = np.array(["A"] * sa.shape[0] + ["B"] * sb.shape[0])
                    m_curve = trajectory_separation(
                        stacked, labels, method="mahalanobis"
                    )[("A", "B")]
                    if not np.all(np.isfinite(m_curve)):
                        raise ValueError(
                            f"Non-finite Mahalanobis separation in space={space_name!r}, "
                            f"pair={pair_name!r}, subject={subjects[s_idx]!r}"
                        )
                    mahal_all[s_idx] = m_curve
                    _, m_pk, m_pt, m_auc = _summarize_curve(
                        m_curve, times_arr, summary_window_s
                    )
                    mahal_peak[s_idx], mahal_peak_t[s_idx], mahal_auc[s_idx] = (
                        m_pk,
                        m_pt,
                        m_auc,
                    )

            pair_metrics[space_name][pair_name] = {
                "n_a": n_a_all,
                "n_b": n_b_all,
                "n_matched": n_matched_all,
                "equal_n_speed_a": speed_a_all,
                "equal_n_speed_b": speed_b_all,
                "centroid_separation": centroid_all,
                "centroid_peak": centroid_peak,
                "centroid_peak_time": centroid_peak_t,
                "centroid_auc": centroid_auc,
                "mahalanobis_separation": mahal_all,
                "mahalanobis_peak": mahal_peak,
                "mahalanobis_peak_time": mahal_peak_t,
                "mahalanobis_auc": mahal_auc,
                "cv_separation_sq": cv_sep_all,
                "cv_speed_sq_a": cv_va_all,
                "cv_speed_sq_b": cv_vb_all,
            }

    return {
        "subjects": list(subjects),
        "groups": list(group_names),
        "times": times_arr,
        "speed_times": speed_times,
        "condition_counts": cond_counts,
        "spaces": [name for name, _ in spaces],
        "sigmas_ms": sigmas_ms,
        "condition_metrics": condition_metrics,
        "pair_metrics": pair_metrics,
    }


__all__ = ["DEFAULT_PAIR_SPECS", "compute_band_geometry"]
