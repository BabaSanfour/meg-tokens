"""Step 3: per-participant trajectory geometry via ``coco-pipe``.

- Zero-phase Gaussian smoothing (default sigma = 25 ms; checks 10 and 50 ms)
  before speed, hinge turn time, and exploratory curvature/turning angle/tortuosity.
- Unsmoothed equal-N centroid separation and smoothed equal-N condition speeds
  via ``trajectory_equal_n_separation_speed``.
- Cross-validated split-half squared separation and squared speeds via
  ``trajectory_cv_separation_speed``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from coco_pipe.dim_reduction import (
    smooth_trajectory,
    trajectory_curvature,
    trajectory_curve_summary,
    trajectory_cv_separation_speed,
    trajectory_equal_n_separation_speed,
    trajectory_speed,
    trajectory_tortuosity,
    trajectory_turn_time,
    trajectory_turning_angle,
)
import numpy as np

from meg_tokens.analysis.pca import window_mask
from meg_tokens.core.constants import (
    EQUALIZE_DRAWS,
    EQUALIZE_SEED,
    EQUALIZE_TRIALS,
    FIT_WINDOW_S,
    GEOMETRY_CV_SPLIT_HALVES,
    SMOOTH_CHECKS_MS,
    SMOOTH_SIGMA_MS,
    TOP_K_COMPONENTS,
    TURN_MARGIN_S,
    TURN_STEP_MS,
    TURN_WIDE_WINDOW_S,
    TURN_WINDOW_S,
)

DEFAULT_PAIR_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("fast-right_vs_slow-right", ("fast-right",), ("slow-right",)),
    ("fast-left_vs_slow-left", ("fast-left",), ("slow-left",)),
    ("fast-right_vs_fast-left", ("fast-right",), ("fast-left",)),
    ("slow-right_vs_slow-left", ("slow-right",), ("slow-left",)),
    ("fast_vs_slow", ("fast-right", "fast-left"), ("slow-right", "slow-left")),
    ("right_vs_left", ("fast-right", "slow-right"), ("fast-left", "slow-left")),
)


def _select_trials(groups: Mapping[str, np.ndarray], names: Sequence[str]) -> np.ndarray:
    return np.sort(np.concatenate([np.asarray(groups[name], dtype=int) for name in names]))


def _condition_means(
    scores_64: Sequence[np.ndarray],
    trial_groups: Sequence[Mapping[str, np.ndarray]],
    subjects: Sequence[str],
    group_names: Sequence[str],
    n_times: int,
    k_dims: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-participant condition means ``(n_sub, n_groups, n_times, k_dims)`` and counts."""
    n_subjects, n_groups = len(subjects), len(group_names)
    cond_means = np.empty((n_subjects, n_groups, n_times, k_dims), dtype=np.float64)
    cond_counts = np.zeros((n_subjects, n_groups), dtype=np.int32)
    for s_idx, scores_sub in enumerate(scores_64):
        for g_idx, g_name in enumerate(group_names):
            rows = np.asarray(trial_groups[s_idx].get(g_name, ()), dtype=int)
            cond_counts[s_idx, g_idx] = rows.size
            if rows.size == 0:
                raise ValueError(
                    f"Condition group {g_name!r} for subject {subjects[s_idx]!r} has 0 "
                    "finite trials in the analysis window"
                )
            cond_means[s_idx, g_idx] = np.mean(scores_sub[rows], axis=0)
    return cond_means, cond_counts


def _condition_space_metrics(
    grid_space: np.ndarray,
    times_arr: np.ndarray,
    speed_times: np.ndarray,
    *,
    summary_window_s: tuple[float, float],
    smooth_sigma_ms: float,
    sigmas_ms: Sequence[float],
    turn_window_s: tuple[float, float],
    turn_margin_s: float,
    turn_step_s: float,
    turn_wide_window_s: tuple[float, float],
) -> dict[str, np.ndarray]:
    """Compute per-condition speed summaries, hinge turn times, and exploratory metrics."""
    space_out: dict[str, np.ndarray] = {}
    spd_mask = window_mask(speed_times, summary_window_s)
    exp_mask = window_mask(times_arr, summary_window_s)
    is_multidim = grid_space.shape[-1] >= 2

    for sigma_ms in sigmas_ms:
        tag = f"sigma{int(round(sigma_ms))}ms"
        sm_grid = smooth_trajectory(grid_space, sigma=sigma_ms / 1000.0, time=times_arr)
        spd = trajectory_speed(sm_grid, time=times_arr)
        spd_summary = trajectory_curve_summary(spd[..., spd_mask], speed_times[spd_mask])
        tau_main, det_main = trajectory_turn_time(
            sm_grid, times_arr, window=turn_window_s, margin=turn_margin_s, step=turn_step_s
        )
        space_out[f"speed_timecourse_{tag}"] = spd
        space_out[f"speed_mean_{tag}"] = spd_summary["mean"]
        space_out[f"speed_peak_{tag}"] = spd_summary["peak"]
        space_out[f"speed_peak_time_{tag}"] = spd_summary["peak_time"]
        space_out[f"speed_auc_{tag}"] = spd_summary["auc"]
        space_out[f"turn_time_hinge_{tag}"] = tau_main
        space_out[f"turn_angle_hinge_{tag}"] = det_main["turn_angle"]
        space_out[f"turn_r2_hinge_{tag}"] = det_main["r2"]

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
                exp_traj = sm_grid[..., exp_mask, :]
                space_out["exploratory_mean_curvature"] = np.mean(
                    trajectory_curvature(exp_traj, method="cosine"), axis=-1
                )
                space_out["exploratory_mean_turning_angle"] = np.mean(
                    trajectory_turning_angle(exp_traj), axis=-1
                )
                space_out["exploratory_tortuosity"] = trajectory_tortuosity(exp_traj)

    return space_out


def _pair_space_metrics(
    scores_64: Sequence[np.ndarray],
    trial_groups: Sequence[Mapping[str, np.ndarray]],
    active_pairs: Sequence[tuple[str, tuple[str, ...], tuple[str, ...]]],
    slc: slice,
    times_arr: np.ndarray,
    *,
    summary_window_s: tuple[float, float],
    main_sigma_s: float,
    equalize_trials: bool,
    equalize_draws: int,
    equalize_seed: int,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute pairwise equal-N separation/speed and cross-validated split-half metrics."""
    n_subjects, n_times = len(scores_64), times_arr.size
    t_mask = window_mask(times_arr, summary_window_s)
    out: dict[str, dict[str, np.ndarray]] = {}

    for p_idx, (pair_name, groups_a, groups_b) in enumerate(active_pairs):
        speed_a_all = np.full((n_subjects, n_times - 1), np.nan)
        speed_b_all = np.full((n_subjects, n_times - 1), np.nan)
        centroid_all = np.full((n_subjects, n_times), np.nan)
        cv_sep_all = np.full((n_subjects, n_times), np.nan)
        cv_va_all = np.full((n_subjects, n_times - 1), np.nan)
        cv_vb_all = np.full((n_subjects, n_times - 1), np.nan)
        n_a_all = np.zeros(n_subjects, dtype=np.int32)
        n_b_all = np.zeros(n_subjects, dtype=np.int32)
        n_matched_all = np.zeros(n_subjects, dtype=np.int32)

        for s_idx in range(n_subjects):
            rows_a = _select_trials(trial_groups[s_idx], groups_a)
            rows_b = _select_trials(trial_groups[s_idx], groups_b)
            scores_sub = scores_64[s_idx][..., slc]
            sa, sb = scores_sub[rows_a], scores_sub[rows_b]
            n_a, n_b = sa.shape[0], sb.shape[0]
            n_a_all[s_idx], n_b_all[s_idx], n_matched_all[s_idx] = n_a, n_b, min(n_a, n_b)

            stacked = np.concatenate([sa, sb], axis=0)
            labels = np.array(["A"] * n_a + ["B"] * n_b)
            seed = equalize_seed + 1009 * p_idx + 37 * s_idx

            if equalize_trials:
                eq = trajectory_equal_n_separation_speed(
                    stacked,
                    labels,
                    times_arr,
                    smooth_sigma=main_sigma_s,
                    n_draws=equalize_draws,
                    random_state=seed,
                )[("A", "B")]
                centroid_all[s_idx] = eq["separation"]
                speed_a_all[s_idx] = eq["speed_a"]
                speed_b_all[s_idx] = eq["speed_b"]
            else:
                mean_a, mean_b = sa.mean(axis=0), sb.mean(axis=0)
                centroid_all[s_idx] = np.linalg.norm(mean_a - mean_b, axis=-1)
                speed_a_all[s_idx] = trajectory_speed(
                    smooth_trajectory(mean_a, sigma=main_sigma_s, time=times_arr),
                    time=times_arr,
                )
                speed_b_all[s_idx] = trajectory_speed(
                    smooth_trajectory(mean_b, sigma=main_sigma_s, time=times_arr),
                    time=times_arr,
                )

            cv = trajectory_cv_separation_speed(
                stacked,
                labels,
                times_arr,
                smooth_sigma=main_sigma_s,
                n_splits=GEOMETRY_CV_SPLIT_HALVES,
                random_state=seed + 10_000_000,
            )[("A", "B")]
            cv_sep_all[s_idx] = cv["separation_sq"]
            cv_va_all[s_idx] = cv["speed_sq_a"]
            cv_vb_all[s_idx] = cv["speed_sq_b"]

        sep_summary = trajectory_curve_summary(centroid_all[..., t_mask], times_arr[t_mask])
        out[pair_name] = {
            "n_a": n_a_all,
            "n_b": n_b_all,
            "n_matched": n_matched_all,
            "equal_n_speed_a": speed_a_all,
            "equal_n_speed_b": speed_b_all,
            "centroid_separation": centroid_all,
            "centroid_peak": sep_summary["peak"],
            "centroid_peak_time": sep_summary["peak_time"],
            "centroid_auc": sep_summary["auc"],
            "cv_separation_sq": cv_sep_all,
            "cv_speed_sq_a": cv_va_all,
            "cv_speed_sq_b": cv_vb_all,
        }
    return out


def compute_band_geometry(
    single_trial_scores: Sequence[np.ndarray],
    trial_groups: Sequence[Mapping[str, np.ndarray]],
    subjects: Sequence[str],
    group_names: Sequence[str],
    times: np.ndarray,
    *,
    summary_window_s: tuple[float, float] = FIT_WINDOW_S,
    smooth_sigma_ms: float = SMOOTH_SIGMA_MS,
    smooth_checks_ms: Sequence[float] = SMOOTH_CHECKS_MS,
    equalize_trials: bool = EQUALIZE_TRIALS,
    equalize_draws: int = EQUALIZE_DRAWS,
    equalize_seed: int = EQUALIZE_SEED,
    turn_window_s: tuple[float, float] = TURN_WINDOW_S,
    turn_margin_s: float = TURN_MARGIN_S,
    turn_step_ms: float = TURN_STEP_MS,
    turn_wide_window_s: tuple[float, float] = TURN_WIDE_WINDOW_S,
    top_k: int = TOP_K_COMPONENTS,
) -> dict[str, object]:
    """Compute per-participant trajectory geometry for one frequency band."""
    times_arr = np.asarray(times, dtype=np.float64)
    speed_times = times_arr[:-1]
    k_dims = min(top_k, min(arr.shape[-1] for arr in single_trial_scores))
    spaces: list[tuple[str, slice]] = [(f"top{k_dims}", slice(0, k_dims))] + [
        (f"pc{i + 1}", slice(i, i + 1)) for i in range(k_dims)
    ]
    sigmas_ms = [float(smooth_sigma_ms)] + [
        float(s)
        for s in smooth_checks_ms
        if abs(float(s) - float(smooth_sigma_ms)) > 1e-9
    ]

    group_set = set(group_names)
    active_pairs = [
        (name, a, b)
        for name, a, b in DEFAULT_PAIR_SPECS
        if all(g in group_set for g in a) and all(g in group_set for g in b)
    ]
    if not active_pairs:
        raise ValueError(
            f"None of DEFAULT_PAIR_SPECS match group_names={list(group_names)!r}"
        )

    scores_64 = [
        np.asarray(arr[..., :k_dims], dtype=np.float64) for arr in single_trial_scores
    ]
    cond_means, cond_counts = _condition_means(
        scores_64, trial_groups, subjects, group_names, times_arr.size, k_dims
    )

    turn_step_s = float(turn_step_ms) / 1000.0
    main_sigma_s = float(smooth_sigma_ms) / 1000.0
    condition_metrics = {
        space_name: _condition_space_metrics(
            cond_means[..., slc],
            times_arr,
            speed_times,
            summary_window_s=summary_window_s,
            smooth_sigma_ms=smooth_sigma_ms,
            sigmas_ms=sigmas_ms,
            turn_window_s=turn_window_s,
            turn_margin_s=turn_margin_s,
            turn_step_s=turn_step_s,
            turn_wide_window_s=turn_wide_window_s,
        )
        for space_name, slc in spaces
    }
    pair_metrics = {
        space_name: _pair_space_metrics(
            scores_64,
            trial_groups,
            active_pairs,
            slc,
            times_arr,
            summary_window_s=summary_window_s,
            main_sigma_s=main_sigma_s,
            equalize_trials=equalize_trials,
            equalize_draws=equalize_draws,
            equalize_seed=equalize_seed,
        )
        for space_name, slc in spaces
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
