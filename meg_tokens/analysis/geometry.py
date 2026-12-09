"""Step 3: per-participant trajectory geometry via ``coco-pipe``."""

from __future__ import annotations

from collections.abc import Sequence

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
    window_mask,
)
from coco_pipe.io import DataContainer
import numpy as np

from meg_tokens.core import constants as const

DEFAULT_PAIR_SPECS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("fast-right_vs_slow-right", ("fast-right",), ("slow-right",)),
    ("fast-left_vs_slow-left", ("fast-left",), ("slow-left",)),
    ("fast-right_vs_fast-left", ("fast-right",), ("fast-left",)),
    ("slow-right_vs_slow-left", ("slow-right",), ("slow-left",)),
    ("fast_vs_slow", ("fast-right", "fast-left"), ("slow-right", "slow-left")),
    ("right_vs_left", ("fast-right", "slow-right"), ("fast-left", "slow-left")),
)


def _pair_stacked(
    container: DataContainer,
    groups_a: Sequence[str],
    groups_b: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Select and stack two trial groups for pairwise trajectory metrics."""
    sa = np.asarray(container.select(group=list(groups_a)).X, dtype=np.float64)
    sb = np.asarray(container.select(group=list(groups_b)).X, dtype=np.float64)
    n_a, n_b = sa.shape[0], sb.shape[0]
    stacked = np.concatenate([sa, sb], axis=0)
    labels = np.array(["A"] * n_a + ["B"] * n_b)
    return stacked, labels, n_a, n_b


def condition_means(
    containers: Sequence[DataContainer],
    subjects: Sequence[str],
    group_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-participant condition means ``(n_sub, n_groups, n_times, k_dims)`` and counts."""
    n_times, k_dims = containers[0].shape[1], containers[0].shape[2]
    means = np.empty((len(subjects), len(group_names), n_times, k_dims), dtype=np.float64)
    counts = np.zeros((len(subjects), len(group_names)), dtype=np.int32)
    for s_idx, (subject, container) in enumerate(zip(subjects, containers, strict=True)):
        if container.shape[0] == 0:
            raise ValueError(
                f"Condition group {group_names[0]!r} for subject {subject!r} has 0 finite trials in the analysis window"
            )
        c64 = (
            container
            if container.X.dtype == np.float64
            else container.replace(X=np.asarray(container.X, dtype=np.float64))
        )
        agg = c64.aggregate(by="group", stats="mean")
        agg_index = {str(name): i for i, name in enumerate(agg.coords["obs"])}
        agg_counts = agg.coords["epoch_count"]
        for g_idx, g_name in enumerate(group_names):
            pos = agg_index.get(g_name)
            if pos is None:
                raise ValueError(
                    f"Condition group {g_name!r} for subject {subject!r} has 0 finite trials in the analysis window"
                )
            means[s_idx, g_idx] = agg.X[pos]
            counts[s_idx, g_idx] = int(agg_counts[pos])
    return means, counts


def condition_speed_metrics(
    cond_means: np.ndarray,
    times: np.ndarray,
    *,
    sigmas_ms: Sequence[float] = (const.SMOOTH_SIGMA_MS, *const.SMOOTH_CHECKS_MS),
) -> dict[str, np.ndarray]:
    """Compute per-condition speed timecourses and curve summaries across smoothing widths."""
    times_arr = np.asarray(times, dtype=np.float64)
    speed_times = times_arr[:-1]
    out: dict[str, np.ndarray] = {}
    for sigma_ms in sigmas_ms:
        tag = f"sigma{int(round(sigma_ms))}ms"
        sm = smooth_trajectory(cond_means, sigma=float(sigma_ms) / 1000.0, time=times_arr)
        spd = trajectory_speed(sm, time=times_arr)
        summary = trajectory_curve_summary(spd, speed_times)
        out[f"speed_timecourse_{tag}"] = spd
        out[f"speed_mean_{tag}"] = summary["mean"]
        out[f"speed_peak_{tag}"] = summary["peak"]
        out[f"speed_peak_time_{tag}"] = summary["peak_time"]
        out[f"speed_auc_{tag}"] = summary["auc"]
    return out


def condition_turn_time_metrics(
    cond_means: np.ndarray,
    times: np.ndarray,
    *,
    smooth_sigma_ms: float = const.SMOOTH_SIGMA_MS,
    sigmas_ms: Sequence[float] = (const.SMOOTH_SIGMA_MS, *const.SMOOTH_CHECKS_MS),
    turn_window_s: tuple[float, float] = const.TURN_WINDOW_S,
    turn_margin_s: float = const.TURN_MARGIN_S,
    turn_step_ms: float = const.TURN_STEP_MS,
    turn_wide_window_s: tuple[float, float] = const.TURN_WIDE_WINDOW_S,
) -> dict[str, np.ndarray]:
    """Fit piecewise-linear hinge turn times after slicing to each turn window before smoothing."""
    times_arr = np.asarray(times, dtype=np.float64)
    step_s = float(turn_step_ms) / 1000.0
    fits: list[tuple[str, tuple[float, float], float]] = [
        *((f"sigma{int(round(s))}ms", turn_window_s, float(s)) for s in sigmas_ms),
        ("wide", turn_wide_window_s, float(smooth_sigma_ms)),
    ]
    out: dict[str, np.ndarray] = {}
    for suffix, window, sigma_ms in fits:
        mask = window_mask(times_arr, window)
        times_win = times_arr[mask]
        smoothed_win = smooth_trajectory(
            cond_means[..., mask, :], sigma=sigma_ms / 1000.0, time=times_win
        )
        tau, details = trajectory_turn_time(
            smoothed_win,
            time=times_win,
            window=None,
            margin=turn_margin_s,
            step=step_s,
        )
        out[f"turn_time_hinge_{suffix}"] = tau
        out[f"turn_angle_hinge_{suffix}"] = details["turn_angle"]
        out[f"turn_r2_hinge_{suffix}"] = details["r2"]
    return out


def exploratory_geometry_metrics(
    cond_means: np.ndarray,
    times: np.ndarray,
    *,
    smooth_sigma_ms: float = const.SMOOTH_SIGMA_MS,
) -> dict[str, np.ndarray]:
    """Compute exploratory curvature, turning angle, and tortuosity on multi-dimensional spaces."""
    if cond_means.shape[-1] < 2:
        return {}
    times_arr = np.asarray(times, dtype=np.float64)
    sm = smooth_trajectory(cond_means, sigma=float(smooth_sigma_ms) / 1000.0, time=times_arr)
    return {
        "exploratory_mean_curvature": np.mean(trajectory_curvature(sm, method="cosine"), axis=-1),
        "exploratory_mean_turning_angle": np.mean(trajectory_turning_angle(sm), axis=-1),
        "exploratory_tortuosity": trajectory_tortuosity(sm),
    }


def pairwise_equal_n_metrics(
    containers: Sequence[DataContainer],
    pair_specs: Sequence[tuple[str, tuple[str, ...], tuple[str, ...]]],
    *,
    smooth_sigma_ms: float = const.SMOOTH_SIGMA_MS,
    equalize_draws: int = const.EQUALIZE_DRAWS,
    equalize_seed: int = const.EQUALIZE_SEED,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute pairwise equal-N separation, smoothed speeds, and separation curve summaries."""
    times_arr = np.asarray(containers[0].coords["time"], dtype=np.float64)
    n_subjects, n_times = len(containers), times_arr.size
    main_sigma_s = float(smooth_sigma_ms) / 1000.0
    out: dict[str, dict[str, np.ndarray]] = {}

    for p_idx, (pair_name, groups_a, groups_b) in enumerate(pair_specs):
        speed_a_all = np.full((n_subjects, n_times - 1), np.nan)
        speed_b_all = np.full((n_subjects, n_times - 1), np.nan)
        centroid_all = np.full((n_subjects, n_times), np.nan)
        n_a_all = np.zeros(n_subjects, dtype=np.int32)
        n_b_all = np.zeros(n_subjects, dtype=np.int32)
        n_matched_all = np.zeros(n_subjects, dtype=np.int32)

        for s_idx, container in enumerate(containers):
            stacked, labels, n_a, n_b = _pair_stacked(container, groups_a, groups_b)
            n_a_all[s_idx], n_b_all[s_idx], n_matched_all[s_idx] = n_a, n_b, min(n_a, n_b)
            seed = equalize_seed + 1009 * p_idx + 37 * s_idx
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

        sep_summary = trajectory_curve_summary(centroid_all, times_arr)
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
        }
    return out


def pairwise_cv_metrics(
    containers: Sequence[DataContainer],
    pair_specs: Sequence[tuple[str, tuple[str, ...], tuple[str, ...]]],
    *,
    smooth_sigma_ms: float = const.SMOOTH_SIGMA_MS,
    n_splits: int = const.GEOMETRY_CV_SPLIT_HALVES,
    equalize_seed: int = const.EQUALIZE_SEED,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute pairwise cross-validated split-half squared separation and squared speeds."""
    times_arr = np.asarray(containers[0].coords["time"], dtype=np.float64)
    n_subjects, n_times = len(containers), times_arr.size
    main_sigma_s = float(smooth_sigma_ms) / 1000.0
    out: dict[str, dict[str, np.ndarray]] = {}

    for p_idx, (pair_name, groups_a, groups_b) in enumerate(pair_specs):
        cv_sep_all = np.full((n_subjects, n_times), np.nan)
        cv_va_all = np.full((n_subjects, n_times - 1), np.nan)
        cv_vb_all = np.full((n_subjects, n_times - 1), np.nan)

        for s_idx, container in enumerate(containers):
            stacked, labels, _, _ = _pair_stacked(container, groups_a, groups_b)
            seed = equalize_seed + 1009 * p_idx + 37 * s_idx + 10_000_000
            cv = trajectory_cv_separation_speed(
                stacked,
                labels,
                times_arr,
                smooth_sigma=main_sigma_s,
                n_splits=n_splits,
                random_state=seed,
            )[("A", "B")]
            cv_sep_all[s_idx] = cv["separation_sq"]
            cv_va_all[s_idx] = cv["speed_sq_a"]
            cv_vb_all[s_idx] = cv["speed_sq_b"]

        out[pair_name] = {
            "cv_separation_sq": cv_sep_all,
            "cv_speed_sq_a": cv_va_all,
            "cv_speed_sq_b": cv_vb_all,
        }
    return out


def compute_band_geometry(
    containers: Sequence[DataContainer],
    subjects: Sequence[str],
    group_names: Sequence[str],
    *,
    smooth_sigma_ms: float = const.SMOOTH_SIGMA_MS,
    smooth_checks_ms: Sequence[float] = const.SMOOTH_CHECKS_MS,
    equalize_draws: int = const.EQUALIZE_DRAWS,
    equalize_seed: int = const.EQUALIZE_SEED,
    turn_window_s: tuple[float, float] = const.TURN_WINDOW_S,
    turn_margin_s: float = const.TURN_MARGIN_S,
    turn_step_ms: float = const.TURN_STEP_MS,
    turn_wide_window_s: tuple[float, float] = const.TURN_WIDE_WINDOW_S,
) -> dict[str, object]:
    """Compute per-participant trajectory geometry for one frequency band."""
    times_arr = np.asarray(containers[0].coords["time"], dtype=np.float64)
    speed_times = times_arr[:-1]
    k_dims = containers[0].shape[-1]
    spaces = [(f"top{k_dims}", slice(0, k_dims)), *((f"pc{i + 1}", slice(i, i + 1)) for i in range(k_dims))]
    sigmas_ms = [
        float(smooth_sigma_ms),
        *(float(s) for s in smooth_checks_ms if abs(float(s) - float(smooth_sigma_ms)) > 1e-9),
    ]

    group_set = set(group_names)
    active_pairs = [
        (name, groups_a, groups_b)
        for name, groups_a, groups_b in DEFAULT_PAIR_SPECS
        if all(g in group_set for g in groups_a) and all(g in group_set for g in groups_b)
    ]
    if not active_pairs:
        raise ValueError(f"None of DEFAULT_PAIR_SPECS match group_names={list(group_names)!r}")

    containers_64 = [
        c if c.X.dtype == np.float64 else c.replace(X=np.asarray(c.X, dtype=np.float64))
        for c in containers
    ]
    cond_means, cond_counts = condition_means(containers_64, subjects, group_names)

    condition_metrics: dict[str, dict[str, np.ndarray]] = {}
    pair_metrics: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for space_name, slc in spaces:
        space_means = cond_means[..., slc]
        condition_metrics[space_name] = {
            **condition_speed_metrics(space_means, times_arr, sigmas_ms=sigmas_ms),
            **condition_turn_time_metrics(
                space_means,
                times_arr,
                smooth_sigma_ms=smooth_sigma_ms,
                sigmas_ms=sigmas_ms,
                turn_window_s=turn_window_s,
                turn_margin_s=turn_margin_s,
                turn_step_ms=turn_step_ms,
                turn_wide_window_s=turn_wide_window_s,
            ),
            **exploratory_geometry_metrics(
                space_means,
                times_arr,
                smooth_sigma_ms=smooth_sigma_ms,
            ),
        }
        space_containers = [c.isel(component=slc) for c in containers_64]
        eq = pairwise_equal_n_metrics(
            space_containers,
            active_pairs,
            smooth_sigma_ms=smooth_sigma_ms,
            equalize_draws=equalize_draws,
            equalize_seed=equalize_seed,
        )
        cv = pairwise_cv_metrics(
            space_containers,
            active_pairs,
            smooth_sigma_ms=smooth_sigma_ms,
            equalize_seed=equalize_seed,
        )
        pair_metrics[space_name] = {
            pair_name: {**eq[pair_name], **cv[pair_name]} for pair_name, _, _ in active_pairs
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


__all__ = [
    "DEFAULT_PAIR_SPECS",
    "compute_band_geometry",
    "condition_means",
    "condition_speed_metrics",
    "condition_turn_time_metrics",
    "exploratory_geometry_metrics",
    "pairwise_cv_metrics",
    "pairwise_equal_n_metrics",
]
