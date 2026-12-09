"""Step 3: per-participant trajectory geometry via ``coco-pipe``."""

from __future__ import annotations

from collections.abc import Sequence

from coco_pipe.dim_reduction import (
    smooth_trajectory, trajectory_curvature, trajectory_curve_summary,
    trajectory_cv_separation_speed, trajectory_equal_n_separation_speed,
    trajectory_speed, trajectory_tortuosity, trajectory_turn_time,
    trajectory_turning_angle, window_mask,
)
from coco_pipe.io import DataContainer
import numpy as np

from meg_tokens.core import constants as const

PairSpec = tuple[str, tuple[str, ...], tuple[str, ...]]
DEFAULT_PAIR_SPECS: tuple[PairSpec, ...] = (
    ("fast-right_vs_slow-right", ("fast-right",), ("slow-right",)),
    ("fast-left_vs_slow-left", ("fast-left",), ("slow-left",)),
    ("fast-right_vs_fast-left", ("fast-right",), ("fast-left",)),
    ("slow-right_vs_slow-left", ("slow-right",), ("slow-left",)),
    ("fast_vs_slow", ("fast-right", "fast-left"), ("slow-right", "slow-left")),
    ("right_vs_left", ("fast-right", "slow-right"), ("fast-left", "slow-left")),
)


def condition_means(
    container: DataContainer, subjects: Sequence[str], group_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-participant condition means ``(n_sub, n_groups, n_times, k_dims)`` and counts."""
    agg = container.aggregate(
        by=list(zip(container.coords["subject"], container.coords["group"], strict=True)), stats="mean"
    )
    sel = agg.data.set_index(obs=["subject", "group"]).sel(obs=[(s, g) for s in subjects for g in group_names])
    shape = (len(subjects), len(group_names))
    return sel.values.reshape(*shape, *agg.shape[1:]), sel.coords["epoch_count"].values.astype(np.int32).reshape(shape)


def condition_speed_metrics(
    cond_means: np.ndarray, times: np.ndarray, *,
    sigmas_ms: Sequence[float] = (const.SMOOTH_SIGMA_MS, *const.SMOOTH_CHECKS_MS),
) -> dict[str, np.ndarray]:
    """Compute per-condition speed timecourses and curve summaries across smoothing widths."""
    out: dict[str, np.ndarray] = {}
    for sigma_ms in sigmas_ms:
        tag = f"sigma{int(round(sigma_ms))}ms"
        spd = trajectory_speed(smooth_trajectory(cond_means, sigma=float(sigma_ms) / 1000.0, time=times), time=times)
        summary = trajectory_curve_summary(spd, times[:-1])
        out[f"speed_timecourse_{tag}"] = spd
        for k in ("mean", "peak", "peak_time", "auc"):
            out[f"speed_{k}_{tag}"] = summary[k]
    return out


def condition_turn_time_metrics(
    cond_means: np.ndarray, times: np.ndarray, *,
    smooth_sigma_ms: float = const.SMOOTH_SIGMA_MS,
    sigmas_ms: Sequence[float] = (const.SMOOTH_SIGMA_MS, *const.SMOOTH_CHECKS_MS),
    turn_window_s: tuple[float, float] = const.TURN_WINDOW_S,
    turn_margin_s: float = const.TURN_MARGIN_S, turn_step_ms: float = const.TURN_STEP_MS,
    turn_wide_window_s: tuple[float, float] = const.TURN_WIDE_WINDOW_S,
) -> dict[str, np.ndarray]:
    """Fit piecewise-linear hinge turn times after slicing to each turn window before smoothing."""
    fits = [
        *((f"sigma{int(round(s))}ms", turn_window_s, float(s)) for s in sigmas_ms),
        ("wide", turn_wide_window_s, float(smooth_sigma_ms)),
    ]
    out: dict[str, np.ndarray] = {}
    for suffix, window, sigma_ms in fits:
        mask = window_mask(times, window, tol=1e-9)
        times_win = times[mask]
        sm_win = smooth_trajectory(cond_means[..., mask, :], sigma=sigma_ms / 1000.0, time=times_win)
        tau, details = trajectory_turn_time(
            sm_win, time=times_win, window=window, margin=turn_margin_s, step=float(turn_step_ms) / 1000.0
        )
        out[f"turn_time_hinge_{suffix}"] = tau
        out[f"turn_angle_hinge_{suffix}"] = details["turn_angle"]
        out[f"turn_r2_hinge_{suffix}"] = details["r2"]
    return out


def exploratory_geometry_metrics(
    cond_means: np.ndarray, times: np.ndarray, *, smooth_sigma_ms: float = const.SMOOTH_SIGMA_MS,
) -> dict[str, np.ndarray]:
    """Compute exploratory curvature, turning angle, and tortuosity on multi-dimensional spaces."""
    if cond_means.shape[-1] < 2:
        return {}
    sm = smooth_trajectory(cond_means, sigma=float(smooth_sigma_ms) / 1000.0, time=times)
    return {
        "exploratory_mean_curvature": np.mean(trajectory_curvature(sm, method="cosine"), axis=-1),
        "exploratory_mean_turning_angle": np.mean(trajectory_turning_angle(sm), axis=-1),
        "exploratory_tortuosity": trajectory_tortuosity(sm),
    }


def pairwise_equal_n_metrics(
    container: DataContainer, subjects: Sequence[str], pair_specs: Sequence[PairSpec], *,
    smooth_sigma_ms: float = const.SMOOTH_SIGMA_MS,
    equalize_draws: int = const.EQUALIZE_DRAWS, equalize_seed: int = const.EQUALIZE_SEED,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute pairwise equal-N separation, smoothed speeds, and separation curve summaries."""
    times, sigma_s = container.coords["time"], float(smooth_sigma_ms) / 1000.0
    by_subject = [container.select(subject=s) for s in subjects]
    out: dict[str, dict[str, np.ndarray]] = {}
    for p_idx, (pair_name, groups_a, groups_b) in enumerate(pair_specs):
        pairs = [(sub.select(group=list(groups_a)).X, sub.select(group=list(groups_b)).X) for sub in by_subject]
        rows = [
            trajectory_equal_n_separation_speed(
                np.concatenate([sa, sb]), np.array(["A"] * len(sa) + ["B"] * len(sb)),
                times, smooth_sigma=sigma_s, n_draws=equalize_draws,
                random_state=equalize_seed + 1009 * p_idx + 37 * s_idx,
            )[("A", "B")]
            for s_idx, (sa, sb) in enumerate(pairs)
        ]
        n_a = np.array([len(sa) for sa, _ in pairs], dtype=np.int32)
        n_b = np.array([len(sb) for _, sb in pairs], dtype=np.int32)
        centroid = np.stack([r["separation"] for r in rows])
        summary = trajectory_curve_summary(centroid, times)
        out[pair_name] = {
            "n_a": n_a, "n_b": n_b, "n_matched": np.minimum(n_a, n_b),
            "equal_n_speed_a": np.stack([r["speed_a"] for r in rows]),
            "equal_n_speed_b": np.stack([r["speed_b"] for r in rows]),
            "centroid_separation": centroid, "centroid_peak": summary["peak"],
            "centroid_peak_time": summary["peak_time"], "centroid_auc": summary["auc"],
        }
    return out


def pairwise_cv_metrics(
    container: DataContainer, subjects: Sequence[str], pair_specs: Sequence[PairSpec], *,
    smooth_sigma_ms: float = const.SMOOTH_SIGMA_MS,
    n_splits: int = const.GEOMETRY_CV_SPLIT_HALVES, equalize_seed: int = const.EQUALIZE_SEED,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute pairwise cross-validated split-half squared separation and squared speeds."""
    times, sigma_s = container.coords["time"], float(smooth_sigma_ms) / 1000.0
    by_subject = [container.select(subject=s) for s in subjects]
    out: dict[str, dict[str, np.ndarray]] = {}
    for p_idx, (pair_name, groups_a, groups_b) in enumerate(pair_specs):
        rows = [
            trajectory_cv_separation_speed(
                np.concatenate([sa, sb]), np.array(["A"] * len(sa) + ["B"] * len(sb)),
                times, smooth_sigma=sigma_s, n_splits=n_splits,
                random_state=equalize_seed + 1009 * p_idx + 37 * s_idx + 10_000_000,
            )[("A", "B")]
            for s_idx, sub in enumerate(by_subject)
            for sa, sb in ((sub.select(group=list(groups_a)).X, sub.select(group=list(groups_b)).X),)
        ]
        out[pair_name] = {
            "cv_separation_sq": np.stack([r["separation_sq"] for r in rows]),
            "cv_speed_sq_a": np.stack([r["speed_sq_a"] for r in rows]),
            "cv_speed_sq_b": np.stack([r["speed_sq_b"] for r in rows]),
        }
    return out


def compute_band_geometry(
    container: DataContainer, subjects: Sequence[str], group_names: Sequence[str], *,
    smooth_sigma_ms: float = const.SMOOTH_SIGMA_MS,
    smooth_checks_ms: Sequence[float] = const.SMOOTH_CHECKS_MS,
    equalize_draws: int = const.EQUALIZE_DRAWS, equalize_seed: int = const.EQUALIZE_SEED,
    turn_window_s: tuple[float, float] = const.TURN_WINDOW_S,
    turn_margin_s: float = const.TURN_MARGIN_S, turn_step_ms: float = const.TURN_STEP_MS,
    turn_wide_window_s: tuple[float, float] = const.TURN_WIDE_WINDOW_S,
) -> dict[str, object]:
    """Compute per-participant trajectory geometry for one frequency band."""
    times, k_dims = container.coords["time"], container.shape[-1]
    spaces = [(f"top{k_dims}", slice(0, k_dims)), *((f"pc{i + 1}", slice(i, i + 1)) for i in range(k_dims))]
    sigmas_ms = [float(smooth_sigma_ms), *(float(s) for s in smooth_checks_ms if abs(float(s) - float(smooth_sigma_ms)) > 1e-9)]
    group_set = set(group_names)
    active_pairs = [spec for spec in DEFAULT_PAIR_SPECS if all(g in group_set for g in (*spec[1], *spec[2]))]
    if not active_pairs:
        raise ValueError(f"None of DEFAULT_PAIR_SPECS match group_names={list(group_names)!r}")

    cond_means, cond_counts = condition_means(container, subjects, group_names)
    condition_metrics, pair_metrics = {}, {}
    for space_name, slc in spaces:
        space_means, space_c = cond_means[..., slc], container.isel(component=slc)
        condition_metrics[space_name] = {
            **condition_speed_metrics(space_means, times, sigmas_ms=sigmas_ms),
            **condition_turn_time_metrics(
                space_means, times, smooth_sigma_ms=smooth_sigma_ms, sigmas_ms=sigmas_ms,
                turn_window_s=turn_window_s, turn_margin_s=turn_margin_s,
                turn_step_ms=turn_step_ms, turn_wide_window_s=turn_wide_window_s,
            ),
            **exploratory_geometry_metrics(space_means, times, smooth_sigma_ms=smooth_sigma_ms),
        }
        eq = pairwise_equal_n_metrics(
            space_c, subjects, active_pairs,
            smooth_sigma_ms=smooth_sigma_ms, equalize_draws=equalize_draws, equalize_seed=equalize_seed,
        )
        cv = pairwise_cv_metrics(
            space_c, subjects, active_pairs, smooth_sigma_ms=smooth_sigma_ms, equalize_seed=equalize_seed,
        )
        pair_metrics[space_name] = {name: {**eq[name], **cv[name]} for name, _, _ in active_pairs}

    return {
        "subjects": list(subjects), "groups": list(group_names), "times": times,
        "speed_times": times[:-1], "condition_counts": cond_counts,
        "spaces": [name for name, _ in spaces], "sigmas_ms": sigmas_ms,
        "condition_metrics": condition_metrics, "pair_metrics": pair_metrics,
    }


__all__ = [
    "DEFAULT_PAIR_SPECS", "compute_band_geometry", "condition_means",
    "condition_speed_metrics", "condition_turn_time_metrics",
    "exploratory_geometry_metrics", "pairwise_cv_metrics", "pairwise_equal_n_metrics",
]
