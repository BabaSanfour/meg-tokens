"""Step 3: per-participant trajectory geometry via ``coco-pipe``."""

from __future__ import annotations

from collections.abc import Sequence

from coco_pipe import dim_reduction as dr
from coco_pipe.io import DataContainer
import numpy as np

from meg_tokens.core import constants as const


def compute_band_geometry(
    cond_means: np.ndarray, container: DataContainer,
    subjects: Sequence[str], group_names: Sequence[str], *,
    smooth_sigma_ms: float = const.SMOOTH_SIGMA_MS,
    smooth_checks_ms: Sequence[float] = const.SMOOTH_CHECKS_MS,
    equalize_draws: int = const.EQUALIZE_DRAWS, equalize_seed: int = const.EQUALIZE_SEED,
    turn_window_s: tuple[float, float] = const.TURN_WINDOW_S,
    turn_margin_s: float = const.TURN_MARGIN_S, turn_step_ms: float = const.TURN_STEP_MS,
    turn_wide_window_s: tuple[float, float] = const.TURN_WIDE_WINDOW_S,
) -> dict[str, object]:
    """Compute per-participant trajectory geometry for one frequency band."""
    times = container.coords["time"]
    k_dims = container.shape[-1]
    sigma_s = float(smooth_sigma_ms) / const.MS_PER_S
    step_s = float(turn_step_ms) / const.MS_PER_S
    spaces = [
        (f"top{k_dims}", slice(0, k_dims)),
        *((f"pc{i + 1}", slice(i, i + 1)) for i in range(k_dims)),
    ]
    sigmas_ms = [float(smooth_sigma_ms)] + [
        float(s) for s in smooth_checks_ms
        if abs(float(s) - float(smooth_sigma_ms)) > const.WINDOW_TOL_S
    ]
    sigma_tags = [(const.SIGMA_TAG_FMT.format(ms=int(round(s))), s) for s in sigmas_ms]
    turn_fits = [
        *((tag, turn_window_s, s) for tag, s in sigma_tags),
        ("wide", turn_wide_window_s, float(smooth_sigma_ms)),
    ]
    group_set = set(group_names)
    active_pairs = [
        spec for spec in const.GEOMETRY_PAIR_SPECS
        if all(g in group_set for g in (*spec[1], *spec[2]))
    ]
    if not active_pairs:
        raise ValueError(f"None of GEOMETRY_PAIR_SPECS match group_names={list(group_names)!r}")

    by_subject = [container.select(subject=s) for s in subjects]
    pair_inputs = []
    for p_idx, (pair_name, ga, gb) in enumerate(active_pairs):
        pairs = [(s.select(group=list(ga)).X, s.select(group=list(gb)).X) for s in by_subject]
        n_a = np.array([len(sa) for sa, _ in pairs], dtype=np.int32)
        n_b = np.array([len(sb) for _, sb in pairs], dtype=np.int32)
        trials = [
            (np.concatenate([sa, sb]), np.array(["A"] * len(sa) + ["B"] * len(sb)))
            for sa, sb in pairs
        ]
        pair_inputs.append((p_idx, pair_name, n_a, n_b, trials))

    condition_metrics: dict[str, dict[str, np.ndarray]] = {}
    pair_metrics: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for space_name, slc in spaces:
        space_means = cond_means[..., slc]
        cm: dict[str, np.ndarray] = {}
        for idx, (tag, sigma_ms) in enumerate(sigma_tags):
            sm = dr.smooth_trajectory(space_means, sigma=sigma_ms / const.MS_PER_S, time=times)
            spd = dr.trajectory_speed(sm, time=times)
            summary = dr.trajectory_curve_summary(spd, times[:-1])
            cm[f"speed_timecourse_{tag}"] = spd
            for stat in ("mean", "peak", "peak_time", "auc"):
                cm[f"speed_{stat}_{tag}"] = summary[stat]
            if idx == 0 and space_means.shape[-1] >= 2:
                curv = dr.trajectory_curvature(sm, method=const.CURVATURE_METHOD)
                cm["mean_curvature"] = np.mean(curv, axis=-1)
                cm["mean_turning_angle"] = np.mean(dr.trajectory_turning_angle(sm), axis=-1)
                cm["tortuosity"] = dr.trajectory_tortuosity(sm)

        for suffix, window, sigma_ms in turn_fits:
            mask = dr.window_mask(times, window, tol=const.WINDOW_TOL_S)
            times_win = times[mask]
            sm_win = dr.smooth_trajectory(
                space_means[..., mask, :], sigma=sigma_ms / const.MS_PER_S, time=times_win
            )
            tau, details = dr.trajectory_turn_time(
                sm_win, time=times_win, window=window, margin=turn_margin_s, step=step_s
            )
            cm[f"turn_time_hinge_{suffix}"] = tau
            cm[f"turn_angle_hinge_{suffix}"] = details["turn_angle"]
            cm[f"turn_r2_hinge_{suffix}"] = details["r2"]
        condition_metrics[space_name] = cm

        pm: dict[str, dict[str, np.ndarray]] = {}
        for p_idx, pair_name, n_a, n_b, trials in pair_inputs:
            seed_base = equalize_seed + const.GEOMETRY_PAIR_SEED_STRIDE * p_idx
            eq_rows = []
            cv_rows = []
            for s_idx, (x, lbl) in enumerate(trials):
                seed = seed_base + const.GEOMETRY_SUBJECT_SEED_STRIDE * s_idx
                x_space = np.ascontiguousarray(x[..., slc])
                eq_rows.append(
                    dr.trajectory_equal_n_separation_speed(
                        x_space, lbl, times,
                        smooth_sigma=sigma_s, n_draws=equalize_draws, random_state=seed,
                    )[("A", "B")]
                )
                cv_rows.append(
                    dr.trajectory_cv_separation_speed(
                        x_space, lbl, times,
                        smooth_sigma=sigma_s, n_splits=const.GEOMETRY_CV_SPLIT_HALVES,
                        random_state=seed + const.GEOMETRY_CV_SEED_OFFSET,
                    )[("A", "B")]
                )
            centroid = np.stack([r["separation"] for r in eq_rows])
            summary = dr.trajectory_curve_summary(centroid, times)
            pm[pair_name] = {
                "n_a": n_a, "n_b": n_b, "n_matched": np.minimum(n_a, n_b),
                "equal_n_speed_a": np.stack([r["speed_a"] for r in eq_rows]),
                "equal_n_speed_b": np.stack([r["speed_b"] for r in eq_rows]),
                "centroid_separation": centroid,
                **{f"centroid_{k}": summary[k] for k in ("peak", "peak_time", "auc")},
                "cv_separation_sq": np.stack([r["separation_sq"] for r in cv_rows]),
                "cv_speed_sq_a": np.stack([r["speed_sq_a"] for r in cv_rows]),
                "cv_speed_sq_b": np.stack([r["speed_sq_b"] for r in cv_rows]),
            }
        pair_metrics[space_name] = pm

    return {
        "subjects": list(subjects), "groups": list(group_names),
        "times": times, "speed_times": times[:-1],
        "spaces": [name for name, _ in spaces], "sigmas_ms": sigmas_ms,
        "condition_metrics": condition_metrics, "pair_metrics": pair_metrics,
    }


__all__ = ["compute_band_geometry"]
