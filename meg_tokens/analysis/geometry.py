"""Step 3: per-participant trajectory geometry via ``coco-pipe``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from coco_pipe import dim_reduction as dr
from coco_pipe.io import DataContainer
import numpy as np

from meg_tokens.core import StateSpaceConfig, constants as const


def compute_band_geometry(
    cond_means: np.ndarray,
    container: DataContainer,
    subjects: Sequence[str],
    group_names: Sequence[str],
    *,
    config: StateSpaceConfig,
) -> dict[str, Any]:
    """Compute per-participant trajectory geometry for one frequency band."""
    times = container.coords["time"]
    k_dims = container.shape[-1]
    sigma_s = config.smooth_sigmas_ms[0] / 1000.0
    step_s = config.turn_step_ms / 1000.0
    spaces = [
        (f"top{k_dims}", slice(0, k_dims)),
        *((f"pc{i + 1}", slice(i, i + 1)) for i in range(k_dims)),
    ]
    sigma_tags = [(f"sigma{int(round(s))}ms", s) for s in config.smooth_sigmas_ms]
    turn_fits = [
        *((tag, config.turn_window_s, s) for tag, s in sigma_tags),
        ("wide", config.turn_wide_window_s, config.smooth_sigmas_ms[0]),
    ]

    by_subject = [container.select(subject=s) for s in subjects]
    pair_inputs = []
    for pair_name, ga, gb in const.GEOMETRY_PAIR_SPECS:
        pairs = [(s.select(group=list(ga)).X, s.select(group=list(gb)).X) for s in by_subject]
        n_a = np.array([len(sa) for sa, _ in pairs], dtype=np.int32)
        n_b = np.array([len(sb) for _, sb in pairs], dtype=np.int32)
        trials = [
            (np.concatenate([sa, sb]), np.array(["A"] * len(sa) + ["B"] * len(sb)))
            for sa, sb in pairs
        ]
        pair_inputs.append((pair_name, n_a, n_b, trials))

    condition_metrics: dict[str, dict[str, np.ndarray]] = {}
    pair_metrics: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for space_name, slc in spaces:
        space_means = cond_means[..., slc]
        smoothed = {
            tag: dr.smooth_trajectory(space_means, sigma=s / 1000.0, time=times)
            for tag, s in sigma_tags
        }
        cm: dict[str, np.ndarray] = {}
        for tag, sm in smoothed.items():
            spd = dr.trajectory_speed(sm, time=times)
            cm[f"speed_timecourse_{tag}"] = spd
            for k, val in dr.trajectory_curve_summary(spd, times[:-1]).items():
                cm[f"speed_{k}_{tag}"] = val
        if space_means.shape[-1] >= 2:
            sm0 = smoothed[sigma_tags[0][0]]
            curv = dr.trajectory_curvature(sm0, method=const.CURVATURE_METHOD)
            cm["mean_curvature"] = curv.mean(axis=-1)
            cm["mean_turning_angle"] = dr.trajectory_turning_angle(sm0).mean(axis=-1)
            cm["tortuosity"] = dr.trajectory_tortuosity(sm0)

        for suffix, window, sigma_ms in turn_fits:
            mask = dr.window_mask(times, window, tol=const.WINDOW_TOL_S)
            t_win = times[mask]
            sm_win = dr.smooth_trajectory(
                space_means[..., mask, :], sigma=sigma_ms / 1000.0, time=t_win
            )
            tau, det = dr.trajectory_turn_time(
                sm_win, time=t_win, window=window, margin=config.turn_margin_s, step=step_s
            )
            cm[f"turn_time_hinge_{suffix}"] = tau
            cm[f"turn_angle_hinge_{suffix}"] = det["turn_angle"]
            cm[f"turn_r2_hinge_{suffix}"] = det["r2"]
        condition_metrics[space_name] = cm

        pm: dict[str, dict[str, np.ndarray]] = {}
        for p_idx, (pair_name, n_a, n_b, trials) in enumerate(pair_inputs):
            seed_base = config.equalize_seed + const.GEOMETRY_PAIR_SEED_STRIDE * p_idx
            eq_rows = []
            cv_rows = []
            for s_idx, (x, lbl) in enumerate(trials):
                seed = seed_base + const.GEOMETRY_SUBJECT_SEED_STRIDE * s_idx
                eq_rows.append(
                    dr.trajectory_equal_n_separation_speed(
                        x[..., slc],
                        lbl,
                        times,
                        smooth_sigma=sigma_s,
                        n_draws=config.equalize_draws,
                        random_state=seed,
                    )[("A", "B")]
                )
                cv_rows.append(
                    dr.trajectory_cv_separation_speed(
                        x[..., slc],
                        lbl,
                        times,
                        smooth_sigma=sigma_s,
                        n_splits=const.GEOMETRY_CV_SPLIT_HALVES,
                        random_state=seed + const.GEOMETRY_CV_SEED_OFFSET,
                    )[("A", "B")]
                )
            centroid = np.stack([r["separation"] for r in eq_rows])
            summary = dr.trajectory_curve_summary(centroid, times)
            pm[pair_name] = {
                "n_a": n_a,
                "n_b": n_b,
                "n_matched": np.minimum(n_a, n_b),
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
        "subjects": list(subjects),
        "groups": list(group_names),
        "times": times,
        "speed_times": times[:-1],
        "spaces": [name for name, _ in spaces],
        "sigma_tag": sigma_tags[0][0],
        "condition_metrics": condition_metrics,
        "pair_metrics": pair_metrics,
    }


__all__ = ["compute_band_geometry"]
