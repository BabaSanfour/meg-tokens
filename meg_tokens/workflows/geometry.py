"""Step 3 workflow: per-participant trajectory geometry from Step 2 single-trial projections."""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from meg_tokens.analysis.geometry import compute_band_geometry
from meg_tokens.analysis.pca import window_mask
from meg_tokens.analysis.trials import build_condition_groups
from meg_tokens.core import StateSpaceConfig, WorkflowResult
from meg_tokens.io import StateSpaceLayout, require_file
from meg_tokens.workflows._state_space import (
    _collect_git_info,
    _decode_str,
    _init_worker,
    _mp_context,
    _n_workers,
    _write_provenance,
)


def _geometry_band_worker(task: dict[str, Any]) -> tuple[str, dict[str, object]]:
    config: StateSpaceConfig = task["config"]
    geom = compute_band_geometry(
        task["scores"],
        task["trial_groups"],
        task["subjects"],
        task["group_names"],
        task["times"],
        summary_window_s=config.fit_window_s,
        smooth_sigma_ms=config.smooth_sigma_ms,
        smooth_checks_ms=config.smooth_checks_ms,
        equalize_trials=config.equalize_trials,
        equalize_draws=config.equalize_draws,
        equalize_seed=config.equalize_seed,
        turn_window_s=config.turn_window_s,
        turn_margin_s=config.turn_margin_s,
        turn_step_ms=config.turn_step_ms,
        turn_wide_window_s=config.turn_wide_window_s,
        angular_min_speed_fraction=config.angular_min_speed_fraction,
        top_k=config.top_k_check,
    )
    return task["band"], geom


def compute_state_space_geometry(
    config: StateSpaceConfig,
    *,
    config_path: str | Path | None = None,
) -> WorkflowResult:
    """Step 3: per-participant trajectory geometry from Step 2 single-trial projections.

    Crops single-trial projections to ``config.fit_window_s`` on load and leaves
    out any trial carrying a non-finite projection inside that analysis window
    once per band, participant, and condition so every geometry metric uses the
    exact same finite trials at every time point.
    """
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    git_at_start = _collect_git_info()
    run_layout = StateSpaceLayout(config.output_root)
    bands = list(config.bands)

    # Read subject list and fit group names from first band's PCA artifact.
    first_pca = require_file(
        run_layout.pca_band(band=bands[0]),
        purpose=f"{bands[0]} PCA output; run `state-space pca` first",
    )
    with h5py.File(first_pca, "r") as handle:
        subjects = _decode_str(handle["subjects"][:])
        group_names = _decode_str(handle["fit_groups"][:])

    n_subjects = len(subjects)
    n_groups = len(group_names)
    lock = config.fit_lock
    scores_by_band: list[list[np.ndarray]] = [[] for _ in bands]
    trial_groups_by_band: list[list[dict[str, np.ndarray]]] = [[] for _ in bands]
    total_counts_by_band = [
        np.zeros((n_subjects, n_groups), dtype=np.int32) for _ in bands
    ]
    dropped_counts_by_band = [
        np.zeros((n_subjects, n_groups), dtype=np.int32) for _ in bands
    ]
    inputs: list[Path] = [first_pca]
    times: np.ndarray | None = None

    for s_idx, subject in enumerate(subjects):
        t_path = require_file(
            run_layout.trial_table(subject=subject, lock=lock),
            purpose=f"{subject} {lock} joined trial table",
        )
        st_path = require_file(
            run_layout.pca_single_trials(subject=subject, lock=lock),
            purpose=f"{subject} {lock} single-trial PCA scores",
        )
        inputs.extend([t_path, st_path])
        trials = pd.read_csv(t_path, sep="\t", low_memory=False)
        raw_groups = build_condition_groups(trials, config.condition_set)
        with h5py.File(st_path, "r") as handle:
            full_times = handle["times"][:]
            win_mask = window_mask(full_times, config.fit_window_s)
            if not np.any(win_mask):
                raise ValueError(
                    f"{subject} {lock} single-trial times contain no samples in "
                    f"fit_window_s={config.fit_window_s}"
                )
            subj_times = full_times[win_mask]
            if times is None:
                times = subj_times
            elif subj_times.shape != times.shape or not np.allclose(
                subj_times, times, atol=1e-9
            ):
                raise ValueError(
                    f"{subject} {lock} single-trial times disagree with {subjects[0]}"
                )
            st_bands = _decode_str(handle["bands"][:])
            b_lookup = {name: i for i, name in enumerate(st_bands)}
            missing = [b for b in bands if b not in b_lookup]
            if missing:
                raise ValueError(
                    f"{subject} {lock} single-trial scores missing band(s): {missing}"
                )
            for b_pos, band in enumerate(bands):
                arr_win = handle["scores"][b_lookup[band], :, :, : config.top_k_check][
                    :, win_mask, :
                ]
                if arr_win.shape[0] != len(trials):
                    raise ValueError(
                        f"{subject} {lock} {band} score trial count ({arr_win.shape[0]}) "
                        f"!= trial table ({len(trials)})"
                    )
                finite_trial = np.all(np.isfinite(arr_win), axis=(1, 2))
                filtered_groups: dict[str, np.ndarray] = {}
                for g_idx, g_name in enumerate(group_names):
                    raw_rows = np.asarray(raw_groups[g_name], dtype=int)
                    keep_rows = raw_rows[finite_trial[raw_rows]]
                    total_counts_by_band[b_pos][s_idx, g_idx] = int(raw_rows.size)
                    dropped_counts_by_band[b_pos][s_idx, g_idx] = int(
                        raw_rows.size - keep_rows.size
                    )
                    filtered_groups[g_name] = keep_rows
                scores_by_band[b_pos].append(arr_win)
                trial_groups_by_band[b_pos].append(filtered_groups)

    if times is None:
        raise ValueError("No participants were loaded for trajectory geometry")
    outputs: list[Path] = []
    health_rows: list[dict[str, Any]] = []
    dropped_rows: list[dict[str, Any]] = []

    g_tasks = [
        {
            "band": band,
            "scores": scores_by_band[b_pos],
            "trial_groups": trial_groups_by_band[b_pos],
            "subjects": subjects,
            "group_names": group_names,
            "times": times,
            "config": config,
        }
        for b_pos, band in enumerate(bands)
    ]
    n_gw = _n_workers(len(g_tasks), cap=5)
    print(f"[geometry] {len(bands)} bands with {n_gw} worker(s)", file=sys.stderr, flush=True)
    if n_gw > 1:
        with ProcessPoolExecutor(
            max_workers=n_gw, mp_context=_mp_context(), initializer=_init_worker
        ) as pool:
            geom_pairs = list(pool.map(_geometry_band_worker, g_tasks))
    else:
        geom_pairs = [_geometry_band_worker(t) for t in g_tasks]

    dropped_by_band_subj_cond: dict[str, dict[str, dict[str, int]]] = {}
    for b_pos, (band, geom) in enumerate(geom_pairs):
        dropped_counts = dropped_counts_by_band[b_pos]
        total_counts = total_counts_by_band[b_pos]
        kept_counts = geom["condition_counts"]
        dropped_by_band_subj_cond[band] = {}
        for s_idx, subject in enumerate(subjects):
            dropped_by_band_subj_cond[band][subject] = {}
            for g_idx, g_name in enumerate(group_names):
                n_drop = int(dropped_counts[s_idx, g_idx])
                dropped_by_band_subj_cond[band][subject][g_name] = n_drop
                dropped_rows.append(
                    {
                        "band": band,
                        "subject": subject,
                        "condition": g_name,
                        "n_total": int(total_counts[s_idx, g_idx]),
                        "n_kept": int(kept_counts[s_idx, g_idx]),
                        "n_dropped_nan": n_drop,
                    }
                )

        g_path = run_layout.geometry_band(band=band)
        g_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(g_path, "w") as handle:
            handle.create_dataset("subjects", data=np.array(geom["subjects"], dtype="S"))
            handle.create_dataset("groups", data=np.array(geom["groups"], dtype="S"))
            handle.create_dataset("times", data=geom["times"])
            handle.create_dataset("speed_times", data=geom["speed_times"])
            handle.create_dataset("condition_counts", data=kept_counts)
            handle.create_dataset("condition_dropped_nan_counts", data=dropped_counts)

            cm_root = handle.create_group("condition_metrics")
            for space_name, arrays in geom["condition_metrics"].items():
                sp_grp = cm_root.create_group(space_name)
                for k, arr in arrays.items():
                    sp_grp.create_dataset(k, data=arr)

            pm_root = handle.create_group("pair_metrics")
            for space_name, pairs in geom["pair_metrics"].items():
                sp_grp = pm_root.create_group(space_name)
                for pair_name, arrays in pairs.items():
                    p_grp = sp_grp.create_group(pair_name)
                    for k, arr in arrays.items():
                        p_grp.create_dataset(k, data=arr)

            handle.attrs.update(
                {
                    "band": band,
                    "lock": lock,
                    "analysis_window_s": list(config.fit_window_s),
                    "smooth_sigma_ms": float(config.smooth_sigma_ms),
                    "turn_window_s": list(config.turn_window_s),
                    "turn_margin_s": float(config.turn_margin_s),
                    "turn_step_ms": float(config.turn_step_ms),
                    "turn_wide_window_s": list(config.turn_wide_window_s),
                    "equalize_trials": bool(config.equalize_trials),
                    "equalize_draws": int(config.equalize_draws),
                    "equalize_seed": int(config.equalize_seed),
                }
            )
        outputs.append(g_path)

        # Record structural run-health stats (shapes, dropped counts & NaN counts only).
        main_tag = f"sigma{int(round(config.smooth_sigma_ms))}ms"
        band_dropped_total = int(dropped_counts.sum())
        for space_name in geom["spaces"]:
            cm = geom["condition_metrics"][space_name]
            pm = geom["pair_metrics"][space_name]
            n_nan_speed = int(np.isnan(cm[f"speed_timecourse_{main_tag}"]).sum())
            n_nan_turn = int(np.isnan(cm[f"turn_time_hinge_{main_tag}"]).sum())
            n_nan_sep = int(
                sum(np.isnan(p["centroid_separation"]).sum() for p in pm.values())
            )
            n_nan_mahal = int(
                sum(np.isnan(p["mahalanobis_separation"]).sum() for p in pm.values())
            )
            health_rows.append(
                {
                    "band": band,
                    "space": space_name,
                    "n_subjects": n_subjects,
                    "n_groups": n_groups,
                    "n_pairs": len(pm),
                    "n_times": int(times.size),
                    "n_trials_dropped_nan": band_dropped_total,
                    "nan_speed_main": n_nan_speed,
                    "nan_turn_main": n_nan_turn,
                    "nan_centroid_sep": n_nan_sep,
                    "nan_mahalanobis_sep": n_nan_mahal,
                }
            )

    summary_df = pd.DataFrame(health_rows)
    summary_path = run_layout.geometry_summary()
    summary_df.to_csv(summary_path, sep="\t", index=False)
    outputs.append(summary_path)

    dropped_df = pd.DataFrame(dropped_rows)
    dropped_path = run_layout.geometry_dropped_trials()
    dropped_df.to_csv(dropped_path, sep="\t", index=False)
    outputs.append(dropped_path)

    prov = _write_provenance(
        run_layout,
        step="geometry",
        config=config,
        config_path=config_path,
        elapsed_s=time.perf_counter() - t0,
        git_at_start=git_at_start,
        started_utc=started_utc,
        health={
            "n_subjects": n_subjects,
            "bands": bands,
            "dropped_nan_trials_by_band": {
                b: int(c.sum()) for b, c in zip(bands, dropped_counts_by_band)
            },
            "dropped_nan_trials_by_band_subject_condition": dropped_by_band_subj_cond,
            "total_nan_speed_main": int(summary_df["nan_speed_main"].sum()),
            "total_nan_turn_main": int(summary_df["nan_turn_main"].sum()),
            "total_nan_centroid_sep": int(summary_df["nan_centroid_sep"].sum()),
            "total_nan_mahalanobis_sep": int(summary_df["nan_mahalanobis_sep"].sum()),
        },
    )
    outputs.append(prov)
    return WorkflowResult(
        stage="state_space_geometry",
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        settings=config.to_dict(),
    )


__all__ = ["compute_state_space_geometry"]
