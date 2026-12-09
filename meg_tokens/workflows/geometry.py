"""Step 3 workflow: per-participant trajectory geometry from Step 2 single-trial projections."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import sys
import time
from typing import Any

from coco_pipe.dim_reduction import window_mask
from coco_pipe.io import DataContainer
from coco_pipe.utils import resolve_n_jobs, run_task_batch
import h5py
import numpy as np
import pandas as pd

from meg_tokens.analysis.geometry import compute_band_geometry
from meg_tokens.core import StateSpaceConfig, WorkflowResult
from meg_tokens.io import StateSpaceLayout, require_file
from meg_tokens.io.provenance import (
    STATE_SPACE_PACKAGES,
    runtime_provenance,
    write_step_provenance,
)
from meg_tokens.meg.evoked import build_condition_groups


def _geometry_band_worker(
    item: tuple[str, list[DataContainer]],
    *,
    subjects: list[str],
    group_names: list[str],
    config: StateSpaceConfig,
) -> tuple[str, dict[str, object]]:
    band, containers = item
    geom = compute_band_geometry(
        containers,
        subjects,
        group_names,
        smooth_sigma_ms=config.smooth_sigma_ms,
        smooth_checks_ms=config.smooth_checks_ms,
        equalize_draws=config.equalize_draws,
        equalize_seed=config.equalize_seed,
        turn_window_s=config.turn_window_s,
        turn_margin_s=config.turn_margin_s,
        turn_step_ms=config.turn_step_ms,
        turn_wide_window_s=config.turn_wide_window_s,
    )
    return band, geom


def compute_state_space_geometry(
    config: StateSpaceConfig, *, config_path: str | Path | None = None, n_jobs: int = 1
) -> WorkflowResult:
    """Step 3: per-participant trajectory geometry from Step 2 single-trial projections."""
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    env_at_start = runtime_provenance(packages=STATE_SPACE_PACKAGES)
    workers = resolve_n_jobs(n_jobs)
    run_layout = StateSpaceLayout(config.output_root)
    bands = list(config.bands)

    first_pca = require_file(
        run_layout.pca_band(band=bands[0]),
        purpose=f"{bands[0]} PCA output; run `state-space pca` first",
    )
    with h5py.File(first_pca, "r") as handle:
        subjects = handle["subjects"].asstr()[:].tolist()
        group_names = handle["fit_groups"].asstr()[:].tolist()

    n_subjects, n_groups, lock = len(subjects), len(group_names), config.fit_lock
    containers_by_band: list[list[DataContainer]] = [[] for _ in bands]
    total_counts_by_band = [np.zeros((n_subjects, n_groups), dtype=np.int32) for _ in bands]
    dropped_counts_by_band = [np.zeros((n_subjects, n_groups), dtype=np.int32) for _ in bands]

    for s_idx, subject in enumerate(subjects):
        t_path = require_file(
            run_layout.trial_table(subject=subject, lock=lock),
            purpose=f"{subject} {lock} joined trial table",
        )
        st_path = require_file(
            run_layout.pca_single_trials(subject=subject, lock=lock),
            purpose=f"{subject} {lock} single-trial PCA scores",
        )
        trials = pd.read_csv(t_path, sep="\t", low_memory=False)
        raw_groups = build_condition_groups(trials, config.condition_set)
        group_labels = np.full(len(trials), "", dtype=object)
        for g_name, rows in raw_groups.items():
            group_labels[rows] = g_name
        trial_ids = trials["trial_id"].astype(str).to_numpy()

        with h5py.File(st_path, "r") as handle:
            full_times = np.asarray(handle["times"][:], dtype=np.float64)
            file_bands = handle["bands"].asstr()[:].tolist()
            for b_pos, file_b in enumerate(file_bands.index(b) for b in bands):
                arr = handle["scores"][file_b, :, :, : config.top_k_check]
                container = DataContainer(
                    X=arr,
                    dims=("obs", "time", "component"),
                    coords={
                        "time": full_times,
                        "component": [f"pc{i + 1}" for i in range(arr.shape[-1])],
                        "group": group_labels,
                    },
                    ids=trial_ids,
                )
                in_groups = container.select(
                    time=lambda t: window_mask(t, config.fit_window_s),
                    group=group_names,
                )
                finite = np.all(np.isfinite(in_groups.X), axis=(1, 2))
                in_group_labels = in_groups.coords["group"]
                for g_idx, g_name in enumerate(group_names):
                    g_mask = in_group_labels == g_name
                    total_counts_by_band[b_pos][s_idx, g_idx] = int(g_mask.sum())
                    dropped_counts_by_band[b_pos][s_idx, g_idx] = int((g_mask & ~finite).sum())
                containers_by_band[b_pos].append(in_groups.isel(obs=np.flatnonzero(finite)))

    g_items = list(zip(bands, containers_by_band, strict=True))
    print(f"[geometry] {len(bands)} bands with {min(workers, len(g_items))} worker(s)", file=sys.stderr, flush=True)
    geom_pairs = run_task_batch(
        g_items,
        partial(_geometry_band_worker, subjects=subjects, group_names=group_names, config=config),
        workers,
    )

    outputs: list[Path] = []
    health_rows: list[dict[str, Any]] = []
    dropped_rows: list[dict[str, Any]] = []
    dropped_by_band_subj_cond: dict[str, dict[str, dict[str, int]]] = {}
    main_tag = f"sigma{int(round(config.smooth_sigma_ms))}ms"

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
                dropped_rows.append({
                    "band": band,
                    "subject": subject,
                    "condition": g_name,
                    "n_total": int(total_counts[s_idx, g_idx]),
                    "n_kept": int(kept_counts[s_idx, g_idx]),
                    "n_dropped_nan": n_drop,
                })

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

            handle.attrs.update({
                "band": band,
                "lock": lock,
                "analysis_window_s": list(config.fit_window_s),
                "smooth_sigma_ms": float(config.smooth_sigma_ms),
                "turn_window_s": list(config.turn_window_s),
                "turn_margin_s": float(config.turn_margin_s),
                "turn_step_ms": float(config.turn_step_ms),
                "turn_wide_window_s": list(config.turn_wide_window_s),
                "equalize_draws": int(config.equalize_draws),
                "equalize_seed": int(config.equalize_seed),
            })
        outputs.append(g_path)

        band_dropped_total = int(dropped_counts.sum())
        n_times = int(geom["times"].size)
        for space_name in geom["spaces"]:
            cm, pm = geom["condition_metrics"][space_name], geom["pair_metrics"][space_name]
            health_rows.append({
                "band": band,
                "space": space_name,
                "n_subjects": n_subjects,
                "n_groups": n_groups,
                "n_pairs": len(pm),
                "n_times": n_times,
                "n_trials_dropped_nan": band_dropped_total,
                "nan_speed_main": int(np.isnan(cm[f"speed_timecourse_{main_tag}"]).sum()),
                "nan_turn_main": int(np.isnan(cm[f"turn_time_hinge_{main_tag}"]).sum()),
                "nan_centroid_sep": int(sum(np.isnan(p["centroid_separation"]).sum() for p in pm.values())),
            })

    summary_df = pd.DataFrame(health_rows)
    summary_path, dropped_path = run_layout.geometry_summary(), run_layout.geometry_dropped_trials()
    summary_df.to_csv(summary_path, sep="\t", index=False)
    pd.DataFrame(dropped_rows).to_csv(dropped_path, sep="\t", index=False)
    outputs.extend([summary_path, dropped_path])

    prov = write_step_provenance(
        run_layout,
        step="geometry",
        config=config,
        config_path=config_path,
        elapsed_s=time.perf_counter() - t0,
        started_utc=started_utc,
        env_at_start=env_at_start,
        health={
            "n_subjects": n_subjects,
            "bands": bands,
            "dropped_nan_trials_by_band": {
                b: int(c.sum()) for b, c in zip(bands, dropped_counts_by_band, strict=True)
            },
            "dropped_nan_trials_by_band_subject_condition": dropped_by_band_subj_cond,
            "total_nan_speed_main": int(summary_df["nan_speed_main"].sum()),
            "total_nan_turn_main": int(summary_df["nan_turn_main"].sum()),
            "total_nan_centroid_sep": int(summary_df["nan_centroid_sep"].sum()),
        },
    )
    outputs.append(prov)
    return WorkflowResult(stage="state_space_geometry", outputs=tuple(outputs), settings=config.to_dict())


__all__ = ["compute_state_space_geometry"]
