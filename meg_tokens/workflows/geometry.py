"""Step 3 workflow: per-participant trajectory geometry from Step 2 projections."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import partial
import operator
from pathlib import Path
import time
from typing import Any

from coco_pipe.dim_reduction import window_mask
from coco_pipe.io import DataContainer
from coco_pipe.utils import resolve_n_jobs, run_task_batch
import h5py
import numpy as np
import pandas as pd

from meg_tokens.analysis.geometry import compute_band_geometry
from meg_tokens.core import StateSpaceConfig, WorkflowResult, constants as const
from meg_tokens.io import StateSpaceLayout, require_file
from meg_tokens.io.provenance import (
    STATE_SPACE_PACKAGES,
    runtime_provenance,
    write_step_provenance,
)


def compute_state_space_geometry(
    config: StateSpaceConfig,
    *,
    config_path: str | Path | None = None,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Step 3: per-participant trajectory geometry from Step 2 projections."""
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    env_at_start = runtime_provenance(packages=STATE_SPACE_PACKAGES)
    workers = resolve_n_jobs(n_jobs)
    run_layout = StateSpaceLayout(config.output_root)
    bands = list(config.bands)
    lock = config.fit_lock
    in_fit_window = partial(window_mask, window=config.fit_window_s, tol=const.WINDOW_TOL_S)

    subjects: list[str] = []
    group_names: list[str] = []
    cond_means_by_band: list[np.ndarray] = []
    fit_counts_by_band: list[np.ndarray] = []
    for band in bands:
        pca_path = require_file(
            run_layout.pca_band(band=band),
            purpose=f"{band} PCA output; run `state-space pca` first",
        )
        with h5py.File(pca_path, "r") as handle:
            if not subjects:
                subjects = handle["subjects"].asstr()[:].tolist()
                group_names = handle["fit_groups"].asstr()[:].tolist()
            proj = handle[f"projections/{lock}"]
            mask = in_fit_window(proj["times"][:])
            scores = np.asarray(proj["fit_scores"][..., : config.top_k], dtype=np.float64)
            cond_means_by_band.append(scores[:, :, mask, :])
            fit_counts_by_band.append(proj["fit_counts"][:])

    n_subjects = len(subjects)
    n_groups = len(group_names)
    band_parts: list[list[DataContainer]] = [[] for _ in bands]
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
        group_labels = np.full(len(trials), "", dtype=object)
        for g_name, query in const.FIT_GROUP_QUERIES.items():
            group_labels[trials.query(query).index.to_numpy()] = g_name
        trial_ids = trials["trial_id"].astype(str).to_numpy()
        subject_labels = np.full(len(trials), subject, dtype=object)

        with h5py.File(st_path, "r") as handle:
            full_times = np.asarray(handle["times"][:], dtype=np.float64)
            file_bands = handle["bands"].asstr()[:].tolist()
            for b_pos, band in enumerate(bands):
                file_b = file_bands.index(band)
                arr = np.asarray(handle["scores"][file_b, :, :, : config.top_k], dtype=np.float64)
                sub_c = DataContainer(
                    X=arr,
                    dims=("obs", "time", "component"),
                    coords={
                        "time": full_times,
                        "component": [f"pc{i + 1}" for i in range(arr.shape[-1])],
                        "subject": subject_labels,
                        "group": group_labels,
                    },
                    ids=trial_ids,
                )
                in_groups = sub_c.select(time=in_fit_window, group=group_names)
                finite = np.all(np.isfinite(in_groups.X), axis=(1, 2))
                dropped_counts_by_band[b_pos][s_idx] = (
                    pd.Categorical(
                        in_groups.coords["group"][~finite],
                        categories=group_names,
                    )
                    .value_counts()
                    .to_numpy()
                )
                band_parts[b_pos].append(in_groups.isel(obs=np.flatnonzero(finite)))

    tasks = [
        partial(
            compute_band_geometry,
            means,
            DataContainer.concat(parts, fill_condition_from_meta=False),
            subjects,
            group_names,
            config=config,
        )
        for means, parts in zip(cond_means_by_band, band_parts, strict=True)
    ]
    band_geoms = run_task_batch(tasks, operator.call, workers)

    outputs: list[Path] = []
    health_rows: list[dict[str, Any]] = []

    for band, geom, fit_counts, dropped_counts in zip(
        bands,
        band_geoms,
        fit_counts_by_band,
        dropped_counts_by_band,
        strict=True,
    ):
        g_path = run_layout.geometry_band(band=band)
        g_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(g_path, "w") as handle:
            handle.create_dataset("subjects", data=np.array(geom["subjects"], dtype="S"))
            handle.create_dataset("groups", data=np.array(geom["groups"], dtype="S"))
            handle.create_dataset("times", data=geom["times"])
            handle.create_dataset("speed_times", data=geom["speed_times"])
            handle.create_dataset("condition_counts", data=fit_counts)
            handle.create_dataset("condition_dropped_nan_counts", data=dropped_counts)
            for space_name, arrays in geom["condition_metrics"].items():
                sp_grp = handle.require_group(f"condition_metrics/{space_name}")
                for k, arr in arrays.items():
                    sp_grp.create_dataset(k, data=arr)
            for space_name, pairs in geom["pair_metrics"].items():
                for pair_name, arrays in pairs.items():
                    p_grp = handle.require_group(f"pair_metrics/{space_name}/{pair_name}")
                    for k, arr in arrays.items():
                        p_grp.create_dataset(k, data=arr)
            handle.attrs.update(
                {
                    "band": band,
                    "lock": lock,
                    "analysis_window_s": list(config.fit_window_s),
                    "smooth_sigmas_ms": list(config.smooth_sigmas_ms),
                    "turn_window_s": list(config.turn_window_s),
                    "turn_margin_s": float(config.turn_margin_s),
                    "turn_step_ms": float(config.turn_step_ms),
                    "turn_wide_window_s": list(config.turn_wide_window_s),
                    "equalize_draws": int(config.equalize_draws),
                    "equalize_seed": int(config.equalize_seed),
                }
            )
        outputs.append(g_path)

        n_times = int(geom["times"].size)
        for space_name in geom["spaces"]:
            cm = geom["condition_metrics"][space_name]
            pm = geom["pair_metrics"][space_name]
            health_rows.append(
                {
                    "band": band,
                    "space": space_name,
                    "n_subjects": n_subjects,
                    "n_groups": n_groups,
                    "n_pairs": len(pm),
                    "n_times": n_times,
                    "nan_speed": int(np.isnan(cm[f"speed_timecourse_{geom['sigma_tag']}"]).sum()),
                    "nan_turn": int(np.isnan(cm[f"turn_time_hinge_{geom['sigma_tag']}"]).sum()),
                    "nan_centroid_sep": int(
                        sum(np.isnan(p["centroid_separation"]).sum() for p in pm.values())
                    ),
                }
            )

    summary_df = pd.DataFrame(health_rows)
    summary_path = run_layout.geometry_summary()
    summary_df.to_csv(summary_path, sep="\t", index=False)
    outputs.append(summary_path)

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
            "total_nan_speed": int(summary_df["nan_speed"].sum()),
            "total_nan_turn": int(summary_df["nan_turn"].sum()),
            "total_nan_centroid_sep": int(summary_df["nan_centroid_sep"].sum()),
        },
    )
    outputs.append(prov)
    return WorkflowResult(
        stage="state_space_geometry", outputs=tuple(outputs), settings=config.to_dict()
    )


__all__ = ["compute_state_space_geometry"]
