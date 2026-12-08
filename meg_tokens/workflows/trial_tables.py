"""Step 1 workflow: join MEG trial tables to behaviour and compute model latents."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import time
from typing import Any

from coco_pipe.utils import resolve_n_jobs, run_task_batch
import h5py
import numpy as np
import pandas as pd

from meg_tokens.analysis.trials import join_trial_table, trial_latent_time_courses
from meg_tokens.behavior.tables import read_trial_features
from meg_tokens.core import StateSpaceConfig, WorkflowResult
from meg_tokens.core.constants import LATENT_MODELS, TASK_CONDITIONS
from meg_tokens.io import (
    DerivativeLayout,
    StateSpaceLayout,
    collect_step_git,
    require_file,
    write_step_provenance,
)


def _trial_tables_subject_worker(
    item: tuple[str, pd.DataFrame],
    *,
    config: StateSpaceConfig,
    locks: list[str],
) -> tuple[list[Path], list[dict[str, Any]]]:
    subject, subj_features = item
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    beh_layout = DerivativeLayout(config.behavior_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)

    fit_frames, pred_frames = [], []
    for speed in TASK_CONDITIONS:
        fit_path = require_file(
            beh_layout.behavior_subject_analysis(subject, f"ssmcomparison{speed}"),
            purpose=f"{subject} {speed} SSM comparison fits",
        )
        pred_path = require_file(
            beh_layout.behavior_subject_analysis(subject, f"ssmtrialpredictions{speed}"),
            purpose=f"{subject} {speed} SSM trial predictions",
        )
        fit_frames.append(pd.read_csv(fit_path, sep="\t"))
        pred_frames.append(pd.read_csv(pred_path, sep="\t"))
    ssm_fits = pd.concat(fit_frames, ignore_index=True)
    ssm_preds = pd.concat(pred_frames, ignore_index=True)

    outputs: list[Path] = []
    summary_rows: list[dict[str, Any]] = []
    for lock in locks:
        meg_trials_path = require_file(
            meg_layout.band_power_trials(subject=subject, stream=config.stream, lock=lock),
            purpose=f"{subject} {config.stream} {lock} trial table",
        )
        meg_trials = pd.read_csv(meg_trials_path, sep="\t", low_memory=False)
        joined, audit = join_trial_table(
            meg_trials, subj_features, ssm_preds, models=LATENT_MODELS
        )
        latents = trial_latent_time_courses(joined, ssm_fits, models=LATENT_MODELS)

        tsv_out = run_layout.trial_table(subject=subject, lock=lock)
        joined.to_csv(tsv_out, sep="\t", index=False, na_rep="n/a")

        h5_out = run_layout.trial_latents(subject=subject, lock=lock)
        with h5py.File(h5_out, "w") as handle:
            handle.create_dataset(
                "trial_id", data=np.array(joined["trial_id"].astype(str), dtype="S")
            )
            handle.create_dataset(
                "model_time_at_lock_zero_s",
                data=joined["model_time_at_lock_zero_s"].to_numpy(dtype=np.float64),
            )
            for key, arr in latents.items():
                handle.create_dataset(key, data=arr)
            handle.attrs.update({"subject": subject, "lock": lock, "stream": config.stream})

        outputs.extend([tsv_out, h5_out])
        nan_ev = int(np.isnan(latents["urgency_filtered_evidence_correct"]).sum())
        summary_rows.append(
            {
                "subject": subject,
                "lock": lock,
                **audit,
                "n_model_times": int(latents["times_s"].size),
                "urgency_post_commit_nans": nan_ev,
            }
        )
    return outputs, summary_rows


def build_trial_tables(
    config: StateSpaceConfig,
    *,
    config_path: str | Path | None = None,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Step 1: join MEG trial tables to behaviour and compute model latents."""
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    git_at_start = collect_step_git()
    workers = resolve_n_jobs(n_jobs)
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    beh_layout = DerivativeLayout(config.behavior_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)

    subjects = (
        list(config.subjects)
        if config.subjects is not None
        else meg_layout.band_power_subjects(stream=config.stream, lock=config.fit_lock)
    )
    if not subjects:
        raise FileNotFoundError(
            f"No {config.stream} {config.fit_lock} band-power derivatives under {config.bids_root}"
        )
    all_features = read_trial_features(beh_layout.behavior_trial_features())
    locks = list(dict.fromkeys([*config.project_locks, config.fit_lock]))

    run_layout.trial_summary().parent.mkdir(parents=True, exist_ok=True)
    subject_col = all_features["subject"].astype(str)
    tasks = [(s, all_features.loc[subject_col == s].copy()) for s in subjects]
    batch = run_task_batch(
        tasks,
        partial(_trial_tables_subject_worker, config=config, locks=locks),
        workers,
    )

    outputs: list[Path] = []
    summary_rows: list[dict[str, Any]] = []
    for subj_outputs, subj_rows in batch:
        outputs.extend(subj_outputs)
        summary_rows.extend(subj_rows)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = run_layout.trial_summary()
    summary_df.to_csv(summary_path, sep="\t", index=False)
    outputs.append(summary_path)

    prov = write_step_provenance(
        run_layout,
        step="trial_tables",
        config=config,
        config_path=config_path,
        elapsed_s=time.perf_counter() - t0,
        git_at_start=git_at_start,
        started_utc=started_utc,
        health={
            "n_subjects": len(subjects),
            "locks": locks,
            "total_trial_rows": int(summary_df["n_trials"].sum()),
            "total_errors": int(summary_df["n_errors"].sum()),
            "total_errors_lead_unchosen": int(summary_df["n_errors_lead_unchosen"].sum()),
        },
    )
    outputs.append(prov)
    return WorkflowResult(
        stage="trial_tables",
        outputs=tuple(outputs),
        settings=config.to_dict(),
    )


__all__ = ["build_trial_tables"]
