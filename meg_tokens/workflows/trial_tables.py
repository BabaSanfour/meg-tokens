"""Step 1 workflow: join MEG trial tables to behaviour and compute model latents."""

from __future__ import annotations

from collections.abc import Sequence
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
from meg_tokens.core.constants import TASK_CONDITION_KEYS, URGENCY_MODEL
from meg_tokens.io import DerivativeLayout, StateSpaceLayout, require_file
from meg_tokens.io.provenance import (
    STATE_SPACE_PACKAGES,
    runtime_provenance,
    write_step_provenance,
)
from meg_tokens.meg.meg_bids import resolve_subjects


def read_ssm_fits(beh_layout: DerivativeLayout, subject: str) -> pd.DataFrame:
    """One participant's Fast and Slow sequential-sampling model fits."""
    return pd.concat(
        [
            pd.read_csv(
                require_file(
                    beh_layout.behavior_subject_analysis(subject, f"ssmcomparison{speed}"),
                    purpose=f"{subject} {speed} SSM comparison fits",
                ),
                sep="\t",
            )
            for speed in TASK_CONDITION_KEYS
        ],
        ignore_index=True,
    )


def _trial_tables_subject_worker(
    item: tuple[str, pd.DataFrame], *, config: StateSpaceConfig, locks: list[str]
) -> tuple[list[Path], list[dict[str, Any]]]:
    subject, subj_features = item
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    beh_layout = DerivativeLayout(config.behavior_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)

    ssm_fits = read_ssm_fits(beh_layout, subject)
    ssm_preds = pd.concat(
        [
            pd.read_csv(
                require_file(
                    beh_layout.behavior_subject_analysis(subject, f"ssmtrialpredictions{speed}"),
                    purpose=f"{subject} {speed} SSM trial predictions",
                ),
                sep="\t",
            )
            for speed in TASK_CONDITION_KEYS
        ],
        ignore_index=True,
    )

    outputs: list[Path] = []
    summary_rows: list[dict[str, Any]] = []
    for lock in locks:
        meg_trials = pd.read_csv(
            require_file(
                meg_layout.band_power_trials(subject=subject, stream=config.stream, lock=lock),
                purpose=f"{subject} {config.stream} {lock} trial table",
            ),
            sep="\t",
            low_memory=False,
        )
        joined, audit = join_trial_table(meg_trials, subj_features, ssm_preds)
        latents = trial_latent_time_courses(joined, ssm_fits)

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
        summary_rows.append(
            {
                "subject": subject,
                "lock": lock,
                **audit,
                "n_model_times": int(latents["times_s"].size),
                "urgency_post_commit_nans": int(
                    np.isnan(latents[f"{URGENCY_MODEL}_filtered_evidence_correct"]).sum()
                ),
            }
        )
    return outputs, summary_rows


def build_trial_tables(
    config: StateSpaceConfig,
    *,
    config_path: str | Path | None = None,
    n_jobs: int = 1,
    subjects: Sequence[str] | None = None,
) -> WorkflowResult:
    """Step 1: join MEG trial tables to behaviour and compute model latents."""
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    env_at_start = runtime_provenance(packages=STATE_SPACE_PACKAGES)
    workers = resolve_n_jobs(n_jobs)
    beh_layout = DerivativeLayout(config.behavior_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)

    selected = resolve_subjects(
        config.bids_root, subjects if subjects is not None else config.subjects
    )
    all_features = read_trial_features(beh_layout.behavior_trial_features())
    locks = list(dict.fromkeys([*config.project_locks, config.fit_lock]))

    run_layout.trial_summary().parent.mkdir(parents=True, exist_ok=True)
    subject_col = all_features["subject"].astype(str)
    tasks = [(s, all_features.loc[subject_col == s].copy()) for s in selected]
    batch = run_task_batch(
        tasks, partial(_trial_tables_subject_worker, config=config, locks=locks), workers
    )

    outputs = [p for subj_outputs, _ in batch for p in subj_outputs]
    summary_df = pd.DataFrame([row for _, subj_rows in batch for row in subj_rows])
    summary_path = run_layout.trial_summary()
    summary_df.to_csv(summary_path, sep="\t", index=False)
    outputs.append(summary_path)

    prov = write_step_provenance(
        run_layout,
        step="trial_tables",
        config=config,
        config_path=config_path,
        elapsed_s=time.perf_counter() - t0,
        started_utc=started_utc,
        env_at_start=env_at_start,
        health={
            "n_subjects": len(selected),
            "locks": locks,
            "total_trial_rows": int(summary_df["n_trials"].sum()),
            "total_errors": int(summary_df["n_errors"].sum()),
            "total_errors_lead_unchosen": int(summary_df["n_errors_lead_unchosen"].sum()),
        },
    )
    outputs.append(prov)
    return WorkflowResult(stage="trial_tables", outputs=tuple(outputs), settings=config.to_dict())


__all__ = ["build_trial_tables", "read_ssm_fits"]
