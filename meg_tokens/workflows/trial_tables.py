"""Step 1 workflow: join MEG trial tables to locked behaviour and compute model latents."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from meg_tokens.analysis.trials import (
    LATENT_MODELS,
    join_trial_table,
    trial_latent_time_courses,
)
from meg_tokens.core import StateSpaceConfig, WorkflowResult
from meg_tokens.io import DerivativeLayout, StateSpaceLayout, require_file
from meg_tokens.workflows._state_space import (
    _collect_git_info,
    _discover_subjects,
    _write_provenance,
)


def _load_subject_ssm_tables(
    beh_layout: DerivativeLayout, subject: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    fit_frames, pred_frames = [], []
    for speed in ("fast", "slow"):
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
    return pd.concat(fit_frames, ignore_index=True), pd.concat(pred_frames, ignore_index=True)


def build_trial_tables(
    config: StateSpaceConfig,
    *,
    config_path: str | Path | None = None,
) -> WorkflowResult:
    """Step 1: join MEG trial tables to locked v3 behaviour and compute model latents."""
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    git_at_start = _collect_git_info()
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    beh_layout = DerivativeLayout(config.behavior_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)

    subjects = _discover_subjects(config, meg_layout)
    features_path = require_file(
        beh_layout.behavior_trial_features(),
        purpose="locked v3 group trial-feature table",
    )
    all_features = pd.read_csv(features_path, sep="\t", low_memory=False)
    locks = sorted(set(config.project_locks) | {config.fit_lock})

    inputs: list[Path] = [features_path]
    outputs: list[Path] = []
    summary_rows: list[dict[str, Any]] = []

    for subject in subjects:
        subj_features = all_features.loc[all_features["subject"].astype(str) == subject].copy()
        ssm_fits, ssm_preds = _load_subject_ssm_tables(beh_layout, subject)
        pred_by_model = {m: ssm_preds for m in LATENT_MODELS}

        for lock in locks:
            meg_trials_path = require_file(
                meg_layout.band_power_trials(subject=subject, stream=config.stream, lock=lock),
                purpose=f"{subject} {config.stream} {lock} trial table",
            )
            inputs.append(meg_trials_path)
            meg_trials = pd.read_csv(meg_trials_path, sep="\t", low_memory=False)
            joined, audit = join_trial_table(meg_trials, subj_features, pred_by_model)
            latents = trial_latent_time_courses(joined, ssm_fits, models=LATENT_MODELS)

            tsv_out = run_layout.trial_table(subject=subject, lock=lock)
            tsv_out.parent.mkdir(parents=True, exist_ok=True)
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

    summary_df = pd.DataFrame(summary_rows)
    summary_path = run_layout.trial_summary()
    summary_df.to_csv(summary_path, sep="\t", index=False)
    outputs.append(summary_path)

    prov = _write_provenance(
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
            "parity_checked": True,
        },
    )
    outputs.append(prov)
    return WorkflowResult(
        stage="trial_tables",
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        settings=config.to_dict(),
    )


__all__ = ["build_trial_tables"]
