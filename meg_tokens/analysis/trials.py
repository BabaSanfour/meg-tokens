"""Step 1: join MEG trial tables to behaviour and align model latent signals."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from meg_tokens.behavior.analyses.sequential_sampling import (
    running_success_probability,
    trial_urgency_trajectories,
)
from meg_tokens.behavior.features import (
    chosen_frame_token_lead,
    evidence_side_at_commitment,
)
from meg_tokens.core.constants import LATENT_MODELS, MAIN_LATENT_MODEL, SIDE_NAMES
from meg_tokens.meg.evoked import build_condition_groups, build_error_groups


def join_trial_table(
    meg_trials: pd.DataFrame,
    behavior_features: pd.DataFrame,
    ssm_predictions: pd.DataFrame | None = None,
    *,
    models: Sequence[str] = LATENT_MODELS,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Join one subject/lock MEG trial table to behaviour tables and SSM predictions."""
    if meg_trials.empty:
        raise ValueError("MEG trial table is empty")
    if "trial_id" not in meg_trials.columns or "trial_id" not in behavior_features.columns:
        raise ValueError("Both MEG and behaviour tables require a 'trial_id' column")
    if meg_trials["trial_id"].duplicated().any():
        raise ValueError("MEG trial table contains duplicate trial_id values")

    merged = meg_trials.merge(
        behavior_features,
        on="trial_id",
        how="left",
        suffixes=("", "_beh"),
        validate="one_to_one",
        indicator="_beh_match",
    )
    unmatched = merged["_beh_match"] != "both"
    if unmatched.any():
        missing = merged.loc[unmatched, "trial_id"].head(5).tolist()
        raise ValueError(
            f"{int(unmatched.sum())} MEG trial(s) failed to join behaviour on trial_id: {missing}"
        )

    out = meg_trials.copy()
    for col in behavior_features.columns:
        if col != "trial_id":
            src_col = f"{col}_beh" if f"{col}_beh" in merged.columns else col
            out[col] = merged[src_col].to_numpy()

    is_correct = out["isCorrect"].astype("boolean")
    lead_correct = pd.to_numeric(out["token_lead_at_decision"], errors="coerce")
    lead_vals = lead_correct.to_numpy(dtype=float)

    out["chosen_side_label"] = pd.to_numeric(out["choice_side"], errors="coerce").map(SIDE_NAMES).fillna("")
    out["correct_side_label"] = pd.to_numeric(out["nCorrectChoice"], errors="coerce").map(SIDE_NAMES).fillna("")
    out["token_lead_at_commitment_correct"] = lead_correct
    out["token_lead_at_commitment_chosen"] = chosen_frame_token_lead(lead_correct, is_correct)
    out["evidence_side_at_commitment"] = evidence_side_at_commitment(lead_correct, out["nCorrectChoice"])
    out["model_time_at_lock_zero_s"] = (
        pd.to_numeric(out["lock_onset_s"], errors="coerce")
        - pd.to_numeric(out["go_onset_s"], errors="coerce")
    )

    is_error = (~is_correct).fillna(False).to_numpy(dtype=bool)
    out["error_lead_favoured_unchosen"] = is_error & (lead_vals > 0)

    dt_num = pd.to_numeric(out["dt_ms"], errors="coerce")
    eligible = out["primary_analysis_eligible"].astype("boolean").fillna(False)
    scorable = eligible & np.isfinite(dt_num) & (dt_num > 0) & is_correct.notna()

    n_matched_ssm: dict[str, int] = {}
    if ssm_predictions is not None and not ssm_predictions.empty:
        pred_cols = [
            "trial_id",
            "criterion_at_decision",
            "decision_variable_at_decision",
            "predicted_accuracy",
        ]
        for model_name in models:
            sub_pred = ssm_predictions.loc[ssm_predictions["model"].astype(str) == model_name]
            joined_pred = out[["trial_id"]].merge(
                sub_pred[pred_cols], on="trial_id", how="left", validate="one_to_one"
            )
            matched_mask = joined_pred["decision_variable_at_decision"].notna()
            out[f"{model_name}_criterion_at_decision"] = joined_pred["criterion_at_decision"].to_numpy(dtype=float)
            out[f"{model_name}_decision_variable_at_decision"] = joined_pred[
                "decision_variable_at_decision"
            ].to_numpy(dtype=float)
            out[f"{model_name}_predicted_accuracy"] = joined_pred["predicted_accuracy"].to_numpy(dtype=float)
            n_matched_ssm[model_name] = int(matched_mask.sum())

            missing_ssm = scorable & out[f"{model_name}_decision_variable_at_decision"].isna()
            if missing_ssm.any():
                examples = out.loc[missing_ssm, "trial_id"].head(5).tolist()
                raise ValueError(
                    f"{int(missing_ssm.sum())} scorable MEG trial(s) missing from "
                    f"ssmtrialpredictions for model={model_name!r}: {examples}"
                )

    audit = {
        "n_trials": int(len(out)),
        "n_scorable": int(scorable.sum()),
        "n_has_choice": int((out["chosen_side_label"] != "").sum()),
        "n_errors": int(is_error.sum()),
        "n_errors_lead_unchosen": int((is_error & (lead_vals > 0)).sum()),
        "n_errors_lead_tied": int((is_error & (lead_vals == 0)).sum()),
        "n_errors_lead_chosen": int((is_error & (lead_vals < 0)).sum()),
        **{f"n_matched_ssm_{k}": v for k, v in n_matched_ssm.items()},
    }
    return out, audit


def trial_latent_time_courses(
    joined_trials: pd.DataFrame,
    ssm_fits: pd.DataFrame,
    *,
    models: Sequence[str] = LATENT_MODELS,
) -> dict[str, np.ndarray]:
    """Build post-commitment masked, chosen-frame latent trajectories on the model clock."""
    correct_mask = joined_trials["isCorrect"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    sign = np.where(correct_mask, 1.0, -1.0)
    out: dict[str, np.ndarray] = {}
    commit_by_model: dict[str, np.ndarray] = {}
    times_s: np.ndarray | None = None

    for model_name in models:
        traj = trial_urgency_trajectories(joined_trials, ssm_fits, model=model_name)
        times_s = traj["times_s"]
        commit_idx = traj["commit_index"]
        commit_by_model[model_name] = commit_idx
        keep = np.arange(times_s.size)[None, :] <= commit_idx[:, None]
        ev = traj["filtered_evidence"]
        dv = traj["decision_variable"]

        out[f"{model_name}_filtered_evidence_correct"] = np.where(keep, ev, np.nan).astype(np.float32)
        out[f"{model_name}_filtered_evidence_chosen"] = np.where(keep, sign[:, None] * ev, np.nan).astype(np.float32)
        out[f"{model_name}_urgency"] = np.where(keep, traj["urgency"], np.nan).astype(np.float32)
        out[f"{model_name}_decision_variable_correct"] = np.where(keep, dv, np.nan).astype(np.float32)
        out[f"{model_name}_decision_variable_chosen"] = np.where(keep, sign[:, None] * dv, np.nan).astype(np.float32)
        out[f"{model_name}_commit_index"] = commit_idx

    assert times_s is not None
    out["times_s"] = times_s

    cutoff_model = MAIN_LATENT_MODEL if MAIN_LATENT_MODEL in commit_by_model else models[0]
    cutoff_idx = commit_by_model[cutoff_model]
    keep_main = np.arange(times_s.size)[None, :] <= cutoff_idx[:, None]
    sp_raw = np.full((len(joined_trials), times_s.size), np.nan, dtype=np.float64)
    directions_col = joined_trials["token_directions"].astype(str).to_numpy()
    correct_target_col = pd.to_numeric(joined_trials["nCorrectChoice"], errors="coerce").to_numpy()
    sp_cache: dict[tuple[str, int], np.ndarray] = {}
    for idx in np.flatnonzero(cutoff_idx >= 0):
        key = (directions_col[idx], int(correct_target_col[idx]))
        if key not in sp_cache:
            sp_cache[key] = running_success_probability(key[0], key[1], times_s)
        sp_raw[idx] = sp_cache[key]

    out["success_probability_correct"] = np.where(keep_main, sp_raw, np.nan).astype(np.float32)
    out["success_probability_chosen"] = np.where(
        keep_main, np.where(correct_mask[:, None], sp_raw, 1.0 - sp_raw), np.nan
    ).astype(np.float32)
    return out


__all__ = [
    "LATENT_MODELS",
    "MAIN_LATENT_MODEL",
    "build_condition_groups",
    "build_error_groups",
    "join_trial_table",
    "trial_latent_time_courses",
]
