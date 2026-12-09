"""Step 1: join MEG trial tables to behaviour and align model latent signals."""

from __future__ import annotations

import numpy as np
import pandas as pd

from meg_tokens.behavior.analyses.sequential_sampling import (
    running_success_probability,
    trial_urgency_trajectories,
)
from meg_tokens.behavior.features import (
    chosen_frame_token_lead,
    error_lead_counts,
    error_lead_favoured_unchosen,
    evidence_side_at_decision,
    side_label,
)
from meg_tokens.behavior.trials import scorable_mask
from meg_tokens.core.constants import LATENT_MODELS, MAIN_LATENT_MODEL

_SSM_PRED_COLUMNS: dict[str, str] = {
    "criterion_at_decision": "criterion_at_decision",
    "decision_variable_at_decision": "filtered_evidence_at_decision",
    "predicted_accuracy": "predicted_accuracy",
}


def join_trial_table(
    meg_trials: pd.DataFrame,
    behavior_features: pd.DataFrame,
    ssm_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Join one subject/lock MEG trial table to behaviour tables and SSM predictions."""
    if meg_trials.empty:
        raise ValueError("MEG trial table is empty")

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
    lead_chosen = chosen_frame_token_lead(lead_correct, is_correct)

    out["chosen_side_label"] = side_label(out["choice_side"])
    out["correct_side_label"] = side_label(out["nCorrectChoice"])
    out["token_lead_at_decision_correct"] = lead_correct
    out["token_lead_at_decision_chosen"] = lead_chosen
    out["evidence_side_at_decision"] = evidence_side_at_decision(lead_correct, out["nCorrectChoice"])
    out["model_time_at_lock_zero_s"] = (
        pd.to_numeric(out["lock_onset_s"], errors="coerce")
        - pd.to_numeric(out["go_onset_s"], errors="coerce")
    )
    out["error_lead_favoured_unchosen"] = error_lead_favoured_unchosen(is_correct, lead_chosen)

    scorable = out["primary_analysis_eligible"].to_numpy(dtype=bool) & scorable_mask(out)

    latent_preds = ssm_predictions.loc[
        ssm_predictions["model"].isin(LATENT_MODELS),
        ["trial_id", "model", *_SSM_PRED_COLUMNS],
    ]
    expected_cols = pd.MultiIndex.from_tuples(
        [(src, model) for model in LATENT_MODELS for src in _SSM_PRED_COLUMNS]
    )
    wide_preds = latent_preds.pivot(
        index="trial_id",
        columns="model",
        values=list(_SSM_PRED_COLUMNS),
    ).reindex(columns=expected_cols)
    wide_preds.columns = [
        f"{model}_{dst}"
        for model in LATENT_MODELS
        for dst in _SSM_PRED_COLUMNS.values()
    ]
    out = out.join(wide_preds.astype(float), on="trial_id", how="left", validate="one_to_one")

    n_matched_ssm: dict[str, int] = {}
    for model_name in LATENT_MODELS:
        ev_col = f"{model_name}_filtered_evidence_at_decision"
        n_matched_ssm[model_name] = int(out[ev_col].notna().sum())
        missing_ssm = scorable & out[ev_col].isna().to_numpy()
        if missing_ssm.any():
            examples = out.loc[missing_ssm, "trial_id"].head(5).tolist()
            raise ValueError(
                f"{int(missing_ssm.sum())} scorable MEG trial(s) missing from "
                f"ssmtrialpredictions for model={model_name!r}: {examples}"
            )

    is_error = (~is_correct).fillna(False).to_numpy(dtype=bool)
    audit = {
        "n_trials": int(len(out)),
        "n_scorable": int(scorable.sum()),
        "n_has_choice": int((out["chosen_side_label"] != "").sum()),
        "n_errors": int(is_error.sum()),
        **error_lead_counts(is_correct, lead_chosen),
        **{f"n_matched_ssm_{k}": v for k, v in n_matched_ssm.items()},
    }
    return out, audit


def trial_latent_time_courses(
    joined_trials: pd.DataFrame,
    ssm_fits: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Build post-commitment masked, chosen-frame latent trajectories on the model clock."""
    correct_mask = joined_trials["isCorrect"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    sign = np.where(correct_mask, 1.0, -1.0)
    out: dict[str, np.ndarray] = {}
    commit_by_model: dict[str, np.ndarray] = {}
    times_s: np.ndarray | None = None

    for model_name in LATENT_MODELS:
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

    cutoff_idx = commit_by_model[MAIN_LATENT_MODEL]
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


__all__ = ["join_trial_table", "trial_latent_time_courses"]
