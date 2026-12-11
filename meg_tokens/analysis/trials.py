"""Step 1: join MEG trial tables to behaviour and align model latent signals."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from meg_tokens.behavior.analyses.sequential_sampling import (
    running_success_probability,
    trial_urgency_trajectories,
)
from meg_tokens.behavior.features import (
    chosen_frame_token_lead,
    design_spd_at_decision,
    error_lead_counts,
    error_lead_favoured_unchosen,
    evidence_side_at_decision,
    side_label,
)
from meg_tokens.behavior.math.probability import tokens_seen_at_decision
from meg_tokens.behavior.trials import scorable_mask
from meg_tokens.core.constants import LATENT_MODELS, URGENCY_MODEL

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
    out["evidence_side_at_decision"] = evidence_side_at_decision(
        lead_correct, out["nCorrectChoice"]
    )
    out["model_time_at_lock_zero_s"] = pd.to_numeric(
        out["lock_onset_s"], errors="coerce"
    ) - pd.to_numeric(out["go_onset_s"], errors="coerce")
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
        f"{model}_{dst}" for model in LATENT_MODELS for dst in _SSM_PRED_COLUMNS.values()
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
    *,
    extra_samples: int = 0,
) -> dict[str, np.ndarray]:
    """Build post-commitment masked, chosen-frame latent trajectories on the model clock.

    ``extra_samples`` keeps that many model samples past the estimated commitment.
    """
    correct_mask = joined_trials["isCorrect"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    sign = np.where(correct_mask, 1.0, -1.0)
    out: dict[str, np.ndarray] = {}

    for model_name in LATENT_MODELS:
        traj = trial_urgency_trajectories(joined_trials, ssm_fits, model=model_name)
        times_s = traj["times_s"]
        commit_idx = traj["commit_index"]
        keep = (commit_idx[:, None] >= 0) & (
            np.arange(times_s.size)[None, :] <= commit_idx[:, None] + extra_samples
        )
        if model_name == URGENCY_MODEL:
            cutoff_idx, keep_urgency = commit_idx, keep
        ev = traj["filtered_evidence"]
        dv = traj["decision_variable"]

        for suffix, arr in (
            ("filtered_evidence_correct", ev),
            ("filtered_evidence_chosen", sign[:, None] * ev),
            ("urgency", traj["urgency"]),
            ("decision_variable_correct", dv),
            ("decision_variable_chosen", sign[:, None] * dv),
        ):
            out[f"{model_name}_{suffix}"] = np.where(keep, arr, np.nan).astype(np.float32)
        out[f"{model_name}_commit_index"] = commit_idx

    out["times_s"] = times_s
    sp_raw = np.full((len(joined_trials), times_s.size), np.nan, dtype=np.float64)
    directions_col = joined_trials["token_directions"].astype(str).to_numpy()
    correct_target_col = pd.to_numeric(joined_trials["nCorrectChoice"], errors="coerce").to_numpy()
    sp_cache: dict[tuple[str, int], np.ndarray] = {}
    for idx in np.flatnonzero(cutoff_idx >= 0):
        key = (directions_col[idx], int(correct_target_col[idx]))
        if key not in sp_cache:
            sp_cache[key] = running_success_probability(key[0], key[1], times_s)
        sp_raw[idx] = sp_cache[key]

    out["success_probability_correct"] = np.where(keep_urgency, sp_raw, np.nan).astype(np.float32)
    out["success_probability_chosen"] = np.where(
        keep_urgency, np.where(correct_mask[:, None], sp_raw, 1.0 - sp_raw), np.nan
    ).astype(np.float32)
    return out


def join_stage1_token_times(
    trials: pd.DataFrame,
    behavior_by_run: Mapping[tuple[str, int], pd.DataFrame],
) -> pd.DataFrame:
    """Join ``tTime`` and ``tEnterTarget`` from Stage 1 run tables by ``(condition, run, nTrialIndex)``.

    Returns a copy of ``trials`` with ``tTime`` (token timestamp sequence or ``None``) and
    ``tEnterTarget`` (float ms or ``NaN``) aligned to ``trials`` row order. Unmatched trials
    receive ``tTime = None`` and ``tEnterTarget = NaN``.
    """
    lookup: dict[tuple[str, int, int], tuple[object, float]] = {}
    for (condition, run), table in behavior_by_run.items():
        cond_key = str(condition)
        run_num = int(run)
        for row in table[["nTrialIndex", "tTime", "tEnterTarget"]].itertuples(index=False):
            lookup[cond_key, run_num, int(row.nTrialIndex)] = (row.tTime, float(row.tEnterTarget))

    n_rows = len(trials)
    token_times: list[object] = [None] * n_rows
    enter_times = np.full(n_rows, np.nan, dtype=float)
    conditions = trials["condition"].to_numpy()
    runs = pd.to_numeric(trials["run"], errors="coerce").to_numpy(dtype=float)
    trial_indices = pd.to_numeric(trials["nTrialIndex"], errors="coerce").to_numpy(dtype=float)
    for idx in range(n_rows):
        if (
            pd.isna(conditions[idx])
            or not np.isfinite(runs[idx])
            or not np.isfinite(trial_indices[idx])
        ):
            continue
        match = lookup.get((str(conditions[idx]), int(runs[idx]), int(trial_indices[idx])))
        if match is not None:
            token_times[idx] = match[0]
            enter_times[idx] = match[1]

    out = trials.copy()
    out["tTime"] = token_times
    out["tEnterTarget"] = enter_times
    return out


def spd_at_shift(
    trials: pd.DataFrame,
    behavior_by_run: Mapping[tuple[str, int], pd.DataFrame],
    *,
    shift_s: float = 0.0,
) -> np.ndarray:
    """Chosen-target success probability on logged ``tTime`` at ``decision_time + shift_s``.

    Uses ``tokens_seen_at_decision`` and ``design_spd_at_decision`` with the same inputs as
    ``behavior.features.build_trial_features`` (at ``shift_s == 0.0``, equals the trial
    table's ``spd`` column on matched task trials with a choice). Unmatched or non-choice
    trials receive ``NaN``.
    """
    joined = join_stage1_token_times(trials, behavior_by_run)
    out = np.full(len(joined), np.nan, dtype=float)
    shift_ms = 1000.0 * float(shift_s)
    choice_sides = pd.to_numeric(joined["choice_side"], errors="coerce").to_numpy(dtype=float)
    motor_ms = pd.to_numeric(joined["motor_baseline_ms"], errors="coerce").to_numpy(dtype=float)
    enter_ms = joined["tEnterTarget"].to_numpy(dtype=float)
    token_times_col = joined["tTime"].tolist()
    directions_col = joined["token_directions"].tolist()
    for idx in range(len(joined)):
        side_val = choice_sides[idx]
        if not np.isfinite(side_val) or int(side_val) not in (1, 2):
            continue
        t_time = token_times_col[idx]
        decision_ms = enter_ms[idx] - motor_ms[idx] + shift_ms
        if t_time is None or not np.isfinite(decision_ms):
            continue
        dirs = directions_col[idx]
        if not isinstance(dirs, str) or not dirs:
            continue
        n_tokens = tokens_seen_at_decision(t_time, decision_time=decision_ms)
        out[idx] = design_spd_at_decision(dirs, target=int(side_val), n_tokens_at_decision=n_tokens)
    return out


__all__ = [
    "join_stage1_token_times",
    "join_trial_table",
    "spd_at_shift",
    "trial_latent_time_courses",
]
