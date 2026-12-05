"""Step 1: join MEG trial tables to locked v3 behaviour and compute model latent signals.

All sequential-sampling model logic is imported directly from the locked
``meg_tokens.behavior`` package without modifying or duplicating it.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from meg_tokens.behavior.analyses.sequential_sampling.models import (
    DEFAULT_SETTINGS,
    MODEL_PARAMETERS,
    TOKEN_INTERVAL_S,
    _build_model,
    _lead_path,
    _mean_decision_variable,
)
from meg_tokens.behavior.analyses.sequential_sampling.predictive import (
    urgency_time_course,
)
from meg_tokens.behavior.math.probability import success_probability_profile
from meg_tokens.behavior.schema import parse_token_directions
from meg_tokens.meg.evoked import CLASSES, SIDES, condition_masks

LATENT_MODELS: tuple[str, ...] = ("urgency", "urgency_logodds")


def _side_label(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.map(SIDES).fillna("")


def _as_bool(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype("boolean")
    text = values.astype("string").str.strip().str.lower()
    mapped = text.map({"true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False})
    return mapped.astype("boolean")


def _evidence_side_at_commitment(
    correct_side: pd.Series, token_lead_correct: pd.Series
) -> pd.Series:
    """Physical side favoured by the running token lead at commitment."""
    correct_num = pd.to_numeric(correct_side, errors="coerce")
    lead = pd.to_numeric(token_lead_correct, errors="coerce")
    out = []
    for c_side, val in zip(correct_num, lead, strict=True):
        if pd.isna(c_side) or pd.isna(val):
            out.append("")
        elif val > 0:
            out.append(SIDES.get(int(c_side), ""))
        elif val < 0:
            out.append(SIDES.get(3 - int(c_side), ""))
        else:
            out.append("tie")
    return pd.Series(out, index=correct_side.index, dtype="object")


def join_trial_table(
    meg_trials: pd.DataFrame,
    behavior_features: pd.DataFrame,
    ssm_predictions: Mapping[str, pd.DataFrame] | None = None,
    *,
    dt_atol_ms: float = 1e-6,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Join one subject/lock MEG trial table to locked v3 behaviour tables.

    Validates exact agreement on trial class, decision time (within ``dt_atol_ms``),
    condition, and chosen side, and appends model commitment predictions and
    error-trial evidence-side flags.
    """
    if meg_trials.empty:
        raise ValueError("MEG trial table is empty")
    if "trial_id" not in meg_trials.columns or "trial_id" not in behavior_features.columns:
        raise ValueError("Both MEG and behaviour tables require a 'trial_id' column")
    if meg_trials["trial_id"].duplicated().any():
        raise ValueError("MEG trial table contains duplicate trial_id values")
    if behavior_features["trial_id"].duplicated().any():
        raise ValueError("Behaviour trial-feature table contains duplicate trial_id values")

    beh = behavior_features.copy()
    merged = meg_trials.merge(
        beh,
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
            f"{int(unmatched.sum())} MEG trial(s) failed to join locked behaviour on trial_id: {missing}"
        )

    # Check exact agreement on condition, trial_class_name, dt_ms, choice_side.
    for col in ("condition", "trial_class_name"):
        if f"{col}_beh" in merged.columns:
            left = merged[col].astype("string").str.strip().str.lower().fillna("")
            right = merged[f"{col}_beh"].astype("string").str.strip().str.lower().fillna("")
            bad = left != right
            if bad.any():
                raise ValueError(
                    f"MEG and locked behaviour disagree on {col!r} in {int(bad.sum())} trial(s)"
                )

    if "dt_ms_beh" in merged.columns:
        dt_meg = pd.to_numeric(merged["dt_ms"], errors="coerce").to_numpy(dtype=float)
        dt_beh = pd.to_numeric(merged["dt_ms_beh"], errors="coerce").to_numpy(dtype=float)
        both_nan = np.isnan(dt_meg) & np.isnan(dt_beh)
        equal = both_nan | (np.isfinite(dt_meg) & np.isfinite(dt_beh) & (np.abs(dt_meg - dt_beh) <= dt_atol_ms))
        if not np.all(equal):
            max_diff = float(np.nanmax(np.abs(dt_meg - dt_beh)))
            raise ValueError(
                f"MEG and locked behaviour disagree on dt_ms in {int((~equal).sum())} trial(s) "
                f"(max diff {max_diff:.3e} ms)"
            )

    if "run_beh" in merged.columns:
        r_meg = merged["run"].astype("string").str.strip().str.removesuffix(".0").fillna("")
        r_beh = merged["run_beh"].astype("string").str.strip().str.removesuffix(".0").fillna("")
        bad_r = r_meg != r_beh
        if bad_r.any():
            raise ValueError(
                f"MEG and locked behaviour disagree on 'run' in {int(bad_r.sum())} trial(s)"
            )

    if "choice_side_beh" in merged.columns:
        c_meg = pd.to_numeric(merged["choice_side"], errors="coerce").to_numpy(dtype=float)
        c_beh = pd.to_numeric(merged["choice_side_beh"], errors="coerce").to_numpy(dtype=float)
        both_nan = np.isnan(c_meg) & np.isnan(c_beh)
        equal = both_nan | (c_meg == c_beh)
        if not np.all(equal):
            raise ValueError(
                f"MEG and locked behaviour disagree on choice_side in {int((~equal).sum())} trial(s)"
            )

    # Keep canonical locked behaviour values for any overlapping columns.
    out = meg_trials.copy()
    for col in beh.columns:
        if col != "trial_id" and col not in out.columns:
            out[col] = merged[col].to_numpy()
        elif col != "trial_id" and f"{col}_beh" in merged.columns:
            out[col] = merged[f"{col}_beh"].to_numpy()

    is_correct = _as_bool(out["isCorrect"])
    sign = np.where(is_correct.fillna(False).to_numpy(dtype=bool), 1.0, -1.0)
    lead_correct = pd.to_numeric(out["token_lead_at_decision"], errors="coerce")
    has_correct_flag = is_correct.notna().to_numpy(dtype=bool)

    out["chosen_side_label"] = _side_label(out["choice_side"])
    out["correct_side_label"] = _side_label(out["nCorrectChoice"])
    out["token_lead_at_commitment_correct"] = lead_correct
    out["token_lead_at_commitment_chosen"] = np.where(
        has_correct_flag & np.isfinite(lead_correct.to_numpy(dtype=float)),
        sign * lead_correct.to_numpy(dtype=float),
        np.nan,
    )
    out["evidence_side_at_commitment"] = _evidence_side_at_commitment(
        out["nCorrectChoice"], lead_correct
    )
    if "go_onset_s" in out.columns and "lock_onset_s" in out.columns:
        out["model_time_at_lock_zero_s"] = (
            pd.to_numeric(out["lock_onset_s"], errors="coerce")
            - pd.to_numeric(out["go_onset_s"], errors="coerce")
        )
    else:
        out["model_time_at_lock_zero_s"] = np.nan

    is_error = (is_correct == False).fillna(False)  # noqa: E712
    lead_vals = lead_correct.to_numpy(dtype=float)
    out["error_lead_favoured_unchosen"] = is_error.to_numpy(dtype=bool) & (lead_vals > 0)

    n_matched_ssm: dict[str, int] = {}
    if ssm_predictions:
        for model_name, pred_df in ssm_predictions.items():
            sub_pred = pred_df.loc[pred_df["model"].astype(str) == model_name].copy()
            if sub_pred["trial_id"].duplicated().any():
                raise ValueError(f"Duplicate trial_id in ssmtrialpredictions for model={model_name!r}")
            joined_pred = out[["trial_id", "dt_ms"]].merge(
                sub_pred[
                    [
                        "trial_id",
                        "dt_ms",
                        "criterion_at_decision",
                        "decision_variable_at_decision",
                        "predicted_accuracy",
                    ]
                ],
                on="trial_id",
                how="left",
                suffixes=("", "_ssm"),
                validate="one_to_one",
            )
            matched_mask = joined_pred["decision_variable_at_decision"].notna()
            if matched_mask.any():
                diff = np.abs(
                    pd.to_numeric(joined_pred.loc[matched_mask, "dt_ms"], errors="coerce")
                    - pd.to_numeric(joined_pred.loc[matched_mask, "dt_ms_ssm"], errors="coerce")
                )
                if (diff > dt_atol_ms).any():
                    raise ValueError(
                        f"dt_ms mismatch against ssmtrialpredictions for model={model_name!r} "
                        f"(max diff {float(diff.max()):.3e} ms)"
                    )
            out[f"{model_name}_criterion_at_decision"] = joined_pred["criterion_at_decision"].to_numpy(dtype=float)
            out[f"{model_name}_decision_variable_at_decision"] = joined_pred[
                "decision_variable_at_decision"
            ].to_numpy(dtype=float)
            out[f"{model_name}_predicted_accuracy"] = joined_pred["predicted_accuracy"].to_numpy(dtype=float)
            n_matched_ssm[model_name] = int(matched_mask.sum())

    # Require every scorable trial (eligible, positive dt_ms, non-null isCorrect) to match ssm predictions.
    dt_num = pd.to_numeric(out["dt_ms"], errors="coerce")
    if "primary_analysis_eligible" in out.columns:
        eligible = (_as_bool(out["primary_analysis_eligible"]) == True).fillna(False)  # noqa: E712
    else:
        eligible = pd.Series(True, index=out.index)
    scorable = eligible & np.isfinite(dt_num) & (dt_num > 0) & is_correct.notna()
    if ssm_predictions:
        for model_name in ssm_predictions:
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
        "n_errors_lead_unchosen": int((is_error.to_numpy(dtype=bool) & (lead_vals > 0)).sum()),
        "n_errors_lead_tied": int((is_error.to_numpy(dtype=bool) & (lead_vals == 0)).sum()),
        "n_errors_lead_chosen": int((is_error.to_numpy(dtype=bool) & (lead_vals < 0)).sum()),
        **{f"n_matched_ssm_{k}": v for k, v in n_matched_ssm.items()},
    }
    return out, audit


def _running_success_probability(
    directions: str, correct_target: int, times_s: np.ndarray
) -> np.ndarray:
    """Running success probability of ``correct_target`` on the model clock (0.2*k s)."""
    parsed = parse_token_directions(str(directions))
    profile = success_probability_profile(parsed, target=int(correct_target))
    jumps = np.floor(times_s / TOKEN_INTERVAL_S + 1e-9).astype(int)
    out = np.full(times_s.shape, 0.5, dtype=np.float64)
    if profile:
        prof_arr = np.asarray(profile, dtype=np.float64)
        seen = jumps >= 1
        out[seen] = prof_arr[np.minimum(jumps[seen], prof_arr.size) - 1]
    return out


def trial_latent_time_courses(
    joined_trials: pd.DataFrame,
    ssm_fits: pd.DataFrame,
    *,
    models: Sequence[str] = LATENT_MODELS,
    parity_atol: float = 1e-12,
) -> dict[str, np.ndarray]:
    """Compute per-trial latent signals over time using the locked behaviour model code.

    Uses separate converged Fast and Slow fits (never pooled ``all``). Signals
    are stored on the PyDDM solver clock (go cue = 0 s, ``dt = 0.01 s``) in both
    the correct-target frame and the chosen-side frame, masked to NaN strictly
    after each trial's commitment sample. Verifies parity at the commitment
    sample against stored ``decision_variable_at_decision`` and
    ``criterion_at_decision`` when present in ``joined_trials``.
    """
    n_trials = len(joined_trials)
    step = float(DEFAULT_SETTINGS.solver_step_s)
    n_times = int(round(DEFAULT_SETTINGS.t_dur_s / step)) + 1
    times_s = np.arange(n_times, dtype=np.float64) * step

    cond_lower = joined_trials["condition"].astype(str).str.strip().str.lower().to_numpy()
    dt_s = pd.to_numeric(joined_trials["dt_ms"], errors="coerce").to_numpy(dtype=float) / 1000.0
    is_correct = _as_bool(joined_trials["isCorrect"])
    correct_flag = is_correct.to_numpy()
    directions_col = joined_trials["token_directions"].astype(str).to_numpy()
    correct_target_col = pd.to_numeric(joined_trials["nCorrectChoice"], errors="coerce").to_numpy()

    out: dict[str, np.ndarray] = {"times_s": times_s}

    # Precompute running success probability per trial (model-independent).
    sp_correct = np.full((n_trials, n_times), np.nan, dtype=np.float32)
    sp_chosen = np.full((n_trials, n_times), np.nan, dtype=np.float32)
    sp_cache: dict[tuple[str, int], np.ndarray] = {}

    for model_name in models:
        if model_name not in ("urgency", "urgency_logodds"):
            raise ValueError(f"Expected multiplicative-urgency model, got {model_name!r}")

        ev_correct = np.full((n_trials, n_times), np.nan, dtype=np.float32)
        ev_chosen = np.full((n_trials, n_times), np.nan, dtype=np.float32)
        urg_arr = np.full((n_trials, n_times), np.nan, dtype=np.float32)
        dv_correct = np.full((n_trials, n_times), np.nan, dtype=np.float32)
        dv_chosen = np.full((n_trials, n_times), np.nan, dtype=np.float32)
        commit_idx_arr = np.full(n_trials, -1, dtype=np.int32)

        stored_dv_col = f"{model_name}_decision_variable_at_decision"
        stored_crit_col = f"{model_name}_criterion_at_decision"
        has_stored = stored_dv_col in joined_trials.columns and stored_crit_col in joined_trials.columns
        stored_dv = (
            pd.to_numeric(joined_trials[stored_dv_col], errors="coerce").to_numpy(dtype=float)
            if has_stored
            else None
        )
        stored_crit = (
            pd.to_numeric(joined_trials[stored_crit_col], errors="coerce").to_numpy(dtype=float)
            if has_stored
            else None
        )

        for speed in ("fast", "slow"):
            row_indices = np.flatnonzero(cond_lower == speed)
            if row_indices.size == 0:
                continue

            fit_rows = ssm_fits.loc[
                (ssm_fits["model"].astype(str) == model_name)
                & (ssm_fits["condition"].astype(str).str.lower() == speed)
                & (ssm_fits["converged"].astype(bool))
            ]
            if len(fit_rows) != 1:
                raise ValueError(
                    f"Expected exactly 1 converged {speed!r} fit for model={model_name!r}, "
                    f"found {len(fit_rows)}"
                )
            fit = fit_rows.iloc[0]
            values = {name: float(fit[name]) for name in MODEL_PARAMETERS[model_name]}
            solver = _build_model(model_name, values, settings=DEFAULT_SETTINGS)
            solver_times = np.asarray(solver.t_domain(), dtype=np.float64)
            if solver_times.shape != times_s.shape or not np.allclose(solver_times, times_s, atol=1e-12):
                raise ValueError("Solver time grid disagrees with DEFAULT_SETTINGS")

            urg_df = urgency_time_course(fit_rows, model=model_name, times_s=solver_times)
            u_course = urg_df["urgency"].to_numpy(dtype=np.float64)
            delay = values["nondecision_s"] + values.get("nondecision_spread_s", 0.0) / 2.0

            # Deduplicate unique token lead paths within this speed block.
            path_cache: dict[tuple[int, ...], np.ndarray] = {}
            for idx in row_indices:
                rt = dt_s[idx]
                c_flag = correct_flag[idx]
                c_target = correct_target_col[idx]
                if not np.isfinite(rt) or rt <= 0.0 or pd.isna(c_flag) or not np.isfinite(c_target):
                    continue
                target_int = int(c_target)
                lead_path = _lead_path(directions_col[idx], target_int)
                if lead_path not in path_cache:
                    path_cache[lead_path] = _mean_decision_variable(solver, lead_path)
                e_vec = path_cache[lead_path]
                commit_idx = int(
                    np.clip(np.floor((rt - delay) / step + 1e-9), 0, solver_times.size - 1)
                )
                commit_idx_arr[idx] = commit_idx

                if has_stored and np.isfinite(stored_dv[idx]):
                    dv_err = abs(float(e_vec[commit_idx]) - float(stored_dv[idx]))
                    crit_err = abs(float(1.0 / u_course[commit_idx]) - float(stored_crit[idx]))
                    if dv_err > parity_atol or crit_err > parity_atol:
                        raise ValueError(
                            f"Model parity failure for trial={joined_trials['trial_id'].iloc[idx]!r} "
                            f"model={model_name!r}: dv_err={dv_err:.3e}, crit_err={crit_err:.3e}"
                        )

                end = commit_idx + 1
                sign = 1.0 if bool(c_flag) else -1.0
                e_slice = e_vec[:end]
                u_slice = u_course[:end]
                dv_slice = e_slice * u_slice
                ev_correct[idx, :end] = e_slice
                ev_chosen[idx, :end] = sign * e_slice
                urg_arr[idx, :end] = u_slice
                dv_correct[idx, :end] = dv_slice
                dv_chosen[idx, :end] = sign * dv_slice

                if model_name == models[0]:
                    sp_key = (directions_col[idx], target_int)
                    if sp_key not in sp_cache:
                        sp_cache[sp_key] = _running_success_probability(
                            directions_col[idx], target_int, solver_times
                        )
                    sp_slice = sp_cache[sp_key][:end]
                    sp_correct[idx, :end] = sp_slice
                    sp_chosen[idx, :end] = sp_slice if bool(c_flag) else (1.0 - sp_slice)

        out[f"{model_name}_filtered_evidence_correct"] = ev_correct
        out[f"{model_name}_filtered_evidence_chosen"] = ev_chosen
        out[f"{model_name}_urgency"] = urg_arr
        out[f"{model_name}_decision_variable_correct"] = dv_correct
        out[f"{model_name}_decision_variable_chosen"] = dv_chosen
        out[f"{model_name}_commit_index"] = commit_idx_arr

    out["success_probability_correct"] = sp_correct
    out["success_probability_chosen"] = sp_chosen
    return out


def sample_latents_on_lock_times(
    values: np.ndarray,
    model_times_s: np.ndarray,
    model_time_at_lock_zero_s: np.ndarray,
    lock_times_s: np.ndarray,
) -> np.ndarray:
    """Sample ``(n_trials, n_model_times)`` latent signals onto a MEG lock time grid.

    Returns ``(n_trials, n_lock_times)`` with NaN outside ``[0, t_commit]``.
    """
    n_trials = values.shape[0]
    step = float(model_times_s[1] - model_times_s[0])
    out = np.full((n_trials, lock_times_s.size), np.nan, dtype=np.float32)
    for i in range(n_trials):
        offset = float(model_time_at_lock_zero_s[i])
        if not np.isfinite(offset):
            continue
        t_query = lock_times_s + offset
        in_range = (t_query >= -1e-9) & (t_query <= model_times_s[-1] + 1e-9)
        if not np.any(in_range):
            continue
        idx = np.clip(
            np.floor(t_query[in_range] / step + 1e-9).astype(int),
            0,
            model_times_s.size - 1,
        )
        out[i, in_range] = values[i, idx]
    return out


def build_condition_groups(
    trials: pd.DataFrame, condition_set: str = "4groups"
) -> dict[str, np.ndarray]:
    """Return ordered mapping ``group_name -> sorted trial row indices``."""
    if condition_set == "12classes":
        return {name: np.flatnonzero(mask) for name, mask in condition_masks(trials).items()}

    speed = trials["condition"].astype(str).str.strip().str.lower().to_numpy()
    side = trials["chosen_side_label"].astype(str).to_numpy()
    is_correct = _as_bool(trials["isCorrect"])
    corr_mask = (is_correct == True).fillna(False).to_numpy(dtype=bool)  # noqa: E712
    err_mask = (is_correct == False).fillna(False).to_numpy(dtype=bool)  # noqa: E712

    if condition_set == "4groups":
        return {
            f"{sp}-{sd}": np.flatnonzero((speed == sp) & (side == sd))
            for sp in ("fast", "slow")
            for sd in ("right", "left")
        }
    if condition_set == "fast_only":
        return {f"fast-{sd}": np.flatnonzero((speed == "fast") & (side == sd)) for sd in ("right", "left")}
    if condition_set == "slow_only":
        return {f"slow-{sd}": np.flatnonzero((speed == "slow") & (side == sd)) for sd in ("right", "left")}
    if condition_set == "8groups":
        return {
            f"{sp}-{sd}-{outcome}": np.flatnonzero((speed == sp) & (side == sd) & mask)
            for sp in ("fast", "slow")
            for sd in ("right", "left")
            for outcome, mask in (("correct", corr_mask), ("error", err_mask))
        }
    if condition_set == "feedback_4groups":
        return {
            f"{sp}-{outcome}": np.flatnonzero((speed == sp) & mask)
            for sp in ("fast", "slow")
            for outcome, mask in (("correct", corr_mask), ("error", err_mask))
        }
    raise ValueError(f"Unknown condition_set: {condition_set!r}")


def build_error_groups(trials: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Error trials sorted by evidence side at commitment and by chosen side."""
    speed = trials["condition"].astype(str).str.strip().str.lower().to_numpy()
    is_error = (_as_bool(trials["isCorrect"]) == False).fillna(False).to_numpy(dtype=bool)  # noqa: E712
    chosen = trials["chosen_side_label"].astype(str).to_numpy()
    ev_side = trials["evidence_side_at_commitment"].astype(str).to_numpy()

    return {
        "by_evidence_side": {
            f"{sp}-err-ev_{sd}": np.flatnonzero(is_error & (speed == sp) & (ev_side == sd))
            for sp in ("fast", "slow")
            for sd in ("right", "left")
        },
        "by_chosen_side": {
            f"{sp}-err-ch_{sd}": np.flatnonzero(is_error & (speed == sp) & (chosen == sd))
            for sp in ("fast", "slow")
            for sd in ("right", "left")
        },
    }


__all__ = [
    "CLASSES",
    "LATENT_MODELS",
    "SIDES",
    "build_condition_groups",
    "build_error_groups",
    "join_trial_table",
    "sample_latents_on_lock_times",
    "trial_latent_time_courses",
]
