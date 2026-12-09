"""Construct the canonical trial-level behavioral feature table (times in ms)."""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from meg_tokens.behavior.math.evidence import (
    evidence_after_tokens,
    log_posterior_odds,
    token_lead_profile,
)
from meg_tokens.behavior.math.probability import (
    success_probability_profile,
    tokens_seen_at_decision,
)
from meg_tokens.behavior.schema import (
    OUTCOME_NEVER_STARTED,
    parse_token_directions,
    validate_trial_features,
)
from meg_tokens.behavior.trials import OUTCOME_LABELS
from meg_tokens.core.constants import CLASS_NAMES, DEFAULT_TASK, SIDE_NAMES, TASK_CONDITIONS
from meg_tokens.core.entities import condition_key

_FEATURE_INPUT_COLUMNS: Final[tuple[str, ...]] = (
    "nOutcome",
    "nChoiceMade",
    "tTime",
    "tEnterTarget",
    "token_log_rows",
    "sTrialClass",
    "nCorrectChoice",
    "sTokenDirs",
    "nTrialIndex",
    "nInitialTime",
    "source_file",
    "sTrialClassRaw",
    "trial_class_source",
    "trial_class_rule",
    "isCorrect",
    "token_log_short",
)


def calculate_motor_baseline(rt_dfs: list[pd.DataFrame]) -> float:
    """Mean of each RT run's mean finite ``rawRT``, in milliseconds."""
    run_means = []
    for table in rt_dfs:
        if table.empty:
            continue
        values = pd.to_numeric(table["rawRT"]).dropna()
        if not values.empty:
            run_means.append(float(values.mean()))
    if not run_means:
        raise ValueError("No valid RT trials are available for the motor baseline")
    return float(np.mean(run_means))


def calculate_motor_baseline_by_side(rt_dfs: list[pd.DataFrame]) -> dict[int, float]:
    """Per-hand motor baseline (1 = right, 2 = left), averaged across RT runs."""
    per_side: dict[int, list[float]] = {}
    for table in rt_dfs:
        if table.empty:
            continue
        sides = pd.to_numeric(table["nChoiceMade"], errors="coerce")
        values = pd.to_numeric(table["rawRT"], errors="coerce")
        for side in (1, 2):
            usable = values.loc[(sides == side) & values.notna()]
            if not usable.empty:
                per_side.setdefault(side, []).append(float(usable.mean()))
    if not per_side:
        raise ValueError("No valid RT trials are available for the motor baseline")
    return {side: float(np.mean(means)) for side, means in per_side.items()}


def decision_token_count(trial: pd.Series, motor_baseline: float) -> int:
    """Count token jumps at or before ``tEnterTarget - motor_baseline``."""
    return tokens_seen_at_decision(
        trial["tTime"],
        decision_time=float(trial["tEnterTarget"]) - float(motor_baseline),
    )


def design_spd_at_decision(
    token_directions: object,
    *,
    target: int,
    n_tokens_at_decision: int,
) -> float:
    """15-token success probability of ``target`` after ``n_tokens_at_decision`` jumps."""
    if target not in (1, 2):
        return float("nan")
    profile = success_probability_profile(
        parse_token_directions(token_directions),
        target=target,
    )
    return evidence_after_tokens(profile, n_tokens_at_decision, prior=0.5)


def design_evidence(
    token_directions: object,
    *,
    target: int,
    n_tokens_at_decision: int,
) -> dict[str, object]:
    """Derive early (jump 3) and decision-time evidence for ``target``."""
    blank = {
        "sp_design_early": float("nan"),
        "sum_log_lr_design_early": float("nan"),
        "token_lead_at_decision": pd.NA,
        "sum_log_lr_at_decision": float("nan"),
        "sum_log_lr_saturated": pd.NA,
    }
    if target not in (1, 2):
        return blank
    directions = parse_token_directions(token_directions)
    if len(directions) < 3:
        return blank
    profile = success_probability_profile(directions, target=target)
    lead = token_lead_profile(directions, target=target)
    early_odds, _ = log_posterior_odds(profile[2])
    probability = evidence_after_tokens(
        profile,
        n_tokens_at_decision,
        prior=0.5,
    )
    odds, saturated = log_posterior_odds(probability)
    return {
        "sp_design_early": float(profile[2]),
        "sum_log_lr_design_early": early_odds,
        "token_lead_at_decision": int(
            evidence_after_tokens(lead, n_tokens_at_decision, prior=0.0)
        ),
        "sum_log_lr_at_decision": odds,
        "sum_log_lr_saturated": bool(saturated),
    }


def build_trial_features(
    by_subject: dict[str, list[pd.DataFrame]],
    motor_baselines: dict[str, float],
    motor_baselines_by_side: dict[str, dict[int, float]] | None = None,
) -> pd.DataFrame:
    """Build and validate one canonical feature row for every staged trial.

    Uses per-hand motor baselines when supplied (falling back to the pooled
    baseline for any missing hand) and retains every row with eligibility flags.
    """
    rows = []
    for subject, tables in sorted(by_subject.items()):
        pooled_baseline = motor_baselines[subject]
        side_baselines = (motor_baselines_by_side or {}).get(subject, {})
        for table in tables:
            condition = str(table["condition"].iloc[0])
            run = int(table["run"].iloc[0])
            is_task = condition in TASK_CONDITIONS
            cond_key = condition_key(condition)
            raw_rts = pd.to_numeric(table["rawRT"], errors="coerce")
            started_index = 0
            trial_rows = table[list(_FEATURE_INPUT_COLUMNS)].itertuples(index=False)
            for run_trial_index, (trial, raw_rt) in enumerate(
                zip(trial_rows, raw_rts),
                start=1,
            ):
                outcome = int(trial.nOutcome)
                is_started = outcome != OUTCOME_NEVER_STARTED
                if is_started:
                    started_index += 1
                has_choice = bool(pd.notna(raw_rt))
                raw_rt_value = raw_rt if has_choice else float("nan")
                choice_side = int(trial.nChoiceMade)
                motor_baseline = side_baselines.get(choice_side, pooled_baseline)
                dt = (
                    float(raw_rt_value) - motor_baseline
                    if is_task and has_choice
                    else float("nan")
                )

                decision_token_index = pd.NA
                if is_task and has_choice:
                    decision_token_index = tokens_seen_at_decision(
                        trial.tTime,
                        decision_time=float(trial.tEnterTarget) - float(motor_baseline),
                    )
                log_rows = int(trial.token_log_rows)
                trial_class = int(trial.sTrialClass)
                correct_side = int(trial.nCorrectChoice)
                tokens_seen = (
                    int(decision_token_index)
                    if pd.notna(decision_token_index)
                    else 0
                )
                spd = (
                    design_spd_at_decision(
                        trial.sTokenDirs,
                        target=choice_side,
                        n_tokens_at_decision=tokens_seen,
                    )
                    if is_task and has_choice
                    else float("nan")
                )
                rows.append({
                    "trial_id": (
                        f"sub-{subject}_task-{DEFAULT_TASK}_run-{run}_desc-"
                        f"{cond_key}_trial-{run_trial_index:03d}"
                    ),
                    "subject": subject,
                    "condition": condition,
                    "run": run,
                    "block_index": run,
                    "run_trial_index": run_trial_index,
                    "started_trial_index": (
                        started_index if is_started else pd.NA
                    ),
                    "nTrialIndex": int(trial.nTrialIndex),
                    "initial_time_ms": int(trial.nInitialTime),
                    "source_file": trial.source_file,
                    "trial_class": trial_class,
                    "trial_class_name": CLASS_NAMES.get(
                        trial_class,
                        "unclassified",
                    ),
                    "sTrialClassRaw": trial.sTrialClassRaw,
                    "trial_class_source": trial.trial_class_source,
                    "trial_class_rule": trial.trial_class_rule,
                    "nChoiceMade": choice_side,
                    "nCorrectChoice": correct_side,
                    "choice_side": choice_side if has_choice else pd.NA,
                    "correct_side": (
                        correct_side if correct_side in (1, 2) else pd.NA
                    ),
                    "isCorrect": trial.isCorrect,
                    "nOutcome": outcome,
                    "outcome_label": OUTCOME_LABELS.get(outcome, "completed"),
                    "motor_baseline_ms": motor_baseline,
                    "rawRT": raw_rt_value,
                    "dt_ms": dt,
                    "spd": spd,
                    "spd_log_odds": (
                        log_posterior_odds(spd)[0]
                        if pd.notna(spd)
                        else float("nan")
                    ),
                    "evidence_at_decision": (
                        spd - 0.5 if pd.notna(spd) else float("nan")
                    ),
                    "decision_token_index": decision_token_index,
                    "token_directions": trial.sTokenDirs,
                    **design_evidence(
                        trial.sTokenDirs,
                        target=correct_side,
                        n_tokens_at_decision=tokens_seen if has_choice else 0,
                    ),
                    "token_log_rows": log_rows,
                    "token_log_short": trial.token_log_short,
                    "is_started": is_started,
                    "has_choice": has_choice,
                    "is_no_response": is_started and not has_choice,
                    "dt_anticipation": bool(pd.notna(dt) and dt < 0),
                    "spd_available": bool(pd.notna(spd)),
                    "design_time_alignment_valid": bool(
                        is_task and has_choice and log_rows in (14, 15)
                    ),
                    "primary_analysis_eligible": bool(
                        is_task and is_started and has_choice
                    ),
                })
    features = pd.DataFrame(rows)
    validate_trial_features(features)
    return features


def side_label(codes: pd.Series) -> pd.Series:
    """Map numeric side codes (1 = right, 2 = left) to side labels, or ``''``."""
    return pd.to_numeric(codes, errors="coerce").map(SIDE_NAMES).fillna("")


def chosen_frame_token_lead(
    token_lead: pd.Series,
    is_correct: pd.Series,
) -> pd.Series:
    """Token lead at decision referenced to the chosen target (positive favours chosen)."""
    lead = pd.to_numeric(token_lead, errors="coerce").to_numpy(dtype=float)
    correct = is_correct.astype("boolean")
    sign = np.where(correct.fillna(False).to_numpy(dtype=bool), 1.0, -1.0)
    values = np.where(
        correct.notna().to_numpy(dtype=bool) & np.isfinite(lead),
        sign * lead,
        np.nan,
    )
    return pd.Series(values, index=token_lead.index, dtype=float)


def evidence_side_at_decision(
    token_lead: pd.Series,
    correct_side: pd.Series,
) -> pd.Series:
    """Target side favoured by token lead at decision: 'right', 'left', 'tie', or ''."""
    lead = pd.to_numeric(token_lead, errors="coerce")
    side = pd.to_numeric(correct_side, errors="coerce")
    valid = side.isin(SIDE_NAMES) & lead.notna()
    return pd.Series(
        np.select(
            [valid & (lead > 0), valid & (lead < 0), valid],
            [side_label(side), side_label(3 - side), "tie"],
            default="",
        ),
        index=token_lead.index,
        dtype="object",
    )


def error_lead_favoured_unchosen(
    is_correct: pd.Series,
    lead_chosen: pd.Series,
) -> pd.Series:
    """Flag error trials where the chosen-frame token lead favoured the unchosen target."""
    is_error = (~is_correct.astype("boolean")).fillna(False).to_numpy(dtype=bool)
    lead = pd.to_numeric(lead_chosen, errors="coerce").to_numpy(dtype=float)
    return pd.Series(is_error & (lead < 0), index=lead_chosen.index, dtype=bool)


def error_lead_counts(
    is_correct: pd.Series,
    lead_chosen: pd.Series,
) -> dict[str, int]:
    """Count error trials by chosen-frame token lead sign (unchosen, tied, or chosen)."""
    is_error = (~is_correct.astype("boolean")).fillna(False).to_numpy(dtype=bool)
    lead = pd.to_numeric(lead_chosen, errors="coerce").to_numpy(dtype=float)
    return {
        "n_errors_lead_unchosen": int((is_error & (lead < 0)).sum()),
        "n_errors_lead_tied": int((is_error & (lead == 0)).sum()),
        "n_errors_lead_chosen": int((is_error & (lead > 0)).sum()),
    }
