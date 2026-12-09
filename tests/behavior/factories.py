"""Table factories shared by the behavioral test modules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from meg_tokens.core import condition_key
from meg_tokens.io import DerivativeLayout, save_table


# A 15-jump design with an 8-to-7 majority for target 1.
TOKEN_DIRECTIONS = "121121122112212"

# Literal 15-element design success-probability profile (test fixture input).
DESIGN_PROBABILITIES = [
    0.60,
    0.55,
    0.62,
    0.70,
    0.65,
    0.72,
    0.78,
    0.72,
    0.68,
    0.75,
    0.82,
    0.78,
    0.72,
    0.80,
    1.00,
]

# Token-log timestamps in the acquisition clock, 200 ms apart after the go cue.
TOKEN_TIMES = [1200 + 200 * jump for jump in range(15)]

GO_CUE_MS = 1000


def stage1_run(
    *,
    subject: str = "H01",
    condition: str = "Fast",
    run: int = 1,
    raw_rts: list[float | None],
    choices: list[int] | None = None,
    correct_choices: list[int] | None = None,
    trial_classes: list[int] | None = None,
    outcomes: list[int] | None = None,
    first_trial_index: int = 1,
    initial_time_ms: int = 0,
    token_directions: str = TOKEN_DIRECTIONS,
    log_rows: int = 15,
    **columns,
) -> pd.DataFrame:
    """Build one valid Stage 1 behavioral run table."""
    n_trials = len(raw_rts)
    choices = [1] * n_trials if choices is None else choices
    correct_choices = [1] * n_trials if correct_choices is None else correct_choices
    trial_classes = [1] * n_trials if trial_classes is None else trial_classes
    outcomes = [0] * n_trials if outcomes is None else outcomes

    enter_target = [GO_CUE_MS + float(rt) if rt is not None else 0 for rt in raw_rts]
    class_labels = {0: "x", 1: "e", 2: "a", 3: "m"}
    table = pd.DataFrame(
        {
            "subject": [subject] * n_trials,
            "condition": [condition] * n_trials,
            "run": [run] * n_trials,
            "source_file": [f"{subject}{condition}{run}_180131.tdms"] * n_trials,
            "nTrialIndex": list(range(first_trial_index, first_trial_index + n_trials)),
            "sTrialClass": trial_classes,
            "sTrialClassRaw": [class_labels[code] for code in trial_classes],
            "trial_class_source": ["design"] * n_trials,
            "trial_class_rule": ["recorded_label"] * n_trials,
            "sp_design_correct": [list(DESIGN_PROBABILITIES)] * n_trials,
            "nInitialTime": [initial_time_ms + 5000 * index for index in range(n_trials)],
            "nChoiceMade": [
                choice if rt is not None else 0 for choice, rt in zip(choices, raw_rts)
            ],
            "nCorrectChoice": correct_choices,
            "tGO": [GO_CUE_MS] * n_trials,
            "tExitCenter": enter_target,
            "tEnterTarget": enter_target,
            "tTrialEnd": [value + 200 for value in enter_target],
            "sTokenDirs": [token_directions] * n_trials,
            "nTokenDir": [[int(character) for character in token_directions[:log_rows]]] * n_trials,
            "tTime": [list(TOKEN_TIMES[:log_rows])] * n_trials,
            "token_log_rows": [log_rows] * n_trials,
            "token_log_short": [log_rows == 14] * n_trials,
            "nOutcome": outcomes,
            "rawRT": [float(rt) if rt is not None else None for rt in raw_rts],
            "isCorrect": [
                (choice == expected) if rt is not None else None
                for choice, expected, rt in zip(choices, correct_choices, raw_rts)
            ],
        }
    )
    for column, values in columns.items():
        table[column] = values
    return table


def trial_features(**columns) -> pd.DataFrame:
    """Build a canonical trial-feature table matching ``TRIAL_FEATURE_COLUMNS``."""
    if not columns:
        raise ValueError("supply at least one column to set the trial count")
    length = len(next(iter(columns.values())))
    defaults = {
        "subject": ["H01"] * length,
        "condition": ["Fast"] * length,
        "run": [1] * length,
        "block_index": [1] * length,
        "run_trial_index": list(range(1, length + 1)),
        "started_trial_index": list(range(1, length + 1)),
        "nTrialIndex": list(range(1, length + 1)),
        "initial_time_ms": [1000 * index for index in range(length)],
        "source_file": ["H01Fast1_180131.tdms"] * length,
        "trial_class": [1] * length,
        "trial_class_name": ["easy"] * length,
        "sTrialClassRaw": ["e"] * length,
        "trial_class_source": ["design"] * length,
        "trial_class_rule": ["recorded_label"] * length,
        "nChoiceMade": [1] * length,
        "nCorrectChoice": [1] * length,
        "choice_side": [1] * length,
        "correct_side": [1] * length,
        "isCorrect": [True] * length,
        "nOutcome": [0] * length,
        "outcome_label": ["completed"] * length,
        "motor_baseline_ms": [350.0] * length,
        "rawRT": [1350.0] * length,
        "dt_ms": [1000.0] * length,
        "spd": [0.8] * length,
        "decision_token_index": [5] * length,
        "token_directions": [TOKEN_DIRECTIONS] * length,
        "sp_design_early": [0.6] * length,
        "sum_log_lr_design_early": [0.4054651081081644] * length,
        "token_lead_at_decision": [1] * length,
        "sum_log_lr_at_decision": [1.3862943611198906] * length,
        "sum_log_lr_saturated": [False] * length,
        "token_log_rows": [15] * length,
        "token_log_short": [False] * length,
        "is_started": [True] * length,
        "has_choice": [True] * length,
        "is_no_response": [False] * length,
        "dt_anticipation": [False] * length,
        "spd_available": [True] * length,
        "design_time_alignment_valid": [True] * length,
        "primary_analysis_eligible": [True] * length,
    }
    defaults.update(columns)
    table = pd.DataFrame(defaults)

    spd = pd.to_numeric(table["spd"], errors="coerce")
    if "spd_log_odds" not in columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            table["spd_log_odds"] = np.log(spd / (1.0 - spd))
    if "evidence_at_decision" not in columns:
        table["evidence_at_decision"] = spd - 0.5
    if "sum_log_lr_design_early" not in columns:
        early = pd.to_numeric(table["sp_design_early"], errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            table["sum_log_lr_design_early"] = np.log(early / (1.0 - early))
    table["trial_id"] = [
        f"sub-{row.subject}_task-tokens_run-{row.run}"
        f"_desc-{condition_key(str(row.condition))}_trial-{row.run_trial_index:03d}"
        for row in table.itertuples()
    ]
    return table


SESSION_LAYOUT = {
    "H01": {"rt": [340.0, 360.0], "fast": 900.0, "slow": 1300.0},
    "H02": {"rt": [380.0, 420.0], "fast": 1000.0, "slow": 1500.0},
    "H03": {"rt": [300.0, 340.0], "fast": 1100.0, "slow": 1400.0},
}


def stage_behavior(bids_root, layout=SESSION_LAYOUT):
    """Write a small Stage 1 dataset under ``bids_root``."""
    derivatives = DerivativeLayout(bids_root)
    for subject, timing in layout.items():
        runs = [
            stage1_run(
                subject=subject,
                condition="RT",
                run=1,
                raw_rts=timing["rt"],
                initial_time_ms=0,
            ),
            stage1_run(
                subject=subject,
                condition="Slow",
                run=1,
                raw_rts=[
                    timing["slow"],
                    timing["slow"] + 200.0,
                    timing["slow"] + 100.0,
                    timing["slow"] + 300.0,
                ],
                choices=[1, 2, 1, 2],
                correct_choices=[1, 2, 2, 2],
                trial_classes=[1, 2, 3, 1],
                initial_time_ms=100_000,
            ),
            stage1_run(
                subject=subject,
                condition="Fast",
                run=1,
                raw_rts=[
                    timing["fast"],
                    timing["fast"] + 200.0,
                    timing["fast"] + 100.0,
                    timing["fast"] + 300.0,
                ],
                choices=[1, 2, 1, 2],
                correct_choices=[1, 1, 2, 2],
                trial_classes=[1, 2, 3, 1],
                initial_time_ms=200_000,
            ),
        ]
        for table in runs:
            save_table(
                derivatives.behavior(
                    subject=subject,
                    run=str(table["run"].iloc[0]),
                    condition=str(table["condition"].iloc[0]),
                ),
                table,
                metadata={"stage": "behavior_parsing"},
            )
    return derivatives
