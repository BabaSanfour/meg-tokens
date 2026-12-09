"""Strict schemas and deserialization rules for behavioral tables."""

from __future__ import annotations

from ast import literal_eval
from typing import Final

import numpy as np
import pandas as pd


TRIAL_COLUMNS = [
    "nTrialIndex", "sTrialClass", "sTrialClassRaw", "trial_class_source",
    "trial_class_rule", "sp_design_correct", "nInitialTime", "nChoiceMade",
    "nCorrectChoice", "tGO", "tExitCenter", "tEnterTarget", "tTrialEnd",
    "sTokenDirs", "nTokenDir", "tTime", "token_log_rows", "token_log_short",
    "nOutcome",
]

CLASSIFICATION_COLUMNS: Final[tuple[str, ...]] = (
    "sTrialClass",
    "trial_class_source",
    "trial_class_rule",
)

RAW_TRIAL_COLUMNS = [
    column for column in TRIAL_COLUMNS if column not in CLASSIFICATION_COLUMNS
]

OUTCOME_NEVER_STARTED: Final[int] = 7003

SEQUENCE_COLUMNS: Final[dict[str, type]] = {
    "sp_design_correct": float,
    "nTokenDir": int,
    "tTime": float,
}

TRIAL_FEATURE_COLUMNS = [
    "trial_id", "subject", "condition", "run", "block_index",
    "run_trial_index", "started_trial_index", "nTrialIndex",
    "initial_time_ms", "source_file", "trial_class", "trial_class_name",
    "sTrialClassRaw", "trial_class_source", "trial_class_rule",
    "nChoiceMade", "nCorrectChoice", "choice_side", "correct_side",
    "isCorrect", "nOutcome", "outcome_label", "motor_baseline_ms",
    "rawRT", "dt_ms", "spd", "spd_log_odds", "evidence_at_decision",
    "decision_token_index", "token_directions", "sp_design_early",
    "sum_log_lr_design_early", "token_lead_at_decision",
    "sum_log_lr_at_decision", "sum_log_lr_saturated", "token_log_rows",
    "token_log_short", "is_started", "has_choice", "is_no_response",
    "dt_anticipation", "spd_available", "design_time_alignment_valid",
    "primary_analysis_eligible",
]


def parse_token_directions(value: object) -> list[int]:
    """Parse a non-empty compact direction string of ``1`` and ``2`` characters."""
    if not isinstance(value, str) or not value:
        raise ValueError("Token directions must be a non-empty string")
    if any(character not in {"1", "2"} for character in value):
        raise ValueError("Token directions must contain only 1 and 2")
    return [int(character) for character in value]


def token_direction_converter(value: object) -> str:
    """Validate a serialized token-direction cell while keeping it as text."""
    parse_token_directions(value)
    return str(value)


def validate_boolean_values(
    values: pd.Series,
    *,
    field: str,
    optional: bool = False,
) -> None:
    """Validate a series of canonical booleans without accepting numeric stand-ins."""
    for value in values:
        if value is pd.NA or value is None or (
            isinstance(value, float) and pd.isna(value)
        ):
            if optional:
                continue
            raise ValueError(f"{field} must be boolean")
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{field} must be boolean")


def _parse_sequence_cell(
    value: object,
    *,
    field: str,
    item_type: type,
    optional: bool = False,
) -> list | None:
    """Deserialize one TSV list/tuple cell into a typed Python list."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        if optional:
            return None
        raise ValueError(f"{field} must contain a sequence")
    if isinstance(value, str):
        if not value.strip() and optional:
            return None
        try:
            parsed = literal_eval(value)
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"{field} must contain a sequence") from error
    else:
        parsed = value
    if not isinstance(parsed, (list, tuple)):
        raise ValueError(f"{field} must contain a sequence")
    try:
        return [item_type(item) for item in parsed]
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{field} must contain only {item_type.__name__} values"
        ) from error


def _parse_boolean_cell(
    value: object,
    *,
    field: str,
    optional: bool = False,
) -> object:
    """Deserialize one TSV boolean cell without accepting numeric stand-ins."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        if optional:
            return pd.NA
        raise ValueError(f"{field} must be boolean")
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if not normalized and optional:
            return pd.NA
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    raise ValueError(f"{field} must be boolean")


def behavior_table_converters() -> dict[str, object]:
    """Return strict pandas converters for serialized Stage 1 columns."""
    converters = {
        field: (
            lambda value, field=field, item_type=item_type: _parse_sequence_cell(
                value,
                field=field,
                item_type=item_type,
                optional=field == "sp_design_correct",
            )
        )
        for field, item_type in SEQUENCE_COLUMNS.items()
    }
    converters["token_log_short"] = lambda value: _parse_boolean_cell(
        value,
        field="token_log_short",
    )
    converters["isCorrect"] = lambda value: _parse_boolean_cell(
        value,
        field="isCorrect",
        optional=True,
    )
    converters["sTokenDirs"] = token_direction_converter
    return converters


def validate_behavior_table(table: pd.DataFrame, *, require_classification: bool = True) -> None:
    """Validate one Stage 1 or raw behavioral run table (extra columns ignored)."""
    required = TRIAL_COLUMNS if require_classification else RAW_TRIAL_COLUMNS
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(f"Behavior table is missing required columns: {missing}")

    for field in SEQUENCE_COLUMNS:
        for row_index, value in table[field].items():
            if field == "sp_design_correct" and (
                value is None or (isinstance(value, float) and pd.isna(value))
            ):
                continue
            if not isinstance(value, (list, tuple)):
                raise ValueError(
                    f"{field} must contain a sequence at row {row_index}"
                )

    validate_boolean_values(table["token_log_short"], field="token_log_short")
    if "isCorrect" in table.columns:
        validate_boolean_values(
            table["isCorrect"],
            field="isCorrect",
            optional=True,
        )

    for row_index, value in table["sTokenDirs"].items():
        try:
            parse_token_directions(value)
        except ValueError as error:
            raise ValueError(
                f"Invalid sTokenDirs at row {row_index}: {error}"
            ) from error

    runtime_columns = ["nTokenDir", "tTime", "token_log_rows", "token_log_short"]
    for row in table[runtime_columns].itertuples(index=True):
        n_rows = int(row.token_log_rows)
        lengths = {
            "nTokenDir": len(row.nTokenDir),
            "tTime": len(row.tTime),
            "token_log_rows": n_rows,
        }
        if len(set(lengths.values())) != 1:
            raise ValueError(
                "Runtime token fields must have equal lengths at row "
                f"{row.Index}: {lengths}"
            )
        if bool(row.token_log_short) != (n_rows == 14):
            raise ValueError(
                "token_log_short must be true exactly for 14-row logs "
                f"at row {row.Index}"
            )

    if not table.empty:
        actual_index = table["nTrialIndex"].astype(int).tolist()
        if actual_index[0] < 1:
            raise ValueError("nTrialIndex must start at 1 or above")
        expected_index = list(range(actual_index[0], actual_index[0] + len(table)))
        if actual_index != expected_index:
            raise ValueError(
                "nTrialIndex must be a gap-free consecutive sequence "
                f"(got {actual_index})"
            )

    never_started = table["nOutcome"] == OUTCOME_NEVER_STARTED
    invalid_never_started = never_started & (
        (table["tGO"] != 0) | (table["nChoiceMade"] != 0)
    )
    if invalid_never_started.any():
        rows = table.loc[invalid_never_started, "nTrialIndex"].tolist()
        raise ValueError(
            "OUTCOME_NEVER_STARTED trials must have tGO == 0 and "
            f"nChoiceMade == 0 (trials: {rows})"
        )

    chosen = table["nChoiceMade"] > 0
    invalid_order = chosen & (
        (table["tGO"] > table["tExitCenter"])
        | (table["tExitCenter"] > table["tEnterTarget"])
        | (table["tEnterTarget"] > table["tTrialEnd"])
    )
    if invalid_order.any():
        rows = table.loc[invalid_order, "nTrialIndex"].tolist()
        raise ValueError(f"Invalid event ordering for trials: {rows}")


def validate_trial_features(table: pd.DataFrame) -> None:
    """Validate required columns, booleans, token directions, and MEG join keys."""
    missing = [
        column for column in TRIAL_FEATURE_COLUMNS if column not in table.columns
    ]
    if missing:
        raise ValueError(
            f"Trial-feature table is missing required columns: {missing}"
        )
    validate_boolean_values(
        table["isCorrect"],
        field="isCorrect",
        optional=True,
    )
    for field in (
        "sum_log_lr_saturated",
        "token_log_short",
        "is_started",
        "has_choice",
        "is_no_response",
        "dt_anticipation",
        "spd_available",
        "design_time_alignment_valid",
        "primary_analysis_eligible",
    ):
        validate_boolean_values(
            table[field],
            field=field,
            optional=field == "sum_log_lr_saturated",
        )
    for row_index, value in table["token_directions"].items():
        try:
            parse_token_directions(value)
        except ValueError as error:
            raise ValueError(
                f"Invalid token_directions at row {row_index}: {error}"
            ) from error
    join_key = ["subject", "condition", "run", "run_trial_index"]
    duplicated = table.duplicated(join_key, keep=False)
    if duplicated.any():
        rows = table.loc[duplicated, join_key].to_dict("records")
        raise ValueError(f"Trial-feature join keys must be unique: {rows}")
