"""Shared trial selection and constants for behavioral analyses."""

from __future__ import annotations

from typing import Final, Iterator, Sequence

import numpy as np
import pandas as pd

from meg_tokens.behavior.schema import OUTCOME_NEVER_STARTED
from meg_tokens.core.constants import (
    BEHAVIOR_ANALYSIS_CONDITIONS,
    CLASS_NAMES,
    TASK_CONDITIONS,
)


CHANCE_ACCURACY: Final[float] = 0.5

# LabVIEW outcome codes, from archive/DDM_scripts/matlab_scripts (ERROR CODES).
# 7003 (never started) is handled by started_trials and never reaches analysis.
OUTCOME_LABELS: Final[dict[int, str]] = {
    7002: "subject_did_not_start",
    7003: "center_hold_error",
    7004: "target_hold_error",
    7005: "reaction_time_too_short",
    7006: "reaction_time_too_long",
    7007: "movement_time_too_short",
    7008: "movement_time_too_long",
    7011: "delay_1_error",
    7012: "delay_2_error",
    7013: "delay_3_error",
    7014: "delay_4_error",
    7021: "incorrect_choice",
}

LAPSE_OUTCOMES: Final[tuple[int, ...]] = (7006, 7011)


def require_columns(table: pd.DataFrame, columns: Sequence[str]) -> None:
    """Raise ``ValueError`` if any requested column is absent from ``table``."""
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(
            "Trial-feature table is missing required columns "
            f"{missing}. Re-run 'behavior analyze' to regenerate it."
        )


def started_trials(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of rows whose ``nOutcome`` is not ``OUTCOME_NEVER_STARTED``."""
    return table.loc[table["nOutcome"] != OUTCOME_NEVER_STARTED].copy()


def task_trials(features: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``primary_analysis_eligible`` Fast/Slow choice trials."""
    return features.loc[features["primary_analysis_eligible"].astype(bool)].copy()


def scorable_mask(frame: pd.DataFrame) -> np.ndarray:
    """Boolean mask of rows with finite positive ``dt_ms`` and defined ``isCorrect``."""
    dt = pd.to_numeric(frame["dt_ms"], errors="coerce").to_numpy(dtype=float)
    has_correct = frame["isCorrect"].astype("boolean").notna().to_numpy(dtype=bool)
    return np.isfinite(dt) & (dt > 0.0) & has_correct


def classified_trials(features: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of eligible task trials with class code 1, 2, or 3."""
    trials = task_trials(features)
    return trials.loc[trials["trial_class"].isin(CLASS_NAMES)].copy()


def lapse_trials(features: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of started Fast/Slow trials without a usable choice."""
    condition = features["condition"].astype(str).str.lower()
    return features.loc[
        condition.isin(TASK_CONDITIONS)
        & features["is_started"].astype(bool)
        & ~features["has_choice"].astype(bool)
    ].copy()


def subject_condition_groups(
    trials: pd.DataFrame,
    *,
    skip_empty: bool = False,
) -> Iterator[tuple[object, str, pd.DataFrame]]:
    """Yield ``(subject, group_name, subset)`` for ``"all"`` and each task condition."""
    condition = trials["condition"].astype(str).str.lower()
    for subject, subject_trials in trials.groupby("subject", sort=True):
        subject_condition = condition.loc[subject_trials.index]
        for name in BEHAVIOR_ANALYSIS_CONDITIONS:
            selection = (
                pd.Series(True, index=subject_trials.index)
                if name == "all"
                else subject_condition == name
            )
            selected = subject_trials.loc[selection]
            if skip_empty and selected.empty:
                continue
            yield subject, name, selected


def finite_values(series: pd.Series) -> np.ndarray:
    """Return finite numeric entries of ``series`` as a 1D float array."""
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]
