"""Load and enrich canonical behavioral derivative tables."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from meg_tokens.behavior.schema import (
    behavior_table_converters,
    token_direction_converter,
    validate_behavior_table,
    validate_trial_features,
)
from meg_tokens.io import load_table

if TYPE_CHECKING:
    from meg_tokens.behavior.tdms import TdmsRunInfo


def add_run_metadata(
    table: pd.DataFrame,
    run_info: TdmsRunInfo,
    source_file: str,
) -> pd.DataFrame:
    """Attach run identity (``subject``, ``condition``, ``run``, ``source_file``)
    and chosen-trial ``rawRT`` / ``isCorrect`` to a copy of ``table``.
    """
    out = table.copy()
    out.insert(0, "subject", run_info.subject)
    out.insert(1, "condition", run_info.condition)
    out.insert(2, "run", int(run_info.run))
    out.insert(3, "source_file", source_file)
    chosen = out["nChoiceMade"] > 0
    out["rawRT"] = (out["tEnterTarget"] - out["tGO"]).where(chosen)
    out["isCorrect"] = (
        out["nChoiceMade"] == out["nCorrectChoice"]
    ).where(chosen)
    return out


def read_behavior_table(path: str | Path) -> pd.DataFrame:
    """Load and validate one Stage 1 behavioral run table."""
    table = load_table(path, converters=behavior_table_converters())
    validate_behavior_table(table)
    return table


def read_raw_behavior_table(path: str | Path) -> pd.DataFrame:
    """Load and validate one raw BIDS behavioral table (without classification)."""
    table = load_table(path, converters=behavior_table_converters())
    validate_behavior_table(table, require_classification=False)
    return table


def read_trial_features(path: str | Path) -> pd.DataFrame:
    """Load and validate the canonical trial-feature derivative."""
    table = load_table(
        path,
        converters={"token_directions": token_direction_converter},
    )
    validate_trial_features(table)
    return table
