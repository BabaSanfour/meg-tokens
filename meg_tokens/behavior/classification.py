"""Assign trial difficulty classes from recorded labels and designed profiles."""

from __future__ import annotations

from typing import Final

import pandas as pd

from meg_tokens.behavior.math.probability import classify_design_profile
from meg_tokens.behavior.schema import CLASSIFICATION_COLUMNS

RECORDED_CLASSES: Final[dict[str, int]] = {"e": 1, "a": 2, "m": 3}


def classify_trial(
    trial_class_raw: object,
    sp_design_correct: object,
    *,
    infer_random_classes: bool,
) -> tuple:
    """Return ``(sTrialClass, trial_class_source, trial_class_rule)`` for one trial."""
    normalized = str(trial_class_raw).lower()

    if normalized in RECORDED_CLASSES:
        return RECORDED_CLASSES[normalized], "design", "recorded_label"

    if normalized == "x":
        if not infer_random_classes:
            return 0, "unclassified", "inference_disabled"
        if sp_design_correct is None or (
            isinstance(sp_design_correct, float) and pd.isna(sp_design_correct)
        ):
            return 0, "unclassified", "no_correct_target"
        trial_class, rule = classify_design_profile(sp_design_correct)
        return trial_class, ("inferred" if trial_class else "unclassified"), rule

    if normalized == "r":
        return 0, "not_applicable", "not_applicable"

    try:
        trial_class = int(trial_class_raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"Unrecognized sTrialClassRaw value {trial_class_raw!r}: expected "
            "'x', 'e', 'a', 'm', 'r', or an integer."
        ) from None
    source = "design" if trial_class in (1, 2, 3) else "unclassified"
    return trial_class, source, "recorded_numeric_label"


def classify_trials(table: pd.DataFrame, *, infer_random_classes: bool = True) -> pd.DataFrame:
    """Attach ``CLASSIFICATION_COLUMNS`` to a raw behavioral table without modifying it."""
    missing = [c for c in ("sTrialClassRaw", "sp_design_correct") if c not in table.columns]
    if missing:
        raise ValueError(
            f"Cannot classify trials: table is missing {missing}. Expected a raw "
            "behavioral table (meg_tokens.behavior.tdms.parse_tdms_file output, or "
            "a BIDS/sub-*/beh/*_beh.tsv read with read_raw_behavior_table)."
        )

    out = table.copy()
    assigned = []
    for position, (_, row) in enumerate(out.iterrows()):
        try:
            assigned.append(
                classify_trial(
                    row["sTrialClassRaw"],
                    row["sp_design_correct"],
                    infer_random_classes=infer_random_classes,
                )
            )
        except ValueError as error:
            trial = row["nTrialIndex"] if "nTrialIndex" in out.columns else position
            raise ValueError(f"Trial {trial}: {error}") from None
    for position, column in enumerate(CLASSIFICATION_COLUMNS):
        out[column] = [values[position] for values in assigned]
    return out
