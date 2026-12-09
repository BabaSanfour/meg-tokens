"""Assign trial difficulty classes from recorded labels and designed profiles."""

from __future__ import annotations

from typing import Final

import pandas as pd

from meg_tokens.behavior.math.probability import classify_design_profile
from meg_tokens.behavior.schema import CLASSIFICATION_COLUMNS

RECORDED_CLASSES: Final[dict[str, int]] = {"e": 1, "a": 2, "m": 3}
TRIAL_CLASS_LETTERS: Final[frozenset[str]] = frozenset({*RECORDED_CLASSES, "x", "r"})


def parse_trial_class_label(trial_class_raw: object) -> str | int:
    """Parse a raw TDMS trial-class label into a canonical letter or integer."""
    normalized = str(trial_class_raw).lower()
    if normalized in TRIAL_CLASS_LETTERS:
        return normalized
    try:
        return int(trial_class_raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"Unrecognized sTrialClassRaw value {trial_class_raw!r}: expected "
            "'x', 'e', 'a', 'm', 'r', or an integer."
        ) from None


def classify_trial(
    trial_class_raw: object,
    sp_design_correct: object,
    *,
    infer_random_classes: bool,
) -> tuple:
    """Return ``(sTrialClass, trial_class_source, trial_class_rule)`` for one trial."""
    label = parse_trial_class_label(trial_class_raw)

    if label in RECORDED_CLASSES:
        return RECORDED_CLASSES[label], "design", "recorded_label"

    if label == "x":
        if not infer_random_classes:
            return 0, "unclassified", "inference_disabled"
        if sp_design_correct is None or (
            isinstance(sp_design_correct, float) and pd.isna(sp_design_correct)
        ):
            return 0, "unclassified", "no_correct_target"
        trial_class, rule = classify_design_profile(sp_design_correct)
        return trial_class, ("inferred" if trial_class else "unclassified"), rule

    if label == "r":
        return 0, "not_applicable", "not_applicable"

    source = "design" if label in (1, 2, 3) else "unclassified"
    return label, source, "recorded_numeric_label"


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
    has_trial_index = "nTrialIndex" in out.columns
    columns = ["sTrialClassRaw", "sp_design_correct"]
    if has_trial_index:
        columns.append("nTrialIndex")
    assigned = []
    for position, row in enumerate(out[columns].itertuples(index=False)):
        try:
            assigned.append(
                classify_trial(
                    row.sTrialClassRaw,
                    row.sp_design_correct,
                    infer_random_classes=infer_random_classes,
                )
            )
        except ValueError as error:
            trial = row.nTrialIndex if has_trial_index else position
            raise ValueError(f"Trial {trial}: {error}") from None
    for position, column in enumerate(CLASSIFICATION_COLUMNS):
        out[column] = [values[position] for values in assigned]
    return out
