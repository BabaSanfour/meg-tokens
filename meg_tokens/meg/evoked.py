"""Event-related fields per condition, in sensors and in source regions, through
MNE-Python. Specification: ``docs/meg.md`` (Decisions, Event-related fields).

    Epochs[condition].average()                              (sensors, per run)
    -> apply_inverse, sLORETA at nave = 1, three orientations
    -> cortex: normal component
       -> extract_label_time_course, mode="mean_flip"        (signed, per region)
       -> SourceMorph.apply                                  (signed, fsaverage)
    -> deep structures: x, y, z components, mean per structure
    -> runs combined, weighted by their trials

The inverse is linear, so the inverse of a run's average is the average of its
trials' estimates, and a weighted mean over runs, each through its own
operator, is the subject's average. sLORETA's noise normalisation scales with
the number of trials averaged; every average is inverted at ``nave=1``, the
kernel band power uses, so conditions with different trial counts compare.
"""

from __future__ import annotations

import mne
import numpy as np

from meg_tokens.core.constants import (
    DEFAULT_CONDITION_SET,
    SIDE_LABELS,
    SIDE_NAMES,
    TASK_CONDITIONS,
    TRIAL_CLASSES,
    TWELVE_CONDITIONS,
)
from meg_tokens.meg.sources import LAMBDA2, METHOD

CLASSES = TRIAL_CLASSES
SIDES = SIDE_NAMES
CONDITIONS = TWELVE_CONDITIONS


def condition_masks(metadata) -> dict[str, np.ndarray]:
    """Which epochs belong to each of the twelve conditions; unclassified trials belong to none."""
    speed = metadata["condition"].str.lower().to_numpy()
    trial_class = metadata["trial_class_name"].to_numpy()
    side = metadata["choice_side"].map(SIDES).to_numpy()
    return {
        name: (speed == name.split("-")[0]) & (trial_class == name.split("-")[1]) & (side == name.split("-")[2])
        for name in CONDITIONS
    }


def build_condition_groups(
    trials, condition_set: str = DEFAULT_CONDITION_SET
) -> dict[str, np.ndarray]:
    """Return ordered mapping ``group_name -> sorted trial row indices``."""
    if condition_set == "12classes":
        return {name: np.flatnonzero(mask) for name, mask in condition_masks(trials).items()}

    speed = trials["condition"].astype(str).str.strip().str.lower().to_numpy()
    side = trials["chosen_side_label"].astype(str).to_numpy()

    if condition_set in ("4groups", "fast_only", "slow_only"):
        speeds = (
            TASK_CONDITIONS
            if condition_set == "4groups"
            else (condition_set.removesuffix("_only"),)
        )
        return {
            f"{sp}-{sd}": np.flatnonzero((speed == sp) & (side == sd))
            for sp in speeds
            for sd in SIDE_LABELS
        }
    if condition_set == "8groups":
        is_correct = trials["isCorrect"].astype("boolean")
        outcomes = (
            ("correct", is_correct.fillna(False).to_numpy(dtype=bool)),
            ("error", (~is_correct).fillna(False).to_numpy(dtype=bool)),
        )
        return {
            f"{sp}-{sd}-{outcome}": np.flatnonzero((speed == sp) & (side == sd) & mask)
            for sp in TASK_CONDITIONS
            for sd in SIDE_LABELS
            for outcome, mask in outcomes
        }
    raise ValueError(f"Unknown condition_set: {condition_set!r}")


def build_error_groups(trials) -> dict[str, dict[str, np.ndarray]]:
    """Error trials sorted by evidence side at commitment and by chosen side."""
    speed = trials["condition"].astype(str).str.strip().str.lower().to_numpy()
    is_error = (~trials["isCorrect"].astype("boolean")).fillna(False).to_numpy(dtype=bool)
    chosen = trials["chosen_side_label"].astype(str).to_numpy()
    ev_side = trials["evidence_side_at_commitment"].astype(str).to_numpy()
    return {
        "by_evidence_side": {
            f"{sp}-err-ev_{sd}": np.flatnonzero(is_error & (speed == sp) & (ev_side == sd))
            for sp in TASK_CONDITIONS
            for sd in SIDE_LABELS
        },
        "by_chosen_side": {
            f"{sp}-err-ch_{sd}": np.flatnonzero(is_error & (speed == sp) & (chosen == sd))
            for sp in TASK_CONDITIONS
            for sd in SIDE_LABELS
        },
    }


def source_time_courses(
    evoked: mne.Evoked,
    inv: mne.minimum_norm.InverseOperator,
    labels: list[mne.Label],
    deep: tuple[str, list[str]],
    morph: mne.SourceMorph,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An average's signed time courses: per region, per deep structure, per fsaverage source.

    ``inv`` is prepared at ``nave=1`` (``mne.minimum_norm.prepare_inverse_operator``).
    MNE refuses a normal orientation on a mixed source space, so the estimate is
    taken with three orientations and the cortex projected onto its normals.
    A region's time course is ``mean_flip``: each source flipped by its normal's
    agreement with the region's dominant orientation before averaging, so
    opposite walls of a sulcus add rather than cancel; its sign is a convention
    of the anatomy. A deep source has no surface to be normal to, so a deep
    structure keeps the mean of each of its sources' three components (head
    x, y, z), linear and signed. Returns regions x times (a region with no
    source NaN), structures x 3 x times, and fsaverage sources x times.
    """
    src = inv["src"]
    single = evoked.copy()
    single.nave = 1
    estimate = mne.minimum_norm.apply_inverse(
        single, inv, LAMBDA2, METHOD, pick_ori="vector", prepared=True, verbose=False,
    )
    normal = estimate.surface().project("normal", src[:2])[0]
    regions = mne.extract_label_time_course(normal, labels, src[:2], mode="mean_flip", allow_empty=True, verbose=False)
    regions[[len(label.restrict(src[:2]).vertices) == 0 for label in labels]] = np.nan
    structures = mne.extract_label_time_course(
        estimate.volume(), deep, src[2:], mode="mean", mri_resolution=False, verbose=False,
    )
    return regions, structures, morph.apply(normal).data
