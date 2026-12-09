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
import pandas as pd

from meg_tokens.core.constants import (
    DEFAULT_CONDITION_SET,
    QUINTILE_COUNT,
    SIDE_LABELS,
    SIDE_NAMES,
    TASK_CONDITIONS,
    TWELVE_CONDITIONS,
)
from meg_tokens.meg.sources import LAMBDA2, METHOD

CONDITIONS = TWELVE_CONDITIONS


def _eligible_mask(trials: pd.DataFrame) -> np.ndarray:
    """Boolean mask of ``primary_analysis_eligible`` rows (all True when absent)."""
    if "primary_analysis_eligible" not in trials.columns:
        return np.ones(len(trials), dtype=bool)
    return trials["primary_analysis_eligible"].astype("boolean").fillna(False).to_numpy(dtype=bool)


def condition_masks(metadata: pd.DataFrame) -> dict[str, np.ndarray]:
    """Which epochs belong to each of the twelve conditions; ineligible or unclassified trials belong to none."""
    eligible = _eligible_mask(metadata)
    speed = metadata["condition"].astype(str).str.strip().str.lower().to_numpy()
    trial_class = metadata["trial_class_name"].to_numpy()
    side = metadata["choice_side"].map(SIDE_NAMES).to_numpy()
    return {
        name: eligible & (speed == name.split("-")[0]) & (trial_class == name.split("-")[1]) & (side == name.split("-")[2])
        for name in TWELVE_CONDITIONS
    }


def build_condition_groups(
    trials: pd.DataFrame, condition_set: str = DEFAULT_CONDITION_SET
) -> dict[str, np.ndarray]:
    """Return ordered mapping ``group_name -> sorted trial row indices``."""
    if condition_set == "12classes":
        return {name: np.flatnonzero(mask) for name, mask in condition_masks(trials).items()}

    eligible = _eligible_mask(trials)
    speed = trials["condition"].astype(str).str.strip().str.lower().to_numpy()
    side = trials["chosen_side_label"].astype(str).to_numpy()

    if condition_set in ("4groups", "fast_only", "slow_only"):
        speeds = (
            TASK_CONDITIONS
            if condition_set == "4groups"
            else (condition_set.removesuffix("_only"),)
        )
        return {
            f"{sp}-{sd}": np.flatnonzero(eligible & (speed == sp) & (side == sd))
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
            f"{sp}-{sd}-{outcome}": np.flatnonzero(eligible & (speed == sp) & (side == sd) & mask)
            for sp in TASK_CONDITIONS
            for sd in SIDE_LABELS
            for outcome, mask in outcomes
        }
    raise ValueError(f"Unknown condition_set: {condition_set!r}")


def build_error_groups(trials: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Eligible error trials sorted by evidence side at decision and by chosen side."""
    eligible = _eligible_mask(trials)
    speed = trials["condition"].astype(str).str.strip().str.lower().to_numpy()
    is_error = eligible & (~trials["isCorrect"].astype("boolean")).fillna(False).to_numpy(dtype=bool)
    chosen = trials["chosen_side_label"].astype(str).to_numpy()
    ev_side = trials["evidence_side_at_decision"].astype(str).to_numpy()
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


def build_quintile_groups(
    trials: pd.DataFrame, *, n_quantiles: int = QUINTILE_COUNT
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Split eligible Fast and Slow trials into per-condition decision-time quantiles.

    Returns ``(group_indices, mean_dt_ms)`` keyed by ``'{speed}-q{1..n_quantiles}'``.
    """
    eligible = _eligible_mask(trials)
    speed = trials["condition"].astype(str).str.strip().str.lower().to_numpy()
    dt = pd.to_numeric(trials["dt_ms"], errors="coerce").to_numpy(dtype=float)
    finite_dt = np.isfinite(dt)
    groups: dict[str, np.ndarray] = {}
    mean_dt: dict[str, float] = {}
    for sp in TASK_CONDITIONS:
        pos = np.flatnonzero(eligible & (speed == sp) & finite_dt)
        if pos.size >= 2:
            bins = pd.qcut(pd.Series(dt[pos]).rank(method="first"), n_quantiles, labels=False).to_numpy()
        elif pos.size == 1:
            bins = np.zeros(1, dtype=int)
        else:
            bins = np.empty(0, dtype=int)
        for q in range(n_quantiles):
            name = f"{sp}-q{q + 1}"
            rows = pos[bins == q]
            groups[name] = rows
            mean_dt[name] = float(np.mean(dt[rows])) if rows.size else float("nan")
    return groups, mean_dt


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
