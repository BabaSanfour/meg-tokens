"""Event-related fields per condition, in sensors and in source regions, through
MNE-Python. Specification: ``docs/meg.md`` (Decisions, Event-related fields).

    Epochs[query].average()                                  (sensors, per run)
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
    CONDITION_KEYS,
    ELIGIBLE_QUERY,
    QUINTILE_COUNT,
    TASK_CONDITIONS,
)
from meg_tokens.meg.sources import LAMBDA2, METHOD


def build_quintile_groups(
    trials: pd.DataFrame, *, n_quantiles: int = QUINTILE_COUNT
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Split eligible Fast and Slow trials into per-condition decision-time quantiles.

    Returns ``(group_indices, mean_dt_ms)`` keyed by ``'{speed}-q{1..n_quantiles}'``.
    """
    valid = trials.query(ELIGIBLE_QUERY).dropna(subset=["dt_ms"])
    q = valid.groupby("condition")["dt_ms"].transform(
        lambda s: pd.qcut(s.rank(method="first"), n_quantiles, labels=False) + 1
    )
    by_bin = valid.assign(q=q).groupby(["condition", "q"])
    means = by_bin["dt_ms"].mean().to_dict()
    keys = [
        (cond, i, f"{CONDITION_KEYS[cond]}-q{i}")
        for cond in TASK_CONDITIONS
        for i in range(1, n_quantiles + 1)
    ]
    groups = {
        name: np.asarray(by_bin.groups.get((cond, i), ()), dtype=int) for cond, i, name in keys
    }
    mean_dt = {name: float(means.get((cond, i), np.nan)) for cond, i, name in keys}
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
        single,
        inv,
        LAMBDA2,
        METHOD,
        pick_ori="vector",
        prepared=True,
        verbose=False,
    )
    normal = estimate.surface().project("normal", src[:2])[0]
    regions = mne.extract_label_time_course(
        normal,
        labels,
        src[:2],
        mode="mean_flip",
        allow_empty=True,
        verbose=False,
    )
    regions[[len(label.restrict(src[:2]).vertices) == 0 for label in labels]] = np.nan
    structures = mne.extract_label_time_course(
        estimate.volume(),
        deep,
        src[2:],
        mode="mean",
        mri_resolution=False,
        verbose=False,
    )
    return regions, structures, morph.apply(normal).data
