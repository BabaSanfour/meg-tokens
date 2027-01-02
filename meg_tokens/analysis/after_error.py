"""Error minus correct trials, from the feedback to the go cue of the next trial.

A trial enters when the next trial of its run has a go cue. Every effect is the slope on "error"
of one participant's regression over trials, with the chosen hand, log decision time, trial type,
time in the session, run (and so speed block) and eye movements as covariates.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import product
from typing import Any

from coco_pipe.dim_reduction import window_mask
import numpy as np
import pandas as pd
from scipy.stats import zscore

from meg_tokens.analysis.lateralization import cluster_rows, one_sample_table, roi_means
from meg_tokens.analysis.state_space_regional import outcome_scores, rois_360
from meg_tokens.behavior.math.inference import (
    adjust_p,
    finite_mean,
    ols_beta,
    root_mean_square,
    within_participant_ci95,
)
from meg_tokens.core import constants as const


def trial_pairs(feedback: pd.DataFrame, go: pd.DataFrame) -> pd.DataFrame:
    """Eligible trials followed by another trial of their run.

    The columns ``feedback_row`` and ``go_row`` hold the row of the trial in ``feedback`` and the
    row of the next trial in ``go``; ``feedback_to_go_s`` is the time between the two events.
    """
    keys = ["condition", "run", "run_trial_index"]
    use = feedback.eval(const.ELIGIBLE_QUERY) & feedback["condition"].isin(const.TASK_CONDITIONS)
    use &= feedback["isCorrect"].notna() & feedback["dt_ms"].gt(0)
    following = go[keys].assign(go_row=np.arange(len(go)), next_go_s=go["go_onset_s"])
    following["run_trial_index"] -= 1
    current = feedback.assign(feedback_row=np.arange(len(feedback))).loc[use]
    pairs = current.merge(following, on=keys, validate="one_to_one")
    return pairs.assign(feedback_to_go_s=pairs["next_go_s"] - pairs["lock_onset_s"])


def pair_summary(pairs: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Numbers of trials and errors, and median time to the next go cue: participant means."""
    rows = [
        {
            "n_pairs": len(table),
            "n_errors": table["isCorrect"].eq(False).sum(),
            "feedback_to_go_s": table["feedback_to_go_s"].median(),
        }
        for table in pairs
    ]
    return pd.DataFrame(rows).mean().to_frame().T.assign(n_subjects=len(rows))


def outcome_design(
    pairs: pd.DataFrame, sentinels: Mapping[str, np.ndarray], times: np.ndarray, lock: str
) -> np.ndarray:
    """Column "error", then the covariates, of each pair, with the eye movements around ``lock``.

    ``sentinels`` holds the traces of every trial of ``lock`` at ``times``.
    """
    window = window_mask(times, const.AFTER_ERROR_EYE_WINDOWS_S[lock], tol=const.WINDOW_TOL_S)
    eye = root_mean_square([sentinels["veog"], sentinels["heog"]], window)
    runs = pairs["condition"] + pairs["run"].astype(str)
    continuous = [np.log(pairs["dt_ms"]), pairs["initial_time_ms"], eye[pairs[f"{lock}_row"]]]
    return np.column_stack(
        [
            pairs["isCorrect"].eq(False),
            pairs["choice_side"].eq(const.SIDE_CODE_BY_LABEL["right"]),
            pd.get_dummies(pairs["trial_class_name"], drop_first=True),
            pd.get_dummies(runs, drop_first=True),
            zscore(np.column_stack(continuous), nan_policy="omit"),
        ]
    ).astype(float)


def subject_outcome_scores(
    scores: np.ndarray, design: np.ndarray, conditions: pd.Series
) -> np.ndarray:
    """Scores (trials x times x components) after an error and after a correct trial.

    Returns both blocks together, Fast and Slow (first axis) x error and correct x times x
    components, at the average covariates of the trials.
    """
    blocks = [conditions.eq(level).to_numpy() for level in const.TASK_CONDITIONS]
    rows = [np.ones(len(conditions), dtype=bool), *blocks]
    return np.stack([outcome_scores(scores[use], design[use]) for use in rows])


def subject_region_effects(
    power: np.ndarray,
    design: np.ndarray,
    rows: np.ndarray,
    times: np.ndarray,
    windows: Iterable[tuple[float, float]],
) -> np.ndarray:
    """Error minus correct power (trials x parcels x times) averaged over each window."""
    masks = [window_mask(times, window, tol=const.WINDOW_TOL_S) for window in windows]
    values = np.stack([finite_mean(power[..., mask], axis=2)[rows] for mask in masks], axis=1)
    return ols_beta(values, design)


def component_tables(
    scores: Mapping[str, np.ndarray],
    times: Mapping[str, np.ndarray],
    components: Sequence[tuple[str, int]],
    n_jobs: int = 1,
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS,
) -> dict[str, pd.DataFrame]:
    """Group tables of the component scores around the feedback and the next go cue.

    ``scores`` holds, by lock, the participants' :func:`subject_outcome_scores`. ``scores`` in the
    output is the mean of each outcome in Fast and in Slow, with within-participant intervals, and
    ``differences`` error minus correct. ``clusters`` tests the differences from the event of the
    lock on; p values are adjusted over the components of a lock for both blocks together, and
    over components and blocks for Fast and Slow.
    """
    seeds = np.random.SeedSequence(const.AFTER_ERROR_SEED)
    levels = (const.BOTH_BLOCKS, *const.TASK_CONDITIONS)
    frames: dict[str, list[pd.DataFrame]] = defaultdict(list)
    clusters: list[dict[str, Any]] = []
    for lock, by_level in scores.items():
        tested = times[lock] >= const.AFTER_ERROR_TEST_START_S[lock] - const.WINDOW_TOL_S
        for (k, (band, component)), (i, level) in product(enumerate(components), enumerate(levels)):
            values = by_level[:, i, ..., k]
            head = {"lock": lock, "band": band, "component": component, "level": level}
            if level != const.BOTH_BLOCKS:
                mean, half = values.mean(axis=0), within_participant_ci95(values)
                frames["scores"] += [
                    pd.DataFrame(
                        {
                            **head,
                            "outcome": outcome,
                            "time_s": times[lock],
                            "mean_score": mean[j],
                            "ci95_low": mean[j] - half[j],
                            "ci95_high": mean[j] + half[j],
                        }
                    )
                    for j, outcome in enumerate(("error", "correct"))
                ]
            difference = values[:, 0] - values[:, 1]
            frames["differences"].append(
                one_sample_table(difference, times[lock], head, "mean_diff", "time_s")
            )
            clusters += cluster_rows(
                difference[:, tested],
                times[lock][tested],
                head | {"both_blocks": level == const.BOTH_BLOCKS},
                seeds,
                n_jobs,
                n_permutations=n_permutations,
            )
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()}
    unit = ["band", "component", "level"]
    return tables | {
        "clusters": adjust_p(
            pd.DataFrame(clusters), ["lock", "both_blocks"], unit, p_col="p_cluster"
        )
    }


def region_tables(
    effects: Mapping[str, Mapping[str, np.ndarray]], sources: Sequence[str]
) -> dict[str, pd.DataFrame]:
    """Group tables of the participants' :func:`subject_region_effects`, by lock and band.

    ``maps`` holds every parcel in the windows after the feedback, and ``regions`` the planned
    cortical regions before the next go cue, with p values adjusted over bands and regions.
    """
    rois = {name: columns for name, columns in rois_360(sources).items() if columns.size}

    def table(lock: str, units: Sequence[str], columns: Callable) -> pd.DataFrame:
        windows = enumerate(const.AFTER_ERROR_WINDOWS_S[lock])
        return pd.concat(
            [
                one_sample_table(
                    columns(values[:, i]),
                    units,
                    {"band": band, "window_start_s": start, "window_end_s": end},
                    "mean_diff_db",
                    "target",
                )
                for (i, (start, end)), (band, values) in product(windows, effects[lock].items())
            ],
            ignore_index=True,
        )

    return {
        "maps": table("feedback", sources, np.asarray),
        "regions": adjust_p(table("go", list(rois), lambda values: roi_means(values, rois))),
    }


__all__ = [
    "component_tables",
    "outcome_design",
    "pair_summary",
    "region_tables",
    "subject_outcome_scores",
    "subject_region_effects",
    "trial_pairs",
]
