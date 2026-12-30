"""Component scores of single trials from the first token to the press, and after it in Slow.

Every trial is followed from its own first token: equal fractions of the time to estimated
commitment, then equal fractions of the time to the press. Paths hold the change from the first
token, for each level of a grouping (trial type or speed block) and each choice side. The Slow
trials alone are also followed for a fixed time after the press.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from typing import Any

from coco_pipe.dim_reduction import smooth_trajectory
import numpy as np
import pandas as pd

from meg_tokens.analysis.lateralization import cluster_rows, curve_table, one_sample_table
from meg_tokens.behavior.math.inference import adjust_p
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name


def path_components(naming: pd.DataFrame) -> list[tuple[str, int]]:
    """Components named "urgency", "choice" (same band) and "movement"; empty if one is missing."""
    primary = naming.loc[naming["gate_status"].eq("primary")]
    # A component named "movement" is a "choice" candidate that passes only after commitment.
    label = primary["candidate_label"].mask(
        primary["assigned_quoted_label"].eq("movement"), "movement"
    )
    urgency = primary.loc[label.eq("urgency")]
    choice = primary.loc[label.eq("choice") & primary["band"].isin(urgency["band"])]
    axes = [urgency, choice, primary.loc[label.eq("movement")]]
    if any(rows.empty for rows in axes):
        return []
    return [(str(rows["band"].iloc[0]), int(rows["component"].iloc[0])) for rows in axes]


def path_times(first_token_s: np.ndarray, press_s: np.ndarray) -> np.ndarray:
    """Time from estimated commitment of every path sample (trials x samples)."""
    before = np.linspace(1.0, 0.0, const.PATH_SAMPLES_TO_COMMITMENT)
    to_press = np.linspace(0.0, 1.0, const.PATH_SAMPLES_TO_PRESS + 1)[1:]
    after = np.linspace(0.0, const.PATH_AFTER_PRESS_S, const.PATH_SAMPLES_AFTER_PRESS + 1)[1:]
    return np.hstack(
        [np.outer(first_token_s, before), np.outer(press_s, to_press), press_s[:, None] + after]
    )


def follow_trials(scores: np.ndarray, times: np.ndarray, sample_times: np.ndarray) -> np.ndarray:
    """``scores`` (trials x times x components) at the ``sample_times`` of each trial."""
    return np.stack(
        [
            np.stack([np.interp(at, times, column) for column in trial.T], axis=-1)
            for at, trial in zip(sample_times, scores, strict=True)
        ]
    )


def participant_paths(
    values: np.ndarray, trials: pd.DataFrame, grouping: str, levels: Sequence[str]
) -> np.ndarray:
    """Levels x sides (Right, Left) x samples x components, as the change from the first token.

    A regression over trials for each sample and component: one mean and one Right - Left per
    level, with the other grouping, log decision time (and its product with the side) and the
    first-token score as covariates.
    """
    column = const.PATH_GROUPINGS[grouping][0]
    (other, other_levels) = next(v for k, v in const.PATH_GROUPINGS.items() if k != grouping)
    side = np.where(trials["choice_side"].eq(const.SIDE_CODE_BY_LABEL["right"]), 0.5, -0.5)
    member = np.stack([trials[column].eq(level) for level in levels], axis=1).astype(float)
    log_dt = np.log(trials["dt_ms"].to_numpy())
    covariates = np.column_stack(
        [*(trials[other].eq(level) for level in other_levels[1:]), log_dt]
    ).astype(float)
    covariates -= covariates.mean(axis=0)
    design = np.column_stack([member, member * side[:, None], covariates, covariates[:, -1] * side])
    paths = []
    for component in np.moveaxis(values, -1, 0):
        start = component[:, :1] - component[:, 0].mean()
        beta = np.linalg.lstsq(np.hstack([design, start]), component, rcond=None)[0]
        mean, difference = beta[: len(levels)], beta[len(levels) : 2 * len(levels)]
        paths.append(np.stack([mean + 0.5 * difference, mean - 0.5 * difference], axis=1))
    paths = np.stack(paths, axis=-1)
    return paths - paths[:, :, :1].mean(axis=(0, 1), keepdims=True)


def group_paths(
    subject_records: Iterable[Mapping[str, Any]],
    components: Sequence[tuple[str, int]],
    display_signs: Mapping[tuple[str, int], float],
) -> dict[str, Any]:
    """Paths of every participant by grouping, and the mean time of each sample.

    Uses the trials whose first token falls ``PATH_FIRST_TOKEN_S`` before estimated commitment.
    ``after_press`` holds the Slow trials alone, with samples after the press as well. ``mean``
    holds the average over participants, and ``choice_per_urgency`` the slope of the straight line
    from the first token along the average path up to estimated commitment.
    """
    paths = {grouping: [] for grouping in (*const.PATH_GROUPINGS, "after_press")}
    event_times = []
    to_press = slice(const.PATH_SAMPLES_TO_COMMITMENT + const.PATH_SAMPLES_TO_PRESS)
    for record in subject_records:
        trials = record["trials"]
        first = const.FIRST_TOKEN_S - trials["dt_ms"].to_numpy(dtype=float) / 1000
        earliest, latest = const.PATH_FIRST_TOKEN_S
        use = trials.eval(const.SLOPE_TRIAL_QUERY).to_numpy() & (-first >= earliest)
        use = use & (-first <= latest)
        band = index_by_name(record["bands"])
        scores = np.stack(
            [
                display_signs[name, component] * record["scores"][band[name], use, :, component - 1]
                for name, component in components
            ],
            axis=-1,
        )
        smooth = smooth_trajectory(scores, const.PATH_SMOOTH_S, time=record["times"])
        press = trials.loc[use, "motor_baseline_ms"].to_numpy(dtype=float) / 1000
        values = follow_trials(smooth, record["times"], path_times(first[use], press))
        complete = np.isfinite(values[:, to_press]).all(axis=(1, 2))
        kept = trials.loc[use].loc[complete]
        for grouping, (_, levels) in const.PATH_GROUPINGS.items():
            paths[grouping].append(
                participant_paths(values[complete][:, to_press], kept, grouping, levels)
            )
        slow = np.isfinite(values).all(axis=(1, 2))
        slow &= trials.loc[use, "condition"].eq(const.SLOW_CONDITION).to_numpy()
        paths["after_press"].append(
            participant_paths(
                values[slow], trials.loc[use].loc[slow], "speed_block", [const.SLOW_CONDITION]
            )
        )
        event_times.append([first[use][complete].mean(), press[complete].mean()])
    paths = {grouping: np.stack(stack) for grouping, stack in paths.items()}
    means = {grouping: values.mean(axis=0) for grouping, values in paths.items()}
    slopes = {}
    for grouping in const.PATH_GROUPINGS:
        before = means[grouping][:, :, : const.PATH_SAMPLES_TO_COMMITMENT].mean(axis=(0, 1))
        slopes[grouping] = (before[:, 0] @ before[:, 1]) / (before[:, 0] @ before[:, 0])
    return {
        "times": path_times(*np.mean(event_times, axis=0)[:, None])[0, to_press],
        **paths,
        "mean": means,
        "choice_per_urgency": slopes,
    }


def path_tables(
    paths: Mapping[str, Any], components: Sequence[tuple[str, int]], n_jobs: int
) -> dict[str, pd.DataFrame]:
    """Right - Left along the path: curves, clusters against zero, and differences of levels.

    Clusters are adjusted over the components and levels of a grouping; the differences between
    two levels, averaged before or after estimated commitment, over the pairs of levels. The
    grouping ``after_press`` holds the Slow trials from the press on, in seconds from the press.
    """
    times, seeds = paths["times"], np.random.SeedSequence(const.PATH_SEED)
    before = np.arange(times.size) < const.PATH_SAMPLES_TO_COMMITMENT
    windows = {"first_token_to_commitment": before, "commitment_to_press": ~before}
    curves, clusters, contrasts = [], [], []

    def add_curve(values: np.ndarray, times: np.ndarray, prefix: dict[str, Any], first: int):
        curves.append(curve_table(values, times, prefix, "mean_diff"))
        clusters.extend(cluster_rows(values[:, first:], times[first:], prefix, seeds, n_jobs))

    for grouping, (_, levels) in const.PATH_GROUPINGS.items():
        difference = paths[grouping][:, :, 0] - paths[grouping][:, :, 1]
        for position, (band, component) in enumerate(components):
            values = difference[..., position]
            key = {"grouping": grouping, "band": band, "component": component}
            for index, level in enumerate(levels):
                # Every path starts at zero, so the first sample has no variance to test.
                add_curve(values[:, index], times, {**key, "level": level}, first=1)
            for window, mask in windows.items():
                mean = values[..., mask].mean(axis=-1)
                pairs = list(combinations(range(len(levels)), 2))
                contrasts.append(
                    one_sample_table(
                        np.stack([mean[:, a] - mean[:, b] for a, b in pairs], axis=1),
                        [f"{levels[a]} - {levels[b]}" for a, b in pairs],
                        {**key, "window": window},
                        "mean_diff",
                        "contrast",
                    )
                )
    slow = paths["after_press"][:, 0, :, times.size - 1 :]
    from_press = np.linspace(0.0, const.PATH_AFTER_PRESS_S, slow.shape[2])
    for position, (band, component) in enumerate(components):
        key = {"grouping": "after_press", "band": band, "component": component}
        add_curve(
            (slow[:, 0] - slow[:, 1])[..., position],
            from_press,
            {**key, "level": const.SLOW_CONDITION},
            first=0,
        )
    return {
        "curves": pd.concat(curves, ignore_index=True),
        "clusters": adjust_p(
            pd.DataFrame(clusters), ["grouping"], ["band", "component", "level"], p_col="p_cluster"
        ),
        "contrasts": adjust_p(
            pd.concat(contrasts, ignore_index=True),
            ["grouping", "band", "component", "window"],
            q_col="p_holm",
            method="holm",
        ),
    }


__all__ = [
    "follow_trials",
    "group_paths",
    "participant_paths",
    "path_components",
    "path_tables",
    "path_times",
]
