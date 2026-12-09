"""Behaviour predicted by the fitted models, scored with the real analyses.

A fitted model is evaluated here on quantities it was not fitted to: the
evidence held at commitment against decision time and the psychophysical
kernel. Each subject x condition fit simulates decisions on that cell's own
trials (each real trial's token sequence, ``replicates`` times), and the
simulated trials are written back into the canonical trial-feature table with
decision time, choice and the evidence at commitment recomputed. The real
analysis functions then run on that table unchanged, so data and model are
scored by the same code.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib

import numpy as np
import pandas as pd

from meg_tokens.behavior.features import design_evidence, design_spd_at_decision
from meg_tokens.behavior.math.evidence import (
    evidence_after_tokens,
    log_posterior_odds,
)
from meg_tokens.behavior.math.inference import paired_subject_statistics
from meg_tokens.behavior.math.probability import success_probability_profile
from meg_tokens.behavior.schema import parse_token_directions
from meg_tokens.behavior.trials import scorable_mask, task_trials
from meg_tokens.core.constants import (
    CONDITION_BY_KEY,
    CONDITION_KEYS,
    LATENT_MODELS,
    TASK_CONDITIONS,
    TASK_CONDITION_KEYS,
    URGENCY_MODEL,
    WINDOW_TOL_S,
)

from .models import (
    DEFAULT_SETTINGS,
    FIT_SEED,
    MODEL_PARAMETERS,
    TOKEN_INTERVAL_S,
    FitSettings,
    build_model,
    lead_path,
    mean_decision_variable,
)


def tokens_seen(decision_time_s: float, n_tokens: int) -> int:
    """Number of tokens shown by ``decision_time_s`` on the model's clock.

    Jump k (1-based) arrives at ``k * TOKEN_INTERVAL_S`` after the go cue, the
    timing the models are solved on (:func:`.models._evidence`).
    """
    jump = int(np.floor(decision_time_s / TOKEN_INTERVAL_S + WINDOW_TOL_S))
    return int(min(max(jump, 0), n_tokens))


def simulated_trial_features(
    features: pd.DataFrame,
    fits: pd.DataFrame,
    model: str,
    *,
    replicates: int = 10,
    seed: int = FIT_SEED,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> pd.DataFrame:
    """Replace every scored trial's decision with draws from the fitted model.

    Parameters
    ----------
    features
        Canonical trial-feature table.
    fits
        Production fit table (``ssmcomparison``); the Fast and Slow fits of
        ``model`` are used, so each condition is simulated from its own fit.
    model
        One of :data:`.models.MECHANISTIC_MODELS`.
    replicates
        Simulated decisions per real trial.
    seed
        Base seed; each subject x condition cell derives its own.
    settings
        Solver settings of the simulation (those of the production fits).

    Returns
    -------
    pandas.DataFrame
        Trial-feature rows, one per simulated decision, with ``dt_ms``,
        ``isCorrect``, ``choice_side``, ``nChoiceMade``,
        ``decision_token_index`` and the evidence at commitment recomputed,
        plus ``replicate`` and ``simulated_model``. A draw that reaches no
        threshold within the horizon leaves its trial without a row, as a
        real trial without a response has none. Cells whose fit did not
        converge are left out.
    """
    if replicates < 1:
        raise ValueError("replicates must be positive")
    parameters = MODEL_PARAMETERS[model]
    selected_fits = fits.loc[
        (fits["model"].astype(str) == model)
        & fits["condition"].astype(str).isin(TASK_CONDITION_KEYS)
        & fits["converged"].astype(bool)
    ]
    trials = task_trials(features)
    if selected_fits.empty:
        return trials.iloc[0:0].assign(replicate=pd.Series(dtype=int), simulated_model="")
    frames = []
    fit_columns = ["subject", "condition", *parameters]
    for fit in selected_fits[fit_columns].itertuples(index=False):
        subject = fit.subject
        condition = str(fit.condition)
        cell = trials.loc[
            (trials["subject"].astype(str) == str(subject))
            & (trials["condition"].astype(str) == CONDITION_BY_KEY[condition])
        ]
        cell = cell.loc[scorable_mask(cell)]
        if cell.empty:
            continue
        values = {name: float(getattr(fit, name)) for name in parameters}
        solver = build_model(model, values, settings=settings)
        paths = pd.Series(
            [
                lead_path(directions, int(target))
                for directions, target in zip(cell["token_directions"], cell["nCorrectChoice"])
            ],
            index=cell.index,
        )
        seed_key = f"{seed}:{model}:{subject}:{condition}:predictive".encode("utf-8")
        cell_seed = int.from_bytes(hashlib.sha256(seed_key).digest()[:4], "little")
        rng = np.random.default_rng(cell_seed)
        rows = []
        for path_number, (path, members) in enumerate(paths.groupby(paths, sort=True)):
            n_draws = len(members) * replicates
            sample = solver.solve(conditions={"lead_path": path}).sample(
                n_draws, seed=int(rng.integers(2**31))
            )
            draws: list[tuple[float, bool] | None] = [
                (float(t), True) for t in sample.choice_upper
            ] + [(float(t), False) for t in sample.choice_lower]
            # Draws that never reached a threshold leave a gap; keeping them as
            # placeholders before the shuffle spreads the gaps over all trials
            # and replicates sharing this path, not over the last ones.
            draws += [None] * (n_draws - len(draws))
            order = rng.permutation(len(draws))
            slots = [(index, r) for index in members.index for r in range(replicates)]
            for (index, replicate), draw in zip(slots, (draws[k] for k in order)):
                if draw is not None:
                    rows.append((index, replicate, *draw))
        if not rows:
            continue
        simulated = cell.loc[[index for index, *_ in rows]].copy()
        simulated["replicate"] = [replicate for _, replicate, _, _ in rows]
        decision_s = np.array([time for _, _, time, _ in rows])
        correct = np.array([is_correct for *_, is_correct in rows])
        correct_side = simulated["nCorrectChoice"].astype(int).to_numpy()
        choice = np.where(correct, correct_side, 3 - correct_side)
        simulated["dt_ms"] = decision_s * 1000.0
        simulated["isCorrect"] = correct
        simulated["choice_side"] = choice
        simulated["nChoiceMade"] = choice
        seen = [
            tokens_seen(time, len(str(directions)))
            for time, directions in zip(decision_s, simulated["token_directions"])
        ]
        simulated["decision_token_index"] = seen
        spd = [
            design_spd_at_decision(directions, target=int(target), n_tokens_at_decision=k)
            for directions, target, k in zip(simulated["token_directions"], choice, seen)
        ]
        simulated["spd"] = spd
        simulated["spd_log_odds"] = [log_posterior_odds(value)[0] for value in spd]
        simulated["evidence_at_decision"] = np.asarray(spd, dtype=float) - 0.5
        design = pd.DataFrame(
            [
                design_evidence(directions, target=int(target), n_tokens_at_decision=k)
                for directions, target, k in zip(simulated["token_directions"], correct_side, seen)
            ],
            index=simulated.index,
        )
        for column in design.columns:
            simulated[column] = design[column].to_numpy()
        simulated["trial_id"] = [
            f"{trial_id}_sim-{replicate:02d}"
            for trial_id, replicate in zip(simulated["trial_id"], simulated["replicate"])
        ]
        simulated["simulated_model"] = model
        frames.append(simulated)
    if not frames:
        return trials.iloc[0:0].assign(replicate=pd.Series(dtype=int), simulated_model="")
    return pd.concat(frames, ignore_index=True)


def urgency_time_course(
    fits: pd.DataFrame,
    *,
    model: str = URGENCY_MODEL,
    times_s: np.ndarray | None = None,
) -> pd.DataFrame:
    """Urgency signal ``max(t + urgency_onset_s, 0.2 s) / urgency_scale`` of each fit.

    Matches the solver's one-token-interval denominator floor in
    :func:`.models.build_model`.
    """
    if model not in LATENT_MODELS:
        raise ValueError("urgency_time_course needs a multiplicative-urgency model")
    times = np.round(np.arange(0.0, 3.0001, 0.05), 3) if times_s is None else np.asarray(times_s)
    selected = fits.loc[
        (fits["model"].astype(str) == model)
        & fits["condition"].astype(str).isin(TASK_CONDITION_KEYS)
        & fits["converged"].astype(bool)
    ]
    rows = []
    if not selected.empty:
        fit_columns = ["subject", "condition", "urgency_scale", "urgency_onset_s"]
        for fit in selected[fit_columns].itertuples(index=False):
            scale = float(fit.urgency_scale)
            onset = float(fit.urgency_onset_s)
            condition = str(fit.condition)
            for time in times:
                rows.append(
                    {
                        "subject": fit.subject,
                        "condition": condition,
                        "model": model,
                        "time_s": float(time),
                        # The solver floors t + t0 at one token step
                        # (models.urgency_bound), so the urgency it used is this.
                        "urgency": max(float(time) + onset, TOKEN_INTERVAL_S) / scale,
                    }
                )
    return pd.DataFrame(rows)


def urgency_time_course_statistics(
    course: pd.DataFrame, times_s: tuple[float, ...] = (0.0, 1.0, 2.0)
) -> pd.DataFrame:
    """Paired Fast - Slow test of the urgency signal at a few times.

    Parameters
    ----------
    course
        Output of :func:`urgency_time_course` (one or both urgency models).
    times_s
        Times since the go cue at which to test; each must be on the course's
        time grid.

    Returns
    -------
    pandas.DataFrame
        One row per model and time with the paired Fast-minus-Slow statistics
        across subjects (means, difference, 95% CI, t, p, Cohen's dz).
    """
    rows = []
    for model, model_rows in course.groupby("model", sort=True):
        wide = model_rows.pivot_table(
            index=["subject", "time_s"], columns="condition", values="urgency"
        )
        for time in times_s:
            at = wide.xs(round(float(time), 3), level="time_s")[list(TASK_CONDITION_KEYS)].dropna()
            rows.append(
                {
                    "analysis": "urgency_condition_time_contrast",
                    "model": model,
                    "time_s": float(time),
                    "test": "paired_fast_minus_slow",
                    **paired_subject_statistics(at["fast"], at["slow"]),
                }
            )
    return pd.DataFrame(rows)


def running_success_probability(
    directions: str,
    target: int,
    times_s: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Running 15-token success probability of ``target`` on the model clock ``times_s``."""
    profile = success_probability_profile(parse_token_directions(directions), target=target)
    n_tokens = len(profile)
    return np.array(
        [
            evidence_after_tokens(profile, tokens_seen(float(t), n_tokens), prior=0.5)
            for t in times_s
        ],
        dtype=np.float64,
    )


def trial_urgency_trajectories(
    trials: pd.DataFrame,
    fits: pd.DataFrame,
    *,
    model: str = URGENCY_MODEL,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> dict[str, np.ndarray]:
    """Per-trial filtered evidence, urgency, product (correct-target frame), and commit index."""
    if model not in LATENT_MODELS:
        raise ValueError(f"Expected multiplicative-urgency model, got {model!r}")
    n_trials = len(trials)
    step = float(settings.solver_step_s)
    n_times = int(round(settings.t_dur_s / step)) + 1
    times_s = np.arange(n_times, dtype=np.float64) * step

    filtered_evidence = np.full((n_trials, n_times), np.nan, dtype=np.float64)
    urgency = np.full((n_trials, n_times), np.nan, dtype=np.float64)
    decision_variable = np.full((n_trials, n_times), np.nan, dtype=np.float64)
    commit_index = np.full(n_trials, -1, dtype=np.int32)

    conditions = trials["condition"].astype(str).to_numpy()
    scorable = scorable_mask(trials)
    dt_s = pd.to_numeric(trials["dt_ms"], errors="coerce").to_numpy(dtype=float) / 1000.0
    directions_col = trials["token_directions"].astype(str).to_numpy()
    correct_target_col = pd.to_numeric(trials["nCorrectChoice"], errors="coerce").to_numpy()

    for condition in TASK_CONDITIONS:
        row_indices = np.flatnonzero(conditions == condition)
        if row_indices.size == 0:
            continue
        fit_key = CONDITION_KEYS[condition]
        fit_rows = fits.loc[
            (fits["model"].astype(str) == model)
            & (fits["condition"].astype(str) == fit_key)
            & fits["converged"].astype(bool)
        ]
        if len(fit_rows) != 1:
            raise ValueError(
                f"Expected exactly 1 converged {fit_key!r} fit for model={model!r}, "
                f"found {len(fit_rows)}"
            )
        fit = fit_rows.iloc[0]
        values = {name: float(fit[name]) for name in MODEL_PARAMETERS[model]}
        solver = build_model(model, values, settings=settings)
        solver_times = np.asarray(solver.t_domain(), dtype=np.float64)
        u_course = urgency_time_course(fit_rows, model=model, times_s=solver_times)[
            "urgency"
        ].to_numpy(dtype=np.float64)
        delay = values["nondecision_s"]

        path_cache: dict[tuple[int, ...], np.ndarray] = {}
        for idx in row_indices:
            c_target = correct_target_col[idx]
            if not scorable[idx] or not np.isfinite(c_target):
                continue
            rt = dt_s[idx]
            path = lead_path(directions_col[idx], int(c_target))
            if path not in path_cache:
                path_cache[path] = mean_decision_variable(solver, path)
            e_vec = path_cache[path]
            commit_index[idx] = int(
                np.clip(
                    np.floor((rt - delay) / step + WINDOW_TOL_S),
                    0,
                    solver_times.size - 1,
                )
            )
            filtered_evidence[idx] = e_vec
            urgency[idx] = u_course
            decision_variable[idx] = e_vec * u_course

    return {
        "times_s": times_s,
        "filtered_evidence": filtered_evidence,
        "urgency": urgency,
        "decision_variable": decision_variable,
        "commit_index": commit_index,
    }
