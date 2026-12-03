"""Behaviour predicted by the fitted models, scored with the real analyses.

A fitted model is checked here on quantities it was not fitted to: the
evidence held at commitment against decision time and the psychophysical
kernel. Each subject x condition fit simulates decisions on that cell's own
trials (each real trial's token sequence, ``replicates`` times), and the
simulated trials are written back into the canonical trial-feature table with
decision time, choice and the evidence at commitment recomputed. The real
analysis functions then run on that table unchanged, so data and model are
scored by the same code.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from meg_tokens.behavior.features import _design_evidence, design_spd_at_decision
from meg_tokens.behavior.math.evidence import log_posterior_odds
from meg_tokens.behavior.math.inference import paired_subject_statistics
from meg_tokens.behavior.trials import task_trials

from .models import (
    DEFAULT_SETTINGS,
    FIT_SEED,
    MODEL_PARAMETERS,
    TOKEN_INTERVAL_S,
    FitSettings,
    _build_model,
    _lead_path,
)

SIMULATED_CONDITIONS = ("fast", "slow")


def tokens_seen(decision_time_s: float, n_tokens: int) -> int:
    """Number of tokens shown by ``decision_time_s`` on the model's clock.

    Jump k (1-based) arrives at ``k * TOKEN_INTERVAL_S`` after the go cue, the
    timing the models are solved on (:func:`.models._evidence`).
    """
    jump = int(np.floor(decision_time_s / TOKEN_INTERVAL_S + 1e-9))
    return int(min(max(jump, 0), n_tokens))


def _cell_seed(seed: int, model: str, subject: object, condition: str) -> int:
    key = f"{seed}:{model}:{subject}:{condition}:predictive".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little")


def _scorable(cell: pd.DataFrame) -> pd.DataFrame:
    """The rows a fit scores (as in ``fitting._decision_frame``)."""
    dt = pd.to_numeric(cell["dt_ms"], errors="coerce")
    correct = cell["isCorrect"].astype("boolean")
    return cell.loc[np.isfinite(dt) & (dt > 0) & correct.notna()]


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
        & fits["condition"].astype(str).str.lower().isin(SIMULATED_CONDITIONS)
        & fits["converged"].astype(bool)
    ]
    trials = task_trials(features)
    frames = []
    for _, fit in selected_fits.iterrows():
        subject, condition = fit["subject"], str(fit["condition"]).lower()
        cell = trials.loc[
            (trials["subject"].astype(str) == str(subject))
            & (trials["condition"].astype(str).str.lower() == condition)
        ]
        cell = _scorable(cell)
        if cell.empty:
            continue
        values = {name: float(fit[name]) for name in parameters}
        solver = _build_model(model, values, settings=settings)
        paths = pd.Series(
            [
                _lead_path(directions, int(target))
                for directions, target in zip(cell["token_directions"], cell["nCorrectChoice"])
            ],
            index=cell.index,
        )
        rng = np.random.default_rng(_cell_seed(seed, model, subject, condition))
        rows = []
        for path_number, (path, members) in enumerate(paths.groupby(paths, sort=True)):
            n_draws = len(members) * replicates
            sample = solver.solve(conditions={"lead_path": path}).sample(
                n_draws, seed=int(rng.integers(2**31))
            )
            draws: list[tuple[float, bool] | None] = [(float(t), True) for t in sample.choice_upper] + [
                (float(t), False) for t in sample.choice_lower
            ]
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
                _design_evidence(directions, target=int(target), n_tokens_at_decision=k)
                for directions, target, k in zip(
                    simulated["token_directions"], correct_side, seen
                )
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
    model: str = "urgency",
    times_s: np.ndarray | None = None,
) -> pd.DataFrame:
    """Urgency signal ``(t + urgency_onset_s) / urgency_scale`` of each fit.

    Parameters
    ----------
    fits
        Production fit table; the converged Fast and Slow fits of ``model``.
    model
        A multiplicative-urgency model (``urgency`` or ``urgency_logodds``).
    times_s
        Time since the go cue; default 0 to 3 s in 50-ms steps.

    Returns
    -------
    pandas.DataFrame
        One row per subject, condition and time with ``urgency``.
    """
    if model not in ("urgency", "urgency_logodds"):
        raise ValueError("urgency_time_course needs a multiplicative-urgency model")
    times = np.round(np.arange(0.0, 3.0001, 0.05), 3) if times_s is None else np.asarray(times_s)
    selected = fits.loc[
        (fits["model"].astype(str) == model)
        & fits["condition"].astype(str).str.lower().isin(SIMULATED_CONDITIONS)
        & fits["converged"].astype(bool)
    ]
    rows = []
    for _, fit in selected.iterrows():
        scale, onset = float(fit["urgency_scale"]), float(fit["urgency_onset_s"])
        for time in times:
            rows.append({
                "subject": fit["subject"],
                "condition": str(fit["condition"]).lower(),
                "model": model,
                "time_s": float(time),
                # The solver floors t + t0 at one token step
                # (models.urgency_bound), so the urgency it used is this.
                "urgency": max(float(time) + onset, TOKEN_INTERVAL_S) / scale,
            })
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
        wide = model_rows.pivot_table(index=["subject", "time_s"], columns="condition", values="urgency")
        for time in times_s:
            at = wide.xs(round(float(time), 3), level="time_s")[["fast", "slow"]].dropna()
            rows.append({
                "analysis": "urgency_condition_time_contrast",
                "model": model,
                "time_s": float(time),
                "test": "paired_fast_minus_slow",
                **paired_subject_statistics(at["fast"], at["slow"]),
            })
    return pd.DataFrame(rows)
