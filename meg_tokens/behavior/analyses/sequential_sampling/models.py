"""Constants, fit settings and the accumulator models.

The evidence a trial delivers (the running token lead of the correct target,
or the log odds that the correct target wins), its value at each moment, and
the PyDDM model built for each candidate in :data:`MECHANISTIC_MODELS`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import comb, log
from types import MappingProxyType
from typing import Final, Mapping

import numpy as np

from meg_tokens.behavior.schema import parse_token_directions


# Task timing: decision time is measured from the go cue (rawRT = tEnterTarget
# - tGO, minus the hand's motor baseline). The task log puts the first token
# about 214 ms after the go cue and one every 200 ms after that, so the evidence
# step at jump k lands at about 0.2 k s on this clock.
TOKEN_INTERVAL_S: Final[float] = 0.2

# Low-pass filter time constant. Cisek et al. 2009 (model 6) fitted this task
# with 200 ms; the same filter is 100 ms in Thura et al. 2012 and 250 ms in
# Carland et al. 2015. It is held at the published value for this task rather
# than fitted, so that the urgency model cannot win by nesting the integrator:
# a free time constant recovers the bounded integrator as its long-tau limit.
FILTER_TAU_S: Final[float] = 0.2
MIXTURE_COEF: Final[float] = 0.02

# The first four form a 2 x 2: evidence summed (integrator) or low-pass
# filtered over 200 ms, against a fixed or a falling threshold. The collapsing
# threshold bound / (1 + rate t) and the urgency threshold
# scale / (t + onset) are the same hyperbola (scale = bound / rate,
# onset = 1 / rate), so where their parameter ranges overlap collapsing and
# urgency differ only in the filter. At the edges they differ: collapsing can
# be flat (rate 0, the ddm threshold), urgency can fall as 1 / t (onset 0).
# urgency_free_tau lets the filter time constant vary (Trueblood et al. 2021,
# leak L = 1 / tau). additive_urgency adds urgency to the filtered evidence
# instead of multiplying it, which is a linearly falling threshold, so the
# filtered family holds a fixed (filtered_fixed), a linearly falling
# (additive_urgency) and a hyperbolically falling (urgency) threshold. The two
# *_variability models add trial-to-trial variability in starting point and
# extra delay to the fixed-threshold integrator and to urgency, the comparison
# Smith & Ratcliff (2022) and Hawkins et al. (2015) argue a fixed-threshold
# model needs; it is added to both so neither gets an advantage.
MECHANISTIC_MODELS: Final[tuple[str, ...]] = (
    "ddm",
    "collapsing",
    "filtered_fixed",
    "urgency",
    "urgency_free_tau",
    "additive_urgency",
    "ddm_variability",
    "urgency_variability",
    "ddm_logodds",
    "collapsing_logodds",
    "filtered_fixed_logodds",
    "urgency_logodds",
    "urgency_free_tau_logodds",
    "additive_urgency_logodds",
)
# The *_logodds models are their base model with one change: the evidence that
# enters the drift is the log odds that the correct target wins, given the
# tokens shown and the remaining tokens equally likely to go either way
# (Cisek et al. 2009, Eq. 5), instead of the token lead. Cisek et al. (2009,
# Eq. 23) write the evidence of the urgency-gating model as these log odds and
# use the token lead (SumLogLR) as its first-order estimate; the two diverge
# late in a trial, where the same lead is worth more. Every equation,
# parameter, range and fit setting is the base model's.
LOGODDS_BASE: Final[dict[str, str]] = {
    "ddm_logodds": "ddm",
    "collapsing_logodds": "collapsing",
    "filtered_fixed_logodds": "filtered_fixed",
    "urgency_logodds": "urgency",
    "urgency_free_tau_logodds": "urgency_free_tau",
    "additive_urgency_logodds": "additive_urgency",
}
# A variability model uses its base model's drift and threshold.
VARIABILITY_BASE: Final[dict[str, str]] = {
    "ddm_variability": "ddm",
    "urgency_variability": "urgency",
}
VARIABILITY_PARAMETERS: Final[tuple[str, ...]] = (
    "start_fraction",
    "nondecision_spread_s",
)
MODEL_PARAMETERS: Final[dict[str, tuple[str, ...]]] = {
    "ddm": ("drift_scale", "bound", "nondecision_s"),
    "urgency": (
        "drift_scale",
        "urgency_scale",
        "urgency_onset_s",
        "nondecision_s",
    ),
    # A hyperbolically collapsing bound is the simplest adaptive-bound
    # alternative that remains identifiable with the available trial counts.
    "collapsing": ("drift_scale", "bound", "collapse_rate", "nondecision_s"),
    # Low-pass filtered evidence against a fixed threshold: the urgency model
    # without urgency, the missing cell of the 2 x 2.
    "filtered_fixed": ("drift_scale", "bound", "nondecision_s"),
    # Urgency with the filter time constant fitted. Written in leak form,
    # drift = leak_gain * evidence - x / filter_tau_s, so that a long time
    # constant tends to the integrator with a finite gain.
    "urgency_free_tau": (
        "leak_gain",
        "filter_tau_s",
        "urgency_scale",
        "urgency_onset_s",
        "nondecision_s",
    ),
    # Filtered evidence plus a linear urgency signal against a fixed threshold:
    # the filtered evidence against bound - additive_scale * t.
    "additive_urgency": (
        "drift_scale",
        "additive_scale",
        "bound",
        "nondecision_s",
    ),
    "ddm_variability": (
        "drift_scale", "bound", "nondecision_s", "start_fraction",
        "nondecision_spread_s",
    ),
    "urgency_variability": (
        "drift_scale", "urgency_scale", "urgency_onset_s", "nondecision_s",
        "start_fraction", "nondecision_spread_s",
    ),
}
MODEL_PARAMETERS.update({model: MODEL_PARAMETERS[base] for model, base in LOGODDS_BASE.items()})


def base_model(model: str) -> str:
    """The model whose drift and threshold ``model`` uses (itself for a base model)."""
    model = LOGODDS_BASE.get(model, model)
    return VARIABILITY_BASE.get(model, model)
PARAMETER_RANGES: Final[Mapping[str, tuple[float, float]]] = MappingProxyType({
    "drift_scale": (0.0, 5.0),
    "bound": (0.1, 5.0),
    "urgency_scale": (0.01, 2.0),
    "urgency_onset_s": (0.0, 2.0),
    "collapse_rate": (0.0, 5.0),
    "additive_scale": (0.0, 2.0),
    # leak_gain = drift_scale / tau in the filter form, so 25 matches the
    # drift_scale limit of 5 at the published 200 ms.
    "leak_gain": (0.0, 25.0),
    # 20 ms (two solver steps) to 10 s (longer than any trial,
    # where the filter acts as an integrator).
    "filter_tau_s": (0.02, 10.0),
    # Wide enough for the integrator to buy all the dead time it wants. Decision
    # times already have each subject's motor baseline subtracted, so 1 s is far
    # beyond anything plausible -- but the integrator fits this task by absorbing
    # the urgency it cannot express into non-decision time, and capping that
    # would hand the comparison to the urgency model by construction.
    "nondecision_s": (0.0, 1.0),
    # Starting point uniform over +/- this fraction of the initial threshold.
    "start_fraction": (0.0, 0.9),
    # Extra delay uniform over [nondecision_s, nondecision_s + this width], so
    # the delay never goes below nondecision_s.
    "nondecision_spread_s": (0.0, 0.3),
})

# Lowest value of the additive-urgency threshold bound - additive_scale * t,
# which keeps it positive once urgency alone would reach the threshold.
ADDITIVE_BOUND_FLOOR: Final[float] = 0.01

# Range limits at which a model reduces to a simpler one: collapsing to ddm
# (collapse_rate 0), additive_urgency to filtered_fixed (additive_scale 0),
# a *_variability model to its base (start_fraction or nondecision_spread_s
# 0) and urgency_free_tau to an integrator under the urgency threshold
# (filter_tau_s at its upper limit, longer than any trial). An estimate there
# is a nested special case rather than an arbitrary optimizer limit.
NESTED_LIMITS: Final[Mapping[str, str]] = MappingProxyType({
    "collapse_rate": "lower",
    "additive_scale": "lower",
    "start_fraction": "lower",
    "nondecision_spread_s": "lower",
    "filter_tau_s": "upper",
})
# An estimate within this fraction of its range from a limit is at the limit.
LIMIT_TOLERANCE: Final[float] = 0.01

# Lower limit of the extra delay in the nondecision_below_zero robustness
# refit.
NONDECISION_FLOOR_S: Final[float] = -0.3

# Solver time step in seconds; the same number is the step of the
# decision-variable grid (in noise units) and the bin width of the likelihood.
SOLVER_STEP_S: Final[float] = 0.01

# Integration horizon of every fit, held-out score, simulation and prediction.
# One horizon for all of them keeps the uniform lapse density (MIXTURE_COEF /
# horizon) the same everywhere. It is longer than any decision time in the
# data; a decision time within one solver step of it is an error.
T_DUR_S: Final[float] = 8.0


@dataclass(frozen=True)
class FitSettings:
    """Fitting choices that a robustness refit may vary.

    Parameters
    ----------
    t_dur_s
        Integration horizon in seconds. Every decision time must end at least
        one solver step before it.
    filter_tau_s
        Time constant, in seconds, of the low-pass filter in the models that
        hold it fixed (``urgency``, ``filtered_fixed``, ``additive_urgency``
        and ``urgency_variability``).
    solver_step_s
        Solver time step in seconds. The same number is the step of the
        decision-variable grid, in noise units, and the bin width of the
        likelihood.
    parameter_ranges
        Optimizer bounds for every parameter in :data:`MODEL_PARAMETERS`.
    """

    t_dur_s: float = T_DUR_S
    filter_tau_s: float = FILTER_TAU_S
    solver_step_s: float = SOLVER_STEP_S
    parameter_ranges: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: dict(PARAMETER_RANGES)
    )


DEFAULT_SETTINGS: Final[FitSettings] = FitSettings()

# Configuration names are stable derivative/provenance identifiers. The
# cluster workflow runs one subject x one configuration per array task, so the
# robustness grid is restartable task by task.
ROBUSTNESS_CONFIGURATIONS: Final[tuple[str, ...]] = (
    "baseline",
    "solver_20ms",
    "expanded_bounds",
    "nondecision_below_zero",
)

# Plotting resolution for the fitted time courses. Coarser than the solver step
# because a curve does not need the solver's grid, and the table is written per
# subject, condition, model and trial class.
TIME_COURSE_STEP_S: Final[float] = 0.02
# A cell with fewer scorable trials is not fitted: a four-parameter
# accumulator is not identifiable from a handful of trials.
MINIMUM_FIT_TRIALS: Final[int] = 50

# Differential evolution starts from a random population, so the search is
# seeded to make a derivative reproducible from the same trial table.
FIT_SEED: Final[int] = 0
# Differential-evolution generation limit. A start that stops at it has not
# converged and is reported as such.
FIT_MAXITER: Final[int] = 2000

# Central-difference step for the observed-information Hessian, as a fraction
# of each parameter's range. Non-decision time shifts the predicted density in
# whole solver steps, so its step is at least HESSIAN_MIN_SOLVER_STEPS of them;
# a smaller step would see a flat likelihood.
HESSIAN_STEP_FRACTION: Final[float] = 0.01
HESSIAN_MIN_SOLVER_STEPS: Final[int] = 3


def _lead_path(directions: str, correct_target: int) -> tuple[int, ...]:
    """Build the running token lead of the correct target, jump by jump.

    Parameters
    ----------
    directions
        Compact token-direction string, one ``1`` or ``2`` per jump.
    correct_target
        Identifier of the target that was ultimately correct.

    Returns
    -------
    tuple of int
        Lead after each jump, positive when the correct target is ahead.

    Notes
    -----
    The token lead is the sensory-evidence signal of the monkey work: Cisek et
    al. 2009 define ``SumLogLR`` over token movements and note that it "simply
    amounts to counting the number of tokens which move in each direction",
    and Thura and Cisek 2014 state it is proportional to the difference in
    tokens between the targets. Referencing it to the correct rather than the
    chosen target keeps the regressor independent of the response it predicts.
    """
    lead = 0
    path = []
    for target in parse_token_directions(directions):
        lead += 1 if target == correct_target else -1
        path.append(lead)
    return tuple(path)


# Largest finite log odds of winning before the outcome is decided: 7 tokens on
# one target and none on the other leave 8 to come, and the leading target
# loses only if all 8 go the other way, so p = 1 - 2**-8 and log(p / (1 - p))
# = log(255). Once a target holds 8 tokens the log odds are infinite; they are
# held at this value, so a decided trial carries the strongest evidence any
# undecided trial can.
LOG_ODDS_CAP: Final[float] = log(255.0)
TOTAL_TOKENS: Final[int] = 15
WINNING_TOKENS: Final[int] = 8


@lru_cache(maxsize=None)
def _log_odds_of_winning(jumps: int, lead: int) -> float:
    """Log odds that the correct target ends with at least 8 of 15 tokens.

    ``jumps`` tokens have moved and the correct target leads by ``lead``; each
    remaining token goes either way with probability 1/2 (Cisek et al. 2009,
    Eq. 5). Clipped to +/- :data:`LOG_ODDS_CAP` once the outcome is decided.
    """
    correct = (jumps + lead) // 2
    remaining = TOTAL_TOKENS - jumps
    needed = WINNING_TOKENS - correct
    if needed <= 0:
        return LOG_ODDS_CAP
    if needed > remaining:
        return -LOG_ODDS_CAP
    p = sum(comb(remaining, k) for k in range(needed, remaining + 1)) / 2.0**remaining
    return float(np.clip(log(p / (1.0 - p)), -LOG_ODDS_CAP, LOG_ODDS_CAP))


def _evidence_log_odds(t: float, lead_path: tuple[int, ...]) -> float:
    """Evaluate the log odds of winning at one moment of one trial.

    Same timing as :func:`_evidence`: 0 (even odds) before the first token,
    the value after jump k from jump k on, held after the last jump.
    """
    jump = int(np.floor(t / TOKEN_INTERVAL_S + 1e-9))
    if jump <= 0:
        return 0.0
    jump = min(jump, len(lead_path))
    return _log_odds_of_winning(jump, int(lead_path[jump - 1]))


def _evidence(t: float, lead_path: tuple[int, ...]) -> float:
    """Evaluate the token lead at one moment of one trial.

    Jump k (1-based) shows ``lead_path[k - 1]``; after the last jump the lead
    holds its final value.
    """
    # floor with a tolerance: 0.6 / 0.2 is 2.9999999999999996 in binary, so a
    # plain int() would deliver jumps 3, 6 and 12 one solver step late.
    jump = int(np.floor(t / TOKEN_INTERVAL_S + 1e-9))
    if jump <= 0:
        return 0.0
    return float(lead_path[min(jump, len(lead_path)) - 1])


def _build_model(
    model: str,
    values: dict[str, float] | None = None,
    *,
    settings: FitSettings = DEFAULT_SETTINGS,
):
    """Construct one accumulator, either free for fitting or held at values.

    Parameters
    ----------
    model
        One of :data:`MECHANISTIC_MODELS`: ``"ddm"`` (integrated evidence,
        fixed threshold), ``"collapsing"`` (integrated evidence, threshold
        ``bound / (1 + collapse_rate * t)``), ``"filtered_fixed"`` (filtered
        evidence, fixed threshold), ``"urgency"`` (filtered evidence,
        threshold ``urgency_scale / (t + urgency_onset_s)``),
        ``"urgency_free_tau"`` (``urgency`` with a fitted filter time
        constant, leak form), ``"additive_urgency"`` (filtered evidence,
        threshold ``bound - additive_scale * t``), or ``"ddm_variability"``
        and ``"urgency_variability"`` (``ddm`` and ``urgency`` with a uniform
        starting point within ``+/- start_fraction`` of the initial threshold
        and a delay uniform on ``[nondecision_s, nondecision_s +
        nondecision_spread_s]``).
    values
        Parameter values to hold fixed. When omitted every parameter is left
        free within ``settings.parameter_ranges``.
    settings
        Horizon, filter time constant, solver step and parameter ranges.

    Returns
    -------
    pyddm.Model
        Accumulator with unit noise, so that drift and bound are expressed in
        noise units.

    Notes
    -----
    The urgency model's drift is the low-pass filter written as a
    state-dependent drift, ``(drift_scale * evidence - x) / filter_tau_s``,
    and its criterion is ``urgency_scale / (t + urgency_onset_s)``, the
    threshold divided by a linear urgency signal ``u(t) = t +
    urgency_onset_s``. Only the threshold-to-slope ratio and the
    intercept-to-slope ratio are identifiable, which is what those two
    parameters are: ``urgency_scale`` in criterion-seconds and
    ``urgency_onset_s`` in seconds. ``urgency_onset_s = 0`` is the published
    form ``u(t) = beta * t``, and a large onset is a criterion that barely
    falls, so both ends of the urgency question sit inside the range. The
    denominator is floored at one token interval, because no evidence arrives
    before the first token moves and an unfloored ``1/t`` criterion would
    demand an unbounded diffusion grid. The criterion is therefore flat at
    ``urgency_scale / TOKEN_INTERVAL_S`` until ``t + urgency_onset_s`` reaches
    one token interval, and matches the published form only after that.

    ``additive_urgency`` adds the urgency instead: two channels carry the
    filtered evidence for each target, ``x`` and ``-x``, each receives
    ``additive_scale * t``, and both share the threshold ``bound``. The
    leading channel reaches it when ``|x| + additive_scale * t >= bound``, so
    the filtered evidence meets the linearly falling threshold
    ``bound - additive_scale * t``, floored at :data:`ADDITIVE_BOUND_FLOOR`.
    Thura et al. (2012) discuss additive and multiplicative combinations of
    evidence and urgency; ``urgency`` is the multiplicative one.

    PyDDM's uniform lapse mixture is
    set explicitly to :data:`MIXTURE_COEF` (0.02) for every model, rather than
    relying on a library default; it is identical across models and therefore
    cannot by itself favour one family.
    """
    import pyddm

    if model not in MODEL_PARAMETERS:
        raise ValueError(f"unknown sequential-sampling model: {model!r}")

    parameters = {
        name: settings.parameter_ranges[name] if values is None else float(values[name])
        for name in MODEL_PARAMETERS[model]
    }
    filter_tau_s = settings.filter_tau_s
    evidence = _evidence_log_odds if model in LOGODDS_BASE else _evidence

    def integrator_drift(t, lead_path, drift_scale):
        return drift_scale * evidence(t, lead_path)

    def filter_drift(t, x, lead_path, drift_scale):
        return (drift_scale * evidence(t, lead_path) - x) / filter_tau_s

    def fixed_bound(bound):
        return bound

    def urgency_bound(t, urgency_scale, urgency_onset_s):
        return urgency_scale / max(t + urgency_onset_s, TOKEN_INTERVAL_S)

    def collapsing_bound(t, bound, collapse_rate):
        return bound / (1.0 + collapse_rate * max(float(t), 0.0))

    def leak_drift(t, x, lead_path, leak_gain, filter_tau_s):
        return leak_gain * evidence(t, lead_path) - x / filter_tau_s

    def additive_bound(t, bound, additive_scale):
        return max(bound - additive_scale * t, ADDITIVE_BOUND_FLOOR)

    drift, bound = {
        "ddm": (integrator_drift, fixed_bound),
        "collapsing": (integrator_drift, collapsing_bound),
        "filtered_fixed": (filter_drift, fixed_bound),
        "urgency": (filter_drift, urgency_bound),
        "urgency_free_tau": (leak_drift, urgency_bound),
        "additive_urgency": (filter_drift, additive_bound),
    }[base_model(model)]

    def start_range(x, start_fraction):
        # Uniform over |x| <= start_fraction * (initial threshold); the x
        # grid spans the initial threshold, which is the largest here.
        x = np.asarray(x, dtype=float)
        density = (np.abs(x) <= start_fraction * np.max(np.abs(x)) + 1e-12).astype(float)
        if density.sum() <= 1.0:
            density = (np.arange(x.size) == np.argmin(np.abs(x))).astype(float)
        return density / density.sum()

    def delay_range(T, nondecision_s, nondecision_spread_s):
        # Uniform over [nondecision_s, nondecision_s + spread], in whole solver
        # steps truncated as PyDDM truncates a single delay, so a zero spread
        # is exactly the fixed delay of the base model.
        steps = np.rint(np.asarray(T, dtype=float) / settings.solver_step_s)
        first = int(nondecision_s / settings.solver_step_s)
        last = int((nondecision_s + nondecision_spread_s) / settings.solver_step_s)
        density = ((steps >= first) & (steps <= last)).astype(float)
        return density / density.sum()

    if model in VARIABILITY_BASE:
        start, nondecision = start_range, delay_range
    else:
        start, nondecision = 0, (lambda nondecision_s: nondecision_s)
    return pyddm.gddm(
        drift=drift,
        noise=1.0,
        bound=bound,
        starting_position=start,
        nondecision=nondecision,
        parameters=parameters,
        conditions=["lead_path"],
        T_dur=settings.t_dur_s,
        dt=settings.solver_step_s,
        dx=settings.solver_step_s,
        mixture_coef=MIXTURE_COEF,
    )


def _mean_decision_variable(model, lead_path: tuple[int, ...]) -> np.ndarray:
    """Integrate a built model's noise-free decision variable over its time grid.

    Forward Euler on the solver step with the model's own drift: entry ``i``
    is the state at ``times[i]``, so entry 0 is the starting state 0 and each
    later entry adds one step of drift evaluated at the previous time. The
    decision variable is in the correct-target frame of the evidence
    (positive toward the correct target). Without noise the integrator's
    trajectory is the running integral of the evidence and the filtered
    models' is its low-pass filter, which is the contrast the trajectory
    figure shows. A variability model's mean start is 0, so its trajectory is
    its base model's.
    """
    drift = model.get_dependence("drift")
    conditions = {"lead_path": lead_path}
    times = model.t_domain()
    trajectory = np.empty(times.size)
    state = 0.0
    for index, time in enumerate(times):
        trajectory[index] = state
        rate = drift.get_drift(t=float(time), x=np.array([state]), conditions=conditions)
        state += float(np.squeeze(rate)) * model.dt
    return trajectory
