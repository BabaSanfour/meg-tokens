"""Maximum-likelihood fits of the accumulator models and their comparison.

Per subject and condition fits with optimizer diagnostics and standard
errors, the in-sample information-criterion comparisons, the eligibility and
boundary audits, and the Fast-versus-Slow urgency contrast.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
import json

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tools.numdiff import approx_hess3

from meg_tokens.behavior.math.inference import (
    one_sample_statistics,
    paired_subject_statistics,
)
from meg_tokens.behavior.schema import validate_boolean_values
from meg_tokens.behavior.trials import (
    require_columns,
    subject_condition_groups,
    task_trials,
)

from .models import (
    DEFAULT_SETTINGS,
    FIT_MAXITER,
    FIT_SEED,
    HESSIAN_MIN_SOLVER_STEPS,
    HESSIAN_STEP_FRACTION,
    LIMIT_TOLERANCE,
    MECHANISTIC_MODELS,
    MINIMUM_FIT_TRIALS,
    MODEL_PARAMETERS,
    NESTED_LIMITS,
    PARAMETER_RANGES,
    VARIABILITY_BASE,
    FitSettings,
    _build_model,
    _lead_path,
)


def _decision_frame(trials: pd.DataFrame) -> pd.DataFrame:
    """Reduce task trials to decision times, choices, and evidence paths.

    Parameters
    ----------
    trials
        Eligible task trials for one subject and condition.

    Returns
    -------
    pandas.DataFrame
        Columns ``rt`` (seconds), ``correct`` (0 or 1), ``lead_path``,
        ``trial_class`` and ``trial_id``, holding only rows the accumulator can
        score.

    Notes
    -----
    Anticipations (``dt_ms`` at or below zero) are dropped: a first-passage
    density has no support before the process starts. They are retained and
    flagged everywhere else in the pipeline. The evidence path is a tuple so
    that ``pyddm`` treats trials sharing a token sequence as one condition and
    solves the model once for each distinct sequence.
    """
    validate_boolean_values(trials["isCorrect"], field="isCorrect", optional=True)
    frame = pd.DataFrame(
        {
            "rt": pd.to_numeric(trials["dt_ms"], errors="coerce") / 1000.0,
            "correct": trials["isCorrect"].astype("boolean"),
            "lead_path": [
                _lead_path(directions, int(target))
                for directions, target in zip(
                    trials["token_directions"], trials["nCorrectChoice"]
                )
            ],
            "trial_class": trials["trial_class_name"].astype(str).to_numpy(),
            "trial_id": trials["trial_id"].astype(str).to_numpy(),
        }
    )
    frame = frame.loc[
        np.isfinite(frame["rt"]) & (frame["rt"] > 0.0) & frame["correct"].notna()
    ]
    return frame.astype({"correct": int}).reset_index(drop=True)


def _at_limit(values, lower, upper, side: str):
    """Whether ``values`` lie within :data:`LIMIT_TOLERANCE` of the range
    ``[lower, upper]`` from its ``"lower"`` or ``"upper"`` limit."""
    width = LIMIT_TOLERANCE * (upper - lower)
    return (values - lower <= width) if side == "lower" else (upper - values <= width)


def limit_parameters(
    model: str,
    values: Mapping[str, float],
    ranges: Mapping[str, tuple[float, float]],
) -> tuple[list[str], list[str]]:
    """Split a model's parameters at a range limit by the kind of limit.

    Returns
    -------
    nested : list of str
        Parameters at a limit listed in :data:`NESTED_LIMITS`, where the model
        reduces to a simpler one.
    other : list of str
        Parameters at any other range limit.
    """
    nested, other = [], []
    for name in MODEL_PARAMETERS[model]:
        lower, upper = ranges[name]
        for side in ("lower", "upper"):
            if _at_limit(float(values[name]), lower, upper, side):
                (nested if NESTED_LIMITS.get(name) == side else other).append(name)
                break
    return nested, other


def _sample(frame: pd.DataFrame, settings: FitSettings):
    """Return the ``pyddm`` sample of a decision frame.

    Raises
    ------
    ValueError
        If a decision time does not end at least one solver step before the
        horizon ``settings.t_dur_s``.
    """
    import pyddm

    latest = float(frame["rt"].max())
    if latest >= settings.t_dur_s - settings.solver_step_s:
        raise ValueError(
            f"decision time {latest:.3f} s reaches the {settings.t_dur_s} s horizon"
        )
    return pyddm.Sample.from_pandas_dataframe(
        frame[["rt", "correct", "lead_path"]],
        rt_column_name="rt",
        choice_column_name="correct",
    )


def _observed_information_se(
    loss,
    centre: np.ndarray,
    steps: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    held: np.ndarray,
) -> np.ndarray:
    """Standard errors from the observed information of a negative log-likelihood.

    Parameters
    ----------
    loss : callable
        Negative log-likelihood of a full parameter vector.
    centre : ndarray
        Maximum-likelihood estimates.
    steps : ndarray
        Finite-difference step of each parameter.
    lower, upper : ndarray
        Range of each parameter.
    held : ndarray of bool
        Parameters at a range limit. They are held at their estimate.

    Returns
    -------
    ndarray
        One standard error per parameter. ``NaN`` for a held parameter, for a
        parameter whose difference stencil would leave its range, and for every
        parameter when the information matrix of the remaining ones is not
        positive definite.

    Notes
    -----
    The Hessian is :func:`statsmodels.tools.numdiff.approx_hess3`, which
    evaluates ``centre +/- h_i +/- h_j`` and so reaches ``+/- 2 h_i`` on the
    diagonal. Every evaluation therefore stays inside the parameter ranges.
    The information of a parameter at a range limit does not give a standard
    error (the estimate is not a stationary point), so such parameters and
    those too close to a limit for the stencil are held fixed, and the
    remaining errors are conditional on them.
    """
    free = ~held & (centre - 2 * steps >= lower) & (centre + 2 * steps <= upper)
    errors = np.full(centre.size, np.nan)
    if not free.any():
        return errors

    def free_loss(values: np.ndarray) -> float:
        full = centre.copy()
        full[free] = values
        return loss(full)

    hessian = approx_hess3(centre[free], free_loss, epsilon=steps[free])
    if not np.all(np.isfinite(hessian)) or np.linalg.eigvalsh(hessian).min() <= 0:
        return errors
    errors[free] = np.sqrt(np.diag(np.linalg.inv(hessian)))
    return errors


def _standard_errors(
    model: str,
    sample,
    estimates: dict[str, float],
    held: Sequence[str] = (),
    *,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> dict[str, float]:
    """Observed-information standard errors of one fit.

    Steps are :data:`HESSIAN_STEP_FRACTION` of each parameter's range, and at
    least :data:`HESSIAN_MIN_SOLVER_STEPS` solver steps for ``nondecision_s``,
    which moves the predicted density in whole steps. Parameters in ``held``
    sit at a range limit; see :func:`_observed_information_se`.
    """
    import pyddm

    names = MODEL_PARAMETERS[model]
    lower, upper = np.array([settings.parameter_ranges[name] for name in names]).T
    steps = HESSIAN_STEP_FRACTION * (upper - lower)
    minimum = HESSIAN_MIN_SOLVER_STEPS * settings.solver_step_s
    steps = np.where(np.array(names) == "nondecision_s", np.maximum(steps, minimum), steps)

    def loss(values: np.ndarray) -> float:
        return float(
            pyddm.get_model_loss(
                _build_model(model, dict(zip(names, values)), settings=settings),
                sample,
                lossfunction=pyddm.LossLikelihood,
            )
        )

    errors = _observed_information_se(
        loss,
        np.array([estimates[name] for name in names]),
        steps,
        lower,
        upper,
        np.isin(names, list(held)),
    )
    return dict(zip(names, errors.tolist()))


def _fit_start(
    model: str,
    frame: pd.DataFrame,
    start: int,
    *,
    seed: int = FIT_SEED,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> dict[str, object]:
    """Run one seeded differential-evolution start.

    One start is the unit of parallel work: the starts of one fit are
    independent, so running them in separate processes changes the wall time
    and nothing else. The result holds the objective (negative
    log-likelihood) and the estimates, or the error that stopped the start.
    """
    import pyddm

    sample = _sample(frame, settings)
    try:
        fitted = pyddm.fit_adjust_model(
            sample,
            _build_model(model, settings=settings),
            lossfunction=pyddm.LossLikelihood,
            fitparams={"seed": int(seed + start), "maxiter": FIT_MAXITER},
            verbose=False,
        )
    except Exception as error:  # pragma: no cover - solver-specific failures
        return {
            "start": int(start), "objective": None, "estimates": None,
            "message": "", "error": f"start_{start}:{type(error).__name__}:{error}",
        }
    return {
        "start": int(start),
        "objective": float(fitted.fitresult.value()),
        "estimates": {
            name: float(value)
            for name, value in zip(
                fitted.get_model_parameter_names(), fitted.get_model_parameters()
            )
        },
        "message": str(fitted.fitresult.properties.get("mess", "")),
        "error": "",
    }


def _start_converged(result: dict[str, object]) -> bool:
    """A start converged when its objective is finite and the optimizer did
    not stop at its iteration or evaluation limit."""
    return (
        result["objective"] is not None
        and bool(np.isfinite(result["objective"]))
        and not str(result.get("message", "")).startswith("Maximum number")
    )


def _finish_fit(
    model: str,
    frame: pd.DataFrame,
    starts: list[dict[str, object]],
    *,
    n_starts: int,
    compute_uncertainty: bool = True,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> dict[str, float | str | int | bool]:
    """Keep the best start and add standard errors and diagnostics.

    ``starts`` are the results of :func:`_fit_start` in start order; the
    lowest objective wins and the earliest start breaks a tie.
    """
    starts = sorted(starts, key=lambda result: result["start"])
    candidates = [result for result in starts if result["objective"] is not None]
    fit_errors = [result["error"] for result in starts if result["error"]]
    if not candidates:
        return {
            "log_likelihood": float("nan"),
            "t_dur_s": settings.t_dur_s,
            "n_starts": n_starts,
            "best_start": -1,
            "optimizer_success": False,
            "boundary_hit": False,
            "boundary_parameters": "",
            "nested_limit_parameters": "",
            "start_objectives": json.dumps({}, sort_keys=True),
            "start_converged": json.dumps({}, sort_keys=True),
            "start_messages": json.dumps({}, sort_keys=True),
            "fit_error": " | ".join(fit_errors),
        }
    best = min(candidates, key=lambda result: result["objective"])
    estimates = dict(best["estimates"])
    nested_parameters, boundary_parameters = limit_parameters(
        model, estimates, settings.parameter_ranges
    )
    if compute_uncertainty:
        standard_errors = _standard_errors(
            model, _sample(frame, settings), estimates,
            nested_parameters + boundary_parameters, settings=settings,
        )
    else:
        standard_errors = {name: float("nan") for name in MODEL_PARAMETERS[model]}
    start_objectives = {str(result["start"]): float(result["objective"]) for result in candidates}
    start_converged = {str(result["start"]): _start_converged(result) for result in candidates}
    start_messages = {str(result["start"]): result.get("message", "") for result in candidates}
    return {
        "log_likelihood": -float(best["objective"]),
        "t_dur_s": settings.t_dur_s,
        "n_starts": n_starts,
        "best_start": int(best["start"]),
        "optimizer_success": _start_converged(best),
        "boundary_hit": bool(boundary_parameters),
        "boundary_parameters": ",".join(boundary_parameters),
        "nested_limit_parameters": ",".join(nested_parameters),
        "start_objectives": json.dumps(start_objectives, sort_keys=True),
        "start_converged": json.dumps(start_converged, sort_keys=True),
        "start_messages": json.dumps(start_messages, sort_keys=True),
        "fit_error": " | ".join(fit_errors),
        **estimates,
        **{f"{name}_se": value for name, value in standard_errors.items()},
    }


def _fit_one(
    model: str,
    frame: pd.DataFrame,
    *,
    n_starts: int = 1,
    seed: int = FIT_SEED,
    compute_uncertainty: bool = True,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> dict[str, float | str | int | bool]:
    """Fit one accumulator with deterministic multi-start maximum likelihood.

    ``pyddm``'s differential-evolution solver is global but stochastic.  A
    small, explicitly seeded start set makes the result auditable and exposes
    whether the reported solution is reproducible across starts.  The best
    objective value is retained; all starts and boundary hits are persisted in
    the returned diagnostics rather than silently discarded. The starts run
    one after another here; :func:`_fit_all_cells` runs them in parallel.
    """
    n_starts = max(1, int(n_starts))
    starts = [
        _fit_start(model, frame, start, seed=seed, settings=settings)
        for start in range(n_starts)
    ]
    return _finish_fit(
        model, frame, starts, n_starts=n_starts,
        compute_uncertainty=compute_uncertainty, settings=settings,
    )


def _fit_cost(model: str, frame: pd.DataFrame) -> float:
    """Rough relative cost of one fit, used only to order pool tasks.

    A likelihood solves the diffusion once per distinct token sequence over
    the horizon; differential evolution's population grows with the
    number of parameters; a drift that depends on the state ``x`` is slower
    to solve.
    """
    state_dependent = VARIABILITY_BASE.get(model, model) not in ("ddm", "collapsing")
    return (
        len(MODEL_PARAMETERS[model])
        * (2.0 if state_dependent else 1.0)
        * max(int(frame["lead_path"].nunique()), 1)
    )


def _fit_many(
    tasks: Sequence[tuple[str, pd.DataFrame]],
    *,
    n_jobs: int,
    n_starts: int = 1,
    compute_uncertainty: bool = True,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> list[dict[str, float | str | int | bool]]:
    """Fit every ``(model, frame)`` task in a pool, one process task per start.

    Every seeded start is its own pool task, submitted most expensive first
    (:func:`_fit_cost`) so the CPUs stay busy to the end; as soon as a fit's
    starts are back, one more task picks its best start and computes the
    standard errors. Same seeds and tie rule as :func:`_fit_one`, so the
    results equal the one-process fits. Results come back in task order.
    """
    n_starts = max(1, int(n_starts))
    order = sorted(
        range(len(tasks)), key=lambda position: -_fit_cost(*tasks[position])
    )
    results: list[dict] = [{} for _ in tasks]
    collected: list[list[dict[str, object]]] = [[] for _ in tasks]
    with ProcessPoolExecutor(max_workers=None if n_jobs < 0 else n_jobs) as pool:
        pending = {
            pool.submit(_fit_start, tasks[position][0], tasks[position][1], start, settings=settings):
                ("start", position)
            for position in order
            for start in range(n_starts)
        }
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                kind, position = pending.pop(future)
                if kind == "finish":
                    results[position] = future.result()
                    continue
                collected[position].append(future.result())
                if len(collected[position]) == n_starts:
                    model, frame = tasks[position]
                    pending[pool.submit(
                        _finish_fit, model, frame, collected[position],
                        n_starts=n_starts, compute_uncertainty=compute_uncertainty,
                        settings=settings,
                    )] = ("finish", position)
    return results


def _fit_all_cells(
    cells: list[tuple[object, str, pd.DataFrame]],
    *,
    n_jobs: int,
    models: tuple[str, ...] = MECHANISTIC_MODELS,
    n_starts: int = 1,
    compute_uncertainty: bool = True,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> list[dict[str, dict[str, float] | None]]:
    """Fit every model in every cell, optionally in worker processes.

    Parameters
    ----------
    cells
        Subject, condition, and decision frame for every cell to fit.
    n_jobs
        Worker processes to use; ``1`` stays in this process and a negative
        value uses every available CPU.
    settings
        Settings every fit runs under. Worker processes receive them with
        each task.

    Returns
    -------
    list of dict
        One mapping of model name to fit result per cell, in the order the
        cells were given. A cell with too few trials maps every model to
        ``None``.

    Notes
    -----
    The unit of work is one model in one cell, not one cell, because the
    urgency model takes several times longer than the integrator and pairing
    them would leave workers idle. Cells are fitted independently, so this is
    the level at which a cluster allocation scales.
    """
    tasks = [
        (index, model, frame)
        for index, (_, _, frame) in enumerate(cells)
        for model in models
        if len(frame) >= MINIMUM_FIT_TRIALS
    ]
    results: list[dict[str, dict[str, float] | None]] = [
        {model: None for model in models} for _ in cells
    ]
    if n_jobs == 1:
        for index, model, frame in tasks:
            results[index][model] = _fit_one(model, frame, n_starts=n_starts, compute_uncertainty=compute_uncertainty, settings=settings)
        return results
    fits = _fit_many(
        [(model, frame) for _, model, frame in tasks],
        n_jobs=n_jobs, n_starts=n_starts,
        compute_uncertainty=compute_uncertainty, settings=settings,
    )
    for (index, model, _), fit in zip(tasks, fits):
        results[index][model] = fit
    return results


def fit_sequential_sampling_models(
    features: pd.DataFrame,
    *,
    n_jobs: int = 1,
    models: tuple[str, ...] = MECHANISTIC_MODELS,
    n_starts: int = 1,
    compute_uncertainty: bool = True,
    settings: FitSettings | None = None,
    conditions: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Fit the mechanistic models per subject and condition.

    All requested models see the same trial-by-trial token evidence and differ
    only in how they use it.  The default is the complete prespecified
    Thura et al. comparison; ``models`` narrows it for a smoke test.

    Parameters
    ----------
    features
        Canonical trial-feature table. Only eligible Fast and Slow task trials
        returned by :func:`~meg_tokens.behavior.trials.task_trials` are used.
    n_jobs
        Number of worker processes for the fits. ``1`` runs them in this
        process; a negative value uses every available CPU.
    models
        Model names from :data:`MODEL_PARAMETERS`. The fixed-bound ``ddm``
        must be included because all information criteria are reported
        relative to it.
    n_starts
        Number of independently seeded differential-evolution fits per cell.
    compute_uncertainty
        Whether to compute observed-information standard errors.
    settings
        Filter time constant, solver step and parameter ranges;
        :data:`DEFAULT_SETTINGS` when omitted.
    conditions
        Cells to fit, from ``"all"``, ``"fast"`` and ``"slow"``; every cell
        when omitted. Lets a cluster job fit one condition.

    Returns
    -------
    pandas.DataFrame
        One row per subject, condition, and model, holding the fitted
        parameters and their standard errors, the log-likelihood, Akaike and
        Bayesian information criteria, both criteria relative to the integrator
        fit of the same cell, and the number of distinct token sequences the
        cell contains.

    Raises
    ------
    ValueError
        If ``n_jobs`` is zero.

    Notes
    -----
    Fitting is maximum likelihood by differential evolution over the whole
    decision-time distribution, per subject and condition; the group layer is
    the population model. Cells with fewer than
    :data:`MINIMUM_FIT_TRIALS` scorable trials are reported with ``NaN``
    estimates and ``converged`` false rather than fitted. Some models nest
    others: ``collapsing`` contains ``ddm`` (``collapse_rate = 0``),
    ``additive_urgency`` contains ``filtered_fixed`` (``additive_scale = 0``),
    ``urgency_free_tau`` contains ``urgency`` (``filter_tau_s = 0.2`` and
    ``leak_gain = drift_scale / 0.2``), and each ``*_variability`` model
    contains its base (both variability parameters 0). The other pairs, such
    as ``ddm`` and ``urgency``, are not nested. Every pair is compared by
    information criteria rather than a likelihood-ratio test, whose
    chi-square reference does not hold when the nested value is a range
    limit. The search is seeded, so refitting the same table reproduces it, in
    any number of processes: every fit is independent, so ``n_jobs`` changes
    the wall time and nothing else. Each likelihood evaluation solves the
    diffusion once per distinct token sequence in the cell, which is what makes
    these fits expensive enough to want the workers.
    """
    if n_jobs == 0:
        raise ValueError("n_jobs must not be zero")
    models = tuple(models)
    if not models or "ddm" not in models:
        raise ValueError("models must be non-empty and include the fixed ddm baseline")
    unknown = set(models).difference(MODEL_PARAMETERS)
    if unknown:
        raise ValueError(f"unknown sequential-sampling models: {sorted(unknown)}")
    trials = task_trials(features)
    require_columns(
        trials,
        [
            "dt_ms",
            "isCorrect",
            "token_directions",
            "nCorrectChoice",
            "trial_class_name",
            "trial_id",
            "subject",
            "condition",
        ],
    )
    parameter_columns = list(
        dict.fromkeys(
            column
            for model in models
            for name in MODEL_PARAMETERS[model]
            for column in (name, f"{name}_se")
        )
    )
    # Preserve optimizer provenance in the persisted cell table.  These fields
    # are intentionally separate from ``converged``: a fit can have a valid
    # best solution while showing boundary pressure, missing curvature, or
    # disagreement among seeded starts.
    diagnostic_columns = (
        "n_starts",
        "best_start",
        "optimizer_success",
        "boundary_hit",
        "boundary_parameters",
        "nested_limit_parameters",
        "start_objectives",
        "start_converged",
        "start_messages",
        "fit_error",
    )
    if conditions is not None:
        unknown_conditions = set(conditions).difference({"all", "fast", "slow"})
        if not conditions or unknown_conditions:
            raise ValueError(f"conditions must be from all/fast/slow, got {list(conditions)}")
    cells = [
        (subject, condition, _decision_frame(selected))
        for subject, condition, selected in subject_condition_groups(trials)
        if conditions is None or condition in conditions
    ]
    fitted = _fit_all_cells(
        cells,
        n_jobs=n_jobs,
        models=models,
        n_starts=n_starts,
        compute_uncertainty=compute_uncertainty,
        settings=DEFAULT_SETTINGS if settings is None else settings,
    )
    rows = []
    for (subject, condition, frame), fits in zip(cells, fitted):
        criteria = {}
        for model, fit in fits.items():
            n_parameters = len(MODEL_PARAMETERS[model])
            criteria[model] = (
                {
                    "aic": 2 * n_parameters - 2 * fit["log_likelihood"],
                    "bic": n_parameters * np.log(len(frame))
                    - 2 * fit["log_likelihood"],
                }
                if fit is not None
                else {"aic": float("nan"), "bic": float("nan")}
            )
        for model, fit in fits.items():
            failed_diagnostics = {
                "n_starts": int(n_starts),
                "best_start": -1,
                "optimizer_success": False,
                "boundary_hit": False,
                "boundary_parameters": "",
                "nested_limit_parameters": "",
                "start_objectives": "{}",
                "start_converged": "{}",
                "start_messages": "{}",
                "fit_error": "insufficient_trials",
            }
            rows.append(
                {
                    "subject": subject,
                    "condition": condition,
                    "model": model,
                    "n_trials": int(len(frame)),
                    "n_token_sequences": int(frame["lead_path"].nunique()),
                    "n_parameters": len(MODEL_PARAMETERS[model]),
                    "log_likelihood": (
                        fit["log_likelihood"] if fit is not None else float("nan")
                    ),
                    "t_dur_s": (
                        fit["t_dur_s"] if fit is not None else float("nan")
                    ),
                    **criteria[model],
                    "delta_aic": criteria[model]["aic"] - criteria["ddm"]["aic"],
                    "delta_bic": criteria[model]["bic"] - criteria["ddm"]["bic"],
                    "converged": bool(fit is not None and fit.get("optimizer_success", True)),
                    **{
                        column: (
                            fit.get(column, float("nan"))
                            if fit is not None
                            else float("nan")
                        )
                        for column in parameter_columns
                    },
                    **{
                        column: (
                            fit.get(column, float("nan"))
                            if fit is not None
                            else failed_diagnostics[column]
                        )
                        for column in diagnostic_columns
                    },
                }
            )
    return pd.DataFrame(rows)


def fit_mechanistic_model_set(
    features: pd.DataFrame,
    *,
    n_jobs: int = 1,
    n_starts: int = 3,
    compute_uncertainty: bool = True,
    settings: FitSettings | None = None,
) -> pd.DataFrame:
    """Fit the prespecified model set (MECHANISTIC_MODELS).

    ``n_starts=3`` is the default for
    the final analysis; it can be reduced only for a smoke test. The other
    arguments are those of :func:`fit_sequential_sampling_models`.
    """
    return fit_sequential_sampling_models(
        features,
        n_jobs=n_jobs,
        models=MECHANISTIC_MODELS,
        n_starts=n_starts,
        compute_uncertainty=compute_uncertainty,
        settings=settings,
    )


def model_comparison_statistics(fits: pd.DataFrame) -> pd.DataFrame:
    """Test the urgency-gating advantage over the bounded integrator.

    This is the species-generalization test: urgency gating beats integration
    in Cisek's monkeys and human subjects on this task, and the same
    comparison is made here on the human decision-time distributions.

    Returns
    -------
    pandas.DataFrame
        One row per condition and information criterion, holding how many
        subjects each model wins and a one-sample test of the per-subject
        criterion difference against zero.

    Notes
    -----
    The difference is urgency minus integrator, so a negative mean favors
    urgency gating. Subjects whose cell was not fitted contribute no difference
    and are excluded by the shared inference helper. Both models are fitted to
    identical trials, so the difference is paired by construction; no
    multiplicity correction is applied across conditions.
    """
    urgency = fits.loc[fits["model"] == "urgency"]
    rows = []
    for condition, group in urgency.groupby("condition", sort=True):
        for criterion in ("aic", "bic"):
            contrast = _paired_contrast_from_differences(group[f"delta_{criterion}"])
            rows.append(
                {
                    "analysis": "ssm_model_comparison",
                    "condition": condition,
                    "criterion": criterion,
                    "test": "one_sample_vs_zero",
                    "n_subjects_favoring_urgency": contrast.pop("n_subjects_favoring_b"),
                    "n_subjects_favoring_ddm": contrast.pop("n_subjects_favoring_a"),
                    **contrast,
                }
            )
    return pd.DataFrame(rows)


def mechanistic_model_statistics(fits: pd.DataFrame) -> pd.DataFrame:
    """Compare every candidate model with the fixed-bound ``ddm`` baseline.

    The returned differences are candidate minus ``ddm`` (negative values
    favour the candidate), paired by subject and condition.
    """
    if fits.empty:
        return pd.DataFrame()
    baseline = fits.loc[fits["model"] == "ddm"].set_index(
        ["subject", "condition"]
    )
    rows = []
    for model in sorted(set(fits["model"]) - {"ddm"}):
        candidate = fits.loc[fits["model"] == model].set_index(
            ["subject", "condition"]
        )
        for condition in sorted(set(candidate.index.get_level_values("condition"))):
            candidate_condition = candidate.loc[
                candidate.index.get_level_values("condition") == condition
            ]
            baseline_condition = baseline.loc[
                baseline.index.get_level_values("condition") == condition
            ]
            common = baseline_condition.index.intersection(candidate_condition.index)
            for criterion in ("aic", "bic"):
                difference = (
                    candidate_condition.loc[common, criterion]
                    - baseline_condition.loc[common, criterion]
                )
                contrast = _paired_contrast_from_differences(difference)
                rows.append(
                    {
                        "analysis": "ssm_mechanistic_model_comparison",
                        "model": model,
                        "condition": condition,
                        "criterion": criterion,
                        "test": "one_sample_vs_zero",
                        "n_subjects_favoring_candidate": contrast.pop("n_subjects_favoring_b"),
                        "n_subjects_favoring_ddm": contrast.pop("n_subjects_favoring_a"),
                        **contrast,
                    }
                )
    return pd.DataFrame(rows)


def eligibility_audit(features: pd.DataFrame) -> pd.DataFrame:
    """Persist the exact trial counts entering a mechanistic fit.

    Counts are deliberately derived from the canonical flags rather than from
    model-specific rows.  This makes exclusions (never-started, lapses,
    non-task runs, missing/non-positive decision times and short token logs)
    visible without silently changing the project's primary eligibility rule.
    """
    require_columns(
        features,
        ["primary_analysis_eligible", "condition", "is_started", "has_choice", "dt_ms"],
    )
    condition = features["condition"].astype(str).str.lower()
    task = condition.isin({"fast", "slow"}).fillna(False).to_numpy(dtype=bool)
    started = features["is_started"].fillna(False).astype(bool).to_numpy()
    chosen = features["has_choice"].fillna(False).astype(bool).to_numpy()
    eligible = features["primary_analysis_eligible"].fillna(False).astype(bool).to_numpy()
    dt = pd.to_numeric(features["dt_ms"], errors="coerce")
    checks = {
        "all_feature_rows": np.ones(len(features), dtype=bool),
        "task_condition": task,
        "started_task": task & started,
        "chosen_task": task & started & chosen,
        "primary_analysis_eligible": eligible,
        "finite_dt": eligible & np.isfinite(dt.to_numpy(dtype=float)),
        "positive_dt_for_first_passage": eligible & np.isfinite(dt.to_numpy(dtype=float)) & (dt.to_numpy(dtype=float) > 0),
    }
    previous = np.ones(len(features), dtype=bool)
    rows = []
    for criterion, mask in checks.items():
        mask = np.asarray(mask, dtype=bool)
        retained = previous & mask
        retained_subjects = features.loc[retained, "subject"].nunique() if "subject" in features else np.nan
        retained_cells = features.loc[retained, ["subject", "condition"]].drop_duplicates().shape[0] if {"subject", "condition"}.issubset(features.columns) else np.nan
        rows.append({
            "criterion": criterion,
            "n_rows": int(mask.sum()),
            "n_retained_cumulative": int(retained.sum()),
            "n_excluded_at_step": int(previous.sum() - retained.sum()),
            "retention_fraction_cumulative": float(retained.mean()) if len(retained) else float("nan"),
            "n_subjects_retained": int(retained_subjects) if np.isfinite(retained_subjects) else np.nan,
            "n_subject_condition_cells_retained": int(retained_cells) if np.isfinite(retained_cells) else np.nan,
        })
        previous = retained
    # Short logs are retained by the project's primary eligibility flag, but
    # they cannot support the validated 15-row design-alignment derivative.
    # Record this as a diagnostic rather than silently applying a new exclusion
    # to the mechanistic fit.  This makes the distinction auditable in the
    # output without changing the project's prespecified trial population.
    if "token_log_short" in features:
        short = features["token_log_short"].fillna(False).astype(bool).to_numpy()
        rows.append({
            "criterion": "diagnostic_short_token_log",
            "n_rows": int(short.sum()),
            "n_retained_cumulative": int(previous.sum()),
            "n_excluded_at_step": 0,
            "retention_fraction_cumulative": float(previous.mean()) if len(previous) else float("nan"),
            "n_subjects_retained": int(features.loc[previous, "subject"].nunique()) if "subject" in features else np.nan,
            "n_subject_condition_cells_retained": int(features.loc[previous, ["subject", "condition"]].drop_duplicates().shape[0]) if {"subject", "condition"}.issubset(features.columns) else np.nan,
            "diagnostic_n_short": int(short.sum()),
        })
    return pd.DataFrame(rows)


def _paired_contrast_from_differences(differences: pd.Series) -> dict[str, object]:
    """Favouring counts, a 95% CI, and the one-sample-vs-zero test for an
    already-computed paired-difference series.

    Generic ``n_subjects_favoring_a`` (``differences > 0``) /
    ``n_subjects_favoring_b`` (``differences < 0``) keys: every call site in
    this package relabels them to its own domain (candidate/ddm,
    urgency/ddm, strict/primary, ...), exactly as :func:`_paired_score_contrast`
    already does for ``a``/``b`` in :func:`heldout_model_statistics`. This is
    the CI/favouring-count tail shared by every paired-contrast report here
    -- held-out and in-sample alike -- so it is defined in exactly one place.
    Never signals
    "no data" itself (``one_sample_statistics`` already returns an all-NaN,
    zero-count summary for an empty/all-non-finite series); a caller that
    needs to skip an entirely-empty group checks that before calling in,
    same as :func:`_paired_score_contrast` does.
    """
    differences = pd.Series(differences).replace([np.inf, -np.inf], np.nan)
    summary = one_sample_statistics(differences)
    n = int(summary["n_subjects"])
    if n > 1 and np.isfinite(summary["sem"]):
        half_width = float(stats.t.ppf(0.975, n - 1) * summary["sem"])
    else:
        half_width = float("nan")
    return {
        "n_subjects_favoring_a": int((differences > 0).sum()),
        "n_subjects_favoring_b": int((differences < 0).sum()),
        "ci95_low": float(summary["mean"] - half_width),
        "ci95_high": float(summary["mean"] + half_width),
        **summary,
    }


def near_upper_bound(fits: pd.DataFrame, parameter: str) -> pd.Series:
    """Per-row flag: `parameter` sits within 1% of its upper bound.

    Uses the fit's own recorded bounds when present, since the robustness grid
    deliberately widens them, and falls back to `PARAMETER_RANGES` for tables
    written before the bounds were persisted. A censored estimate is not a
    measurement, and every report that counts or marks one has to agree on
    what "censored" means -- so the rule lives here rather than being spelled
    out at each site.
    """
    values = pd.to_numeric(
        fits.get(parameter, pd.Series(np.nan, index=fits.index)), errors="coerce"
    )
    upper = pd.to_numeric(
        fits.get(
            f"{parameter}_upper_bound",
            pd.Series(PARAMETER_RANGES[parameter][1], index=fits.index),
        ),
        errors="coerce",
    )
    lower = pd.to_numeric(
        fits.get(
            f"{parameter}_lower_bound",
            pd.Series(PARAMETER_RANGES[parameter][0], index=fits.index),
        ),
        errors="coerce",
    )
    return (upper - values).le(0.01 * (upper - lower)) & values.notna()


def boundary_convergence_audit(fits: pd.DataFrame) -> pd.DataFrame:
    """Summarize convergence, boundary hits, and missing-information rates."""
    if fits.empty:
        return pd.DataFrame()
    rows = []
    for (condition, model), group in fits.groupby(["condition", "model"], sort=True):
        row = {
            "analysis": "ssm_boundary_convergence_audit",
            "condition": condition,
            "model": model,
            "n_cells": int(len(group)),
            "n_converged": int(group["converged"].fillna(False).astype(bool).sum()),
            "n_boundary_hit": int(group.get("boundary_hit", pd.Series(False, index=group.index)).fillna(False).astype(bool).sum()),
            "boundary_rate": float(group.get("boundary_hit", pd.Series(False, index=group.index)).fillna(False).astype(bool).mean()),
        }
        for parameter in MODEL_PARAMETERS.get(str(model), ()):
            se = pd.to_numeric(group.get(f"{parameter}_se", pd.Series(np.nan, index=group.index)), errors="coerce")
            row[f"{parameter}_se_missing"] = int(se.isna().sum())
            row[f"{parameter}_near_lower"] = int((pd.to_numeric(group.get(parameter, pd.Series(np.nan, index=group.index)), errors="coerce") - PARAMETER_RANGES[parameter][0]).abs().le(0.01 * (PARAMETER_RANGES[parameter][1] - PARAMETER_RANGES[parameter][0])).sum())
            row[f"{parameter}_near_upper"] = int((PARAMETER_RANGES[parameter][1] - pd.to_numeric(group.get(parameter, pd.Series(np.nan, index=group.index)), errors="coerce")).abs().le(0.01 * (PARAMETER_RANGES[parameter][1] - PARAMETER_RANGES[parameter][0])).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def urgency_condition_contrast(fits: pd.DataFrame) -> pd.DataFrame:
    """Test whether fitted urgency growth differs between Fast and Slow blocks.

    Cisek's account makes urgency the mechanism that carries time pressure, so
    the speed instruction should change how fast urgency grows. Cisek et al.
    2009 found exactly that in this task with a model-free proxy: the slope and
    intercept of evidence at decision against decision time both differed
    between fast and slow blocks.

    Returns
    -------
    pandas.DataFrame
        One row per urgency-model parameter, holding the paired Fast-minus-Slow
        contrast across subjects.

    Notes
    -----
    ``urgency_scale`` is the threshold over the urgency slope, so a *negative*
    Fast-minus-Slow difference is *faster*-rising urgency under time pressure.
    Every parameter is contrasted, not only the urgency ones: a shift in drift
    scale or non-decision time instead is the alternative account of the same
    speed-accuracy change, and it is only visible if reported. Subjects missing
    either condition's fit are dropped pairwise by the shared inference helper.
    """
    urgency = fits.loc[fits["model"] == "urgency"].set_index("subject")
    fast = urgency.loc[urgency["condition"] == "fast"]
    slow = urgency.loc[urgency["condition"] == "slow"]
    paired = fast.index.intersection(slow.index)
    rows = []
    for parameter in MODEL_PARAMETERS["urgency"]:
        rows.append(
            {
                "analysis": "ssm_urgency_condition_contrast",
                "parameter": parameter,
                "test": "paired_fast_minus_slow",
                **paired_subject_statistics(
                    fast.loc[paired, parameter], slow.loc[paired, parameter]
                ),
            }
        )
    return pd.DataFrame(rows)
