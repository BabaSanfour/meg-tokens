"""Maximum-likelihood fits of the accumulator models and their comparison.

Per subject and condition fits with optimizer diagnostics and standard
errors, the in-sample information-criterion comparisons, the eligibility and
boundary audits, and the Fast-versus-Slow urgency contrast.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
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
    FitSettings,
    _build_model,
    base_model,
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


# Diagnostics of a fit that produced no estimate.
_NO_FIT: dict[str, object] = {
    "log_likelihood": float("nan"),
    "best_start": -1,
    "optimizer_success": False,
    "boundary_hit": False,
    "boundary_parameters": "",
    "nested_limit_parameters": "",
    "start_objectives": "{}",
    "start_converged": "{}",
    "start_messages": "{}",
    "fit_error": "",
}
_DIAGNOSTIC_COLUMNS = (
    "n_starts", *(name for name in _NO_FIT if name != "log_likelihood"),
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
    lowest finite objective wins and the earliest start breaks a tie. A start
    without a finite objective is not a candidate.
    """
    starts = sorted(starts, key=lambda result: result["start"])
    candidates = [
        result for result in starts
        if result["objective"] is not None and np.isfinite(result["objective"])
    ]
    fit_errors = [result["error"] for result in starts if result["error"]]
    if not candidates:
        return {**_NO_FIT, "n_starts": n_starts, "fit_error": " | ".join(fit_errors)}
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
    """Fit one accumulator with seeded multi-start maximum likelihood.

    Differential evolution is global but stochastic, so each start is seeded
    and every start's objective and termination message is kept with the
    best one (:func:`_finish_fit`).
    """
    starts = [
        _fit_start(model, frame, start, seed=seed, settings=settings)
        for start in range(max(1, int(n_starts)))
    ]
    return _finish_fit(
        model, frame, starts, n_starts=len(starts),
        compute_uncertainty=compute_uncertainty, settings=settings,
    )


def _fit_cost(model: str, frame: pd.DataFrame) -> float:
    """Rough relative cost of one fit, used only to order pool tasks.

    A likelihood solves the diffusion once per distinct token sequence;
    differential evolution's population grows with the number of parameters;
    a drift that depends on the state ``x`` is slower to solve.
    """
    state_dependent = base_model(model) not in ("ddm", "collapsing")
    return (
        len(MODEL_PARAMETERS[model])
        * (2.0 if state_dependent else 1.0)
        * max(int(frame["lead_path"].nunique()), 1)
    )


def _fit_tasks(
    tasks: Sequence[tuple[str, pd.DataFrame]],
    *,
    n_jobs: int,
    n_starts: int = 1,
    seed: int = FIT_SEED,
    compute_uncertainty: bool = True,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> list[dict[str, float | str | int | bool]]:
    """Fit every ``(model, frame)`` task, in this process or in a pool.

    ``n_jobs == 1`` fits in this process; otherwise every seeded start is its
    own pool task (``n_jobs`` workers, every CPU when negative), submitted
    most expensive first (:func:`_fit_cost`) so the workers stay busy to the
    end, and as soon as a fit's starts are back one more task picks its best
    start and computes the standard errors. Start ``k`` is seeded
    ``seed + k`` and the tie rule is that of :func:`_fit_one`, so the results
    are the same either way. Results come back in task order.
    """
    if n_jobs == 0:
        raise ValueError("n_jobs must not be zero")
    if n_jobs == 1:
        return [
            _fit_one(model, frame, n_starts=n_starts, seed=seed,
                     compute_uncertainty=compute_uncertainty, settings=settings)
            for model, frame in tasks
        ]
    n_starts = max(1, int(n_starts))
    order = sorted(range(len(tasks)), key=lambda position: -_fit_cost(*tasks[position]))
    results: list[dict] = [{} for _ in tasks]
    collected: list[list[dict[str, object]]] = [[] for _ in tasks]
    with ProcessPoolExecutor(max_workers=None if n_jobs < 0 else n_jobs) as pool:
        pending = {
            pool.submit(_fit_start, *tasks[position], start, seed=seed, settings=settings):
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
                    pending[pool.submit(
                        _finish_fit, *tasks[position], collected[position],
                        n_starts=n_starts, compute_uncertainty=compute_uncertainty,
                        settings=settings,
                    )] = ("finish", position)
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
    if conditions is not None and (
        not conditions or set(conditions).difference({"all", "fast", "slow"})
    ):
        raise ValueError(f"conditions must be from all/fast/slow, got {list(conditions)}")
    settings = DEFAULT_SETTINGS if settings is None else settings
    trials = task_trials(features)
    require_columns(
        trials,
        ["dt_ms", "isCorrect", "token_directions", "nCorrectChoice",
         "trial_class_name", "trial_id", "subject", "condition"],
    )
    cells = [
        (subject, condition, _decision_frame(selected))
        for subject, condition, selected in subject_condition_groups(trials)
        if conditions is None or condition in conditions
    ]
    tasks = [
        (index, model)
        for index, (_, _, frame) in enumerate(cells)
        if len(frame) >= MINIMUM_FIT_TRIALS
        for model in models
    ]
    fits = _fit_tasks(
        [(model, cells[index][2]) for index, model in tasks],
        n_jobs=n_jobs, n_starts=n_starts,
        compute_uncertainty=compute_uncertainty, settings=settings,
    )
    fitted = dict(zip(tasks, fits))
    parameter_columns = list(dict.fromkeys(
        column
        for model in models
        for name in MODEL_PARAMETERS[model]
        for column in (name, f"{name}_se")
    ))
    defaults = {**_NO_FIT, "n_starts": n_starts}
    fitted = {key: {**defaults, **fit} for key, fit in fitted.items()}
    not_fitted = {**defaults, "fit_error": "insufficient_trials"}
    rows = []
    for index, (subject, condition, frame) in enumerate(cells):
        criteria = {}
        log_n = np.log(len(frame)) if len(frame) else np.nan
        for model in models:
            n_parameters = len(MODEL_PARAMETERS[model])
            log_likelihood = fitted.get((index, model), not_fitted)["log_likelihood"]
            criteria[model] = {
                "aic": 2 * n_parameters - 2 * log_likelihood,
                "bic": n_parameters * log_n - 2 * log_likelihood,
            }
        for model in models:
            fit = fitted.get((index, model), not_fitted)
            rows.append({
                "subject": subject,
                "condition": condition,
                "model": model,
                "n_trials": int(len(frame)),
                "n_token_sequences": int(frame["lead_path"].nunique()),
                "n_parameters": len(MODEL_PARAMETERS[model]),
                "log_likelihood": fit["log_likelihood"],
                "t_dur_s": settings.t_dur_s,
                **criteria[model],
                "delta_aic": criteria[model]["aic"] - criteria["ddm"]["aic"],
                "delta_bic": criteria[model]["bic"] - criteria["ddm"]["bic"],
                "converged": bool(fit["optimizer_success"]),
                **{column: fit.get(column, float("nan")) for column in parameter_columns},
                **{column: fit[column] for column in _DIAGNOSTIC_COLUMNS},
            })
    return pd.DataFrame(rows)


def mechanistic_model_statistics(fits: pd.DataFrame) -> pd.DataFrame:
    """Compare every candidate model with the fixed-bound ``ddm`` baseline.

    Returns
    -------
    pandas.DataFrame
        One row per candidate, condition and criterion (AIC, BIC): a
        one-sample test of the per-subject candidate-minus-``ddm`` difference
        (``delta_aic``/``delta_bic`` of the same cell) against zero. Negative
        values favour the candidate. No multiplicity correction is applied.
    """
    rows = []
    candidates = fits.loc[fits["model"] != "ddm"] if not fits.empty else fits
    for (model, condition), group in candidates.groupby(["model", "condition"], sort=True):
        for criterion in ("aic", "bic"):
            contrast = _paired_contrast_from_differences(group[f"delta_{criterion}"])
            rows.append({
                "analysis": "ssm_mechanistic_model_comparison",
                "model": model,
                "condition": condition,
                "criterion": criterion,
                "test": "one_sample_vs_zero",
                "n_subjects_favoring_candidate": contrast.pop("n_subjects_favoring_b"),
                "n_subjects_favoring_ddm": contrast.pop("n_subjects_favoring_a"),
                **contrast,
            })
    return pd.DataFrame(rows)


def eligibility_audit(features: pd.DataFrame) -> pd.DataFrame:
    """Count the trials entering a mechanistic fit, one exclusion at a time.

    Counts come from the canonical flags rather than from model rows, so
    every exclusion (non-task runs, never-started trials, lapses, missing or
    non-positive decision times) is visible. Short token logs are retained by
    the primary eligibility rule and reported as a diagnostic row only.
    """
    require_columns(
        features,
        ["subject", "condition", "primary_analysis_eligible", "is_started", "has_choice", "dt_ms"],
    )

    def flag(column: str) -> np.ndarray:
        return features[column].fillna(False).astype(bool).to_numpy()

    task = features["condition"].astype(str).str.lower().isin({"fast", "slow"}).to_numpy()
    dt = pd.to_numeric(features["dt_ms"], errors="coerce").to_numpy(dtype=float)
    eligible = flag("primary_analysis_eligible")
    checks = {
        "all_feature_rows": np.ones(len(features), dtype=bool),
        "task_condition": task,
        "started_task": task & flag("is_started"),
        "chosen_task": task & flag("is_started") & flag("has_choice"),
        "primary_analysis_eligible": eligible,
        "finite_dt": eligible & np.isfinite(dt),
        "positive_dt_for_first_passage": eligible & (dt > 0),
    }

    def retained_counts(retained: np.ndarray) -> dict[str, object]:
        kept = features.loc[retained]
        return {
            "n_retained_cumulative": int(retained.sum()),
            "retention_fraction_cumulative": float(retained.mean()) if len(retained) else np.nan,
            "n_subjects_retained": int(kept["subject"].nunique()),
            "n_subject_condition_cells_retained": int(len(kept[["subject", "condition"]].drop_duplicates())),
        }

    previous = np.ones(len(features), dtype=bool)
    rows = []
    for criterion, mask in checks.items():
        retained = previous & mask
        rows.append({
            "criterion": criterion,
            "n_rows": int(mask.sum()),
            "n_excluded_at_step": int(previous.sum() - retained.sum()),
            **retained_counts(retained),
        })
        previous = retained
    if "token_log_short" in features:
        short = int(flag("token_log_short").sum())
        rows.append({
            "criterion": "diagnostic_short_token_log",
            "n_rows": short,
            "n_excluded_at_step": 0,
            **retained_counts(previous),
            "diagnostic_n_short": short,
        })
    return pd.DataFrame(rows)


def _paired_contrast_from_differences(differences: pd.Series) -> dict[str, object]:
    """One-sample test of paired differences against zero, with a 95% t CI.

    ``n_subjects_favoring_a`` counts positive and ``n_subjects_favoring_b``
    negative differences; each caller renames them for its own contrast.
    Non-finite differences are dropped.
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


def near_limit(fits: pd.DataFrame, parameter: str, side: str = "upper") -> pd.Series:
    """Per-row flag: ``parameter`` sits at its ``"lower"`` or ``"upper"`` limit.

    The limit rule is :func:`_at_limit`. Each row's own recorded range
    (``<parameter>_lower_bound``/``_upper_bound``, which the robustness grid
    writes) is used when present, :data:`PARAMETER_RANGES` otherwise.
    """
    def column(name: str, default: float) -> pd.Series:
        return pd.to_numeric(fits.get(name, pd.Series(default, index=fits.index)), errors="coerce")

    values = column(parameter, np.nan)
    lower = column(f"{parameter}_lower_bound", PARAMETER_RANGES[parameter][0])
    upper = column(f"{parameter}_upper_bound", PARAMETER_RANGES[parameter][1])
    return _at_limit(values, lower, upper, side) & values.notna()


def near_upper_bound(fits: pd.DataFrame, parameter: str) -> pd.Series:
    """Per-row flag: ``parameter`` sits at its upper limit (censored)."""
    return near_limit(fits, parameter, "upper")


def boundary_convergence_audit(fits: pd.DataFrame) -> pd.DataFrame:
    """Summarize convergence, range-limit hits and missing standard errors."""
    rows = []
    for (condition, model), group in fits.groupby(["condition", "model"], sort=True):
        boundary = group["boundary_hit"].fillna(False).astype(bool)
        row = {
            "analysis": "ssm_boundary_convergence_audit",
            "condition": condition,
            "model": model,
            "n_cells": int(len(group)),
            "n_converged": int(group["converged"].fillna(False).astype(bool).sum()),
            "n_boundary_hit": int(boundary.sum()),
            "boundary_rate": float(boundary.mean()),
        }
        for parameter in MODEL_PARAMETERS.get(str(model), ()):
            se = pd.to_numeric(
                group.get(f"{parameter}_se", pd.Series(np.nan, index=group.index)),
                errors="coerce",
            )
            row[f"{parameter}_se_missing"] = int(se.isna().sum())
            row[f"{parameter}_near_lower"] = int(near_limit(group, parameter, "lower").sum())
            row[f"{parameter}_near_upper"] = int(near_limit(group, parameter, "upper").sum())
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
    Only converged fits enter. Both multiplicative-urgency models are
    contrasted, with the token lead (``urgency``) and with the log odds of
    winning (``urgency_logodds``); ``model`` names the one each row belongs to.
    """
    rows = []
    for model in ("urgency", "urgency_logodds"):
        selected = fits.loc[fits["model"] == model]
        if "converged" in selected:
            selected = selected.loc[selected["converged"].astype(bool)]
        selected = selected.set_index("subject")
        fast = selected.loc[selected["condition"] == "fast"]
        slow = selected.loc[selected["condition"] == "slow"]
        paired = fast.index.intersection(slow.index)
        if paired.empty:
            continue
        for parameter in MODEL_PARAMETERS[model]:
            rows.append(
                {
                    "analysis": "ssm_urgency_condition_contrast",
                    "model": model,
                    "parameter": parameter,
                    "test": "paired_fast_minus_slow",
                    **paired_subject_statistics(
                        fast.loc[paired, parameter], slow.loc[paired, parameter]
                    ),
                }
            )
    return pd.DataFrame(rows)
