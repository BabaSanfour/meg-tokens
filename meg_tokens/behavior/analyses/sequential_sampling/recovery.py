"""Parameter and model recovery on data simulated from the fitted models.

Each truth is one accepted subject x condition fit, and its synthetic dataset
is that cell's own design: one simulated decision per real trial, on that
trial's token path, under the fit's horizon. Recovery is therefore asked in
the region the fits occupy and at the cell's trial count and path mix.
"""

from __future__ import annotations

import hashlib
import json
from typing import Iterator, Mapping, NamedTuple, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from meg_tokens.behavior.trials import require_columns, subject_condition_groups, task_trials

from .fitting import _decision_frame, _fit_many, _fit_one, limit_parameters
from .models import (
    DEFAULT_SETTINGS,
    FIT_SEED,
    MECHANISTIC_MODELS,
    MODEL_PARAMETERS,
    FitSettings,
    _build_model,
)

TRUTH_SUBSETS = ("all", "excluding_nested_limit")


def _synthetic_frame(
    model_name: str,
    values: dict[str, float],
    cell: pd.DataFrame,
    *,
    seed: int,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> pd.DataFrame:
    """Simulate one decision per trial of ``cell`` on that trial's lead path.

    Parameters
    ----------
    model_name, values
        The generating model and its parameters.
    cell
        Decision frame of the source cell (:func:`_decision_frame`).
    seed
        Seed of the first distinct path; path ``k`` (in sorted order) uses
        ``seed + k``.
    settings
        Horizon, filter time constant and solver step of the simulation.

    Returns
    -------
    pandas.DataFrame
        Columns ``rt``, ``correct``, ``lead_path``, ``trial_class`` and
        ``trial_id``. A draw that does not reach a threshold within the horizon
        is undecided and has no row, as a real trial without a response has
        none.
    """
    model = _build_model(model_name, values, settings=settings)
    rows = []
    counts = cell["lead_path"].value_counts()
    for index, path in enumerate(sorted(counts.index)):
        sampled = model.solve(conditions={"lead_path": path}).sample(
            int(counts[path]), seed=seed + index
        )
        for times, correct in ((sampled.choice_upper, 1), (sampled.choice_lower, 0)):
            rows.extend(
                {
                    "rt": float(time),
                    "correct": correct,
                    "lead_path": path,
                    "trial_class": "synthetic",
                    "trial_id": f"synthetic-{index}-{correct}-{number}",
                }
                for number, time in enumerate(times)
            )
    return pd.DataFrame(rows)


def fitted_truth_values(
    fits: pd.DataFrame,
    model_name: str,
    *,
    repetition: int,
    seed: int,
) -> tuple[dict[str, float], dict[str, float], dict[str, str]]:
    """Draw one truth point from the accepted fits themselves.

    Parameters
    ----------
    fits
        Accepted production fit table (``ssmcomparison``).
    model_name
        Model whose fitted cells supply the truth.
    repetition
        Position in the truth design.
    seed
        Base seed; the cell order is a permutation derived from it by SHA-256,
        so local and cluster runs pick identical cells.

    Returns
    -------
    values
        Fitted parameter vector of one subject x condition cell.
    quantiles
        Each truth's quantile within the fitted distribution of that
        parameter.
    provenance
        The source cell: ``source_subject`` and ``source_condition``.

    Raises
    ------
    ValueError
        If no converged condition-specific cell exists for ``model_name``.

    Notes
    -----
    Real fitted vectors are used, not a design over the optimizer bounds,
    because the parameters are correlated and the bounds extend far beyond
    the region the fits occupy. Condition-specific cells (``fast``/``slow``)
    are the sampling unit: ``all`` is a pooled refit of the same trials.
    Repetitions take distinct cells until every cell has been used.
    """
    cells = fits.loc[
        fits["converged"].astype(bool)
        & (fits["model"].astype(str) == model_name)
        & (fits["condition"].astype(str) != "all")
    ]
    parameters = MODEL_PARAMETERS[model_name]
    cells = cells.dropna(subset=list(parameters))
    if cells.empty:
        raise ValueError(f"no converged condition-specific fits for {model_name}")
    ordered = cells.sort_values(["subject", "condition"]).reset_index(drop=True)
    permutation_seed = int.from_bytes(
        hashlib.sha256(f"{seed}:{model_name}:truthcell".encode("utf-8")).digest()[:8],
        "little",
    ) % (2**32)
    permutation = np.random.default_rng(permutation_seed).permutation(len(ordered))
    row = ordered.iloc[int(permutation[int(repetition) % len(ordered)])]
    values = {parameter: float(row[parameter]) for parameter in parameters}
    quantiles = {
        parameter: float((ordered[parameter] <= values[parameter]).mean())
        for parameter in parameters
    }
    provenance = {
        "source_subject": str(row["subject"]),
        "source_condition": str(row["condition"]).lower(),
    }
    return values, quantiles, provenance


class _TruthRun(NamedTuple):
    """One recovery truth point and the dataset simulated from it."""

    repetition: int
    true_model: str
    values: dict[str, float]
    quantiles: dict[str, float]
    provenance: dict[str, str]
    nested: list[str]
    simulation_seed: int
    frame: pd.DataFrame


def _truth_runs(
    features: pd.DataFrame,
    fits: pd.DataFrame,
    *,
    models: Sequence[str],
    repetitions: int,
    repetition_indices: Sequence[int] | None,
    seed: int,
    settings: FitSettings,
) -> Iterator[_TruthRun]:
    """Yield one simulated dataset per requested repetition and true model.

    :func:`parameter_recovery` and :func:`model_recovery` both draw their
    truths and datasets here, so repetition ``k`` is one truth vector and one
    simulated dataset in both. ``repetition_indices`` lets an array task run
    one repetition of a ``repetitions``-long design.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    indices = range(repetitions) if repetition_indices is None else repetition_indices
    if any(not 0 <= int(index) < repetitions for index in indices):
        raise ValueError("repetition_indices must lie within the repetitions")
    cells = {
        (str(subject), condition): _decision_frame(selected)
        for subject, condition, selected in subject_condition_groups(task_trials(features))
    }
    for repetition in indices:
        for true_model in models:
            values, quantiles, provenance = fitted_truth_values(
                fits, true_model, repetition=int(repetition), seed=seed
            )
            cell = cells[(provenance["source_subject"], provenance["source_condition"])]
            simulation_seed = int(seed + int(repetition) * 100_000)
            yield _TruthRun(
                repetition=int(repetition),
                true_model=true_model,
                values=values,
                quantiles=quantiles,
                provenance=provenance,
                nested=limit_parameters(true_model, values, settings.parameter_ranges)[0],
                simulation_seed=simulation_seed,
                frame=_synthetic_frame(
                    true_model, values, cell, seed=simulation_seed, settings=settings
                ),
            )


def _run_columns(run: _TruthRun) -> dict[str, object]:
    """Truth and simulation columns shared by both recovery tables."""
    return {
        "repetition": run.repetition,
        "true_model": run.true_model,
        "truth_source": json.dumps(run.provenance, sort_keys=True),
        "truth_at_nested_limit": bool(run.nested),
        "truth_nested_parameters": ",".join(run.nested),
        "simulation_seed": run.simulation_seed,
        "n_simulated_trials": int(len(run.frame)),
    }


def _fit_diagnostics(estimate: Mapping[str, object]) -> dict:
    """The per-fit audit trail both recovery studies record for every row."""
    return {
        "converged": bool(estimate.get("optimizer_success", False)),
        "boundary_hit": bool(estimate.get("boundary_hit", False)),
        "best_start": int(estimate.get("best_start", -1)),
        "start_objectives": estimate.get("start_objectives", "{}"),
        "start_converged": estimate.get("start_converged", "{}"),
        "fit_error": estimate.get("fit_error", ""),
    }


def _recovery_fits(tasks, *, n_starts, settings, n_jobs):
    """Fit the recovery tasks, in this process or in ``n_jobs`` workers."""
    if n_jobs == 1:
        return [
            _fit_one(model, frame, n_starts=n_starts, compute_uncertainty=False, settings=settings)
            for model, frame in tasks
        ]
    return _fit_many(
        tasks, n_jobs=n_jobs, n_starts=n_starts, compute_uncertainty=False, settings=settings
    )


def parameter_recovery(
    features: pd.DataFrame,
    fits: pd.DataFrame,
    *,
    models: tuple[str, ...] = MECHANISTIC_MODELS,
    repetitions: int = 12,
    repetition_indices: Sequence[int] | None = None,
    n_starts: int = 3,
    seed: int = FIT_SEED,
    settings: FitSettings | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Refit each model to data simulated from its own fitted parameters.

    Parameters
    ----------
    features
        Canonical trial-feature table; supplies each source cell's trials.
    fits
        Accepted fit table supplying the truths (:func:`fitted_truth_values`).
    models
        Models to recover.
    repetitions, repetition_indices
        Size of the truth design, and the repetitions to run (all when
        omitted).
    n_starts, seed
        Differential-evolution starts and base seed, as in the primary fit.
    settings
        Settings of both simulation and fit; :data:`DEFAULT_SETTINGS` when
        omitted.
    n_jobs
        Worker processes for the fits (``1`` stays in this process).

    Returns
    -------
    pandas.DataFrame
        One row per repetition, model and parameter, with the true and
        recovered values, whether the truth sits at a nested limit
        (:data:`NESTED_LIMITS`) and the fit diagnostics.
    """
    settings = DEFAULT_SETTINGS if settings is None else settings
    runs = list(_truth_runs(
        features, fits, models=models, repetitions=repetitions,
        repetition_indices=repetition_indices, seed=seed, settings=settings,
    ))
    estimates = _recovery_fits(
        [(run.true_model, run.frame) for run in runs],
        n_starts=n_starts, settings=settings, n_jobs=n_jobs,
    )
    return pd.DataFrame([
        {
            "analysis": "ssm_parameter_recovery",
            **_run_columns(run),
            "parameter": parameter,
            "true_value": run.values[parameter],
            "estimated_value": estimate.get(parameter, np.nan),
            "truth_quantile": run.quantiles[parameter],
            "n_starts": n_starts,
            "fit_seed": seed,
            **_fit_diagnostics(estimate),
        }
        for run, estimate in zip(runs, estimates)
        for parameter in MODEL_PARAMETERS[run.true_model]
    ])


def model_recovery(
    features: pd.DataFrame,
    fits: pd.DataFrame,
    *,
    models: tuple[str, ...] = MECHANISTIC_MODELS,
    repetitions: int = 12,
    repetition_indices: Sequence[int] | None = None,
    n_starts: int = 3,
    seed: int = FIT_SEED,
    settings: FitSettings | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Fit every candidate to data simulated from every candidate.

    Parameters are those of :func:`parameter_recovery`, whose truths and
    datasets this shares repetition for repetition.

    Returns
    -------
    pandas.DataFrame
        One row per repetition, true model and fitted model, with the
        log-likelihood, AIC and BIC of the fit, and the model each criterion
        selects for that dataset (``selected_model`` by BIC,
        ``selected_model_aic`` by AIC).

    Notes
    -----
    Selection here is by in-sample information criteria, so it validates
    those criteria. The main model comparison uses held-out scores, which
    this study does not repeat.
    """
    settings = DEFAULT_SETTINGS if settings is None else settings
    runs = list(_truth_runs(
        features, fits, models=models, repetitions=repetitions,
        repetition_indices=repetition_indices, seed=seed, settings=settings,
    ))
    pairs = [(run, fitted_model) for run in runs for fitted_model in models]
    estimates = _recovery_fits(
        [(fitted_model, run.frame) for run, fitted_model in pairs],
        n_starts=n_starts, settings=settings, n_jobs=n_jobs,
    )
    rows = []
    for (run, fitted_model), estimate in zip(pairs, estimates):
        log_likelihood = float(estimate.get("log_likelihood", np.nan))
        n_parameters = len(MODEL_PARAMETERS[fitted_model])
        rows.append({
            "analysis": "ssm_model_recovery",
            **_run_columns(run),
            "fitted_model": fitted_model,
            "n_starts": n_starts,
            "fit_seed": seed,
            "log_likelihood": log_likelihood,
            "aic": 2 * n_parameters - 2 * log_likelihood,
            "bic": n_parameters * np.log(len(run.frame)) - 2 * log_likelihood,
            **_fit_diagnostics(estimate),
        })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    for criterion, column in (("bic", "selected_model"), ("aic", "selected_model_aic")):
        finite = result.loc[np.isfinite(result[criterion])]
        best = finite.loc[finite.groupby(["repetition", "true_model"])[criterion].idxmin()]
        selected = best.set_index(["repetition", "true_model"])["fitted_model"]
        result[column] = [
            selected.get(key, "") for key in zip(result["repetition"], result["true_model"])
        ]
    result["recovery_correct"] = result["selected_model"] == result["true_model"]
    result["recovery_correct_aic"] = result["selected_model_aic"] == result["true_model"]
    return result


def _subsets(frame: pd.DataFrame):
    """Yield every truth subset of a recovery table."""
    yield "all", frame
    yield "excluding_nested_limit", frame.loc[~frame["truth_at_nested_limit"].astype(bool)]


def parameter_recovery_statistics(recovery: pd.DataFrame) -> pd.DataFrame:
    """Summarize parameter-recovery bias, error, and fit diagnostics.

    Returns
    -------
    pandas.DataFrame
        One row per truth subset (all truths, and truths not at a nested
        limit), model and parameter: bias, RMSE, and the Pearson correlation
        of true and recovered values with its Fisher-z 95% interval.

    Notes
    -----
    Each correlation is estimated from a handful of recovery cases, so its
    interval is wide; read it as "recovers well" or "does not", not as a
    measurement to rank.
    """
    require_columns(
        recovery,
        ["true_model", "parameter", "true_value", "estimated_value", "converged",
         "boundary_hit", "truth_at_nested_limit"],
    )
    rows = []
    for subset, frame in _subsets(recovery):
        for (true_model, parameter), group in frame.groupby(["true_model", "parameter"], sort=True):
            true = pd.to_numeric(group["true_value"], errors="coerce").to_numpy(dtype=float)
            estimated = pd.to_numeric(group["estimated_value"], errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(true) & np.isfinite(estimated)
            errors = estimated[finite] - true[finite]
            correlation, low, high = np.nan, np.nan, np.nan
            if finite.sum() > 2 and np.ptp(true[finite]) > 0 and np.ptp(estimated[finite]) > 0:
                result = stats.pearsonr(true[finite], estimated[finite])
                interval = result.confidence_interval(0.95)
                correlation, low, high = result.statistic, interval.low, interval.high
            rows.append({
                "analysis": "ssm_parameter_recovery_summary",
                "truth_subset": subset,
                "true_model": true_model,
                "parameter": parameter,
                "n_recovery_cases": int(len(group)),
                "n_finite_estimates": int(finite.sum()),
                "bias": float(errors.mean()) if errors.size else np.nan,
                "rmse": float(np.sqrt(np.mean(errors**2))) if errors.size else np.nan,
                "correlation": float(correlation),
                "correlation_ci95_low": float(low),
                "correlation_ci95_high": float(high),
                "convergence_rate": float(group["converged"].astype(bool).mean()),
                "boundary_rate": float(group["boundary_hit"].astype(bool).mean()),
            })
    return pd.DataFrame(rows)


def model_recovery_confusion(recovery: pd.DataFrame) -> pd.DataFrame:
    """Selected-model counts and rates by true model, criterion and subset.

    Returns
    -------
    pandas.DataFrame
        One row per truth subset (all truths, and truths not at a nested
        limit), criterion (``bic``, ``aic``), true model and candidate model.
    """
    require_columns(
        recovery,
        ["repetition", "true_model", "selected_model", "selected_model_aic",
         "truth_at_nested_limit"],
    )
    if recovery.empty:
        return pd.DataFrame()
    datasets = recovery.drop_duplicates(["repetition", "true_model"])
    candidates = sorted(set(recovery["fitted_model"]) if "fitted_model" in recovery else MECHANISTIC_MODELS)
    rows = []
    for subset, frame in _subsets(datasets):
        for criterion, column in (("bic", "selected_model"), ("aic", "selected_model_aic")):
            for true_model, group in frame.groupby("true_model", sort=True):
                counts = group[column].astype(str).value_counts()
                for selected in candidates:
                    count = int(counts.get(selected, 0))
                    rows.append({
                        "analysis": "ssm_model_recovery_confusion",
                        "truth_subset": subset,
                        "criterion": criterion,
                        "true_model": true_model,
                        "selected_model": selected,
                        "n_repetitions": int(len(group)),
                        "n_selected": count,
                        "selection_rate": count / len(group),
                    })
    return pd.DataFrame(rows)
