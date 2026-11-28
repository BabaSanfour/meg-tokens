"""Parameter and model recovery on data simulated from the fitted models."""

from __future__ import annotations

import hashlib
import json
from typing import Iterator, Mapping, NamedTuple, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from meg_tokens.behavior.trials import require_columns

from .fitting import _fit_many, _fit_one
from .models import (
    DEFAULT_SETTINGS,
    FIT_SEED,
    MECHANISTIC_MODELS,
    MODEL_PARAMETERS,
    FitSettings,
    _build_model,
    _lead_path,
)


def _synthetic_frame(
    model_name: str,
    values: dict[str, float],
    *,
    n_per_sequence: int,
    seed: int,
    lead_paths: tuple[tuple[int, ...], ...] | None = None,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> pd.DataFrame:
    """Generate a small synthetic frame from one known model.

    ``lead_paths`` are already in the correct-target frame.  Keeping this
    function ignorant of raw target labels prevents recovery from silently
    reorienting target-2 trials as if target 1 were correct.
    """
    lead_paths = lead_paths or tuple(
        _lead_path(sequence, correct_target=1)
        for sequence in (
            "111211121112111",
            "121212121212121",
            "211211211221122",
            "222122212221222",
        )
    )
    if any(
        not isinstance(path, tuple)
        or not path
        or any(not isinstance(value, (int, np.integer)) for value in path)
        for path in lead_paths
    ):
        raise TypeError("lead_paths must be non-empty tuples of integer leads")
    model = _build_model(model_name, 4.0, values, settings=settings)
    rows = []
    for sequence_index, path in enumerate(lead_paths):
        solution = model.solve(conditions={"lead_path": path})
        sampled = solution.resample(n_per_sequence, seed=seed + sequence_index)
        for times, correct in ((sampled.choice_upper, True), (sampled.choice_lower, False)):
            for index, time in enumerate(times):
                rows.append({
                    "rt": float(time),
                    "correct": int(correct),
                    "lead_path": path,
                    "trial_class": "synthetic",
                    "trial_id": f"synthetic-{model_name}-{sequence_index}-{correct}-{index}",
                })
    return pd.DataFrame(rows)


def _recovery_truth_values(
    model_name: str,
    *,
    repetition: int,
    repetitions: int,
    seed: int,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> tuple[dict[str, float], dict[str, float]]:
    """Construct deterministic interior, Latin-hypercube-like truths."""
    n_design = max(int(repetitions), 1)
    values: dict[str, float] = {}
    fractions: dict[str, float] = {}
    for parameter_index, parameter in enumerate(MODEL_PARAMETERS[model_name]):
        # A seeded permutation gives every parameter every interior stratum
        # exactly once when the production array covers all repetitions.  A
        # stable SHA seed avoids Python's process-randomized ``hash()`` and
        # keeps local/cluster truth points identical.
        permutation_seed = int.from_bytes(
            hashlib.sha256(
                f"{seed}:{model_name}:{parameter}".encode("utf-8")
            ).digest()[:8],
            "little",
        ) % (2**32)
        permutation = np.random.default_rng(permutation_seed).permutation(n_design)
        position = int(permutation[repetition])
        fraction = 0.2 + 0.6 * ((position + 0.5) / n_design)
        lower, upper = settings.parameter_ranges[parameter]
        values[parameter] = float(lower + fraction * (upper - lower))
        fractions[parameter] = float(fraction)
    return values, fractions


def fitted_truth_values(
    fits: pd.DataFrame,
    model_name: str,
    *,
    repetition: int,
    repetitions: int,
    seed: int,
) -> tuple[dict[str, float], dict[str, float | str]]:
    """Draw one truth point from the accepted fits themselves.

    Parameters
    ----------
    fits
        Accepted production fit table (``ssmcomparison``).
    model_name
        Model whose fitted cells supply the truth.
    repetition, repetitions
        Position in the truth design, and its total size.
    seed
        Base seed; the permutation is derived from it by SHA-256 so that
        local and cluster runs pick identical cells.

    Returns
    -------
    values
        Fitted parameter vector for one subject x condition cell.
    fractions
        Each truth's quantile within the fitted distribution of that
        parameter, the analogue of the hypercube's design fraction.
    provenance
        The cell the vector came from, recorded per row.

    Raises
    ------
    ValueError
        If no converged condition-specific cell exists for ``model_name``.

    Notes
    -----
    :func:`_recovery_truth_values` stratifies inside ``PARAMETER_RANGES``, the
    *optimizer bounds*, which do not overlap the region the data occupy --
    urgency ``drift_scale`` is fitted at 0.072-0.415 against truths drawn from
    1.0-4.0. A recovery study run there answers "are these models separable
    somewhere in parameter space", not "are they separable here", and only the
    second question bears on the Act 3 claim.

    Real fitted vectors are used rather than a hypercube rescaled to the
    fitted range because the parameters are correlated: a high ``drift_scale``
    with a low ``urgency_scale`` may be a combination no subject shows, and
    recovering it would say nothing about this cohort. Condition-specific
    cells (``fast``/``slow``) are the sampling unit -- ``condition == "all"``
    is a pooled refit of the same trials, so including it would double-count
    subjects.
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
    # Permuting once and indexing by repetition spreads the truth points over
    # distinct cells; the modulo only bites if the design asks for more
    # repetitions than there are fitted cells.
    permutation = np.random.default_rng(permutation_seed).permutation(len(ordered))
    row = ordered.iloc[int(permutation[int(repetition) % len(ordered)])]
    values = {parameter: float(row[parameter]) for parameter in parameters}
    fractions = {
        parameter: float((ordered[parameter] <= values[parameter]).mean())
        for parameter in parameters
    }
    provenance = {
        "source_subject": str(row["subject"]),
        "source_condition": str(row["condition"]),
        "source_n_trials": float(row.get("n_trials", np.nan)),
    }
    return values, fractions, provenance


class _TruthRun(NamedTuple):
    """One recovery truth point and the dataset simulated from it."""

    repetition: int
    design_repetitions: int
    true_model: str
    values: dict[str, float]
    fractions: dict[str, float]
    truth_source: str
    simulation_seed: int
    frame: pd.DataFrame


def _truth_runs(
    *,
    models: tuple[str, ...],
    repetitions: int,
    n_per_sequence: int,
    seed: int,
    representative_paths: tuple[tuple[int, ...], ...] | None,
    repetition_indices: Sequence[int] | None,
    truth_design_repetitions: int | None,
    truth_fits: pd.DataFrame | None,
    settings: FitSettings,
) -> Iterator[_TruthRun]:
    """Yield one simulated dataset per requested repetition and true model.

    ``repetition_indices`` lets a Slurm array run one truth point at a time.
    ``truth_design_repetitions`` keeps the Latin-hypercube-like design fixed
    across those independent tasks, so task 7 of a 12-point array has exactly
    the same truth and seed as repetition 7 of a local pooled run.

    Notes
    -----
    :func:`parameter_recovery` and :func:`model_recovery` both draw their
    truth points from here rather than each deriving their own, which is what
    makes them comparable: repetition 7 means one truth vector and one
    simulated dataset, not two that merely happen to agree while the seed
    arithmetic is copied correctly in both places. The two studies answer
    different questions about the same simulation, so a silent divergence
    between them would be invisible in either one alone.
    """
    # Not `or repetitions`: zero is falsy, so an explicit zero used to be
    # replaced by the local repetition count instead of being refused, and a
    # task would then have run against a design size nobody asked for.
    design_repetitions = int(
        repetitions if truth_design_repetitions is None else truth_design_repetitions
    )
    if design_repetitions < 1:
        raise ValueError("truth_design_repetitions must be positive")
    indices = tuple(
        range(int(repetitions))
        if repetition_indices is None
        else (int(index) for index in repetition_indices)
    )
    if any(index < 0 or index >= design_repetitions for index in indices):
        raise ValueError("repetition_indices must lie within the truth design")
    for repetition in indices:
        for true_model in models:
            if truth_fits is None:
                values, fractions = _recovery_truth_values(
                    true_model,
                    repetition=repetition,
                    repetitions=design_repetitions,
                    seed=seed,
                    settings=settings,
                )
                truth_source = {"truth_region": "parameter_range_hypercube"}
            else:
                values, fractions, truth_source = fitted_truth_values(
                    truth_fits,
                    true_model,
                    repetition=repetition,
                    repetitions=design_repetitions,
                    seed=seed,
                )
                truth_source = {"truth_region": "accepted_fit", **truth_source}
            simulation_seed = int(seed + repetition * 100)
            yield _TruthRun(
                repetition=repetition,
                design_repetitions=design_repetitions,
                true_model=true_model,
                values=values,
                fractions=fractions,
                truth_source=json.dumps(truth_source, sort_keys=True),
                simulation_seed=simulation_seed,
                frame=_synthetic_frame(
                    true_model,
                    values,
                    n_per_sequence=n_per_sequence,
                    seed=simulation_seed,
                    lead_paths=representative_paths,
                    settings=settings,
                ),
            )


def _fit_diagnostics(estimate: Mapping[str, object]) -> dict:
    """The per-fit audit trail both recovery studies record for every row."""
    return {
        "converged": bool(estimate.get("optimizer_success", False)),
        "optimizer_success": bool(estimate.get("optimizer_success", False)),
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
    *,
    models: tuple[str, ...] = MECHANISTIC_MODELS,
    repetitions: int = 4,
    n_per_sequence: int = 40,
    n_starts: int = 2,
    seed: int = FIT_SEED,
    representative_paths: tuple[tuple[int, ...], ...] | None = None,
    repetition_indices: Sequence[int] | None = None,
    truth_design_repetitions: int | None = None,
    truth_fits: pd.DataFrame | None = None,
    settings: FitSettings | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Recover known parameters from simulated trial paths.

    See :func:`_truth_runs` for the repetition-indexed array contract and
    :func:`fitted_truth_values` for what ``truth_fits`` changes. ``settings``
    govern both the simulation and the fits, :data:`DEFAULT_SETTINGS` when
    omitted. ``n_jobs`` worker processes run the fits (``1`` stays in this
    process); it changes the wall time only.
    """
    settings = DEFAULT_SETTINGS if settings is None else settings
    rows = []
    runs = list(_truth_runs(
        models=models,
        repetitions=repetitions,
        n_per_sequence=n_per_sequence,
        seed=seed,
        representative_paths=representative_paths,
        repetition_indices=repetition_indices,
        truth_design_repetitions=truth_design_repetitions,
        truth_fits=truth_fits,
        settings=settings,
    ))
    estimates = _recovery_fits(
        [(run.true_model, run.frame) for run in runs],
        n_starts=n_starts, settings=settings, n_jobs=n_jobs,
    )
    for run, estimate in zip(runs, estimates):
        for parameter in MODEL_PARAMETERS[run.true_model]:
            rows.append({
                "analysis": "ssm_parameter_recovery",
                "repetition": run.repetition,
                "true_model": run.true_model,
                "parameter": parameter,
                "true_value": run.values[parameter],
                "estimated_value": estimate.get(parameter, np.nan),
                "truth_design_index": run.repetition,
                "truth_design_repetitions": run.design_repetitions,
                "truth_design_fraction": run.fractions[parameter],
                "truth_source": run.truth_source,
                "simulation_seed": run.simulation_seed,
                "n_per_sequence": n_per_sequence,
                "n_starts": n_starts,
                "fit_seed": seed,
                "converged": bool(estimate.get("optimizer_success", False)),
                "boundary_hit": bool(estimate.get("boundary_hit", False)),
                **_fit_diagnostics(estimate),
            })
    return pd.DataFrame(rows)


def model_recovery(
    *,
    models: tuple[str, ...] = MECHANISTIC_MODELS,
    repetitions: int = 4,
    n_per_sequence: int = 40,
    n_starts: int = 2,
    seed: int = FIT_SEED,
    representative_paths: tuple[tuple[int, ...], ...] | None = None,
    repetition_indices: Sequence[int] | None = None,
    truth_design_repetitions: int | None = None,
    truth_fits: pd.DataFrame | None = None,
    settings: FitSettings | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Fit every candidate to data simulated from every candidate model.

    See :func:`_truth_runs` for the repetition-indexed array contract and
    :func:`fitted_truth_values` for what ``truth_fits`` changes. ``settings``
    govern both the simulation and the fits, :data:`DEFAULT_SETTINGS` when
    omitted. ``n_jobs`` worker processes run the fits (``1`` stays in this
    process); it changes the wall time only.
    """
    settings = DEFAULT_SETTINGS if settings is None else settings
    rows = []
    runs = list(_truth_runs(
        models=models,
        repetitions=repetitions,
        n_per_sequence=n_per_sequence,
        seed=seed,
        representative_paths=representative_paths,
        repetition_indices=repetition_indices,
        truth_design_repetitions=truth_design_repetitions,
        truth_fits=truth_fits,
        settings=settings,
    ))
    pairs = [(run, fitted_model) for run in runs for fitted_model in models]
    estimates = _recovery_fits(
        [(fitted_model, run.frame) for run, fitted_model in pairs],
        n_starts=n_starts, settings=settings, n_jobs=n_jobs,
    )
    for (run, fitted_model), estimate in zip(pairs, estimates):
        ll = float(estimate.get("log_likelihood", np.nan))
        rows.append({
            "analysis": "ssm_model_recovery",
            "repetition": run.repetition,
            "true_model": run.true_model,
            "fitted_model": fitted_model,
            "truth_design_index": run.repetition,
            "truth_design_repetitions": run.design_repetitions,
            "truth_design_fraction": json.dumps(run.fractions, sort_keys=True),
            "truth_source": run.truth_source,
            "simulation_seed": run.simulation_seed,
            "n_per_sequence": n_per_sequence,
            "n_starts": n_starts,
            "fit_seed": seed,
            "log_likelihood": ll,
            "bic": (
                len(MODEL_PARAMETERS[fitted_model]) * np.log(len(run.frame)) - 2 * ll
            ) if np.isfinite(ll) else np.nan,
            **_fit_diagnostics(estimate),
        })
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["selected_model"] = result.groupby(["repetition", "true_model"])["bic"].transform(lambda values: result.loc[values.index, "fitted_model"].iloc[int(np.nanargmin(values.to_numpy(dtype=float)))] if np.isfinite(values).any() else "")
    result["recovery_correct"] = result["selected_model"] == result["true_model"]
    return result


def _correlation_interval(
    correlation: float, n: int
) -> tuple[float, float]:
    """Fisher-z 95% interval for a Pearson correlation estimated from ``n``.

    Returns ``(nan, nan)`` below ``n = 4``, where the transform has no
    standard error to work with.
    """
    if not np.isfinite(correlation) or n < 4 or abs(correlation) >= 1.0:
        return float("nan"), float("nan")
    z = np.arctanh(correlation)
    half_width = stats.norm.ppf(0.975) / np.sqrt(n - 3)
    return float(np.tanh(z - half_width)), float(np.tanh(z + half_width))


def parameter_recovery_statistics(recovery: pd.DataFrame) -> pd.DataFrame:
    """Summarize parameter-recovery bias, error, and fit diagnostics.

    Notes
    -----
    Each ``correlation`` is estimated from a handful of recovery cases, so it
    is reported with a Fisher-z 95% interval
    (``correlation_ci95_low``/``correlation_ci95_high``) and the ``n`` behind
    it. At this sample size those intervals are wide enough to span most of the
    range, which is the point: recovery correlations must not be compared with
    one another, ranked, or quoted to three decimals as though they were
    precise. Read them as "recovers well" versus "does not", never as a
    measurement.
    """
    required = {
        "true_model", "parameter", "true_value", "estimated_value",
        "converged", "boundary_hit",
    }
    require_columns(recovery, sorted(required))
    rows = []
    for (true_model, parameter), group in recovery.groupby(
        ["true_model", "parameter"], sort=True
    ):
        true_value = pd.to_numeric(group["true_value"], errors="coerce")
        estimated = pd.to_numeric(group["estimated_value"], errors="coerce")
        finite = true_value.notna() & estimated.notna()
        errors = (estimated[finite] - true_value[finite]).to_numpy(dtype=float)
        if errors.size:
            correlation = (
                float(np.corrcoef(
                    true_value[finite].to_numpy(dtype=float),
                    estimated[finite].to_numpy(dtype=float),
                )[0, 1])
                if errors.size > 1
                and np.std(true_value[finite]) > 0
                and np.std(estimated[finite]) > 0
                else float("nan")
            )
            bias = float(np.mean(errors))
            rmse = float(np.sqrt(np.mean(errors ** 2)))
        else:
            correlation = bias = rmse = float("nan")
        ci_low, ci_high = _correlation_interval(correlation, int(finite.sum()))
        rows.append({
            "analysis": "ssm_parameter_recovery_summary",
            "true_model": true_model,
            "parameter": parameter,
            "n_recovery_cases": int(len(group)),
            "n_finite_estimates": int(finite.sum()),
            "bias": bias,
            "rmse": rmse,
            "correlation": correlation,
            "correlation_ci95_low": ci_low,
            "correlation_ci95_high": ci_high,
            "convergence_rate": float(
                group["converged"].fillna(False).astype(bool).mean()
            ),
            "boundary_rate": float(
                group["boundary_hit"].fillna(False).astype(bool).mean()
            ),
        })
    return pd.DataFrame(rows)


def model_recovery_confusion(recovery: pd.DataFrame) -> pd.DataFrame:
    """Return long-form selected-model counts/rates by true model."""
    require_columns(recovery, ["repetition", "true_model", "selected_model"])
    if recovery.empty:
        return pd.DataFrame()
    selected = recovery.drop_duplicates(
        ["repetition", "true_model"]
    )[["repetition", "true_model", "selected_model"]]
    true_models = sorted(set(recovery["true_model"].astype(str)))
    fitted_models = sorted(
        set(recovery["selected_model"].dropna().astype(str))
        | set(MECHANISTIC_MODELS)
    )
    rows = []
    for true_model in true_models:
        group = selected.loc[selected["true_model"].astype(str) == true_model]
        n_repetitions = int(len(group))
        counts = group["selected_model"].astype(str).value_counts()
        for fitted_model in fitted_models:
            count = int(counts.get(fitted_model, 0))
            rows.append({
                "analysis": "ssm_model_recovery_confusion",
                "true_model": true_model,
                "selected_model": fitted_model,
                "n_repetitions": n_repetitions,
                "n_selected": count,
                "selection_rate": float(count / n_repetitions)
                if n_repetitions else float("nan"),
            })
    return pd.DataFrame(rows)
