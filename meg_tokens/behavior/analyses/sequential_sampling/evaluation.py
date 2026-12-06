"""Checks of the fitted models beyond the in-sample comparison.

Held-out evaluation and its statistics, absolute fit of the decision-time
distributions, robustness refits, and fitted time courses and trial predictions.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
from itertools import combinations, permutations

import numpy as np
import pandas as pd

from meg_tokens.behavior.trials import (
    require_columns,
    subject_condition_groups,
    task_trials,
)

from .fitting import (
    _DIAGNOSTIC_COLUMNS,
    _NO_FIT,
    _decision_frame,
    _fit_tasks,
    _paired_contrast_from_differences,
    _sample,
    fit_sequential_sampling_models,
    near_limit,
    near_upper_bound,
    urgency_condition_contrast,
)
from .models import (
    DEFAULT_SETTINGS,
    FIT_N_STARTS,
    MECHANISTIC_MODELS,
    MINIMUM_FIT_TRIALS,
    MODEL_PARAMETERS,
    NONDECISION_FLOOR_S,
    PARAMETER_RANGES,
    ROBUSTNESS_CONFIGURATIONS,
    TIME_COURSE_STEP_S,
    FitSettings,
    _build_model,
    _mean_decision_variable,
)


def _heldout_splits(trials: pd.DataFrame, folds: int):
    """Yield ``(subject, condition, fold, train, test)`` for every cell.

    Fold assignment is deterministic and stratified by observed response: the
    trials of each response are ordered by a hash of their identifier and
    dealt round-robin into the folds, so a trial's fold does not depend on
    row order or on which other subjects are in the table.
    """
    for subject, condition, selected in subject_condition_groups(trials):
        frame = _decision_frame(selected)
        digest = frame["trial_id"].map(
            lambda trial: hashlib.sha1(trial.encode("utf-8")).hexdigest()
        )
        fold_of = (digest.groupby(frame["correct"]).rank(method="first") - 1).astype(int) % folds
        for fold in range(folds):
            yield subject, condition, fold, frame.loc[fold_of != fold], frame.loc[fold_of == fold]


def _density_quantiles(times, density, dt: float, quantiles) -> list[float]:
    """Quantiles of a first-passage density on the solver grid.

    Evaluates the cumulative sum at each bin centre, matching PyDDM's
    nearest-bin likelihood convention (``LossLikelihood``).
    """
    density = np.asarray(density, dtype=float)
    mass = float(np.sum(density) * dt)
    if mass <= 0:
        return [float("nan")] * len(quantiles)
    cumulative = (np.cumsum(density) - 0.5 * density) * dt / mass
    return [float(np.interp(q, cumulative, times)) for q in quantiles]


_HELDOUT_COLUMNS = (
    "subject", "condition", "model", "fold", "n_train", "n_test",
    "heldout_log_likelihood", "heldout_log_likelihood_per_trial",
    "observed_accuracy", "predicted_accuracy", "observed_mean_rt_s",
    "observed_q50_rt_s", "observed_q90_rt_s", "predicted_q50_rt_s",
    "predicted_q90_rt_s", *_DIAGNOSTIC_COLUMNS, "converged",
)


def heldout_model_evaluation(
    features: pd.DataFrame,
    *,
    models: tuple[str, ...] = MECHANISTIC_MODELS,
    folds: int = 2,
    n_starts: int = FIT_N_STARTS,
    settings: FitSettings | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Fit each model on deterministic folds and score the held-out fold.

    Fold assignment is deterministic and response-stratified within each
    subject/condition cell (:func:`_heldout_splits`). Held-out trials are
    scored with PyDDM's ``Solution.evaluate`` under ``settings.t_dur_s``;
    ``predicted_accuracy`` conditions on a decision within the horizon.
    """
    if folds < 2:
        raise ValueError("folds must be at least 2")
    settings = DEFAULT_SETTINGS if settings is None else settings
    trials = task_trials(features)
    require_columns(
        trials,
        ["dt_ms", "isCorrect", "token_directions", "nCorrectChoice", "trial_class_name",
         "trial_id", "subject", "condition"],
    )
    splits = list(_heldout_splits(trials, folds))
    keys, tasks = [], []
    for subject, condition, fold, train, test in splits:
        if len(train) >= MINIMUM_FIT_TRIALS and not test.empty:
            for model_name in models:
                keys.append((subject, condition, fold, model_name))
                tasks.append((model_name, train))
    fits = dict(zip(
        keys,
        _fit_tasks(
            tasks, n_jobs=n_jobs, n_starts=n_starts, compute_uncertainty=False, settings=settings
        ),
    ))
    rows = []
    for subject, condition, fold, train, test in splits:
        observed = test["rt"].to_numpy(dtype=float)
        cell = {
            "subject": subject,
            "condition": condition,
            "fold": fold,
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "observed_accuracy": float(test["correct"].mean()) if observed.size else np.nan,
            "observed_mean_rt_s": float(observed.mean()) if observed.size else np.nan,
            "observed_q50_rt_s": float(np.quantile(observed, 0.5)) if observed.size else np.nan,
            "observed_q90_rt_s": float(np.quantile(observed, 0.9)) if observed.size else np.nan,
        }
        for model_name in models:
            fit = fits.get((subject, condition, fold, model_name))
            row = {**_NO_FIT, "n_starts": n_starts, **(fit or {}), **cell,
                   "model": model_name, "converged": False}
            if fit is None:
                rows.append({**row, "fit_error": "insufficient_train_or_test_trials"})
                continue
            if not fit["optimizer_success"]:
                rows.append({**row, "fit_error": fit["fit_error"] or "optimizer_not_converged"})
                continue
            _sample(test, settings)  # the horizon check
            model = _build_model(
                model_name,
                {name: float(fit[name]) for name in MODEL_PARAMETERS[model_name]},
                settings=settings,
            )
            solutions = {
                path: model.solve(conditions={"lead_path": path})
                for path in test["lead_path"].unique()
            }
            with np.errstate(divide="ignore"):
                log_scores = np.log([
                    solutions[path].evaluate(rt, "correct" if correct else "error")
                    for path, rt, correct in zip(test["lead_path"], test["rt"], test["correct"])
                ])
            accuracy = np.array([_decided_accuracy(solutions[path]) for path in test["lead_path"]])
            density = sum(
                weight * (np.asarray(solutions[path].pdf("correct"))
                          + np.asarray(solutions[path].pdf("error")))
                for path, weight in test["lead_path"].value_counts(normalize=True).items()
            )
            q50, q90 = _density_quantiles(model.t_domain(), density, model.dt, (0.5, 0.9))
            rows.append({
                **row,
                "heldout_log_likelihood": float(log_scores.sum()),
                "heldout_log_likelihood_per_trial": float(log_scores.sum() / len(test)),
                "predicted_accuracy": float(accuracy.mean()),
                "predicted_q50_rt_s": q50,
                "predicted_q90_rt_s": q90,
                "converged": True,
            })
    return pd.DataFrame(rows, columns=list(_HELDOUT_COLUMNS))


def _heldout_subject_scores(heldout: pd.DataFrame) -> pd.DataFrame:
    """Held-out score per subject, condition and model.

    The score is the summed fold log-likelihood over the summed held-out
    trial count, that is fold means weighted by ``n_test``. Every held-out
    comparison uses it, so the inferential unit is the subject, not a fold or
    a trial.
    """
    require_columns(heldout, ["subject", "condition", "model", "heldout_log_likelihood", "n_test"])
    frame = heldout.assign(
        ll=pd.to_numeric(heldout["heldout_log_likelihood"], errors="coerce"),
        n=pd.to_numeric(heldout["n_test"], errors="coerce"),
    )
    frame = frame.loc[np.isfinite(frame["ll"]) & (frame["n"] > 0)]
    totals = frame.groupby(["subject", "condition", "model"], as_index=False)[["ll", "n"]].sum()
    return totals.assign(score=totals["ll"] / totals["n"])[["subject", "condition", "model", "score"]]


def heldout_pairwise_subject_differences(
    heldout: pd.DataFrame, *, condition: str = "all"
) -> pd.DataFrame:
    """Per-subject held-out score differences for every ordered model pair.

    One row per subject and ordered pair, with ``difference`` = ``model_a``
    minus ``model_b`` in per-trial held-out log-likelihood (positive favours
    ``model_a``), from the same subject scores the group tests use
    (:func:`_heldout_subject_scores`).
    """
    scores = _heldout_subject_scores(heldout)
    wide = scores.loc[scores["condition"].astype(str) == condition].pivot(
        index="subject", columns="model", values="score"
    )
    return pd.DataFrame(
        [
            {"subject": subject, "condition": condition, "model_a": model_a,
             "model_b": model_b, "difference": float(value)}
            for model_a, model_b in permutations(sorted(wide.columns), 2)
            for subject, value in (wide[model_a] - wide[model_b]).items()
        ],
        columns=["subject", "condition", "model_a", "model_b", "difference"],
    )


def heldout_pairwise_model_statistics(
    heldout: pd.DataFrame, *, baseline: str | None = None
) -> pd.DataFrame:
    """Compare held-out scores between models, one paired test per pair.

    Every unordered pair of models is tested, or, with ``baseline``, every
    model against it. The difference is ``model_a`` minus ``model_b`` in
    per-trial held-out log-likelihood per subject, so positive favours
    ``model_a``; each test is one-sample against zero, per condition.
    """
    scores = _heldout_subject_scores(heldout)
    wide = scores.pivot_table(index=["condition", "subject"], columns="model", values="score")
    models = sorted(wide.columns)
    if baseline is None:
        pairs = list(combinations(models, 2))
    else:
        pairs = [(model, baseline) for model in models if model != baseline and baseline in models]
    rows = []
    for model_a, model_b in pairs:
        for condition, group in wide.groupby(level="condition", sort=True):
            differences = (group[model_a] - group[model_b]).replace([np.inf, -np.inf], np.nan).dropna()
            if differences.empty:
                continue
            contrast = _paired_contrast_from_differences(differences)
            rows.append({
                "analysis": "ssm_heldout_pairwise_comparison",
                "model_a": model_a,
                "model_b": model_b,
                "condition": condition,
                "criterion": "heldout_log_likelihood_per_trial",
                "test": "one_sample_vs_zero",
                "direction": "a_minus_b_positive_favors_model_a",
                "n_subjects_favoring_model_a": contrast.pop("n_subjects_favoring_a"),
                "n_subjects_favoring_model_b": contrast.pop("n_subjects_favoring_b"),
                **contrast,
            })
    return pd.DataFrame(rows)


def heldout_model_statistics(heldout: pd.DataFrame) -> pd.DataFrame:
    """Compare every candidate's held-out score with the fixed-bound ``ddm``.

    The ``ddm`` rows of :func:`heldout_pairwise_model_statistics`, with the
    candidate in ``model``. Positive candidate-minus-``ddm`` values favour the
    candidate.
    """
    table = heldout_pairwise_model_statistics(heldout, baseline="ddm")
    if table.empty:
        return table
    return table.drop(columns="model_b").rename(columns={
        "model_a": "model",
        "n_subjects_favoring_model_a": "n_subjects_favoring_candidate",
        "n_subjects_favoring_model_b": "n_subjects_favoring_ddm",
    }).assign(
        analysis="ssm_heldout_model_comparison",
        direction="candidate_minus_ddm_positive_favors_candidate",
    )


# Upper limits that the ``expanded_bounds`` robustness refit doubles; the
# robustness summary counts fits still near each of these limits.
_EXPANDED_UPPER_PARAMETERS = (
    "urgency_scale", "urgency_onset_s", "collapse_rate", "bound", "drift_scale", "leak_gain",
)


def fitted_distribution_check_statistics(checks: pd.DataFrame) -> pd.DataFrame:
    """Summarize absolute fit: observed minus predicted RT at each quantile."""
    required = {
        "condition", "model", "trial_class", "outcome", "quantile",
        "observed_rt_s", "predicted_rt_s",
    }
    require_columns(checks, sorted(required))
    frame = checks.copy()
    for column in ("observed_rt_s", "predicted_rt_s"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["residual_s"] = frame["observed_rt_s"] - frame["predicted_rt_s"]
    rows = []
    # ``trial_class`` carries its own pooled ``all`` level, so it has to be
    # part of the key: collapsing over it would average the pooled row
    # together with the class rows that already compose it.
    grouping = ["condition", "model", "trial_class", "outcome", "quantile"]
    for keys, group in frame.groupby(grouping, sort=True):
        # The observed and predicted means use the same participants as the
        # residual: a participant with no trials of this outcome in this class
        # has no observed quantile, and keeping their predicted one would make
        # the two means disagree with the mean residual.
        group = group.loc[np.isfinite(group["residual_s"])]
        residuals = group.groupby("subject")["residual_s"].mean().dropna()
        if residuals.empty:
            continue
        rows.append({
            "analysis": "ssm_fitted_distribution_check_summary",
            **dict(zip(grouping, keys)),
            "n_subjects": int(len(residuals)),
            "mean_observed_rt_s": float(group["observed_rt_s"].mean()),
            "mean_predicted_rt_s": float(group["predicted_rt_s"].mean()),
            "mean_residual_s": float(residuals.mean()),
            **_paired_contrast_from_differences(residuals),
        })
    return pd.DataFrame(rows)


def robustness_settings(configuration: str) -> FitSettings:
    """Fit settings for one named robustness configuration."""
    ranges = dict(PARAMETER_RANGES)
    if configuration == "expanded_bounds":
        for parameter in _EXPANDED_UPPER_PARAMETERS:
            lower, upper = ranges[parameter]
            ranges[parameter] = (lower, 2.0 * upper)
    if configuration == "nondecision_below_zero":
        ranges["nondecision_s"] = (NONDECISION_FLOOR_S, ranges["nondecision_s"][1])
    step = 2 * DEFAULT_SETTINGS.solver_step_s if configuration == "solver_20ms" else DEFAULT_SETTINGS.solver_step_s
    return replace(DEFAULT_SETTINGS, solver_step_s=step, parameter_ranges=ranges)


def robustness_grid(
    features: pd.DataFrame,
    *,
    n_jobs: int = 1,
    n_starts: int = FIT_N_STARTS,
    configurations: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Refit the model set under each requested robustness configuration."""
    wanted = tuple(configurations or ROBUSTNESS_CONFIGURATIONS)
    unknown = set(wanted).difference(ROBUSTNESS_CONFIGURATIONS)
    if unknown:
        raise ValueError(f"unknown robustness configurations: {sorted(unknown)}")
    tables = []
    for name in ROBUSTNESS_CONFIGURATIONS:
        if name not in wanted:
            continue
        settings = robustness_settings(name)
        fits = fit_sequential_sampling_models(
            features, n_jobs=n_jobs, n_starts=n_starts,
            compute_uncertainty=False, settings=settings,
        )
        fits.insert(0, "analysis", "ssm_robustness_grid")
        fits.insert(1, "configuration", name)
        fits["solver_step_s"] = settings.solver_step_s
        for parameter, (lower, upper) in settings.parameter_ranges.items():
            fits[f"{parameter}_lower_bound"] = lower
            fits[f"{parameter}_upper_bound"] = upper
        tables.append(fits)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def robustness_statistics(
    robustness: pd.DataFrame,
    *,
    baseline_configuration: str = "baseline",
) -> pd.DataFrame:
    """Summarize the robustness refits.

    Returns
    -------
    pandas.DataFrame
        ``ssm_robustness_summary``: per configuration, condition and model,
        convergence and limit counts and the one-sample test of
        ``delta_bic``. ``ssm_robustness_paired_sensitivity``: the per-subject
        change of ``delta_bic`` from the baseline configuration.
        ``ssm_robustness_parameter_contrast``: the Fast-minus-Slow urgency
        parameter contrast under each configuration, with the number of cells
        at the upper limit (``expanded_bounds`` removes that censoring).
    """
    require_columns(
        robustness,
        ["configuration", "subject", "condition", "model", "delta_bic", "converged", "boundary_hit"],
    )
    rows = []
    for (configuration, condition, model), group in robustness.groupby(
        ["configuration", "condition", "model"], sort=True
    ):
        contrast = _paired_contrast_from_differences(pd.to_numeric(group["delta_bic"], errors="coerce"))
        censored = {
            parameter: near_upper_bound(group, parameter)
            for parameter in _EXPANDED_UPPER_PARAMETERS
        }
        converged = group["converged"].fillna(False).astype(bool)
        boundary = group["boundary_hit"].fillna(False).astype(bool)
        rows.append({
            "analysis": "ssm_robustness_summary",
            "configuration": configuration,
            "condition": condition,
            "model": model,
            "criterion": "delta_bic",
            "n_subjects": int(group["subject"].nunique()),
            "n_converged": int(converged.sum()),
            "convergence_rate": float(converged.mean()),
            "n_boundary_hit": int(boundary.sum()),
            "boundary_rate": float(boundary.mean()),
            **{f"{parameter}_near_upper": int(flag.sum()) for parameter, flag in censored.items()},
            "n_targeted_near_upper": int(pd.concat(censored, axis=1).any(axis=1).sum()),
            "nondecision_s_near_lower": int(near_limit(group, "nondecision_s", "lower").sum()),
            "n_subjects_favoring_candidate": contrast.pop("n_subjects_favoring_b"),
            "n_subjects_favoring_ddm": contrast.pop("n_subjects_favoring_a"),
            **contrast,
        })
    keys = ["subject", "condition", "model"]
    baseline = robustness.loc[
        robustness["configuration"] == baseline_configuration, [*keys, "delta_bic"]
    ]
    paired = robustness.loc[
        robustness["configuration"] != baseline_configuration, ["configuration", *keys, "delta_bic"]
    ].merge(baseline, on=keys, suffixes=("", "_baseline"))
    for (configuration, condition, model), group in paired.groupby(
        ["configuration", "condition", "model"], sort=True
    ):
        differences = (
            pd.to_numeric(group["delta_bic"], errors="coerce")
            - pd.to_numeric(group["delta_bic_baseline"], errors="coerce")
        ).replace([np.inf, -np.inf], np.nan).dropna()
        contrast = _paired_contrast_from_differences(differences)
        rows.append({
            "analysis": "ssm_robustness_paired_sensitivity",
            "configuration": configuration,
            "condition": condition,
            "model": model,
            "criterion": "delta_bic_change_vs_baseline",
            "n_subjects": int(len(differences)),
            # Sign of the change in delta_bic: negative means the candidate
            # gains against ddm under this configuration.
            "n_subjects_change_negative": contrast.pop("n_subjects_favoring_b"),
            "n_subjects_change_positive": contrast.pop("n_subjects_favoring_a"),
            **contrast,
        })
    # A table without the urgency parameters (criterion columns only) has no
    # parameter contrast.
    has_parameters = set(MODEL_PARAMETERS["urgency"]).issubset(robustness.columns)
    for configuration, group in (
        robustness.groupby("configuration", sort=True) if has_parameters else []
    ):
        urgency_cells = group.loc[
            (group["model"] == "urgency") & group["condition"].isin(["fast", "slow"])
        ]
        for row in urgency_condition_contrast(urgency_cells).to_dict("records"):
            parameter = str(row["parameter"])
            rows.append({
                "analysis": "ssm_robustness_parameter_contrast",
                "configuration": configuration,
                "condition": "fast_minus_slow",
                "model": "urgency",
                "criterion": parameter,
                "parameter": parameter,
                "n_cells_near_upper_bound": int(near_upper_bound(urgency_cells, parameter).sum()),
                **{key: value for key, value in row.items()
                   if key not in {"analysis", "parameter", "test"}},
            })
    return pd.DataFrame(rows)


def fitted_predictions(
    features: pd.DataFrame,
    fits: pd.DataFrame,
    *,
    settings: FitSettings | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate converged fits: time courses, trial predictions, and quantile checks."""
    settings = DEFAULT_SETTINGS if settings is None else settings
    trials = task_trials(features)
    frames = {
        (subject, condition): _decision_frame(selected)
        for subject, condition, selected in subject_condition_groups(trials)
    }
    tables: tuple[list, list, list] = ([], [], [])
    for fit in fits.loc[fits["converged"].astype(bool)].to_dict("records"):
        frame = frames.get((fit["subject"], fit["condition"]))
        if frame is None or frame.empty:
            continue
        for rows, cell_rows in zip(tables, _cell_predictions(fit, frame, settings=settings)):
            rows.extend(cell_rows)
    return tuple(pd.DataFrame(rows) for rows in tables)


def _cell_predictions(
    fit: dict,
    frame: pd.DataFrame,
    *,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Evaluate one fitted subject, condition and model over its own trials."""
    model_name = str(fit["model"])
    values = {name: float(fit[name]) for name in MODEL_PARAMETERS[model_name]}
    model = _build_model(model_name, values, settings=settings)
    step = settings.solver_step_s
    times = np.asarray(model.t_domain(), dtype=float)
    bound = model.get_dependence("bound")
    criterion = np.array(
        [float(bound.get_bound(t=float(time), conditions={})) for time in times]
    )

    solutions = {}
    trajectories = {}
    for path in frame["lead_path"].unique():
        solutions[path] = model.solve(conditions={"lead_path": path})
        trajectories[path] = _mean_decision_variable(model, path)

    stride = max(1, int(round(TIME_COURSE_STEP_S / step)))
    edges = np.append(times, times[-1] + step)
    keys = {"subject": fit["subject"], "condition": fit["condition"], "model": model_name}
    course_rows, check_rows = [], []
    class_groups = [
        ("all", frame),
        *((name, frame.loc[frame["trial_class"] == name]) for name in sorted(frame["trial_class"].unique())),
    ]
    for trial_class, group in class_groups:
        weights = group["lead_path"].value_counts() / len(group)
        predicted = {
            choice: sum(
                weight * np.asarray(solutions[path].pdf(choice))
                for path, weight in weights.items()
            )
            for choice in ("correct", "error")
        }
        decision_variable = sum(
            weight * trajectories[path] for path, weight in weights.items()
        )
        observed = {}
        for choice, wanted in (("correct", 1), ("error", 0)):
            counted, _ = np.histogram(
                group.loc[group["correct"] == wanted, "rt"].to_numpy(dtype=float),
                bins=edges,
            )
            observed[choice] = counted / (len(group) * step)
        for index in range(0, times.size, stride):
            course_rows.append(
                {
                    **keys,
                    "trial_class": trial_class,
                    "n_trials": int(len(group)),
                    "time_s": float(times[index]),
                    "criterion": float(criterion[index]),
                    "mean_decision_variable": float(decision_variable[index]),
                    "predicted_density_correct": float(predicted["correct"][index]),
                    "predicted_density_error": float(predicted["error"][index]),
                    "observed_density_correct": float(observed["correct"][index]),
                    "observed_density_error": float(observed["error"][index]),
                }
            )
        masses = {choice: float(np.sum(predicted[choice]) * step) for choice in predicted}
        for outcome, code in (("correct", 1), ("error", 0)):
            rts = group.loc[group["correct"] == code, "rt"].to_numpy(dtype=float)
            fitted = _density_quantiles(times, predicted[outcome], step, _CHECK_QUANTILES)
            for quantile, value in zip(_CHECK_QUANTILES, fitted):
                check_rows.append({
                    "analysis": "ssm_fitted_distribution_check",
                    **keys,
                    "trial_class": trial_class,
                    "outcome": outcome,
                    "quantile": quantile,
                    "n_observed": int(rts.size),
                    "observed_rt_s": float(np.quantile(rts, quantile)) if rts.size else np.nan,
                    "predicted_rt_s": value,
                    "predicted_correct_mass": masses["correct"],
                    "predicted_error_mass": masses["error"],
                    "predicted_decision_mass": masses["correct"] + masses["error"],
                    "predicted_accuracy": (
                        masses["correct"] / (masses["correct"] + masses["error"])
                        if masses["correct"] + masses["error"] > 0 else np.nan
                    ),
                })

    # The accumulator commits at the decision time minus the delay, so the
    # criterion and the decision variable are read there. A variability
    # model's delay is uniform from nondecision_s, so its mean is used.
    delay = values["nondecision_s"] + values.get("nondecision_spread_s", 0.0) / 2.0
    trial_rows = []
    for trial in frame.to_dict("records"):
        index = int(np.clip(
            np.floor((trial["rt"] - delay) / step + 1e-9), 0, times.size - 1
        ))
        trial_rows.append(
            {
                "trial_id": trial["trial_id"],
                **keys,
                "trial_class": trial["trial_class"],
                "dt_ms": float(trial["rt"] * 1000.0),
                "criterion_at_decision": float(criterion[index]),
                "decision_variable_at_decision": float(
                    trajectories[trial["lead_path"]][index]
                ),
                "predicted_accuracy": _decided_accuracy(solutions[trial["lead_path"]]),
            }
        )
    return course_rows, trial_rows, check_rows


_CHECK_QUANTILES = (0.1, 0.5, 0.9)


def _decided_accuracy(solution) -> float:
    """Probability of a correct choice given a decision within the horizon."""
    correct, error = float(solution.prob("correct")), float(solution.prob("error"))
    return correct / (correct + error) if correct + error > 0 else float("nan")
