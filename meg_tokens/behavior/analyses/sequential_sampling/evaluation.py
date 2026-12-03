"""Checks of the fitted models beyond the in-sample comparison.

Held-out evaluation and its statistics, the matched-sequence diagnostic and
the models' predictions for it, absolute fit of the decision-time
distributions, the robustness refits, and the fitted time courses and
per-trial predictions.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
from itertools import combinations, permutations
import json

import numpy as np
import pandas as pd
from scipy import stats

from meg_tokens.behavior.math.inference import one_sample_statistics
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
    MECHANISTIC_MODELS,
    MINIMUM_FIT_TRIALS,
    MODEL_PARAMETERS,
    NONDECISION_FLOOR_S,
    PARAMETER_RANGES,
    ROBUSTNESS_CONFIGURATIONS,
    TIME_COURSE_STEP_S,
    TOKEN_INTERVAL_S,
    FitSettings,
    _build_model,
    _lead_path,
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


def _heldout_training_fits(splits, models, *, n_starts, settings, n_jobs):
    """Fit every model on every training fold large enough to fit."""
    keys, tasks = [], []
    for subject, condition, fold, train, test in splits:
        if len(train) >= MINIMUM_FIT_TRIALS and not test.empty:
            for model_name in models:
                keys.append((subject, condition, fold, model_name))
                tasks.append((model_name, train))
    fits = _fit_tasks(
        tasks, n_jobs=n_jobs, n_starts=n_starts, compute_uncertainty=False, settings=settings
    )
    return dict(zip(keys, fits))


def _density_quantiles(times, density, dt: float, quantiles) -> list[float]:
    """Quantiles of a first-passage density on the solver grid."""
    density = np.asarray(density, dtype=float)
    mass = float(np.sum(density) * dt)
    if mass <= 0:
        return [float("nan")] * len(quantiles)
    cumulative = np.cumsum(density) * dt / mass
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
    n_starts: int = 1,
    return_predictions: bool = False,
    settings: FitSettings | None = None,
    n_jobs: int = 1,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Fit each model on deterministic folds and score the held-out fold.

    Fold assignment is deterministic and stratified by observed response
    within each subject/condition cell (:func:`_heldout_splits`). The same
    primary-eligibility and first-passage rules as the full fit are used, and
    the held-out fold is scored under the fit's own horizon
    ``settings.t_dur_s``. Each trial's score is PyDDM's density at its
    decision time and choice (``Solution.evaluate``, the lookup its likelihood
    uses), and a fold's log-likelihood is the sum of its trial scores.
    ``predicted_accuracy`` is the probability of a correct choice given a
    decision within the horizon, the same conditioning as
    ``observed_accuracy``, which is over decided trials. A fold
    whose training fit did not converge is reported with missing scores. Set
    ``return_predictions`` to receive ``(aggregate, per_trial)``; otherwise
    only the aggregate table is returned. ``settings`` defaults to
    :data:`DEFAULT_SETTINGS`. ``n_jobs`` worker processes fit the training
    folds (``1`` stays in this process, a negative value uses every CPU); it
    changes the wall time only.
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
    fits = _heldout_training_fits(
        splits, models, n_starts=n_starts, settings=settings, n_jobs=n_jobs
    )
    rows, trial_rows = [], []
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
            trial_rows.extend(
                {
                    "subject": subject,
                    "condition": condition,
                    "model": model_name,
                    "fold": fold,
                    "trial_id": trial_id,
                    "dt_s": rt,
                    "observed_correct": correct,
                    "predicted_accuracy": float(predicted),
                    "heldout_log_score": float(score),
                }
                for trial_id, rt, correct, predicted, score in zip(
                    test["trial_id"], test["rt"], test["correct"], accuracy, log_scores
                )
            )
    aggregate = pd.DataFrame(rows, columns=list(_HELDOUT_COLUMNS))
    predictions = pd.DataFrame(trial_rows)
    return (aggregate, predictions) if return_predictions else aggregate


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

_MATCHING_RULE = "stimulus_only_equal_early_abs_and_jump6_lead_greedy_rmse"


def _number(value: object) -> float:
    """A table value as a float, ``NaN`` when it is missing or not numeric."""
    return float(pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0])


def matched_sequence_diagnostic(
    features: pd.DataFrame,
    *,
    early_jumps: int = 3,
    convergence_jump: int = 6,
    max_late_trajectory_distance: float = 2.0,
) -> pd.DataFrame:
    """Match opposite early histories after a prespecified convergence point.

    Exact suffix matching immediately after the early window is impossible for
    this fixed-length design when both paths end at the same correct-target
    lead: opposite early signs cannot have the same intervening evidence and
    still converge. The diagnostic therefore matches stimulus-only paths on
    (i) opposite early signs with equal absolute lead, (ii) equal running lead
    at jump 6 (600 ms, three filter time constants after the early window),
    and (iii) a maximum absolute late lead-trajectory distance of two tokens.
    A deterministic greedy one-to-one match minimizes the trajectory RMSE,
    breaking ties by trial ID. Response, correctness and final outcome are
    never used to select pairs; ``post_convergence_eligible`` marks the pairs
    whose two decisions both come at or after jump 6, which the tests use.

    Returns
    -------
    pandas.DataFrame
        One row per matched trial (two per pair), with the pair, its early
        bias (``for``/``against`` the correct target), the trial's decision
        time (``mean_dt_ms``), accuracy (``mean_accuracy``) and lead path.
    """
    if early_jumps < 1:
        raise ValueError("early_jumps must be positive")
    if convergence_jump <= early_jumps:
        raise ValueError("convergence_jump must be after early_jumps")
    if max_late_trajectory_distance < 0:
        raise ValueError("max_late_trajectory_distance must be non-negative")
    trials = task_trials(features)
    require_columns(
        trials,
        ["token_directions", "nCorrectChoice", "dt_ms", "decision_token_index",
         "isCorrect", "subject", "condition", "trial_id"],
    )
    rows = []
    for (subject, condition), group in trials.groupby(["subject", "condition"], sort=True):
        records = []
        for trial in group.to_dict("records"):
            path = _lead_path(str(trial["token_directions"]), int(trial["nCorrectChoice"]))
            if len(path) < convergence_jump or path[early_jumps - 1] == 0:
                continue
            records.append({
                "trial": trial,
                "id": str(trial["trial_id"]),
                "path": path,
                "late": np.asarray(path[convergence_jump - 1:], dtype=float),
                "key": (abs(path[early_jumps - 1]), path[convergence_jump - 1]),
                "bias": "for" if path[early_jumps - 1] > 0 else "against",
            })
        pair_index = 0
        for key in sorted({record["key"] for record in records}):
            candidates = [record for record in records if record["key"] == key]
            edges = []
            for biased_for in (record for record in candidates if record["bias"] == "for"):
                for biased_against in (record for record in candidates if record["bias"] == "against"):
                    if biased_for["late"].shape != biased_against["late"].shape:
                        continue
                    gap = biased_for["late"] - biased_against["late"]
                    distance = float(np.max(np.abs(gap)))
                    if distance <= max_late_trajectory_distance:
                        rmse = float(np.sqrt(np.mean(gap**2)))
                        edges.append((rmse, distance, biased_for["id"], biased_against["id"],
                                      biased_for, biased_against))
            used: set[tuple[str, str]] = set()
            for rmse, distance, for_id, against_id, biased_for, biased_against in sorted(
                edges, key=lambda edge: edge[:4]
            ):
                if ("for", for_id) in used or ("against", against_id) in used:
                    continue
                used |= {("for", for_id), ("against", against_id)}
                pair_id = f"{subject}-{str(condition).lower()}-p{pair_index:05d}"
                pair_index += 1
                after = all(
                    # At or after the convergence jump, the same window the
                    # model predictions use (t >= convergence_jump * 0.2 s).
                    _number(record["trial"]["decision_token_index"]) >= convergence_jump
                    for record in (biased_for, biased_against)
                )
                for bias, record in (("for", biased_for), ("against", biased_against)):
                    rows.append({
                        "subject": subject,
                        "condition": condition,
                        "pair_id": pair_id,
                        "early_bias": bias,
                        "early_jumps": early_jumps,
                        "convergence_jump": convergence_jump,
                        "early_lead_abs": int(key[0]),
                        "convergence_lead": int(key[1]),
                        "matched_trial_id": record["id"],
                        "decision_token_index": _number(record["trial"]["decision_token_index"]),
                        "mean_dt_ms": _number(record["trial"]["dt_ms"]),
                        "mean_accuracy": _number(record["trial"]["isCorrect"]),
                        "lead_path": json.dumps(list(record["path"])),
                        "trajectory_rmse": rmse,
                        "late_trajectory_max_distance": distance,
                        "max_late_trajectory_distance": max_late_trajectory_distance,
                        "post_convergence_eligible": after,
                        "n_input_trials_subject_condition": len(records),
                        "matching_rule": _MATCHING_RULE,
                    })
    return pd.DataFrame(rows)


def matched_sequence_audit(
    matched: pd.DataFrame,
    features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Matched-pair retention per subject and condition.

    With ``features``, every task cell is listed, including those without a
    pair. Retention is the share of a cell's candidate trials that were
    paired, for all pairs and for pairs decided after convergence.
    """
    counts = (
        {} if features is None
        else task_trials(features).groupby(["subject", "condition"]).size().to_dict()
    )
    groups = dict(tuple(matched.groupby(["subject", "condition"]))) if not matched.empty else {}
    rows = []
    for key in sorted(set(counts) | set(groups), key=lambda item: (str(item[0]), str(item[1]))):
        row = {"analysis": "ssm_matched_sequence_audit", "subject": key[0], "condition": key[1]}
        group = groups.get(key)
        if group is None:
            rows.append({**row, "n_input_trials": counts[key], "n_stimulus_pairs": 0,
                         "n_post_convergence_pairs": 0, "stimulus_pair_retention": 0.0,
                         "post_convergence_pair_retention": 0.0})
            continue
        pairs = group.drop_duplicates("pair_id")
        n_pairs = len(pairs)
        n_post = int(pairs["post_convergence_eligible"].astype(bool).sum())
        n_input = max(int(pairs["n_input_trials_subject_condition"].iloc[0]), 1)
        rmse = pd.to_numeric(pairs["trajectory_rmse"], errors="coerce")
        rows.append({
            **row,
            "early_jumps": int(pairs["early_jumps"].iloc[0]),
            "convergence_jump": int(pairs["convergence_jump"].iloc[0]),
            "max_late_trajectory_distance": float(pairs["max_late_trajectory_distance"].iloc[0]),
            "n_input_trials": n_input,
            "n_stimulus_pairs": n_pairs,
            "n_post_convergence_pairs": n_post,
            "post_convergence_pair_fraction": n_post / n_pairs,
            "stimulus_pair_retention": 2 * n_pairs / n_input,
            "post_convergence_pair_retention": 2 * n_post / n_input,
            "trajectory_rmse_mean": float(rmse.mean()),
            "trajectory_rmse_max": float(rmse.max()),
            "late_trajectory_max_distance_max": float(
                pd.to_numeric(pairs["late_trajectory_max_distance"], errors="coerce").max()
            ),
            "matching_rule": pairs["matching_rule"].iloc[0],
        })
    return pd.DataFrame(rows)


def _against_minus_for(
    frame: pd.DataFrame, measures
) -> dict[str, tuple[pd.Series, int]]:
    """Per-subject mean against-minus-for difference over matched pairs.

    Returns
    -------
    dict
        For each measure present for both biases: the per-subject mean
        difference, and the number of pairs behind it.
    """
    pivot = frame.pivot_table(
        index=["subject", "pair_id"], columns="early_bias", values=list(measures), aggfunc="mean"
    )
    differences = {}
    for measure in measures:
        if (measure, "for") in pivot and (measure, "against") in pivot:
            pairs = (pivot[(measure, "against")] - pivot[(measure, "for")]).dropna()
            differences[measure] = (pairs.groupby(level="subject").mean(), len(pairs))
    return differences


def _post_convergence(matched: pd.DataFrame) -> pd.DataFrame:
    """The matched rows whose pair was decided after the convergence jump."""
    return matched.loc[matched["post_convergence_eligible"].fillna(False).astype(bool)]


def matched_sequence_statistics(matched: pd.DataFrame) -> pd.DataFrame:
    """Test the observed against-minus-for differences across subjects."""
    if matched.empty:
        return pd.DataFrame()
    rows = []
    for condition, group in _post_convergence(matched).groupby("condition", sort=True):
        for measure, (differences, n_pairs) in _against_minus_for(
            group, ("mean_dt_ms", "mean_accuracy")
        ).items():
            rows.append({
                "analysis": "matched_sequence",
                "condition": condition,
                "measure": measure,
                "n_pairs": n_pairs,
                "mean_against_minus_for": float(differences.mean()) if len(differences) else np.nan,
                **one_sample_statistics(differences),
            })
    return pd.DataFrame(rows)


def matched_sequence_model_predictions(
    features: pd.DataFrame,
    fits: pd.DataFrame,
    matched: pd.DataFrame,
    *,
    settings: FitSettings | None = None,
) -> pd.DataFrame:
    """Predict behavior for the exact retained matched histories.

    For each fitted subject x condition x model x pair x early-bias row, the
    correct probability and mean decision time are conditioned on first
    passage after the prespecified convergence jump. No new matching occurs
    here: this table is keyed to the retained stimulus-only pairs.
    ``settings`` are those the fits were made under, :data:`DEFAULT_SETTINGS`
    when omitted.
    """
    if matched.empty or fits.empty:
        return pd.DataFrame()
    settings = DEFAULT_SETTINGS if settings is None else settings
    require_columns(
        matched,
        ["subject", "condition", "pair_id", "early_bias", "lead_path", "convergence_jump",
         "post_convergence_eligible"],
    )
    matched = _post_convergence(matched)
    rows = []
    for fit in fits.loc[fits["converged"].fillna(False).astype(bool)].to_dict("records"):
        fit_condition = str(fit["condition"]).lower()
        selected = matched.loc[
            (matched["subject"].astype(str) == str(fit["subject"]))
            & (matched["condition"].astype(str).str.lower() == fit_condition)
        ]
        if selected.empty:
            continue
        values = {name: float(fit[name]) for name in MODEL_PARAMETERS[str(fit["model"])]}
        model = _build_model(str(fit["model"]), values, settings=settings)
        times = np.asarray(model.t_domain(), dtype=float)
        for record in selected.to_dict("records"):
            path = tuple(int(lead) for lead in json.loads(str(record["lead_path"])))
            solution = model.solve(conditions={"lead_path": path})
            after = times >= float(record["convergence_jump"]) * TOKEN_INTERVAL_S
            correct = np.asarray(solution.pdf("correct"), dtype=float)[after]
            total = correct + np.asarray(solution.pdf("error"), dtype=float)[after]
            total_mass = float(np.sum(total) * model.dt)
            correct_mass = float(np.sum(correct) * model.dt)
            positive = total_mass > 0
            rows.append({
                "analysis": "ssm_matched_sequence_model_prediction",
                "subject": fit["subject"],
                "condition": fit_condition,
                "model": fit["model"],
                "pair_id": record["pair_id"],
                "early_bias": record["early_bias"],
                "convergence_jump": int(record["convergence_jump"]),
                "lead_path": json.dumps(list(path)),
                "predicted_survival_after_convergence": total_mass,
                "predicted_accuracy_after_convergence": (
                    correct_mass / total_mass if positive else np.nan
                ),
                "predicted_mean_rt_after_convergence_s": (
                    float(np.sum(times[after] * total) * model.dt / total_mass)
                    if positive else np.nan
                ),
            })
    return pd.DataFrame(rows)


def matched_sequence_model_statistics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize against-minus-for predictions on retained matched pairs."""
    rows = []
    for (condition, model), group in (
        predictions.groupby(["condition", "model"], sort=True) if not predictions.empty else []
    ):
        for measure, (differences, n_pairs) in _against_minus_for(
            group, [name for name, _ in _MATCHED_PREDICTED_MEASURES.values()]
        ).items():
            rows.append({
                "analysis": "ssm_matched_sequence_model",
                "condition": condition,
                "model": model,
                "measure": measure,
                "n_pairs": n_pairs,
                "mean_against_minus_for": float(differences.mean()) if len(differences) else np.nan,
                **one_sample_statistics(differences),
            })
    return pd.DataFrame(rows)


#: Observed matched-sequence measure -> its model-predicted counterpart and the
#: factor converting the prediction onto the observed scale.
_MATCHED_PREDICTED_MEASURES = {
    "mean_accuracy": ("predicted_accuracy_after_convergence", 1.0),
    "mean_dt_ms": ("predicted_mean_rt_after_convergence_s", 1000.0),
}


def matched_sequence_posterior_predictive(
    predictions: pd.DataFrame,
    matched: pd.DataFrame,
) -> pd.DataFrame:
    """Test each model's matched-sequence prediction against the observed one.

    Returns
    -------
    pandas.DataFrame
        One row per condition, model and measure, holding the within-subject
        observed-minus-predicted against-minus-for contrast.

    Notes
    -----
    The matched-sequence diagnostic is the only prespecified model-free test of
    what separates urgency gating from integration, and on its own it returns a
    null. A null is not evidence for the winning model unless the models'
    *predictions* are compared with the observation, because a model can fail
    the diagnostic in direction while the observed contrast fails to reach
    significance in magnitude. Pairing observed and predicted contrasts within
    subject turns the diagnostic into a posterior-predictive check, which is
    the form in which it can discriminate at all.
    """
    if predictions.empty or matched.empty:
        return pd.DataFrame()
    rows = []
    for condition, observed_group in _post_convergence(matched).groupby("condition", sort=True):
        observed = _against_minus_for(observed_group, list(_MATCHED_PREDICTED_MEASURES))
        # Conditions are cased differently in the two tables ("Fast"/"fast").
        predicted_group = predictions.loc[
            predictions["condition"].astype(str).str.lower() == str(condition).lower()
        ]
        for model, model_group in predicted_group.groupby("model", sort=True):
            predicted = _against_minus_for(
                model_group, [name for name, _ in _MATCHED_PREDICTED_MEASURES.values()]
            )
            for measure, (predicted_name, scale) in _MATCHED_PREDICTED_MEASURES.items():
                if measure not in observed or predicted_name not in predicted:
                    continue
                aligned = pd.DataFrame({
                    "observed": observed[measure][0],
                    "predicted": predicted[predicted_name][0] * scale,
                }).dropna()
                if aligned.empty:
                    continue
                residual = aligned["observed"] - aligned["predicted"]
                rows.append({
                    "analysis": "ssm_matched_sequence_posterior_predictive",
                    "condition": condition,
                    "model": model,
                    "measure": measure,
                    "n_subjects": int(len(aligned)),
                    "mean_observed": float(aligned["observed"].mean()),
                    "mean_predicted": float(aligned["predicted"].mean()),
                    "mean_observed_minus_predicted": float(residual.mean()),
                    **_paired_contrast_from_differences(residual),
                })
    return pd.DataFrame(rows)


def heldout_contrast_robustness(
    heldout: pd.DataFrame,
    fits: pd.DataFrame,
    *,
    model_a: str = "urgency",
    model_b: str = "collapsing",
    condition: str = "all",
) -> pd.DataFrame:
    """Stress the decisive held-out contrast against its three obvious objections.

    Parameters
    ----------
    heldout
        Held-out evaluation rows, as written to ``ssmheldout``.
    fits
        Primary fits, as written to ``ssmcomparison``, used only to classify
        subjects by whether ``model_a``'s signature parameter is identified.
    model_a, model_b
        The ordered contrast to stress. The default is the comparison that
        separates urgency gating from a collapsing bound, which is the one the
        conclusion rests on.
    condition
        Condition whose per-subject scores are used.

    Returns
    -------
    pandas.DataFrame
        Three analyses: ``ssm_heldout_identifiability_subset`` (the contrast
        recomputed within subsets where the winning model's extra parameter is
        actually identified), ``ssm_heldout_influence`` (leave-one-subject-out
        and distribution-free tests), and ``ssm_heldout_condition_pooling``
        (the pooled contrast against the within-condition ones).

    Notes
    -----
    Each analysis answers one objection that the headline table cannot.
    *Identifiability*: a model whose extra parameter is weakly recovered might
    be winning because that parameter runs free, so the contrast is recomputed
    among subjects whose estimate is neither pinned at its bound nor missing an
    observed-information standard error. *Influence*: a group mean over 32
    subjects can be carried by one of them, or by a normality assumption, so
    the worst single deletion and two distribution-free tests are reported.
    *Pooling*: fitting Fast and Slow together could reward the flexible models
    for absorbing a mixture the fixed bound cannot represent, which would show
    up as a larger held-out advantage over ``ddm`` in the pooled fit than in
    the Fast and Slow fits scored on the same trials
    (:func:`_pooled_versus_within_advantage`). Held-out log-likelihood per
    trial carries no complexity penalty, so the two are on one scale.
    """
    differences = heldout_pairwise_subject_differences(heldout, condition=condition)
    if differences.empty:
        return pd.DataFrame()
    paired = differences.loc[
        (differences["model_a"] == model_a) & (differences["model_b"] == model_b)
    ].set_index("subject")["difference"].dropna()
    if paired.empty:
        return pd.DataFrame()

    rows = []
    base = {
        "model_a": model_a, "model_b": model_b, "condition": condition,
    }

    # --- S1: is the win coming from the unidentified subjects? ---------------
    winner = fits.loc[
        (fits["model"] == model_a) & (fits["condition"].astype(str) == condition)
    ].set_index("subject")
    signature = next(
        (
            parameter
            for parameter in MODEL_PARAMETERS.get(model_a, ())
            if parameter not in MODEL_PARAMETERS.get("ddm", ())
        ),
        None,
    )
    subsets: list[tuple[str, pd.Index]] = [("all_subjects", paired.index)]
    if signature is not None and signature in winner:
        pinned = near_upper_bound(winner, signature).reindex(paired.index).fillna(False)
        subsets.append((f"{signature}_not_pinned", paired.index[~pinned.astype(bool)]))
        standard_error = pd.to_numeric(
            winner.get(f"{signature}_se", pd.Series(dtype=float)), errors="coerce"
        ).reindex(paired.index)
        subsets.append(("finite_observed_information_se",
                        paired.index[np.isfinite(standard_error)]))
    for label, index in subsets:
        subset = paired.reindex(index).dropna()
        if subset.empty:
            continue
        rows.append({
            "analysis": "ssm_heldout_identifiability_subset",
            **base,
            "subset": label,
            "criterion": "heldout_per_trial_ll_difference",
            **_paired_contrast_from_differences(subset),
        })
    # Are the pinned and unpinned subjects different from each other?
    if len(subsets) > 1:
        unpinned = paired.reindex(subsets[1][1]).dropna()
        pinned_values = paired.drop(index=unpinned.index, errors="ignore").dropna()
        if len(unpinned) > 1 and len(pinned_values) > 1:
            statistic, p_value = stats.ttest_ind(
                unpinned.to_numpy(dtype=float),
                pinned_values.to_numpy(dtype=float),
                equal_var=False,
            )
            rows.append({
                "analysis": "ssm_heldout_identifiability_subset",
                **base,
                "subset": "pinned_versus_unpinned",
                "criterion": "between_subset_difference",
                "n_subjects": int(len(unpinned) + len(pinned_values)),
                "mean_a": float(unpinned.mean()),
                "mean_b": float(pinned_values.mean()),
                "mean_difference": float(unpinned.mean() - pinned_values.mean()),
                "t": float(statistic),
                "p": float(p_value),
            })

    # --- S2: influence and distribution-free confirmation --------------------
    deletions = []
    for subject in paired.index:
        remaining = paired.drop(index=subject)
        summary = one_sample_statistics(remaining)
        deletions.append((subject, float(summary["t"]), float(summary["p"])))
    worst = max(deletions, key=lambda item: item[2]) if deletions else None
    best = min(deletions, key=lambda item: item[2]) if deletions else None
    if worst is not None:
        rows.append({
            "analysis": "ssm_heldout_influence",
            **base,
            "criterion": "leave_one_subject_out",
            "n_subjects": int(len(paired)),
            "least_favourable_subject": worst[0],
            "least_favourable_t": worst[1],
            "least_favourable_p": worst[2],
            "most_favourable_subject": best[0],
            "most_favourable_p": best[2],
        })
    values = paired.to_numpy(dtype=float)
    if values.size > 1:
        try:
            wilcoxon_stat, wilcoxon_p = stats.wilcoxon(values)
        except ValueError:
            wilcoxon_stat = wilcoxon_p = float("nan")
        positive = int((values > 0).sum())
        sign_p = float(stats.binomtest(positive, values.size, 0.5).pvalue)
        rows.append({
            "analysis": "ssm_heldout_influence",
            **base,
            "criterion": "distribution_free",
            "n_subjects": int(values.size),
            "n_subjects_favoring_a": positive,
            "wilcoxon_statistic": float(wilcoxon_stat),
            "wilcoxon_p": float(wilcoxon_p),
            "sign_test_p": sign_p,
        })

    # --- S3: does pooling manufacture the advantage? -------------------------
    pooled = _pooled_versus_within_advantage(heldout) if condition == "all" else pd.DataFrame()
    if not pooled.empty:
        for model in (model_a, model_b):
            if model not in pooled.columns.get_level_values("model"):
                continue
            advantage = pooled.xs(model, axis=1, level="model")
            excess = (advantage["pooled"] - advantage["within"]).dropna()
            if excess.empty:
                continue
            rows.append({
                "analysis": "ssm_heldout_condition_pooling",
                **base,
                "model": model,
                "criterion": "pooled_minus_within_condition_heldout_advantage_vs_ddm",
                "mean_pooled_advantage": float(advantage["pooled"].mean()),
                "mean_within_condition_advantage": float(advantage["within"].mean()),
                **_paired_contrast_from_differences(excess),
            })
    return pd.DataFrame(rows)


def _pooled_versus_within_advantage(heldout: pd.DataFrame) -> pd.DataFrame:
    """Held-out advantage over ``ddm``, pooled fit against condition fits.

    Returns
    -------
    pandas.DataFrame
        Index ``subject``; columns ``(model, "pooled")`` and
        ``(model, "within")`` holding the candidate-minus-``ddm`` held-out
        log-likelihood per trial. ``pooled`` scores the ``all`` fits;
        ``within`` scores the ``fast`` and ``slow`` fits together, as the
        summed log-likelihood of both over their summed trial count, which is
        the same trials as ``all``. A subject without both conditions has no
        ``within`` value.
    """
    frame = heldout.assign(
        ll=pd.to_numeric(heldout["heldout_log_likelihood"], errors="coerce"),
        n=pd.to_numeric(heldout["n_test"], errors="coerce"),
        part=heldout["condition"].astype(str).str.lower().map(
            {"all": "pooled", "fast": "within", "slow": "within"}
        ),
    )
    frame = frame.loc[np.isfinite(frame["ll"]) & (frame["n"] > 0) & frame["part"].notna()]
    totals = frame.groupby(["subject", "model", "part"]).agg(
        ll=("ll", "sum"), n=("n", "sum"),
        conditions=("condition", lambda values: values.astype(str).str.lower().nunique()),
    )
    totals = totals.loc[
        (totals.index.get_level_values("part") == "pooled") | (totals["conditions"] == 2)
    ]
    score = (totals["ll"] / totals["n"]).unstack(["model", "part"])
    if "ddm" not in score.columns.get_level_values("model"):
        return pd.DataFrame()
    advantage = score.sub(score["ddm"], level="part")
    return advantage.drop(columns="ddm", level="model")


def fitted_distribution_check_statistics(checks: pd.DataFrame) -> pd.DataFrame:
    """Summarize absolute fit: observed minus predicted RT at each quantile.

    Returns
    -------
    pandas.DataFrame
        One row per condition, model, outcome and quantile, holding the
        subject-averaged observed-minus-predicted decision time in seconds.

    Notes
    -----
    Model selection says which model predicts best; it does not say whether
    any of them fits. A comparison can be won by a model that misses the
    observed distribution badly, as long as the alternatives miss it worse, so
    this is the check that decides whether the winner is usable in absolute
    terms rather than only in rank.
    """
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


def _robustness_settings(configuration: str) -> FitSettings:
    """Settings of one robustness configuration.

    ``solver_20ms`` doubles the solver step; ``expanded_bounds`` doubles the
    upper limits of ``urgency_scale``, ``urgency_onset_s``,
    ``collapse_rate``, ``bound``, ``drift_scale`` and ``leak_gain``, so no
    model's threshold or evidence gain is held at the primary fit's limit;
    ``nondecision_below_zero`` lowers the limit of
    ``nondecision_s`` to :data:`NONDECISION_FLOOR_S` (decision time already
    has the simple RT removed, so the remaining delay may want to be
    negative); ``baseline`` is the primary fit's settings.
    """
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
    n_starts: int = 1,
    configurations: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Refit the model set under each robustness configuration.

    ``configurations`` defaults to all of :data:`ROBUSTNESS_CONFIGURATIONS`
    (see :func:`_robustness_settings`); the cluster workflow runs one per
    subject-array task. Every subject x condition x model row is kept with its
    solver step and the parameter ranges it was fitted under
    (``<parameter>_lower_bound``/``_upper_bound``).
    """
    wanted = tuple(configurations or ROBUSTNESS_CONFIGURATIONS)
    unknown = set(wanted).difference(ROBUSTNESS_CONFIGURATIONS)
    if unknown:
        raise ValueError(f"unknown robustness configurations: {sorted(unknown)}")
    tables = []
    for name in ROBUSTNESS_CONFIGURATIONS:
        if name not in wanted:
            continue
        settings = _robustness_settings(name)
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
        for row in urgency_condition_contrast(group).to_dict("records"):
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
    """Evaluate each fitted model: time courses, trial predictions, fit checks.

    Parameters
    ----------
    features
        Canonical trial-feature table, the same one the models were fitted to.
    fits
        Output of :func:`fit_sequential_sampling_models`.
    settings
        Settings the fits were made under; :data:`DEFAULT_SETTINGS` when
        omitted.

    Returns
    -------
    time_courses
        One row per subject, condition, model, trial class, and time point,
        holding the decision criterion, the mean decision variable, and the
        predicted and observed decision-time densities for each response.
    trial_predictions
        One row per trial and model, holding the criterion and the noise-free
        decision variable (correct-target frame, positive toward the correct
        target) at the moment the fitted accumulator commits, the trial's
        decision time minus the fitted mean non-decision delay (clipped to the
        solver grid), and the probability of a correct choice it predicts for
        that trial's token sequence given a decision within the horizon.
    distribution_checks
        One row per subject, condition, model, trial class, outcome and
        quantile (10th, 50th, 90th), holding the observed decision-time
        quantile and the fitted one, computed from the full-resolution
        first-passage densities, the predicted correct and error masses, and
        the predicted accuracy given a decision (correct mass over decided
        mass).

    Notes
    -----
    Both are evaluated once while the fitted model is in hand, because
    refitting to draw a curve costs half an hour per subject. Time courses are
    resolved by trial class because that is where the models disagree and where
    the monkey work plots them: pooling classes averages a misleading trial's
    negative early evidence against an easy trial's positive evidence and
    reports their cancellation. The criterion does not depend on the class and
    repeats across them, as do the observed densities across models, so that
    one row is a complete plotting record. ``trial_predictions`` carries the
    canonical trial key, which is what makes the model-derived criterion usable
    as a regressor joined against source-space features. Cells that were not
    fitted contribute no rows.
    """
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
    for trial_class, group in _class_groups(frame):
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


def _class_groups(frame: pd.DataFrame):
    """Yield the pooled frame and then each declared trial class within it."""
    yield "all", frame
    for trial_class in sorted(frame["trial_class"].unique()):
        yield trial_class, frame.loc[frame["trial_class"] == trial_class]
