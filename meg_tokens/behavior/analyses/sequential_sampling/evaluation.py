"""Checks of the fitted models beyond the in-sample comparison.

Held-out evaluation and its statistics, the matched-sequence diagnostic and
the models' predictions for it, absolute fit of the decision-time
distributions, the robustness refits, and the fitted time courses and
per-trial predictions.
"""

from __future__ import annotations

from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from itertools import combinations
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
    _decision_frame,
    _fit_cost,
    _fit_one,
    _paired_contrast_from_differences,
    fit_mechanistic_model_set,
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
    dealt round-robin into the folds.
    """
    for subject, condition, selected in subject_condition_groups(trials):
        frame = _decision_frame(selected)
        frame = frame.copy()
        if not frame.empty:
            fold_values = np.full(len(frame), -1, dtype=int)
            for _, response_group in frame.groupby("correct", sort=True):
                ordered = sorted(
                    response_group.index,
                    key=lambda index: hashlib.sha1(
                        str(frame.loc[index, "trial_id"]).encode("utf-8")
                    ).hexdigest(),
                )
                for rank, index in enumerate(ordered):
                    fold_values[frame.index.get_loc(index)] = rank % folds
            frame["fold"] = fold_values
        for fold in range(folds):
            if frame.empty:
                train = frame.copy()
                test = frame.copy()
            else:
                train = frame.loc[frame["fold"] != fold].drop(columns="fold")
                test = frame.loc[frame["fold"] == fold].drop(columns="fold")
            yield subject, condition, fold, train, test


def _heldout_training_fits(splits, models, *, n_starts, settings, n_jobs):
    """Fit every model on every training fold large enough to fit."""
    tasks = [
        ((subject, condition, fold, model_name), train)
        for subject, condition, fold, train, test in splits
        for model_name in models
        if len(train) >= MINIMUM_FIT_TRIALS and not test.empty
    ]
    if n_jobs == 1:
        return {
            key: _fit_one(key[3], train, n_starts=n_starts, compute_uncertainty=False, settings=settings)
            for key, train in tasks
        }
    # Most expensive first, so the workers stay busy to the end.
    tasks.sort(key=lambda task: -_fit_cost(task[0][3], task[1]))
    with ProcessPoolExecutor(max_workers=None if n_jobs < 0 else n_jobs) as pool:
        submitted = {
            pool.submit(
                _fit_one, key[3], train, n_starts=n_starts,
                compute_uncertainty=False, settings=settings,
            ): key
            for key, train in tasks
        }
        return {submitted[future]: future.result() for future in as_completed(submitted)}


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
    within each subject/condition cell.  The same primary-eligibility and
    first-passage rules as the full fit are used.  The solver horizon is the
    maximum RT in *both* train and held-out data.  Set ``return_predictions``
    to receive ``(aggregate, per_trial)``; otherwise only the aggregate table
    is returned. ``settings`` defaults to :data:`DEFAULT_SETTINGS`.
    ``n_jobs`` worker processes fit the training folds (``1`` stays in this
    process, a negative value uses every CPU); it changes the wall time only.
    """
    if folds < 2:
        raise ValueError("folds must be at least 2")
    if n_jobs == 0:
        raise ValueError("n_jobs must not be zero")
    settings = DEFAULT_SETTINGS if settings is None else settings
    trials = task_trials(features)
    require_columns(
        trials,
        ["dt_ms", "isCorrect", "token_directions", "nCorrectChoice", "trial_class_name", "trial_id", "subject", "condition"],
    )
    splits = list(_heldout_splits(trials, folds))
    fits = _heldout_training_fits(
        splits, models, n_starts=n_starts, settings=settings, n_jobs=n_jobs
    )
    rows = []
    trial_rows = []
    for subject, condition, fold, train, test in splits:
        for model_name in models:
            failure = None
            fit = None
            if len(train) < MINIMUM_FIT_TRIALS or test.empty:
                failure = "insufficient_train_or_test_trials"
            else:
                fit = fits[(subject, condition, fold, model_name)]
                if not fit.get("optimizer_success", True):
                    failure = fit.get("fit_error", "optimizer_failed")
            if failure is not None:
                rows.append({
                    "subject": subject,
                    "condition": condition,
                    "model": model_name,
                    "fold": fold,
                    "n_train": int(len(train)),
                    "n_test": int(len(test)),
                    "heldout_log_likelihood": float("nan"),
                    "heldout_log_likelihood_per_trial": float("nan"),
                    "observed_accuracy": float(test["correct"].mean()) if len(test) else float("nan"),
                    "predicted_accuracy": float("nan"),
                    "observed_mean_rt_s": float(test["rt"].mean()) if len(test) else float("nan"),
                    "observed_q50_rt_s": float(np.quantile(test["rt"], 0.5)) if len(test) else float("nan"),
                    "observed_q90_rt_s": float(np.quantile(test["rt"], 0.9)) if len(test) else float("nan"),
                    "predicted_q50_rt_s": float("nan"),
                    "predicted_q90_rt_s": float("nan"),
                    "solver_horizon_s": float("nan"),
                    "n_starts": int(fit.get("n_starts", n_starts)) if fit else int(n_starts),
                    "best_start": int(fit.get("best_start", -1)) if fit else -1,
                    "optimizer_success": False,
                    "boundary_hit": bool(fit.get("boundary_hit", False)) if fit else False,
                    "boundary_parameters": fit.get("boundary_parameters", "") if fit else "",
                    "start_objectives": fit.get("start_objectives", "{}") if fit else "{}",
                    "start_converged": fit.get("start_converged", "{}") if fit else "{}",
                    "fit_error": str(failure),
                    "converged": False,
                })
                continue
            horizon = float(np.ceil(max(train["rt"].max(), test["rt"].max()) + 0.5))
            fitted_model = _build_model(model_name, horizon, {
                name: float(fit[name]) for name in MODEL_PARAMETERS[model_name]
            }, settings=settings)
            solution_by_path = {
                path: fitted_model.solve(conditions={"lead_path": path})
                for path in test["lead_path"].unique()
            }
            # PyDDM's own density lookup (the bin nearest the decision time),
            # the rule its likelihood uses, so the trial scores sum to the fold
            # log-likelihood.
            with np.errstate(divide="ignore"):
                log_scores = np.log([
                    solution_by_path[path].evaluate(rt, "correct" if correct else "error")
                    for path, rt, correct in zip(test["lead_path"], test["rt"], test["correct"])
                ])
            log_likelihood = float(log_scores.sum())
            predicted_accuracy = np.array([
                solution_by_path[path].prob("correct")
                for path in test["lead_path"]
            ], dtype=float)
            observed_rt = test["rt"].to_numpy(dtype=float)
            predicted_quantiles = _predicted_quantiles(
                fitted_model, test["lead_path"].value_counts(normalize=True).to_dict(), (0.5, 0.9)
            )
            rows.append({
                "subject": subject,
                "condition": condition,
                "model": model_name,
                "fold": fold,
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "heldout_log_likelihood": log_likelihood,
                "heldout_log_likelihood_per_trial": log_likelihood / len(test),
                "observed_accuracy": float(test["correct"].mean()),
                "predicted_accuracy": float(predicted_accuracy.mean()),
                "observed_mean_rt_s": float(observed_rt.mean()),
                "observed_q50_rt_s": float(np.quantile(observed_rt, 0.5)),
                "observed_q90_rt_s": float(np.quantile(observed_rt, 0.9)),
                "predicted_q50_rt_s": predicted_quantiles[0.5],
                "predicted_q90_rt_s": predicted_quantiles[0.9],
                "solver_horizon_s": horizon,
                "boundary_hit": bool(fit.get("boundary_hit", False)),
                "n_starts": int(fit.get("n_starts", n_starts)),
                "best_start": int(fit.get("best_start", -1)),
                "optimizer_success": bool(fit.get("optimizer_success", True)),
                "boundary_parameters": fit.get("boundary_parameters", ""),
                "start_objectives": fit.get("start_objectives", "{}"),
                "start_converged": fit.get("start_converged", "{}"),
                "fit_error": fit.get("fit_error", ""),
                "converged": True,
            })
            for trial, pred_acc, log_score in zip(
                test.to_dict("records"), predicted_accuracy, log_scores
            ):
                trial_rows.append({
                    "subject": subject,
                    "condition": condition,
                    "model": model_name,
                    "fold": fold,
                    "trial_id": trial["trial_id"],
                    "dt_s": trial["rt"],
                    "observed_correct": trial["correct"],
                    "predicted_accuracy": float(pred_acc),
                    "heldout_log_score": float(log_score),
                    "solver_horizon_s": horizon,
                })
    aggregate = pd.DataFrame(rows)
    predictions = pd.DataFrame(trial_rows)
    return (aggregate, predictions) if return_predictions else aggregate


def _heldout_subject_scores(heldout: pd.DataFrame) -> pd.DataFrame:
    """Return weighted subject × condition × model held-out scores.

    Fold log likelihoods are summed and divided by the total held-out trial
    count within subject × condition × model (equivalently, fold means are
    weighted by ``n_test``).  The inferential unit is therefore a subject, not
    a fold or a trial.  Legacy tables without summed likelihood/count columns
    fall back to an unweighted fold mean.  Shared by every held-out
    comparison so the weighting can only be defined once.
    """
    required = {
        "subject", "condition", "model", "fold",
        "heldout_log_likelihood_per_trial",
    }
    require_columns(heldout, sorted(required))
    if heldout.empty:
        return pd.DataFrame(columns=["subject", "condition", "model", "score"])
    scored = heldout.assign(
        score=pd.to_numeric(
            heldout["heldout_log_likelihood_per_trial"], errors="coerce"
        )
    )
    if {"heldout_log_likelihood", "n_test"}.issubset(scored.columns):
        # A fold's per-trial score is not an equally weighted subject
        # estimate when folds have different sizes.  Reconstruct the
        # subject-level score from summed held-out log likelihood and trial
        # count; this is the same as weighting fold means by n_test.
        scored["heldout_ll"] = pd.to_numeric(
            scored["heldout_log_likelihood"], errors="coerce"
        )
        scored["n_test_numeric"] = pd.to_numeric(
            scored["n_test"], errors="coerce"
        )
        scored = scored.loc[
            np.isfinite(scored["heldout_ll"])
            & np.isfinite(scored["n_test_numeric"])
            & (scored["n_test_numeric"] > 0)
        ]
        folded = (
            scored.groupby(["subject", "condition", "model"], as_index=False)
            .agg(
                heldout_ll=("heldout_ll", "sum"),
                n_test_numeric=("n_test_numeric", "sum"),
            )
        )
        folded["score"] = folded["heldout_ll"] / folded["n_test_numeric"]
    else:
        folded = (
            scored.groupby(["subject", "condition", "model"], as_index=False)["score"]
            .mean()
        )
    return folded[["subject", "condition", "model", "score"]]


def heldout_pairwise_subject_differences(
    heldout: pd.DataFrame, *, condition: str = "all"
) -> pd.DataFrame:
    """Per-subject held-out score differences for every ordered model pair.

    One row per subject x ordered pair, with ``difference`` = ``model_a``
    minus ``model_b`` in per-trial held-out log likelihood, so positive
    favours ``model_a``.

    This exists so that a figure drawing per-subject dots under a registered
    pairwise interval computes neither. Subject scores come from
    :func:`_heldout_subject_scores`, the same ``n_test``-weighted definition
    :func:`heldout_pairwise_model_statistics` tests -- an unweighted fold mean
    is a *different* estimator, and dots built that way sit under an interval
    that was never fitted to them.
    """
    scores = _heldout_subject_scores(heldout)
    scores = scores.loc[scores["condition"].astype(str) == condition]
    if scores.empty:
        return pd.DataFrame(
            columns=["subject", "condition", "model_a", "model_b", "difference"]
        )
    wide = scores.pivot(index="subject", columns="model", values="score")
    models = sorted(wide.columns)
    rows = []
    for model_a in models:
        for model_b in models:
            if model_a == model_b:
                continue
            difference = wide[model_a] - wide[model_b]
            for subject, value in difference.items():
                rows.append({
                    "subject": subject,
                    "condition": condition,
                    "model_a": model_a,
                    "model_b": model_b,
                    "difference": float(value),
                })
    return pd.DataFrame(rows)


def _paired_score_contrast(
    a_scores: pd.Series, b_scores: pd.Series, condition: str
) -> dict[str, object] | None:
    """One-sample paired contrast (a − b) for one condition, or ``None``.

    ``None`` is returned when no subject has both scores after alignment.
    Shared by every held-out comparison so the CI/favouring-count logic is
    defined once regardless of what "a" and "b" represent.
    """
    a_condition = a_scores.loc[a_scores.index.get_level_values("condition") == condition]
    b_condition = b_scores.loc[b_scores.index.get_level_values("condition") == condition]
    common = a_condition.index.intersection(b_condition.index)
    if common.empty:
        return None
    differences = (
        a_condition.loc[common] - b_condition.loc[common]
    ).replace([np.inf, -np.inf], np.nan).dropna()
    if differences.empty:
        return None
    return _paired_contrast_from_differences(differences)


def heldout_model_statistics(heldout: pd.DataFrame) -> pd.DataFrame:
    """Compare held-out candidate scores with the fixed-bound baseline.

    The inferential unit is a subject, not a fold or a trial (see
    :func:`_heldout_subject_scores`), and the output remains
    condition-stratified.  Positive candidate-minus-DDM values favour the
    candidate.
    """
    folded = _heldout_subject_scores(heldout)
    if folded.empty:
        return pd.DataFrame()
    indexed = folded.set_index(["subject", "condition"])
    baseline = indexed.loc[indexed["model"] == "ddm", "score"]
    rows = []
    for model in sorted(set(folded["model"]) - {"ddm"}):
        candidate = indexed.loc[indexed["model"] == model, "score"]
        for condition in sorted(set(candidate.index.get_level_values("condition"))):
            contrast = _paired_score_contrast(candidate, baseline, condition)
            if contrast is None:
                continue
            rows.append({
                "analysis": "ssm_heldout_model_comparison",
                "model": model,
                "condition": condition,
                "criterion": "heldout_log_likelihood_per_trial",
                "test": "one_sample_vs_zero",
                "direction": "candidate_minus_ddm_positive_favors_candidate",
                "n_subjects_favoring_candidate": contrast.pop("n_subjects_favoring_a"),
                "n_subjects_favoring_ddm": contrast.pop("n_subjects_favoring_b"),
                **contrast,
            })
    return pd.DataFrame(rows)


def heldout_pairwise_model_statistics(heldout: pd.DataFrame) -> pd.DataFrame:
    """Compare every pair of candidates' held-out scores directly.

    :func:`heldout_model_statistics` only contrasts each candidate against
    the fixed-bound baseline.  Two candidates that both beat ``ddm`` are not
    thereby shown to differ from each other — e.g. urgency gating and the
    collapsing bound must be compared directly, not inferred by eye from two
    separate baseline contrasts.  Reuses the identical weighted subject-level
    score and one-sample-vs-zero paired contrast as
    :func:`heldout_model_statistics`, for every unordered pair of models
    present (including the pairs already covered against ``ddm``, so this
    table is a complete pairwise view on its own).
    """
    folded = _heldout_subject_scores(heldout)
    if folded.empty:
        return pd.DataFrame()
    indexed = folded.set_index(["subject", "condition"])
    models = sorted(set(folded["model"]))
    rows = []
    for model_a, model_b in combinations(models, 2):
        a_scores = indexed.loc[indexed["model"] == model_a, "score"]
        b_scores = indexed.loc[indexed["model"] == model_b, "score"]
        conditions = sorted(
            set(a_scores.index.get_level_values("condition"))
            & set(b_scores.index.get_level_values("condition"))
        )
        for condition in conditions:
            contrast = _paired_score_contrast(a_scores, b_scores, condition)
            if contrast is None:
                continue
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


def heldout_fold_audit(
    heldout: pd.DataFrame,
    *,
    expected_folds: int | None = None,
) -> pd.DataFrame:
    """Persist fold/count completeness for each subject-cell-model fit."""
    require_columns(
        heldout,
        ["subject", "condition", "model", "fold", "n_train", "n_test"],
    )
    if heldout.empty:
        return pd.DataFrame()
    rows = []
    for keys, group in heldout.groupby(
        ["subject", "condition", "model"], sort=True
    ):
        observed = int(group["fold"].nunique())
        rows.append({
            "analysis": "ssm_heldout_fold_audit",
            "subject": keys[0],
            "condition": keys[1],
            "model": keys[2],
            "expected_folds": int(expected_folds) if expected_folds is not None else np.nan,
            "n_folds_observed": observed,
            "folds_complete": bool(
                expected_folds is None or observed == int(expected_folds)
            ),
            "n_converged": int(group["converged"].fillna(False).astype(bool).sum())
            if "converged" in group else 0,
            "n_failed": int((~group["converged"].fillna(False).astype(bool)).sum())
            if "converged" in group else int(len(group)),
            "n_cells_observed": int(len(group)),
            "n_test_total": int(pd.to_numeric(group["n_test"], errors="coerce").sum()),
            "n_train_min": int(pd.to_numeric(group["n_train"], errors="coerce").min()),
            "n_train_max": int(pd.to_numeric(group["n_train"], errors="coerce").max()),
            "fold_ids": json.dumps(sorted(pd.to_numeric(group["fold"], errors="coerce").dropna().astype(int).unique().tolist())),
        })
    return pd.DataFrame(rows)


def _predicted_quantiles(
    model,
    path_weights: dict[tuple[int, ...], float],
    quantiles: tuple[float, ...],
    choice: str = "both",
) -> dict[float, float]:
    """Compute mixture quantiles from model first-passage densities."""
    times = np.asarray(model.t_domain(), dtype=float)
    density = np.zeros(times.size, dtype=float)
    for path, weight in path_weights.items():
        solution = model.solve(conditions={"lead_path": path})
        if choice == "both":
            density += float(weight) * (
                np.asarray(solution.pdf("correct"), dtype=float)
                + np.asarray(solution.pdf("error"), dtype=float)
            )
        else:
            density += float(weight) * np.asarray(solution.pdf(choice), dtype=float)
    mass = float(np.sum(density) * model.dt)
    if mass <= 0:
        return {q: float("nan") for q in quantiles}
    cumulative = np.cumsum(density) * model.dt / mass
    return {q: float(np.interp(q, cumulative, times)) for q in quantiles}


def matched_sequence_diagnostic(
    features: pd.DataFrame,
    *,
    early_jumps: int = 3,
    convergence_jump: int = 6,
    max_late_trajectory_distance: float = 2.0,
    min_trials: int = 5,
) -> pd.DataFrame:
    """Match opposite early histories after a prespecified convergence point.

    Exact suffix matching immediately after the early window is impossible for
    this fixed-length design when both paths end at the same correct-target
    lead: opposite early signs cannot have the same intervening evidence and
    still converge.  The primary diagnostic therefore matches stimulus-only
    paths on (i) opposite early signs with equal absolute lead, (ii) equal
    running lead at jump 6 (600 ms, three filter time constants after the
    early window), and (iii) a maximum absolute late lead-trajectory distance
    of two tokens.  A deterministic greedy one-to-one match minimizes the
    trajectory RMSE, breaking ties by trial ID.  Both decisions must occur
    strictly after jump 6.  Response, correctness, and final outcome are
    never used to select pairs. ``min_trials`` is retained for compatibility
    with the earlier exact-suffix prototype but is not a selection gate;
    :func:`matched_sequence_audit` reports cell-level retention instead.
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
        ["token_directions", "nCorrectChoice", "dt_ms", "decision_token_index", "isCorrect", "subject", "condition", "trial_id"],
    )
    rows = []
    for (subject, condition), group in trials.groupby(["subject", "condition"], sort=True):
        records = []
        for trial in group.to_dict("records"):
            directions = str(trial["token_directions"])
            target = int(trial["nCorrectChoice"])
            path = _lead_path(directions, target)
            if len(path) < convergence_jump:
                continue
            decision_token_index = pd.to_numeric(
                pd.Series([trial["decision_token_index"]]), errors="coerce"
            ).iloc[0]
            early_lead = int(path[early_jumps - 1])
            if early_lead == 0:
                continue
            late_trajectory = tuple(path[convergence_jump - 1 :])
            records.append({
                **trial,
                "early_lead": early_lead,
                "early_bias": "for" if early_lead > 0 else "against",
                "match_key": (abs(early_lead), int(path[convergence_jump - 1])),
                "convergence_lead": int(path[convergence_jump - 1]),
                "late_trajectory": late_trajectory,
                "late_lead": int(path[-1]),
                "decision_token_index": float(decision_token_index)
                if np.isfinite(decision_token_index) else float("nan"),
                "lead_path": path,
            })
        frame = pd.DataFrame(records)
        if frame.empty:
            continue
        # Greedy 1:1 matching uses only stimulus-derived fields and trial IDs.
        # ``min_trials`` is retained for API compatibility but is not used as
        # a stimulus-selection gate; retention is reported at cell level.
        pair_counter = 0
        n_for_total = int((frame["early_bias"] == "for").sum())
        n_against_total = int((frame["early_bias"] == "against").sum())
        for match_key, candidates in frame.groupby("match_key", sort=True):
            for_records = sorted(
                candidates.loc[candidates["early_bias"] == "for"].to_dict("records"),
                key=lambda row: str(row["trial_id"]),
            )
            against_records = sorted(
                candidates.loc[candidates["early_bias"] == "against"].to_dict("records"),
                key=lambda row: str(row["trial_id"]),
            )
            if not for_records or not against_records:
                continue
            pair_candidates = []
            for biased_for in for_records:
                distances = []
                for biased_against in against_records:
                    left = np.asarray(biased_for["late_trajectory"], dtype=float)
                    right = np.asarray(biased_against["late_trajectory"], dtype=float)
                    if left.shape != right.shape:
                        continue
                    absolute_distance = float(np.max(np.abs(left - right)))
                    if absolute_distance <= max_late_trajectory_distance:
                        rmse = float(np.sqrt(np.mean((left - right) ** 2)))
                        distances.append((rmse, str(biased_against["trial_id"]), absolute_distance, biased_against))
                if distances:
                    for rmse, against_id, absolute_distance, biased_against in distances:
                        pair_candidates.append(
                            (rmse, absolute_distance, str(biased_for["trial_id"]), against_id, biased_for, biased_against)
                        )
            # Sort all possible edges globally.  Tracking IDs, rather than
            # mutable list positions, makes the greedy result stable after a
            # prior against trial has been accepted.
            used_for: set[str] = set()
            used_against: set[str] = set()
            accepted_pairs = []
            for rmse, absolute_distance, for_id, against_id, biased_for, biased_against in sorted(
                pair_candidates, key=lambda row: (row[0], row[1], row[2], row[3])
            ):
                if for_id in used_for or against_id in used_against:
                    continue
                used_for.add(for_id)
                used_against.add(against_id)
                accepted_pairs.append((rmse, absolute_distance, biased_for, biased_against))
            n_stimulus_pairs = len(accepted_pairs)
            n_post_pairs = sum(
                int(
                    np.isfinite(biased_for["decision_token_index"])
                    and np.isfinite(biased_against["decision_token_index"])
                    and biased_for["decision_token_index"] > convergence_jump
                    and biased_against["decision_token_index"] > convergence_jump
                )
                for _, _, biased_for, biased_against in accepted_pairs
            )
            for rmse, absolute_distance, biased_for, biased_against in accepted_pairs:
                pair_id = (
                    f"{subject}-{str(condition).lower()}-"
                    f"p{pair_counter:05d}"
                )
                pair_counter += 1
                post_convergence = bool(
                    np.isfinite(biased_for["decision_token_index"])
                    and np.isfinite(biased_against["decision_token_index"])
                    and biased_for["decision_token_index"] > convergence_jump
                    and biased_against["decision_token_index"] > convergence_jump
                )
                matching_retention = float(2 * n_stimulus_pairs / len(frame)) if len(frame) else float("nan")
                for bias, record in (("for", biased_for), ("against", biased_against)):
                    dt = float(pd.to_numeric(pd.Series([record["dt_ms"]]), errors="coerce").iloc[0])
                    accuracy = float(pd.to_numeric(pd.Series([record["isCorrect"]]), errors="coerce").iloc[0])
                    rows.append({
                        "subject": subject,
                        "condition": condition,
                        "pair_id": pair_id,
                        "match_suffix": json.dumps(list(record["late_trajectory"])),
                        "early_lead_abs": int(match_key[0]),
                        "early_jumps": early_jumps,
                        "convergence_jump": convergence_jump,
                        "convergence_lead": int(match_key[1]),
                        "early_bias": bias,
                        "n_trials": 1,
                        "mean_dt_ms": dt,
                        "mean_accuracy": accuracy,
                        "mean_early_lead": float(record["early_lead"]),
                        "mean_late_lead": float(record["late_lead"]),
                        "n_for": 1,
                        "n_against": 1,
                        "matching_retention": matching_retention,
                        "post_convergence_eligible": post_convergence,
                        "n_stimulus_pairs_subject_condition": n_stimulus_pairs,
                        "n_post_convergence_pairs_subject_condition": n_post_pairs,
                        "post_convergence_pair_fraction": float(n_post_pairs / n_stimulus_pairs)
                        if n_stimulus_pairs else float("nan"),
                        "n_candidates_for": int(len(for_records)),
                        "n_candidates_against": int(len(against_records)),
                        "n_candidates_for_total": n_for_total,
                        "n_candidates_against_total": n_against_total,
                        "n_input_trials_subject_condition": int(len(frame)),
                        "matched_trial_id": str(record["trial_id"]),
                        "decision_token_index": record["decision_token_index"],
                        "lead_path": json.dumps(list(record["lead_path"])),
                        "trajectory_rmse": rmse,
                        "late_trajectory_max_distance": absolute_distance,
                        "max_late_trajectory_distance": max_late_trajectory_distance,
                        "matching_rule": "stimulus_only_equal_early_abs_and_jump6_lead_greedy_rmse",
                        "decision_after_convergence": post_convergence,
                    })
    return pd.DataFrame(rows)


def matched_sequence_audit(
    matched: pd.DataFrame,
    features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Collapse matched-pair retention/balance diagnostics by cell."""
    if matched.empty and features is None:
        return pd.DataFrame()
    input_counts: dict[tuple[object, object], int] = {}
    if features is not None:
        trials = task_trials(features)
        input_counts = {
            (subject, condition): int(len(group))
            for (subject, condition), group in trials.groupby(
                ["subject", "condition"], sort=True
            )
        }
    matched_groups = {
        key: group for key, group in matched.groupby(
            ["subject", "condition"], sort=True
        )
    } if not matched.empty else {}
    rows = []
    for key in sorted(set(input_counts) | set(matched_groups), key=lambda item: (str(item[0]), str(item[1]))):
        subject, condition = key
        group = matched_groups.get(key, pd.DataFrame())
        if group.empty:
            rows.append({
                "analysis": "ssm_matched_sequence_audit",
                "subject": subject,
                "condition": condition,
                "early_jumps": 3,
                "convergence_jump": 6,
                "max_late_trajectory_distance": 2.0,
                "n_input_trials": input_counts[key],
                "n_stimulus_pairs": 0,
                "n_post_convergence_pairs": 0,
                "post_convergence_pair_fraction": float("nan"),
                "n_post_convergence_trials": 0,
                "stimulus_pair_retention": 0.0,
                "post_convergence_pair_retention": 0.0,
                "paired_bias_count_ratio": float("nan"),
                "early_lead_abs_mean_difference": float("nan"),
                "convergence_lead_mean_difference": float("nan"),
                "trajectory_rmse_mean": float("nan"),
                "trajectory_rmse_max": float("nan"),
                "late_trajectory_max_distance_max": float("nan"),
                "matching_rule": "stimulus_only_equal_early_abs_and_jump6_lead_greedy_rmse",
            })
            continue
        pairs = group.drop_duplicates("pair_id")
        row = pairs.iloc[0]
        n_stimulus_pairs = int(len(pairs))
        n_post_pairs = int(
            pairs["post_convergence_eligible"].fillna(False).astype(bool).sum()
        )
        pair_pivot = group.pivot_table(
            index="pair_id", columns="early_bias",
            values=["early_lead_abs", "convergence_lead"], aggfunc="first",
        )
        early_difference = (
            pair_pivot[("early_lead_abs", "against")]
            - pair_pivot[("early_lead_abs", "for")]
        ).dropna() if ("early_lead_abs", "against") in pair_pivot and ("early_lead_abs", "for") in pair_pivot else pd.Series(dtype=float)
        convergence_difference = (
            pair_pivot[("convergence_lead", "against")]
            - pair_pivot[("convergence_lead", "for")]
        ).dropna() if ("convergence_lead", "against") in pair_pivot and ("convergence_lead", "for") in pair_pivot else pd.Series(dtype=float)
        rows.append({
            "analysis": "ssm_matched_sequence_audit",
            "subject": subject,
            "condition": condition,
            "early_jumps": int(row.get("early_jumps", 3)),
            "convergence_jump": int(row["convergence_jump"]),
            "max_late_trajectory_distance": float(row["max_late_trajectory_distance"]),
            "n_input_trials": int(row["n_input_trials_subject_condition"]),
            "n_stimulus_pairs": n_stimulus_pairs,
            "n_post_convergence_pairs": n_post_pairs,
            "post_convergence_pair_fraction": float(n_post_pairs / n_stimulus_pairs)
            if n_stimulus_pairs else float("nan"),
            "n_post_convergence_trials": int(n_post_pairs * 2),
            "stimulus_pair_retention": float(
                2 * n_stimulus_pairs / max(int(row["n_input_trials_subject_condition"]), 1)
            ),
            "post_convergence_pair_retention": float(
                2 * n_post_pairs / max(int(row["n_input_trials_subject_condition"]), 1)
            ),
            "paired_bias_count_ratio": float(
                len(group.loc[group["early_bias"] == "against"])
                / max(len(group.loc[group["early_bias"] == "for"]), 1)
            ),
            "early_lead_abs_mean_difference": float(early_difference.mean()) if len(early_difference) else float("nan"),
            "convergence_lead_mean_difference": float(convergence_difference.mean()) if len(convergence_difference) else float("nan"),
            "trajectory_rmse_mean": float(
                pd.to_numeric(pairs["trajectory_rmse"], errors="coerce").mean()
            ),
            "trajectory_rmse_max": float(
                pd.to_numeric(pairs["trajectory_rmse"], errors="coerce").max()
            ),
            "late_trajectory_max_distance_max": float(
                pd.to_numeric(pairs["late_trajectory_max_distance"], errors="coerce").max()
            ),
            "matching_rule": row["matching_rule"],
        })
    return pd.DataFrame(rows)


def matched_sequence_statistics(matched: pd.DataFrame) -> pd.DataFrame:
    """Test early-bias differences on subject-level matched summaries."""
    if matched.empty:
        return pd.DataFrame()
    if "post_convergence_eligible" in matched:
        matched = matched.loc[matched["post_convergence_eligible"].fillna(False).astype(bool)]
    if matched.empty:
        return pd.DataFrame()
    rows = []
    for condition, group in matched.groupby("condition", sort=True):
        pivot = group.pivot_table(
            index=["subject", "pair_id"],
            columns="early_bias",
            values=["mean_dt_ms", "mean_accuracy"],
            aggfunc="mean",
        )
        for measure in ("mean_dt_ms", "mean_accuracy"):
            if (measure, "for") not in pivot or (measure, "against") not in pivot:
                continue
            pair_differences = (pivot[(measure, "against")] - pivot[(measure, "for")]).dropna()
            differences = pair_differences.groupby(level="subject").mean()
            rows.append({
                "analysis": "matched_sequence",
                "condition": condition,
                "measure": measure,
                "n_subjects": int(differences.index.get_level_values("subject").nunique()),
                "n_pairs": int(len(pair_differences)),
                "mean_against_minus_for": float(differences.mean()) if len(differences) else float("nan"),
                **one_sample_statistics(differences),
            })
    return pd.DataFrame(rows)


def _matched_path(value: object) -> tuple[int, ...]:
    """Decode the JSON path persisted by the matched-sequence derivative."""
    if isinstance(value, tuple):
        return tuple(int(item) for item in value)
    if isinstance(value, list):
        return tuple(int(item) for item in value)
    try:
        decoded = json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid matched lead path: {value!r}") from error
    return tuple(int(item) for item in decoded)


def matched_sequence_model_predictions(
    features: pd.DataFrame,
    fits: pd.DataFrame,
    matched: pd.DataFrame,
    *,
    settings: FitSettings | None = None,
) -> pd.DataFrame:
    """Predict behavior for the exact retained matched histories.

    For each fitted subject × condition × model × pair × early-bias row, the
    correct probability and mean decision time are conditioned on first
    passage after the prespecified convergence jump.  No new matching occurs
    here: this table is keyed to the already retained stimulus-only pairs.
    ``settings`` are those the fits were made under, :data:`DEFAULT_SETTINGS`
    when omitted.
    """
    if matched.empty or fits.empty:
        return pd.DataFrame()
    settings = DEFAULT_SETTINGS if settings is None else settings
    require_columns(matched, ["subject", "condition", "pair_id", "early_bias", "lead_path", "convergence_jump"])
    rows = []
    for fit in fits.loc[fits["converged"].fillna(False).astype(bool)].to_dict("records"):
        fit_condition = str(fit["condition"]).lower()
        selected = matched.loc[
            (matched["subject"].astype(str) == str(fit["subject"]))
            & (matched["condition"].astype(str).str.lower() == fit_condition)
        ]
        if "post_convergence_eligible" in selected:
            selected = selected.loc[
                selected["post_convergence_eligible"].fillna(False).astype(bool)
            ]
        if selected.empty:
            continue
        values = {name: float(fit[name]) for name in MODEL_PARAMETERS[str(fit["model"])]}
        model = _build_model(
            str(fit["model"]), float(fit["t_dur_s"]), values, settings=settings
        )
        for record in selected.to_dict("records"):
            path = _matched_path(record["lead_path"])
            solution = model.solve(conditions={"lead_path": path})
            times = np.asarray(model.t_domain(), dtype=float)
            after = times >= float(record["convergence_jump"]) * TOKEN_INTERVAL_S
            correct_density = np.asarray(solution.pdf("correct"), dtype=float)
            error_density = np.asarray(solution.pdf("error"), dtype=float)
            total_density = correct_density + error_density
            total_mass = float(np.sum(total_density[after]) * model.dt)
            correct_mass = float(np.sum(correct_density[after]) * model.dt)
            mean_time = float(
                np.sum(times[after] * total_density[after]) * model.dt / total_mass
            ) if total_mass > 0 else float("nan")
            rows.append({
                "analysis": "ssm_matched_sequence_model_prediction",
                "subject": fit["subject"],
                "condition": fit_condition,
                "model": fit["model"],
                "pair_id": record["pair_id"],
                "early_bias": record["early_bias"],
                "convergence_jump": int(record["convergence_jump"]),
                "lead_path": json.dumps(list(path)),
                "n_trials": int(record["n_trials"]),
                "predicted_survival_after_convergence": total_mass,
                "predicted_accuracy_after_convergence": correct_mass / total_mass if total_mass > 0 else float("nan"),
                "predicted_mean_rt_after_convergence_s": mean_time,
            })
    return pd.DataFrame(rows)


def matched_sequence_model_statistics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize against-minus-for predictions on retained matched pairs."""
    if predictions.empty:
        return pd.DataFrame()
    rows = []
    for (condition, model), group in predictions.groupby(["condition", "model"], sort=True):
        pivot = group.pivot_table(
            index=["subject", "pair_id"], columns="early_bias",
            values=["predicted_accuracy_after_convergence", "predicted_mean_rt_after_convergence_s"],
            aggfunc="mean",
        )
        for measure in ("predicted_accuracy_after_convergence", "predicted_mean_rt_after_convergence_s"):
            if (measure, "for") not in pivot or (measure, "against") not in pivot:
                continue
            pair_differences = (pivot[(measure, "against")] - pivot[(measure, "for")]).dropna()
            differences = pair_differences.groupby(level="subject").mean()
            rows.append({
                "analysis": "ssm_matched_sequence_model",
                "condition": condition,
                "model": model,
                "measure": measure,
                "n_subjects": int(differences.index.nunique()),
                "n_pairs": int(len(pair_differences)),
                "mean_against_minus_for": float(differences.mean()) if len(differences) else float("nan"),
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
    if "post_convergence_eligible" in matched:
        matched = matched.loc[
            matched["post_convergence_eligible"].fillna(False).astype(bool)
        ]
    if matched.empty:
        return pd.DataFrame()

    def _subject_contrasts(
        frame: pd.DataFrame, values: list[str]
    ) -> pd.DataFrame:
        pivot = frame.pivot_table(
            index=["subject", "pair_id"], columns="early_bias",
            values=values, aggfunc="mean",
        )
        out = {}
        for measure in values:
            if (measure, "for") not in pivot or (measure, "against") not in pivot:
                continue
            differences = (pivot[(measure, "against")] - pivot[(measure, "for")]).dropna()
            out[measure] = differences.groupby(level="subject").mean()
        return pd.DataFrame(out)

    rows = []
    for condition, observed_group in matched.groupby("condition", sort=True):
        observed = _subject_contrasts(
            observed_group, list(_MATCHED_PREDICTED_MEASURES)
        )
        # Conditions are cased differently in the two tables ("Fast"/"fast").
        predicted_group = predictions.loc[
            predictions["condition"].astype(str).str.lower()
            == str(condition).lower()
        ]
        for model, model_group in predicted_group.groupby("model", sort=True):
            predicted = _subject_contrasts(
                model_group, [name for name, _ in _MATCHED_PREDICTED_MEASURES.values()]
            )
            for measure, (predicted_name, scale) in _MATCHED_PREDICTED_MEASURES.items():
                if measure not in observed or predicted_name not in predicted:
                    continue
                aligned = pd.DataFrame({
                    "observed": observed[measure],
                    "predicted": predicted[predicted_name] * scale,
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


def _integrate_timecourse_density(times: np.ndarray, density: np.ndarray) -> float:
    """Integrate a downsampled time-course density in seconds."""
    finite = np.isfinite(times) & np.isfinite(density)
    times = np.asarray(times[finite], dtype=float)
    density = np.clip(np.asarray(density[finite], dtype=float), 0.0, None)
    if not len(times):
        return float("nan")
    order = np.argsort(times)
    times = times[order]
    density = density[order]
    unique, inverse = np.unique(times, return_inverse=True)
    if len(unique) != len(times):
        density = np.asarray(
            [density[inverse == index].mean() for index in range(len(unique))],
            dtype=float,
        )
        times = unique
    if len(times) == 1:
        return float(density[0] * TIME_COURSE_STEP_S)
    return float(np.sum(0.5 * (density[:-1] + density[1:]) * np.diff(times)))


def _timecourse_density_quantiles(
    times: np.ndarray,
    density: np.ndarray,
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
) -> tuple[float, dict[float, float]]:
    """Return mass and outcome-conditional quantiles from time-course rows."""
    finite = np.isfinite(times) & np.isfinite(density)
    times = np.asarray(times[finite], dtype=float)
    density = np.clip(np.asarray(density[finite], dtype=float), 0.0, None)
    if not len(times):
        return float("nan"), {quantile: float("nan") for quantile in quantiles}
    order = np.argsort(times)
    times = times[order]
    density = density[order]
    unique, inverse = np.unique(times, return_inverse=True)
    if len(unique) != len(times):
        density = np.asarray(
            [density[inverse == index].mean() for index in range(len(unique))],
            dtype=float,
        )
        times = unique
    mass = _integrate_timecourse_density(times, density)
    if not np.isfinite(mass) or mass <= 0:
        return mass, {quantile: float("nan") for quantile in quantiles}
    if len(times) == 1:
        cumulative = np.asarray([mass], dtype=float)
    else:
        increments = 0.5 * (density[:-1] + density[1:]) * np.diff(times)
        cumulative = np.concatenate(([0.0], np.cumsum(increments)))
        cumulative[-1] = mass
    return mass, {
        quantile: float(np.interp(quantile * mass, cumulative, times))
        for quantile in quantiles
    }


def _distribution_metrics_from_timecourse(course: pd.DataFrame) -> dict[str, object]:
    """Compute masses and conditional quantiles from one time-course cell."""
    grouped = (
        course.assign(_time=pd.to_numeric(course["time_s"], errors="coerce"))
        .groupby("_time", as_index=False)[
            ["predicted_density_correct", "predicted_density_error"]
        ]
        .mean()
        .dropna(subset=["_time"])
    )
    times = grouped["_time"].to_numpy(dtype=float)
    correct_mass, correct_quantiles = _timecourse_density_quantiles(
        times,
        pd.to_numeric(grouped["predicted_density_correct"], errors="coerce").to_numpy(dtype=float),
    )
    error_mass, error_quantiles = _timecourse_density_quantiles(
        times,
        pd.to_numeric(grouped["predicted_density_error"], errors="coerce").to_numpy(dtype=float),
    )
    return {
        "predicted_correct_mass": correct_mass,
        "predicted_error_mass": error_mass,
        "predicted_decision_mass": (
            float(correct_mass + error_mass)
            if np.isfinite(correct_mass) and np.isfinite(error_mass)
            else float("nan")
        ),
        # This preserves the existing PyDDM convention: ``prob('correct')``
        # is the probability of a correct first passage, rather than a
        # renormalization conditional on a decision within the finite horizon.
        "predicted_accuracy": correct_mass,
        "predicted_quantiles": {
            "correct": correct_quantiles,
            "error": error_quantiles,
        },
    }


def fitted_distribution_checks(
    features: pd.DataFrame,
    fits: pd.DataFrame,
    *,
    timecourse: pd.DataFrame | None = None,
    settings: FitSettings | None = None,
) -> pd.DataFrame:
    """Compare observed and fitted correct/error RT quantiles by cell/class.

    ``features`` retain their acquisition labels (``Fast``/``Slow``), while
    fitted tables use normalized labels (``all``/``fast``/``slow``).  The
    shared subject/condition grouping helper is therefore used for both the
    pooled and condition-specific frames.  When the primary ``ssmtimecourse``
    derivative is supplied, its already-computed density rows are integrated
    and no PyDDM paths are solved again.  Raw decision-time quantiles always
    come directly from the trial features.  Without ``timecourse`` the legacy
    model-solving fallback remains available for small standalone uses; it
    solves under ``settings``, :data:`DEFAULT_SETTINGS` when omitted.
    """
    settings = DEFAULT_SETTINGS if settings is None else settings
    trials = task_trials(features)
    require_columns(trials, ["subject", "condition", "isCorrect", "dt_ms"])
    frames = {
        (str(subject), str(condition).lower()): _decision_frame(selected)
        for subject, condition, selected in subject_condition_groups(trials)
    }
    timecourse_lookup: dict[tuple[str, str, str, str], pd.DataFrame] = {}
    if timecourse is not None:
        require_columns(
            timecourse,
            [
                "subject", "condition", "model", "trial_class", "time_s",
                "predicted_density_correct", "predicted_density_error",
            ],
        )
        normalized = timecourse.copy()
        normalized["_subject"] = normalized["subject"].astype(str)
        normalized["_condition"] = normalized["condition"].astype(str).str.lower()
        normalized["_model"] = normalized["model"].astype(str)
        normalized["_trial_class"] = normalized["trial_class"].astype(str)
        timecourse_lookup = {
            (str(subject), str(condition), str(model), str(trial_class)): group
            for (subject, condition, model, trial_class), group in normalized.groupby(
                ["_subject", "_condition", "_model", "_trial_class"], sort=False
            )
        }

    rows = []
    quantiles = (0.1, 0.5, 0.9)
    for fit in fits.loc[fits["converged"].fillna(False).astype(bool)].to_dict("records"):
        subject = str(fit["subject"])
        condition = str(fit["condition"]).lower()
        frame = frames.get((subject, condition))
        if frame is None or frame.empty:
            continue
        model_name = str(fit["model"])
        model = None
        solutions = {}
        if timecourse is None:
            values = {name: float(fit[name]) for name in MODEL_PARAMETERS[model_name]}
            model = _build_model(
                model_name, float(fit["t_dur_s"]), values, settings=settings
            )
        for trial_class, group in _class_groups(frame):
            if group.empty:
                continue
            source = "ssmtimecourse" if timecourse is not None else "model_solve"
            metrics = None
            if timecourse is not None:
                course = timecourse_lookup.get(
                    (subject, condition, model_name, str(trial_class))
                )
                if course is None or course.empty:
                    continue
                metrics = _distribution_metrics_from_timecourse(course)
            else:
                weights = group["lead_path"].value_counts(normalize=True).to_dict()
                solutions = {
                    path: model.solve(conditions={"lead_path": path})
                    for path in weights
                }
                correct_mass = float(
                    sum(weight * solutions[path].prob("correct") for path, weight in weights.items())
                )
                error_mass = float(
                    sum(weight * solutions[path].prob("error") for path, weight in weights.items())
                )
                metrics = {
                    "predicted_correct_mass": correct_mass,
                    "predicted_error_mass": error_mass,
                    "predicted_decision_mass": correct_mass + error_mass,
                    "predicted_accuracy": correct_mass,
                    "predicted_quantiles": {
                        "correct": _predicted_quantiles(model, weights, quantiles, choice="correct"),
                        "error": _predicted_quantiles(model, weights, quantiles, choice="error"),
                    },
                }
            for outcome, code in (("correct", 1), ("error", 0)):
                observed = group.loc[group["correct"] == code, "rt"].to_numpy(dtype=float)
                observed = observed[np.isfinite(observed)]
                for quantile in quantiles:
                    rows.append({
                        "analysis": "ssm_fitted_distribution_check",
                        "subject": subject,
                        "condition": condition,
                        "model": model_name,
                        "trial_class": trial_class,
                        "outcome": outcome,
                        "quantile": quantile,
                        "n_observed": int(len(observed)),
                        "observed_rt_s": (
                            float(np.quantile(observed, quantile))
                            if len(observed) else float("nan")
                        ),
                        "predicted_rt_s": metrics["predicted_quantiles"][outcome][quantile],
                        "predicted_correct_mass": metrics["predicted_correct_mass"],
                        "predicted_error_mass": metrics["predicted_error_mass"],
                        "predicted_decision_mass": metrics["predicted_decision_mass"],
                        "predicted_accuracy": metrics["predicted_accuracy"],
                        "prediction_source": source,
                    })
    return pd.DataFrame(rows)


def robustness_grid(
    features: pd.DataFrame,
    *,
    n_jobs: int = 1,
    n_starts: int = 1,
    configurations: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Run the prespecified solver-grid and parameter-bound robustness refits.

    ``configurations`` is optional for backwards-compatible local use.  The
    cluster workflow supplies one configuration per subject-array task.  The
    returned table retains every subject × condition × model fit row and its
    active parameter bounds; group summaries are derived separately.
    """
    configuration_specs = (
        ("baseline", 0.01, 1.0),
        ("solver_20ms", 0.02, 1.0),
        ("expanded_bounds", 0.01, 2.0),
        # Decision time already has simple RT removed. If that removes more
        # than the task's sensory and motor delays, the fitted extra delay
        # would want to be negative; at the baseline lower limit of 0 it
        # cannot say so. Here it may go to -0.3 s.
        ("nondecision_below_zero", 0.01, 1.0),
    )
    wanted = set(configurations or ROBUSTNESS_CONFIGURATIONS)
    unknown = wanted.difference(name for name, *_ in configuration_specs)
    if unknown:
        raise ValueError(f"unknown robustness configurations: {sorted(unknown)}")
    rows = []
    for name, step, bound_multiplier in configuration_specs:
        if name not in wanted:
            continue
        ranges = dict(PARAMETER_RANGES)
        for parameter, (lower, upper) in PARAMETER_RANGES.items():
            if name == "expanded_bounds" and parameter not in {"urgency_scale", "urgency_onset_s", "collapse_rate"}:
                continue
            ranges[parameter] = (lower, upper * bound_multiplier)
        if name == "nondecision_below_zero":
            ranges["nondecision_s"] = (
                NONDECISION_FLOOR_S, PARAMETER_RANGES["nondecision_s"][1]
            )
        settings = replace(
            DEFAULT_SETTINGS, solver_step_s=step, parameter_ranges=ranges
        )
        fits = fit_mechanistic_model_set(
            features,
            n_jobs=n_jobs,
            n_starts=n_starts,
            compute_uncertainty=False,
            settings=settings,
        )
        fits = fits.copy()
        fits.insert(0, "analysis", "ssm_robustness_grid")
        fits.insert(1, "configuration", name)
        fits["solver_step_s"] = step
        fits["bound_multiplier"] = bound_multiplier
        fits["parameter_ranges"] = json.dumps(
            {parameter: list(bounds) for parameter, bounds in ranges.items()},
            sort_keys=True,
        )
        for parameter, (lower, upper) in ranges.items():
            fits[f"{parameter}_lower_bound"] = lower
            fits[f"{parameter}_upper_bound"] = upper
        # PyDDM's absorbing boundary handles crossings numerically on the
        # grid; no separate overshoot correction is applied.
        fits["boundary_crossing"] = "absorbing_numerical_grid"
        fits["overshoot_correction"] = "none"
        rows.append(fits)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def robustness_statistics(
    robustness: pd.DataFrame,
    *,
    baseline_configuration: str = "baseline",
) -> pd.DataFrame:
    """Summarize full robustness rows and paired changes from baseline."""
    required = {
        "configuration", "subject", "condition", "model", "delta_bic",
        "converged", "boundary_hit",
    }
    require_columns(robustness, sorted(required))
    if robustness.empty:
        return pd.DataFrame()
    rows = []
    for (configuration, condition, model), group in robustness.groupby(
        ["configuration", "condition", "model"], sort=True
    ):
        values = pd.to_numeric(group["delta_bic"], errors="coerce")
        contrast = _paired_contrast_from_differences(values)
        targeted_near_upper = {}
        targeted_flags = []
        for parameter in ("urgency_scale", "urgency_onset_s", "collapse_rate"):
            near_upper = near_upper_bound(group, parameter)
            targeted_near_upper[parameter] = int(near_upper.sum())
            targeted_flags.append(near_upper)
        ndt = pd.to_numeric(
            group.get("nondecision_s", pd.Series(np.nan, index=group.index)),
            errors="coerce",
        )
        ndt_lower = pd.to_numeric(
            group.get(
                "nondecision_s_lower_bound",
                pd.Series(PARAMETER_RANGES["nondecision_s"][0], index=group.index),
            ),
            errors="coerce",
        )
        ndt_upper = pd.to_numeric(
            group.get(
                "nondecision_s_upper_bound",
                pd.Series(PARAMETER_RANGES["nondecision_s"][1], index=group.index),
            ),
            errors="coerce",
        )
        ndt_near_lower = (ndt - ndt_lower).le(
            0.01 * (ndt_upper - ndt_lower)
        ) & ndt.notna()
        rows.append({
            "analysis": "ssm_robustness_summary",
            "configuration": configuration,
            "condition": condition,
            "model": model,
            "criterion": "delta_bic",
            "n_subjects": int(group["subject"].nunique()),
            "n_converged": int(group["converged"].fillna(False).astype(bool).sum()),
            "convergence_rate": float(group["converged"].fillna(False).astype(bool).mean()),
            "n_boundary_hit": int(group["boundary_hit"].fillna(False).astype(bool).sum()),
            "boundary_rate": float(group["boundary_hit"].fillna(False).astype(bool).mean()),
            **{f"{parameter}_near_upper": count for parameter, count in targeted_near_upper.items()},
            "n_targeted_near_upper": int(
                np.logical_or.reduce([flag.to_numpy(dtype=bool) for flag in targeted_flags]).sum()
            ) if targeted_flags else 0,
            "nondecision_s_near_lower": int(ndt_near_lower.sum()),
            "n_subjects_favoring_candidate": contrast.pop("n_subjects_favoring_b"),
            "n_subjects_favoring_ddm": contrast.pop("n_subjects_favoring_a"),
            **contrast,
        })
    baseline = robustness.loc[
        robustness["configuration"] == baseline_configuration,
        ["subject", "condition", "model", "delta_bic"],
    ].rename(columns={"delta_bic": "baseline_delta_bic"})
    alternatives = robustness.loc[
        robustness["configuration"] != baseline_configuration,
        ["configuration", "subject", "condition", "model", "delta_bic"],
    ]
    paired = alternatives.merge(
        baseline, on=["subject", "condition", "model"], how="inner"
    )
    for (configuration, condition, model), group in paired.groupby(
        ["configuration", "condition", "model"], sort=True
    ):
        differences = (
            pd.to_numeric(group["delta_bic"], errors="coerce")
            - pd.to_numeric(group["baseline_delta_bic"], errors="coerce")
        ).replace([np.inf, -np.inf], np.nan).dropna()
        contrast = _paired_contrast_from_differences(differences)
        rows.append({
            "analysis": "ssm_robustness_paired_sensitivity",
            "configuration": configuration,
            "condition": condition,
            "model": model,
            "criterion": "delta_bic_change_vs_baseline",
            "n_subjects": int(len(differences)),
            "n_converged": np.nan,
            "convergence_rate": np.nan,
            "n_boundary_hit": np.nan,
            "boundary_rate": np.nan,
            "n_near_upper_or_boundary": np.nan,
            "n_subjects_favoring_candidate": contrast.pop("n_subjects_favoring_b"),
            "n_subjects_favoring_ddm": contrast.pop("n_subjects_favoring_a"),
            **contrast,
        })
    # The Fast-minus-Slow urgency contrast under every configuration. Without
    # this the grid answers only "does the winning model change?", and the
    # figure that draws the parameter contrast has no registered defence
    # against the objection that its estimates are censored: `urgency_scale`
    # sits on its upper bound in a minority of cells, and asymmetrically by
    # condition. `expanded_bounds` is the configuration that answers it, since
    # it removes the censoring outright.
    # Robustness tables that carry only the criterion columns -- a grid run
    # for delta BIC alone, or a fixture -- get no parameter rows rather than a
    # KeyError on the first missing parameter.
    has_parameters = set(MODEL_PARAMETERS["urgency"]).issubset(robustness.columns)
    for configuration, group in (
        robustness.groupby("configuration", sort=True) if has_parameters else []
    ):
        contrast = urgency_condition_contrast(group)
        if contrast.empty:
            continue
        paired_cells = group.loc[
            (group["model"] == "urgency") & group["condition"].isin(["fast", "slow"])
        ]
        for _, row in contrast.iterrows():
            parameter = str(row["parameter"])
            rows.append({
                "analysis": "ssm_robustness_parameter_contrast",
                "configuration": configuration,
                "condition": "fast_minus_slow",
                "model": "urgency",
                "criterion": parameter,
                "parameter": parameter,
                "n_cells_near_upper_bound": int(
                    near_upper_bound(paired_cells, parameter).sum()
                ) if parameter in PARAMETER_RANGES else np.nan,
                **{
                    key: value for key, value in row.items()
                    if key not in {"analysis", "parameter", "test"}
                },
            })
    return pd.DataFrame(rows)


def fitted_predictions(
    features: pd.DataFrame,
    fits: pd.DataFrame,
    *,
    settings: FitSettings | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate each fitted model, for plotting and for reuse as a regressor.

    Parameters
    ----------
    features
        Canonical trial-feature table, the same one the models were fitted to.
    fits
        Output of :func:`fit_sequential_sampling_models`, including
        ``t_dur_s``.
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
        One row per trial and model, holding the criterion and decision
        variable the fitted model puts at that trial's decision time, and the
        accuracy it predicts for that trial's token sequence.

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
    time_course_rows = []
    trial_rows = []
    for fit in fits.loc[fits["converged"].astype(bool)].to_dict("records"):
        frame = frames.get((fit["subject"], fit["condition"]))
        if frame is None or frame.empty:
            continue
        courses, predictions = _cell_predictions(fit, frame, settings=settings)
        time_course_rows.extend(courses)
        trial_rows.extend(predictions)
    return pd.DataFrame(time_course_rows), pd.DataFrame(trial_rows)


def _cell_predictions(
    fit: dict,
    frame: pd.DataFrame,
    *,
    settings: FitSettings = DEFAULT_SETTINGS,
) -> tuple[list[dict], list[dict]]:
    """Evaluate one fitted subject, condition and model over its own trials."""
    model_name = str(fit["model"])
    values = {name: float(fit[name]) for name in MODEL_PARAMETERS[model_name]}
    model = _build_model(model_name, float(fit["t_dur_s"]), values, settings=settings)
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
        trajectories[path] = _mean_decision_variable(
            model_name, values, path, times, settings=settings
        )

    stride = max(1, int(round(TIME_COURSE_STEP_S / step)))
    edges = np.append(times, times[-1] + step)
    keys = {"subject": fit["subject"], "condition": fit["condition"], "model": model_name}
    course_rows = []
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

    trial_rows = []
    for trial in frame.to_dict("records"):
        index = min(int(trial["rt"] / step), times.size - 1)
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
                "predicted_accuracy": float(
                    solutions[trial["lead_path"]].prob("correct")
                ),
            }
        )
    return course_rows, trial_rows


def _class_groups(frame: pd.DataFrame):
    """Yield the pooled frame and then each declared trial class within it."""
    yield "all", frame
    for trial_class in sorted(frame["trial_class"].unique()):
        yield trial_class, frame.loc[frame["trial_class"] == trial_class]
