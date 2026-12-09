"""Tests for meg_tokens.behavior.analyses.sequential_sampling.

The evidence trajectory, the model definitions and the group layers are tested
on written-out tables and single model solves, and run in milliseconds.
Fitting an accumulator is a differential-evolution search over a diffusion
solve and takes minutes per subject, so the tests that run the fit itself run
only when ``MEG_TOKENS_RUN_MODEL_FITS`` is set:

    MEG_TOKENS_RUN_MODEL_FITS=1 python -m pytest \
        tests/behavior/test_analyses_sequential_sampling.py

Tests are grouped one per contract rather than one per assertion: the held-out
scoring rule, for instance, is one behaviour whether it is read through the
baseline comparison, the pairwise comparison, or the per-subject differences.
Some tests call private helpers of ``models`` and ``fitting`` because those
helpers are the scientific definition under test (the evidence signal, a
model's drift and threshold, the standard-error rule); each says so.
"""

import json
import os
import pickle

import numpy as np
import pandas as pd
import pytest

from meg_tokens.behavior.analyses.sequential_sampling import (
    FIT_N_STARTS,
    FitSettings,
    MECHANISTIC_MODELS,
    MODEL_PARAMETERS,
    PARAMETER_RANGES,
    ROBUSTNESS_CONFIGURATIONS,
    TOKEN_INTERVAL_S,
    fit_sequential_sampling_models,
    heldout_model_statistics,
    heldout_pairwise_model_statistics,
    heldout_pairwise_subject_differences,
    model_recovery,
    parameter_recovery,
    robustness_grid,
    robustness_statistics,
)
from meg_tokens.behavior.analyses.sequential_sampling.models import (
    _evidence,
    build_model,
    lead_path,
)
from meg_tokens.workflows.sequential_sampling import (
    _ssm_fit_metadata,
    _validate_heldout_coverage,
    _validate_primary_fit_diagnostics,
)

from tests.behavior.factories import trial_features


requires_model_fits = pytest.mark.skipif(
    not os.environ.get("MEG_TOKENS_RUN_MODEL_FITS"),
    reason=(
        "Set MEG_TOKENS_RUN_MODEL_FITS=1 to run the accumulator fits, which "
        "take minutes per subject."
    ),
)

PATH = (1, 2, 3, 2, 3, 4)


def _model(name, **values):
    """Build a model at mid-range parameters, overriding those a test fixes."""
    pytest.importorskip("pyddm")
    defaults = {p: sum(PARAMETER_RANGES[p]) / 2 for p in MODEL_PARAMETERS[name]}
    return build_model(name, {**defaults, **values})


_UNEQUAL_FOLDS = pd.DataFrame(
    [
        {
            "subject": "H01",
            "condition": "fast",
            "model": "ddm",
            "fold": 0,
            "n_test": 1,
            "heldout_log_likelihood": -1.0,
            "heldout_log_likelihood_per_trial": -1.0,
        },
        {
            "subject": "H01",
            "condition": "fast",
            "model": "ddm",
            "fold": 1,
            "n_test": 3,
            "heldout_log_likelihood": -6.0,
            "heldout_log_likelihood_per_trial": -2.0,
        },
        {
            "subject": "H01",
            "condition": "fast",
            "model": "urgency",
            "fold": 0,
            "n_test": 1,
            "heldout_log_likelihood": -0.5,
            "heldout_log_likelihood_per_trial": -0.5,
        },
        {
            "subject": "H01",
            "condition": "fast",
            "model": "urgency",
            "fold": 1,
            "n_test": 3,
            "heldout_log_likelihood": -3.0,
            "heldout_log_likelihood_per_trial": -1.0,
        },
    ]
)


# --- evidence trajectory ------------------------------------------------------


def test_the_evidence_is_the_correct_target_lead_stepping_on_each_jump_and_holding():
    """The evidence signal every model integrates (``lead_path``,
    ``_evidence``): the signed running lead of the correct target, updated on
    each jump's own solver step and held at the last lead after the last jump.

    Jump times such as 0.6 s are not exact binary fractions (0.6 / 0.2 is just
    under 3), so each jump is checked on its own step.
    """
    assert lead_path("1121", correct_target=1) == (1, 2, 1, 2)
    assert lead_path("1121", correct_target=2) == (-1, -2, -1, -2)

    path = tuple(range(1, 16))
    assert _evidence(0.0, path) == 0.0
    for jump in range(1, 16):
        t = round(jump * TOKEN_INTERVAL_S, 2)
        assert _evidence(t, path) == float(jump)
        assert _evidence(t - 0.01, path) == float(jump - 1)
    for t in (16 * TOKEN_INTERVAL_S, 30 * TOKEN_INTERVAL_S):
        assert _evidence(t, path) == 15.0
    # The held value is the last lead, not the largest one.
    assert _evidence(10 * TOKEN_INTERVAL_S, (1, 2, 1)) == 1.0


def test_log_odds_evidence_is_the_design_success_probability_as_log_odds():
    """The *_logodds models' evidence: log(SP / (1 - SP)) of the correct
    target's design success probability (Cisek et al. 2009, Eq. 5) after each
    jump, 0 before the first token, and held at +/- MAX_LOG_ODDS once the
    outcome is decided."""
    from math import log

    from meg_tokens.behavior.analyses.sequential_sampling.models import (
        _evidence_log_odds,
    )
    from meg_tokens.behavior.math.evidence import MAX_LOG_ODDS
    from meg_tokens.behavior.math.probability import success_probability_profile

    sequence = "121121122112212"
    path = lead_path(sequence, correct_target=1)
    profile = success_probability_profile([int(c) for c in sequence], target=1)
    assert _evidence_log_odds(0.0, path) == 0.0
    for jump, sp in enumerate(profile, start=1):
        value = _evidence_log_odds(round(jump * TOKEN_INTERVAL_S, 2), path)
        expected = MAX_LOG_ODDS if sp >= 1.0 else -MAX_LOG_ODDS if sp <= 0.0 else log(sp / (1 - sp))
        assert value == pytest.approx(expected)
    assert MAX_LOG_ODDS == pytest.approx(log(255.0))


def test_log_odds_models_are_their_base_model_with_the_log_odds_input():
    """Same parameters as the base model; only the evidence differs, so with
    the evidence pinned to a constant the two drifts agree."""
    from meg_tokens.behavior.analyses.sequential_sampling.models import LOGODDS_BASE, base_model

    for model, base in LOGODDS_BASE.items():
        assert MODEL_PARAMETERS[model] == MODEL_PARAMETERS[base]
        assert base_model(model) == base
        assert model in MECHANISTIC_MODELS


# --- model definitions --------------------------------------------------------


@pytest.mark.parametrize("model", list(MODEL_PARAMETERS))
def test_every_model_carries_the_uniform_lapse_overlay(model):
    """The lapse mixture is set explicitly for every model, not left to PyDDM."""
    assert _model(model).get_dependence("overlay").overlays[-1].name == "easy_mixture_model"


@pytest.mark.parametrize(
    ("model", "reference"),
    [
        ("collapsing", "ddm"),
        ("urgency", "filtered_fixed"),
        ("additive_urgency", "filtered_fixed"),
    ],
)
def test_models_in_the_same_drift_family_compute_the_same_drift(model, reference):
    """The 2x2 design crosses the drift (integrated or filtered evidence) with
    the threshold (fixed or falling): models in one drift family differ only
    in their threshold."""
    drift = _model(model, drift_scale=1.0).get_dependence("drift")
    expected = _model(reference, drift_scale=1.0).get_dependence("drift")
    for t, x in ((0.5, 0.3), (1.1, -0.2)):
        conditions = {"lead_path": PATH}
        assert drift.get_drift(t=t, x=x, conditions=conditions) == pytest.approx(
            expected.get_drift(t=t, x=x, conditions=conditions)
        )


@pytest.mark.parametrize(
    ("model", "values", "expected"),
    [
        pytest.param("ddm", {"bound": 1.5}, lambda t: 1.5, id="ddm"),
        pytest.param("filtered_fixed", {"bound": 1.5}, lambda t: 1.5, id="filtered_fixed"),
        pytest.param(
            "collapsing",
            {"bound": 1.5, "collapse_rate": 2.0},
            lambda t: 0.75 / (t + 0.5),
            id="collapsing",
        ),
        pytest.param(
            "urgency",
            {"urgency_scale": 0.75, "urgency_onset_s": 0.5},
            lambda t: 0.75 / (t + 0.5),
            id="urgency",
        ),
        pytest.param(
            "additive_urgency",
            {"bound": 1.5, "additive_scale": 0.5},
            lambda t: 1.5 - 0.5 * t,
            id="additive_urgency",
        ),
    ],
)
def test_each_threshold_follows_its_definition(model, values, expected):
    """Fixed thresholds hold ``bound``. The collapsing threshold
    bound / (1 + rate t) is the urgency hyperbola scale / (t + onset) with
    scale = bound / rate and onset = 1 / rate, so the two share one
    expression. Additive urgency, added to both target channels, is a
    threshold falling linearly with time."""
    bound = _model(model, **values).get_dependence("bound")
    for t in (0.0, 0.4, 1.3, 2.7):
        assert bound.get_bound(t=t, conditions={}) == pytest.approx(expected(t))


def test_the_free_filter_is_the_published_filter_at_200_ms_and_integrates_when_long():
    """The leak form gain * E(t) - x / tau equals the filter form
    (drift_scale * E(t) - x) / tau at tau = 0.2 s with gain = drift_scale / tau,
    and becomes an integrator as tau grows."""
    pytest.importorskip("pyddm")
    urgency = dict(drift_scale=2.0, urgency_scale=1.0, urgency_onset_s=0.5, nondecision_s=0.0)
    free = {
        "leak_gain": 10.0,
        "filter_tau_s": 0.2,
        "urgency_scale": 1.0,
        "urgency_onset_s": 0.5,
        "nondecision_s": 0.0,
    }
    long = dict(free, filter_tau_s=1e6)
    fixed = build_model("urgency", urgency).get_dependence("drift")
    leak = build_model("urgency_free_tau", free).get_dependence("drift")
    integrator = build_model("urgency_free_tau", long).get_dependence("drift")
    for t, x in ((0.5, 0.3), (1.1, -0.2)):
        conditions = {"lead_path": PATH}
        assert leak.get_drift(t=t, x=x, conditions=conditions) == pytest.approx(
            fixed.get_drift(t=t, x=x, conditions=conditions)
        )
        assert integrator.get_drift(t=t, x=x, conditions=conditions) == pytest.approx(
            10.0 * _evidence(t, PATH), abs=1e-5
        )


def test_variability_models_reduce_to_their_base_without_variability():
    pytest.importorskip("pyddm")
    path = (1, 2, 1, 2, 3, 4, 5, 4, 5, 6)
    ddm = {"drift_scale": 1.5, "bound": 1.2, "nondecision_s": 0.1}
    urgency = dict(drift_scale=1.5, urgency_scale=0.8, urgency_onset_s=0.4, nondecision_s=0.1)
    none = {"start_fraction": 0.0, "nondecision_spread_s": 0.0}
    for base, values in (("ddm", ddm), ("urgency", urgency)):
        reference = build_model(base, values).solve(conditions={"lead_path": path})
        same = build_model(f"{base}_variability", {**values, **none}).solve(
            conditions={"lead_path": path}
        )
        assert np.allclose(same.pdf("correct"), reference.pdf("correct"), atol=1e-8)
        # With variability the prediction changes but stays a distribution.
        spread = build_model(
            f"{base}_variability",
            {**values, "start_fraction": 0.5, "nondecision_spread_s": 0.1},
        ).solve(conditions={"lead_path": path})
        assert not np.allclose(spread.pdf("correct"), reference.pdf("correct"), atol=1e-6)
        total = spread.prob("correct") + spread.prob("error") + spread.prob_undecided()
        assert total == pytest.approx(1.0, abs=1e-6)

    # The delay is uniform on [nondecision_s, nondecision_s + spread]: nothing
    # moves before nondecision_s, so no decision mass is shifted off the grid.
    values = {**ddm, "nondecision_s": 0.0, "start_fraction": 0.0, "nondecision_spread_s": 0.3}
    delayed = build_model("ddm_variability", values).solve(conditions={"lead_path": path})
    base = build_model("ddm", {**ddm, "nondecision_s": 0.0}).solve(conditions={"lead_path": path})
    lost = (base.prob("correct") + base.prob("error")) - (
        delayed.prob("correct") + delayed.prob("error")
    )
    assert abs(lost) < 0.01
    early = int(round(0.3 / 0.01))
    assert np.cumsum(delayed.pdf("correct"))[early] < np.cumsum(base.pdf("correct"))[early]


# --- fitting ------------------------------------------------------------------


@requires_model_fits
def test_the_fit_recovers_a_planted_urgency_signal():
    """Decisions simulated from filtered evidence gated by a growing urgency are
    fitted back to it, and the comparison selects urgency over integration."""
    planted = {
        "drift_scale": 0.8,
        "nondecision_s": 0.1,
        "urgency_scale": 0.6,
        "urgency_onset_s": 0.15,
    }
    model = build_model("urgency", planted)
    decision_times = []
    correct = []
    directions = []
    for sequence in ("111211121112111", "121212121212121", "211211211221122"):
        solution = model.solve(conditions={"lead_path": lead_path(sequence, correct_target=1)})
        sample = solution.resample(400, seed=1)
        for times, outcome in ((sample.choice_upper, True), (sample.choice_lower, False)):
            decision_times.extend(float(value) * 1000.0 for value in times)
            correct.extend([outcome] * len(times))
            directions.extend([sequence] * len(times))

    fits = fit_sequential_sampling_models(
        trial_features(
            dt_ms=decision_times,
            isCorrect=correct,
            token_directions=directions,
            nCorrectChoice=[1] * len(decision_times),
        )
    ).set_index(["condition", "model"])

    urgency = fits.loc[("all", "urgency")]
    assert urgency["urgency_scale"] == pytest.approx(planted["urgency_scale"], abs=0.2)
    assert urgency["drift_scale"] == pytest.approx(planted["drift_scale"], abs=0.3)
    assert urgency["urgency_onset_s"] == pytest.approx(planted["urgency_onset_s"], abs=0.2)
    assert urgency["delta_bic"] < 0
    assert urgency["urgency_scale_se"] > 0


def test_every_decision_must_end_a_solver_step_before_the_fit_horizon():
    """The horizon guard of the likelihood sample (``sample``): a decision
    time at the horizon would be scored against a truncated density."""
    pytest.importorskip("pyddm")
    from meg_tokens.behavior.analyses.sequential_sampling import DEFAULT_SETTINGS
    from meg_tokens.behavior.analyses.sequential_sampling.fitting import sample

    last = DEFAULT_SETTINGS.t_dur_s - DEFAULT_SETTINGS.solver_step_s
    frame = pd.DataFrame({"rt": [0.6, last - 0.001], "correct": [1, 0], "lead_path": [(1,), (1,)]})
    assert len(sample(frame, DEFAULT_SETTINGS)) == 2
    with pytest.raises(ValueError, match="horizon"):
        sample(frame.assign(rt=[0.6, last]), DEFAULT_SETTINGS)


def test_parallel_starts_give_the_sequential_fit_and_converge_only_with_the_best_start(monkeypatch):
    """Each seeded start is a separate worker task (``_fit_start``) joined by
    ``_finish_fit``; joining starts that arrive in any order must equal the
    one-process fit. The lowest objective wins, a failed start is recorded,
    and the fit has converged only if its best start did."""
    from meg_tokens.behavior.analyses.sequential_sampling import fitting

    def _start(model, frame, start, *, seed=0, settings=None):
        # Start 1 is best, start 2 failed; deterministic stand-ins for PyDDM.
        if start == 2:
            return {
                "start": 2,
                "objective": None,
                "estimates": None,
                "message": "",
                "error": "start_2:Boom:x",
            }
        value = {0: 12.0, 1: 10.0}[start]
        return {
            "start": start,
            "objective": value,
            "estimates": {name: float(start + 1) for name in MODEL_PARAMETERS[model]},
            "message": "Optimization terminated successfully.",
            "error": "",
        }

    monkeypatch.setattr(fitting, "_fit_start", _start)
    frame = pd.DataFrame({"rt": [0.6, 0.9], "correct": [1, 0], "lead_path": [(1,), (1,)]})
    one = fitting.fit_tasks([("ddm", frame)], n_jobs=1, n_starts=3, compute_uncertainty=False)[0]
    starts = [_start("ddm", frame, start) for start in (2, 0, 1)]
    finished = fitting._finish_fit("ddm", frame, starts, n_starts=3, compute_uncertainty=False)
    # NaN standard errors compare equal only as serialised text.
    assert json.dumps(one, sort_keys=True) == json.dumps(finished, sort_keys=True)
    assert one["best_start"] == 1 and one["log_likelihood"] == -10.0
    assert one["bound"] == 2.0 and "start_2:Boom" in one["fit_error"]
    assert one["optimizer_success"]

    # A best start that stopped at the generation limit has not converged.
    limited = [
        dict(start, message="Maximum number of iterations has been exceeded.")
        if start["start"] == 1
        else start
        for start in starts
    ]
    stopped = fitting._finish_fit("ddm", frame, limited, n_starts=3, compute_uncertainty=False)
    assert stopped["best_start"] == 1 and not stopped["optimizer_success"]
    assert json.loads(stopped["start_converged"]) == {"0": True, "1": False}

    # A start without a finite objective is never the best start.
    undefined = [
        dict(start, objective=float("nan")) if start["start"] == 0 else start for start in starts
    ]
    finite = fitting._finish_fit("ddm", frame, undefined, n_starts=3, compute_uncertainty=False)
    assert finite["best_start"] == 1 and finite["log_likelihood"] == -10.0


@requires_model_fits
def test_the_pool_returns_every_fit_in_task_order():
    """Pool fits come back in task order whatever order they finish in,
    and equal the one-process fits."""
    pytest.importorskip("pyddm")
    from meg_tokens.behavior.analyses.sequential_sampling import fitting

    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "rt": rng.uniform(0.3, 1.5, 80),
            "correct": rng.integers(0, 2, 80),
            "lead_path": [(1, 2, 3)] * 40 + [(1, 0, 1)] * 40,
        }
    )
    tasks = [("ddm", frame), ("collapsing", frame.iloc[:60].reset_index(drop=True))]
    one = fitting.fit_tasks(tasks, n_jobs=1, n_starts=2, compute_uncertainty=False)
    pooled = fitting.fit_tasks(tasks, n_jobs=2, n_starts=2, compute_uncertainty=False)
    assert json.dumps(one, sort_keys=True) == json.dumps(pooled, sort_keys=True)


def test_standard_errors_are_the_inverse_curvature_inside_the_ranges_only():
    """The observed-information rule (``_observed_information_se``) on a
    quadratic loss with a known information matrix; any stencil that would
    leave a range, a parameter at its limit, or a curvature that is not
    positive definite gives NaN rather than a number."""
    from meg_tokens.behavior.analyses.sequential_sampling.fitting import (
        _observed_information_se,
    )

    information = np.array([[4.0, 1.0, 0.0], [1.0, 2.0, 0.5], [0.0, 0.5, 1.0]])
    centre = np.array([0.5, 0.5, 0.5])

    def quadratic(values):
        offset = values - centre
        return 0.5 * offset @ information @ offset

    lower = np.zeros(3)
    upper = np.ones(3)
    steps = np.full(3, 0.01)
    errors = _observed_information_se(
        quadratic, centre, steps, lower, upper, np.zeros(3, dtype=bool)
    )
    expected = np.sqrt(np.diag(np.linalg.inv(information)))
    assert np.allclose(errors, expected, rtol=1e-6)

    # A held parameter is fixed: the others take the conditional curvature.
    held = np.array([False, False, True])
    errors = _observed_information_se(quadratic, centre, steps, lower, upper, held)
    assert np.isnan(errors[2])
    assert np.allclose(errors[:2], np.sqrt(np.diag(np.linalg.inv(information[:2, :2]))))

    # A stencil reaching past a limit (2 h on the diagonal) is never evaluated.
    near = centre.copy()
    near[0] = 0.015
    visited = []

    def recording(values):
        visited.append(values.copy())
        return quadratic(values)

    errors = _observed_information_se(recording, near, steps, lower, upper, np.zeros(3, dtype=bool))
    assert np.isnan(errors[0]) and np.isfinite(errors[1:]).all()
    assert all((point >= lower).all() and (point <= upper).all() for point in visited)

    # A saddle is not an information matrix.
    errors = _observed_information_se(
        lambda values: -quadratic(values),
        centre,
        steps,
        lower,
        upper,
        np.zeros(3, dtype=bool),
    )
    assert np.isnan(errors).all()


def test_a_condition_subset_fits_only_those_cells(monkeypatch):
    from meg_tokens.behavior.analyses.sequential_sampling import fitting

    submitted = []

    def _tasks(tasks, **kwargs):
        submitted.append(len(tasks))
        return [{"log_likelihood": -1.0, "optimizer_success": True} for _ in tasks]

    monkeypatch.setattr(fitting, "fit_tasks", _tasks)
    features = trial_features(dt_ms=[600.0] * 60, isCorrect=[True, False] * 30)
    table = fit_sequential_sampling_models(features, conditions=["fast"])
    # One cell, every model in it.
    assert submitted == [len(MECHANISTIC_MODELS)] and set(table["condition"]) == {"fast"}
    assert table["converged"].all() and table["delta_bic"].notna().all()
    with pytest.raises(ValueError, match="conditions"):
        fit_sequential_sampling_models(features, conditions=["medium"])


# --- provenance and acceptance gates ------------------------------------------


def test_the_fit_provenance_and_acceptance_gates_reject_a_stale_or_partial_run(tmp_path):
    assert FIT_N_STARTS == 3
    metadata = _ssm_fit_metadata(
        models=MECHANISTIC_MODELS,
        n_jobs=8,
        features_path=tmp_path / "trialfeatures.tsv",
        excluded=set(),
    )
    assert metadata["n_jobs"] == 8
    assert metadata["n_starts"] == FIT_N_STARTS
    assert isinstance(metadata["git_commit"], str) and len(metadata["git_commit"]) == 40
    assert {"python", "pyddm", "numpy", "pandas", "scipy"}.issubset(metadata["versions"])
    assert "source_tree_sha256" not in metadata

    diagnostics = pd.DataFrame(
        {
            "n_starts": [3],
            "optimizer_success": [True],
            "boundary_hit": [False],
            "boundary_parameters": [""],
            "start_objectives": ['{"0": 1.0, "1": 2.0, "2": 3.0}'],
            "start_converged": ['{"0": true, "1": true, "2": true}'],
            "fit_error": [""],
        }
    )
    _validate_primary_fit_diagnostics(diagnostics, subject="H01")
    stale = diagnostics.assign(n_starts=[1])
    with pytest.raises(ValueError, match="n_starts=3"):
        _validate_primary_fit_diagnostics(stale, subject="H01")
    incomplete = diagnostics.assign(start_objectives=['{"0": 1.0}'])
    with pytest.raises(ValueError, match="start_objectives has 1 starts"):
        _validate_primary_fit_diagnostics(incomplete, subject="H01")

    coverage = pd.DataFrame(
        [
            {"subject": "H01", "condition": condition, "model": model, "fold": fold}
            for condition in ("all", "fast", "slow")
            for model in MECHANISTIC_MODELS
            for fold in range(3)
        ]
    )
    _validate_heldout_coverage(coverage, subjects=["H01"], folds=3)
    with pytest.raises(ValueError, match="held-out coverage is incomplete"):
        _validate_heldout_coverage(coverage.iloc[:-1], subjects=["H01"], folds=3)


# --- held-out adjudication ----------------------------------------------------


def test_every_heldout_score_weights_folds_by_test_trial_count():
    """Unequal folds: a subject score is n_test-weighted, never a fold mean,
    through every entry point into the held-out scores."""
    # Candidate -3.5/4, baseline -7/4, so the weighted contrast is 0.875.
    assert heldout_model_statistics(_UNEQUAL_FOLDS).iloc[0]["mean"] == pytest.approx(0.875)

    pairwise = heldout_pairwise_model_statistics(_UNEQUAL_FOLDS)
    row = pairwise.loc[(pairwise["model_a"] == "ddm") & (pairwise["model_b"] == "urgency")].iloc[0]
    assert row["mean"] == pytest.approx(-0.875)
    assert row["n_subjects_favoring_model_b"] == 1
    assert row["n_subjects_favoring_model_a"] == 0

    # Fold sizes 10 and 90, so the two weightings differ by a wide margin.
    lopsided = pd.DataFrame(
        [
            {
                "subject": "H01",
                "condition": "all",
                "model": model,
                "fold": fold,
                "n_test": n_test,
                "heldout_log_likelihood": per_trial * n_test,
                "heldout_log_likelihood_per_trial": per_trial,
            }
            for fold, (n_test, urgency_score) in enumerate([(10, 0.0), (90, -1.0)])
            for model, per_trial in (("urgency", urgency_score), ("ddm", -2.0))
        ]
    )
    difference = heldout_pairwise_subject_differences(lopsided)
    difference = difference.loc[
        (difference["model_a"] == "urgency") & (difference["model_b"] == "ddm")
    ]
    assert len(difference) == 1
    # Weighted: (0*10 + -1*90)/100 = -0.9 against ddm's -2.0. The unweighted
    # fold mean would give (0 + -1)/2 = -0.5, a difference of 1.5.
    assert difference["difference"].iloc[0] == pytest.approx(1.1)


def test_heldout_folds_are_stratified_deterministic_and_scored_by_pyddm(monkeypatch):
    """Folds are dealt per observed response from the trial identifiers, so
    they are balanced and do not depend on row order. Each fold's held-out
    log-likelihood equals PyDDM's likelihood on that fold's test sample."""
    pyddm = pytest.importorskip("pyddm")
    from meg_tokens.behavior.analyses.sequential_sampling import evaluation
    from meg_tokens.behavior.trials import task_trials

    values = {"drift_scale": 0.3, "bound": 1.0, "nondecision_s": 0.1}
    monkeypatch.setattr(
        evaluation,
        "fit_tasks",
        lambda tasks, **kwargs: [{**values, "optimizer_success": True} for _ in tasks],
    )
    rng = np.random.default_rng(0)
    n_trials = 120
    features = trial_features(
        dt_ms=rng.uniform(250.0, 2500.0, n_trials).round(1).tolist(),
        isCorrect=rng.integers(0, 2, n_trials).astype(bool).tolist(),
        token_directions=["121121122112212", "111211121112111"] * (n_trials // 2),
    )

    def _fold_assignments(frame):
        return pd.concat(
            [
                test.assign(fold=fold)
                for _, condition, fold, _, test in evaluation._heldout_splits(task_trials(frame), 2)
                if condition == "all"
            ],
            ignore_index=True,
        )

    assigned = _fold_assignments(features)
    counts = assigned.groupby(["correct", "fold"]).size().unstack()
    assert (counts.max(axis=1) - counts.min(axis=1)).le(1).all()
    reordered = _fold_assignments(features.iloc[::-1])
    assert (
        reordered.set_index("trial_id")["fold"]
        .sort_index()
        .equals(assigned.set_index("trial_id")["fold"].sort_index())
    )

    aggregate = evaluation.heldout_model_evaluation(features, models=("ddm",), folds=2)
    assert set(aggregate["n_starts"]) == {FIT_N_STARTS}
    aggregate = aggregate.loc[aggregate["condition"] == "all"]
    model = build_model("ddm", values)
    for row in aggregate.itertuples():
        test = assigned.loc[assigned["fold"] == row.fold, ["rt", "correct", "lead_path"]]
        sample = pyddm.Sample.from_pandas_dataframe(
            test, rt_column_name="rt", choice_column_name="correct"
        )
        assert -pyddm.get_model_loss(model, sample) == pytest.approx(row.heldout_log_likelihood)


def test_density_quantiles_use_bin_centre_convention():
    """Quantiles evaluate cumulative mass at each bin centre, matching PyDDM's
    nearest-bin likelihood convention (+dt/2 relative to right-edge cumsum)."""
    from meg_tokens.behavior.analyses.sequential_sampling.evaluation import _density_quantiles

    dt = 0.01
    times = np.arange(10, dtype=float) * dt

    # Point mass at times[7]: median is exactly times[7].
    point = np.zeros(10, dtype=float)
    point[7] = 1.0 / dt
    assert _density_quantiles(times, point, dt, (0.5,)) == [pytest.approx(times[7])]

    # Uniform density across 10 bins centred at 0.00..0.09 (support [-dt/2, 0.095]):
    # exact analytical quantile is (q * n - 0.5) * dt, +dt/2 above right-edge cumsum.
    uniform = np.ones(10, dtype=float)
    quantiles = (0.1, 0.5, 0.9)
    expected = [(q * 10 - 0.5) * dt for q in quantiles]
    right_edge = [(q * 10 - 1.0) * dt for q in quantiles]
    result = _density_quantiles(times, uniform, dt, quantiles)
    assert result == pytest.approx(expected)
    assert np.allclose(np.array(result) - np.array(right_edge), 0.5 * dt)

    # Zero-mass density yields NaN.
    assert np.isnan(_density_quantiles(times, np.zeros(10), dt, (0.1, 0.5, 0.9))).all()


def test_fitted_predictions_check_each_cell_against_its_own_trials():
    """The distribution check reads the fitted model's full-resolution
    densities: predicted masses are probabilities, quantiles are ordered, and
    the observed quantiles are the cell's own decision times."""
    pytest.importorskip("pyddm")
    from meg_tokens.behavior.analyses.sequential_sampling import fitted_predictions

    rng = np.random.default_rng(2)
    features = trial_features(
        dt_ms=rng.uniform(300.0, 2000.0, 60).round(1).tolist(),
        isCorrect=rng.integers(0, 2, 60).astype(bool).tolist(),
        token_directions=["121121122112212", "111211121112111"] * 30,
    )
    values = {"drift_scale": 0.3, "bound": 1.0, "nondecision_s": 0.1}
    fits = pd.DataFrame(
        [{"subject": "H01", "condition": "all", "model": "ddm", "converged": True, **values}]
    )
    _, trials, checks = fitted_predictions(features, fits)
    assert len(trials) == 60
    pooled = checks.loc[checks["trial_class"] == "all"]
    assert pooled["predicted_decision_mass"].iloc[0] == pytest.approx(1.0, abs=0.01)
    for outcome, rows in pooled.groupby("outcome"):
        assert rows.sort_values("quantile")["predicted_rt_s"].is_monotonic_increasing
    observed = (features.loc[features["isCorrect"], "dt_ms"] / 1000.0).quantile(0.5)
    median = pooled.loc[(pooled["outcome"] == "correct") & (pooled["quantile"] == 0.5)]
    assert median["observed_rt_s"].iloc[0] == pytest.approx(observed)


def test_trial_predictions_are_read_where_the_accumulator_commits():
    """The decision variable and criterion of a trial are read at its decision
    time minus the fitted delay, on a trajectory that starts at 0 at time 0;
    predicted accuracy is conditional on a decision within the horizon."""
    pytest.importorskip("pyddm")
    from meg_tokens.behavior.analyses.sequential_sampling import fitted_predictions

    # The first jump moves the correct-target lead to 1 at 0.2 s and the
    # second back to 0 at 0.4 s. A 0.45 s decision with a 0.1 s delay commits
    # at 0.35 s, after 0.15 s of evidence 1.
    features = trial_features(
        dt_ms=[450.0] * 4, isCorrect=[True, False] * 2, token_directions=["121121122112212"] * 4
    )
    values = {"drift_scale": 0.3, "bound": 4.0, "nondecision_s": 0.1}
    fits = pd.DataFrame(
        [{"subject": "H01", "condition": "all", "model": "ddm", "converged": True, **values}]
    )
    _, trials, checks = fitted_predictions(features, fits)
    assert trials["decision_variable_at_decision"].to_numpy() == pytest.approx(0.3 * 0.15)
    assert trials["criterion_at_decision"].eq(4.0).all()

    solution = build_model("ddm", values).solve(
        conditions={"lead_path": lead_path("121121122112212", 1)}
    )
    correct = solution.prob("correct")
    error = solution.prob("error")
    assert correct + error < 0.99  # an undecided share the conditioning removes
    assert trials["predicted_accuracy"].to_numpy() == pytest.approx(correct / (correct + error))
    assert checks["predicted_accuracy"].to_numpy() == pytest.approx(
        (checks["predicted_correct_mass"] / checks["predicted_decision_mass"]).to_numpy()
    )


# --- recovery -----------------------------------------------------------------


def _recovery_inputs():
    """Two condition cells of one subject, and accepted fits for both."""
    directions = ["112211221122112", "111211121112111", "121212121212121"]
    features = pd.concat(
        [
            trial_features(
                dt_ms=[700.0 + 10 * index for index in range(12)],
                token_directions=[directions[index % 3] for index in range(12)],
                nCorrectChoice=[1, 2] * 6,
                condition=[condition] * 12,
                trial_id=[f"{condition}-{index}" for index in range(12)],
            )
            for condition in ("Fast", "Slow")
        ],
        ignore_index=True,
    )
    fits = pd.DataFrame(
        [
            {
                "subject": "H01",
                "condition": condition,
                "model": model,
                "converged": True,
                **{name: sum(PARAMETER_RANGES[name]) / 2 for name in MODEL_PARAMETERS[model]},
            }
            for condition in ("fast", "slow")
            for model in ("ddm", "collapsing")
        ]
    )
    fits.loc[(fits["model"] == "collapsing") & (fits["condition"] == "slow"), "collapse_rate"] = 0.0
    return features, fits


def test_recovery_simulates_each_truth_on_its_source_cells_own_trials():
    """One simulated decision per real trial, on that trial's own lead path
    in the correct-target frame, under the fit horizon, reproducibly from the
    seed. The simulator (``_synthetic_frame``) is called directly because the
    recovery tables keep only the refitted parameters."""
    pytest.importorskip("pyddm")
    from meg_tokens.behavior.analyses.sequential_sampling import DEFAULT_SETTINGS
    from meg_tokens.behavior.analyses.sequential_sampling.fitting import decision_frame
    from meg_tokens.behavior.analyses.sequential_sampling.recovery import _synthetic_frame
    from meg_tokens.behavior.trials import task_trials

    features, _ = _recovery_inputs()
    trials = task_trials(features)
    cell = decision_frame(trials.loc[trials["condition"] == "Fast"])
    values = {"drift_scale": 0.4, "bound": 1.0, "nondecision_s": 0.1}
    simulated = _synthetic_frame("ddm", values, cell, seed=3)
    sim_counts = simulated["lead_path"].value_counts().to_dict()
    assert sim_counts == cell["lead_path"].value_counts().to_dict()
    # Mirrored token strings appear as mirrored paths, never relabelled.
    assert lead_path("112211221122112", 2) in set(simulated["lead_path"])
    assert simulated["rt"].max() < DEFAULT_SETTINGS.t_dur_s
    again = _synthetic_frame("ddm", values, cell, seed=3)
    assert simulated.equals(again)


def test_both_recovery_studies_read_the_same_truth_and_flag_nested_ones(monkeypatch):
    """Repetition k is one truth and one dataset in both studies; a truth at a
    nested limit is flagged and every summary is given with and without it."""
    from meg_tokens.behavior.analyses.sequential_sampling import (
        model_recovery_confusion,
        parameter_recovery_statistics,
        recovery,
    )

    features, fits = _recovery_inputs()
    simulated = []

    def _record(model, values, cell, *, seed, settings):
        simulated.append((model, dict(values), len(cell), seed))
        return pd.DataFrame({"rt": [0.5] * 20})

    monkeypatch.setattr(recovery, "_synthetic_frame", _record)
    monkeypatch.setattr(
        recovery,
        "fit_tasks",
        lambda tasks, **kwargs: [
            {
                **{parameter: 1.0 for parameter in MODEL_PARAMETERS[model]},
                "log_likelihood": -10.0 - len(MODEL_PARAMETERS[model]),
                "optimizer_success": True,
                "boundary_hit": False,
            }
            for model, _ in tasks
        ],
    )
    models = ("ddm", "collapsing")
    runs = [
        parameter_recovery(features, fits, models=models, repetitions=2, repetition_indices=[index])
        for index in (0, 1)
    ]
    parameter = pd.concat(runs, ignore_index=True)
    from_parameter = list(simulated)
    simulated[:] = []
    model = pd.concat(
        [
            model_recovery(features, fits, models=models, repetitions=2, repetition_indices=[index])
            for index in (0, 1)
        ],
        ignore_index=True,
    )
    assert from_parameter == simulated
    assert {cells for _, _, cells, _ in simulated} == {12}
    for column in ("truth_source", "simulation_seed", "truth_at_nested_limit"):
        assert set(parameter[column]) == set(model[column])

    # The two repetitions take the two cells; the slow collapsing truth has
    # collapse_rate 0, which is ddm.
    collapsing = parameter.loc[parameter["true_model"] == "collapsing"]
    nested = collapsing.groupby("repetition")["truth_at_nested_limit"].first()
    assert sorted(nested) == [False, True]
    assert set(collapsing.loc[collapsing["truth_at_nested_limit"], "truth_nested_parameters"]) == {
        "collapse_rate"
    }

    statistics = parameter_recovery_statistics(parameter)
    assert set(statistics["truth_subset"]) == {"all", "excluding_nested_limit"}
    counts = statistics.set_index(["truth_subset", "true_model", "parameter"])["n_recovery_cases"]
    assert counts[("all", "collapsing", "collapse_rate")] == 2
    assert counts[("excluding_nested_limit", "collapsing", "collapse_rate")] == 1

    # Every dataset is fitted by both models; the fewer-parameter fit has the
    # higher likelihood here, so both criteria select ddm.
    assert set(model["selected_model"]) == {"ddm"} == set(model["selected_model_aic"])
    confusion = model_recovery_confusion(model)
    assert set(confusion["criterion"]) == {"bic", "aic"}
    rate = confusion.set_index(["truth_subset", "criterion", "true_model", "selected_model"])
    assert rate.loc[("all", "bic", "ddm", "ddm"), "selection_rate"] == 1.0
    assert rate.loc[("excluding_nested_limit", "aic", "collapsing", "ddm"), "n_repetitions"] == 1


def test_recovery_fits_are_seeded_with_the_recovery_seed(monkeypatch):
    """The ``seed`` of a recovery study seeds its refits as well as its
    truths and simulations, and is the ``fit_seed`` it records."""
    from meg_tokens.behavior.analyses.sequential_sampling import recovery

    features, fits = _recovery_inputs()
    seeds = []
    monkeypatch.setattr(
        recovery,
        "_synthetic_frame",
        lambda model, values, cell, *, seed, settings: pd.DataFrame({"rt": [0.5] * 20}),
    )

    def _record(tasks, *, seed, **kwargs):
        seeds.append(seed)
        return [{parameter: 1.0 for parameter in MODEL_PARAMETERS[model]} for model, _ in tasks]

    monkeypatch.setattr(recovery, "fit_tasks", _record)
    table = parameter_recovery(features, fits, models=("ddm",), repetitions=1, seed=7)
    assert seeds == [7] and set(table["fit_seed"]) == {7}
    model_recovery(features, fits, models=("ddm", "collapsing"), repetitions=1, seed=7)
    assert set(seeds) == {7}


# --- robustness ---------------------------------------------------------------


def test_a_robustness_configuration_reaches_every_fit(monkeypatch):
    """Each refit runs under its own configuration's settings, which are
    passed to the fit rather than installed as module state, so the defaults
    are untouched afterwards and a worker process receives them by pickling.
    """
    import meg_tokens.behavior.analyses.sequential_sampling as ss
    from meg_tokens.behavior.analyses.sequential_sampling import fitting
    from meg_tokens.behavior.analyses.sequential_sampling.evaluation import (
        robustness_settings,
    )

    assert ROBUSTNESS_CONFIGURATIONS == (
        "solver_20ms",
        "expanded_bounds",
        "nondecision_below_zero",
    )

    received = []

    def _record(tasks, *, settings, **kwargs):
        results = []
        for model, _ in tasks:
            received.append(settings)
            results.append(
                {
                    **{parameter: 1.0 for parameter in MODEL_PARAMETERS[model]},
                    "log_likelihood": -10.0,
                    "t_dur_s": 2.0,
                    "optimizer_success": True,
                }
            )
        return results

    monkeypatch.setattr(fitting, "fit_tasks", _record)
    features = trial_features(dt_ms=[600.0] * 60, isCorrect=[True, False] * 30)
    table = robustness_grid(features)

    assert len(received) == int(table["converged"].sum()) > 0
    assert set(table["configuration"]) == set(ROBUSTNESS_CONFIGURATIONS)
    assert {
        (
            settings.solver_step_s,
            settings.parameter_ranges["nondecision_s"],
            settings.parameter_ranges["urgency_scale"],
        )
        for settings in received
    } == {
        (0.02, (0.0, 1.0), (0.01, 2.0)),
        (0.01, (0.0, 1.0), (0.01, 4.0)),
        (0.01, (-0.3, 1.0), (0.01, 2.0)),
    }
    floors = table.groupby("configuration")["nondecision_s_lower_bound"].unique()
    assert list(floors["nondecision_below_zero"]) == [-0.3]
    assert ss.DEFAULT_SETTINGS == FitSettings()
    assert ss.DEFAULT_SETTINGS.parameter_ranges["nondecision_s"] == (0.0, 1.0)
    assert pickle.loads(pickle.dumps(received[-1])) == received[-1]

    with pytest.raises(ValueError, match="unknown robustness configuration"):
        robustness_settings("baseline")
    with pytest.raises(ValueError, match="unknown robustness configurations"):
        robustness_grid(features, configurations=("baseline",))


def test_distribution_check_means_use_only_participants_with_that_outcome():
    """A participant with no error trials in a class has no observed error
    quantile; their predicted quantile must not enter the predicted mean."""
    from meg_tokens.behavior.analyses.sequential_sampling import (
        fitted_distribution_check_statistics,
    )

    rows = [
        {
            "subject": sub,
            "condition": "all",
            "model": "urgency",
            "trial_class": "easy",
            "outcome": "error",
            "quantile": "q50",
            "observed_rt_s": obs,
            "predicted_rt_s": pred,
        }
        for sub, obs, pred in (("H01", 1.0, 0.8), ("H02", 2.0, 1.5), ("H03", np.nan, 0.5))
    ]
    summary = fitted_distribution_check_statistics(pd.DataFrame(rows)).iloc[0]
    assert summary["n_subjects"] == 2
    assert summary["mean_observed_rt_s"] == pytest.approx(1.5)
    assert summary["mean_predicted_rt_s"] == pytest.approx(1.15)
    assert summary["mean_observed_rt_s"] - summary["mean_predicted_rt_s"] == pytest.approx(
        summary["mean_residual_s"]
    )


def test_urgency_contrast_covers_both_urgency_models_and_only_converged_fits():
    from meg_tokens.behavior.analyses.sequential_sampling import urgency_condition_contrast

    rows = []
    for model in ("urgency", "urgency_logodds"):
        for index in range(6):
            for condition, scale in (("fast", 1.0 + 0.05 * index), ("slow", 1.2 + 0.07 * index)):
                failed = model == "urgency" and index == 5 and condition == "slow"
                rows.append(
                    {
                        "subject": f"H{index:02d}",
                        "model": model,
                        "condition": condition,
                        "converged": not failed,
                        **{name: scale for name in MODEL_PARAMETERS[model]},
                    }
                )
    contrast = urgency_condition_contrast(pd.DataFrame(rows))
    assert set(contrast["model"]) == {"urgency", "urgency_logodds"}
    scale = contrast.loc[contrast["parameter"] == "urgency_scale"].set_index("model")
    # The participant whose Slow fit did not converge leaves the urgency pair only.
    assert scale.loc["urgency", "n_subjects"] == 5
    assert scale.loc["urgency_logodds", "n_subjects"] == 6


def test_robustness_statistics_restricts_parameter_contrast_to_urgency_only():
    """``robustness_statistics`` emits summary and ``model == "urgency"``
    Fast - Slow parameter contrasts for the robustness configurations only."""
    rows = []
    for configuration in ROBUSTNESS_CONFIGURATIONS:
        for index in range(4):
            for condition, offset in (("all", 0.0), ("fast", -0.1), ("slow", 0.1)):
                for model in ("ddm", "urgency", "urgency_logodds"):
                    rows.append(
                        {
                            "configuration": configuration,
                            "subject": f"H{index:02d}",
                            "condition": condition,
                            "model": model,
                            "delta_bic": 0.0 if model == "ddm" else -10.0 - index,
                            "converged": True,
                            "boundary_hit": False,
                            "drift_scale": 1.0 + 0.05 * index + offset,
                            "urgency_scale": 0.8 + 0.04 * index + offset,
                            "urgency_onset_s": 0.5 + 0.03 * index + offset,
                            "nondecision_s": 0.1 + 0.01 * index,
                        }
                    )
    summary = robustness_statistics(pd.DataFrame(rows))
    assert set(summary["analysis"]) == {
        "ssm_robustness_summary",
        "ssm_robustness_parameter_contrast",
    }
    assert set(summary["configuration"]) == set(ROBUSTNESS_CONFIGURATIONS)
    contrast = summary.loc[summary["analysis"] == "ssm_robustness_parameter_contrast"]
    assert set(contrast["model"]) == {"urgency"}
    assert len(contrast) == len(ROBUSTNESS_CONFIGURATIONS) * len(MODEL_PARAMETERS["urgency"])


def test_workflow_stages_omit_per_subject_and_per_rep_stats_and_record_robustness_settings(
    tmp_path, monkeypatch
):
    """Subject evaluation writes only ``ssmheldout``; per-rep recovery writes
    only raw recovery tables; robustness sidecars record their own settings."""
    from meg_tokens.core import ProjectConfig
    from meg_tokens.io import DerivativeLayout, save_table, sidecar_path
    from meg_tokens.workflows import sequential_sampling as wf

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    features = trial_features(subject=["H01"] * 4, isCorrect=[True, False] * 2)
    save_table(layout.behavior_trial_features(), features)
    fits = pd.DataFrame(
        [
            {
                "subject": "H01",
                "condition": condition,
                "model": model,
                "converged": True,
                "boundary_hit": False,
                **{name: 0.5 for name in MODEL_PARAMETERS[model]},
            }
            for condition in ("all", "fast", "slow")
            for model in MECHANISTIC_MODELS
        ]
    )
    save_table(layout.behavior_analysis("ssmcomparison"), fits)

    seen_starts = []

    def _fake_heldout(df, *, models, folds, n_starts, n_jobs):
        seen_starts.append(("eval", n_starts))
        return pd.DataFrame(
            [
                {
                    "subject": "H01",
                    "condition": condition,
                    "model": model,
                    "fold": fold,
                    "n_test": 10,
                    "heldout_log_likelihood": -10.0,
                    "heldout_log_likelihood_per_trial": -1.0,
                    "n_starts": n_starts,
                }
                for condition in ("all", "fast", "slow")
                for model in models
                for fold in range(folds)
            ]
        )

    monkeypatch.setattr(wf, "heldout_model_evaluation", _fake_heldout)
    subj_eval = wf.evaluate_thura2012(project, subjects=["H01"], folds=2)
    assert [p.name for p in subj_eval.outputs] == [
        layout.behavior_subject_analysis("H01", "ssmheldout").name
    ]
    group_eval = wf.evaluate_thura2012(project, folds=2)
    assert {p.name for p in group_eval.outputs} == {
        layout.behavior_analysis(name).name
        for name in ("ssmheldout", "ssmboundaryaudit", "ssmheldoutstats", "ssmheldoutpairwise")
    }

    def _fake_param_rec(df, f, *, repetitions, repetition_indices, n_starts, n_jobs):
        seen_starts.append(("param_rec", n_starts))
        return pd.DataFrame(
            [
                {"repetition": idx, "true_model": m, "parameter": p, "n_starts": n_starts}
                for idx in (repetition_indices or range(repetitions))
                for m in MECHANISTIC_MODELS
                for p in MODEL_PARAMETERS[m]
            ]
        )

    def _fake_model_rec(df, f, *, repetitions, repetition_indices, n_starts, n_jobs):
        seen_starts.append(("model_rec", n_starts))
        return pd.DataFrame(
            [
                {"repetition": idx, "true_model": tm, "fitted_model": fm, "n_starts": n_starts}
                for idx in (repetition_indices or range(repetitions))
                for tm in MECHANISTIC_MODELS
                for fm in MECHANISTIC_MODELS
            ]
        )

    monkeypatch.setattr(wf, "parameter_recovery", _fake_param_rec)
    monkeypatch.setattr(wf, "model_recovery", _fake_model_rec)
    rep_rec = wf.run_recovery_stage(project, repetitions=8, repetition_index=0)
    assert {p.name for p in rep_rec.outputs} == {
        layout.behavior_analysis("ssmparameterrecoveryrep000").name,
        layout.behavior_analysis("ssmmodelrecoveryrep000").name,
    }

    def _fake_robust(df, *, n_jobs, n_starts, configurations):
        seen_starts.append(("robust", n_starts))
        return pd.DataFrame(
            [{"subject": "H01", "configuration": configurations[0], "n_starts": n_starts}]
        )

    monkeypatch.setattr(wf, "robustness_grid", _fake_robust)
    rob_step = wf.run_robustness_stage(project, subject="H01", configuration="solver_20ms")
    meta_step = json.loads(sidecar_path(rob_step.outputs[0]).read_text())["metadata"]
    assert meta_step["solver"]["dt_s"] == 0.02
    assert meta_step["solver"]["state_grid_step"] == 0.02

    rob_bounds = wf.run_robustness_stage(project, subject="H01", configuration="expanded_bounds")
    meta_bounds = json.loads(sidecar_path(rob_bounds.outputs[0]).read_text())["metadata"]
    assert meta_bounds["parameter_ranges"]["urgency_scale"] == [0.01, 4.0]
    assert meta_bounds["solver"]["dt_s"] == 0.01

    with pytest.raises(ValueError, match="subject-scoped robustness"):
        wf.run_robustness_stage(project, subject="H01", configuration="baseline")

    assert all(starts == FIT_N_STARTS for _, starts in seen_starts)


def _valid_fit_diagnostics(n_starts: int = FIT_N_STARTS) -> dict[str, object]:
    """Minimal diagnostic columns accepted by ``_validate_primary_fit_diagnostics``."""
    return {
        "n_starts": n_starts,
        "optimizer_success": True,
        "boundary_hit": False,
        "boundary_parameters": "",
        "start_objectives": json.dumps({str(i): 10.0 - 0.1 * i for i in range(n_starts)}),
        "start_converged": json.dumps({str(i): True for i in range(n_starts)}),
        "fit_error": "",
    }


def test_provenance_reads_repo_git_outside_cwd(tmp_path, monkeypatch):
    """``runtime_provenance`` and ``_ssm_fit_metadata`` resolve the repo commit
    even when invoked from a working directory outside the checkout."""
    from meg_tokens.io import runtime_provenance

    monkeypatch.chdir(tmp_path)
    repo_meta = runtime_provenance()
    provenance = _ssm_fit_metadata(
        models=MECHANISTIC_MODELS,
        n_jobs=1,
        features_path=tmp_path / "trialfeatures.tsv",
        excluded=set(),
    )
    commit = provenance["git_commit"]
    assert repo_meta["git_commit"] == commit
    assert isinstance(commit, str) and len(commit) == 40
    assert all(ch in "0123456789abcdef" for ch in commit)
    assert "source_tree_sha256" not in provenance
    assert {"python", "pyddm", "numpy", "pandas", "scipy"}.issubset(provenance["versions"])


def test_evaluate_thura2012_checks_complete_fits_before_running_heldout(tmp_path, monkeypatch):
    """Group ``evaluate_thura2012(project, subjects=None)`` validates the
    pooled ``ssmcomparison`` table before launching held-out fits."""
    from meg_tokens.core import ProjectConfig
    from meg_tokens.io import DerivativeLayout, save_table
    from meg_tokens.workflows import sequential_sampling as wf

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    save_table(
        layout.behavior_trial_features(),
        trial_features(subject=["H01"] * 4, isCorrect=[True, False] * 2),
    )

    called = False

    def _forbid_heldout(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("heldout_model_evaluation ran before _complete_fits")

    monkeypatch.setattr(wf, "heldout_model_evaluation", _forbid_heldout)

    with pytest.raises(FileNotFoundError, match="complete mechanistic model fits"):
        wf.evaluate_thura2012(project, subjects=None, folds=2)
    assert not called

    # An incomplete ssmcomparison table must also fail before fitting starts.
    save_table(
        layout.behavior_analysis("ssmcomparison"),
        pd.DataFrame([{"subject": "H01", "condition": "all", "model": "ddm"}]),
    )
    with pytest.raises(ValueError, match="complete fit rows"):
        wf.evaluate_thura2012(project, subjects=None, folds=2)
    assert not called


def test_aggregate_mechanistic_evaluation_pools_heldout_and_enforces_gates(tmp_path):
    """``aggregate_mechanistic_evaluation`` writes all four group tables with
    provenance, tolerates an empty git_commit, and rejects single-start fits,
    commit conflicts, and empty subject tables."""
    from meg_tokens.core import ProjectConfig
    from meg_tokens.io import DerivativeLayout, load_table, save_table, sidecar_path
    from meg_tokens.workflows import sequential_sampling as wf

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    subjects = ("H01", "H02")
    features = pd.concat(
        [trial_features(subject=[s] * 4, isCorrect=[True, False] * 2) for s in subjects],
        ignore_index=True,
    )
    save_table(layout.behavior_trial_features(), features)

    all_params = sorted({p for params in MODEL_PARAMETERS.values() for p in params})
    fits = pd.DataFrame(
        [
            {
                "subject": subject,
                "condition": condition,
                "model": model,
                "converged": True,
                "boundary_hit": False,
                **{name: sum(PARAMETER_RANGES[name]) / 2 for name in all_params},
                **{f"{name}_se": 0.05 for name in all_params},
            }
            for subject in subjects
            for condition in ("all", "fast", "slow")
            for model in MECHANISTIC_MODELS
        ]
    )
    save_table(layout.behavior_analysis("ssmcomparison"), fits)

    def _subject_heldout(subject: str, s_idx: int, *, n_starts: int = FIT_N_STARTS) -> pd.DataFrame:
        diag = _valid_fit_diagnostics(n_starts=n_starts)
        rows = []
        for condition in ("all", "fast", "slow"):
            for m_idx, model in enumerate(MECHANISTIC_MODELS):
                for fold in range(2):
                    score = -1.5 + 0.05 * m_idx + 0.02 * s_idx + 0.01 * fold
                    rows.append(
                        {
                            "subject": subject,
                            "condition": condition,
                            "model": model,
                            "fold": fold,
                            "n_train": 20,
                            "n_test": 10,
                            "heldout_log_likelihood": score * 10.0,
                            "heldout_log_likelihood_per_trial": score,
                            "converged": True,
                            **diag,
                        }
                    )
        return pd.DataFrame(rows)

    commit = "1" * 40
    save_table(
        layout.behavior_subject_analysis("H01", "ssmheldout"),
        _subject_heldout("H01", 0),
        metadata={"git_commit": ""},
    )
    save_table(
        layout.behavior_subject_analysis("H02", "ssmheldout"),
        _subject_heldout("H02", 1),
        metadata={"git_commit": commit},
    )

    result = wf.aggregate_mechanistic_evaluation(project, folds=2)
    expected_names = {
        "ssmheldout",
        "ssmboundaryaudit",
        "ssmheldoutstats",
        "ssmheldoutpairwise",
    }
    assert {p.name for p in result.outputs} == {
        layout.behavior_analysis(name).name for name in expected_names
    }
    assert len(load_table(layout.behavior_analysis("ssmheldout"))) == (
        len(subjects) * 3 * len(MECHANISTIC_MODELS) * 2
    )
    assert len(load_table(layout.behavior_analysis("ssmboundaryaudit"))) == (
        3 * len(MECHANISTIC_MODELS)
    )
    assert len(load_table(layout.behavior_analysis("ssmheldoutstats"))) == (
        3 * (len(MECHANISTIC_MODELS) - 1)
    )
    assert len(load_table(layout.behavior_analysis("ssmheldoutpairwise"))) == (
        3 * (len(MECHANISTIC_MODELS) * (len(MECHANISTIC_MODELS) - 1) // 2)
    )

    for path in result.outputs:
        meta = json.loads(sidecar_path(path).read_text())["metadata"]
        assert meta["accepted_subject_count"] == 2
        assert "accepted_subject_source_tree_sha256" not in meta
        assert meta["accepted_subject_git_commit"] == commit
        assert meta["required_n_starts"] == FIT_N_STARTS
        assert len(meta["git_commit"]) == 40

    # Single-start fits are rejected when multi-start diagnostics are required.
    save_table(
        layout.behavior_subject_analysis("H02", "ssmheldout"),
        _subject_heldout("H02", 1, n_starts=1),
        metadata={"git_commit": commit},
    )
    with pytest.raises(ValueError, match="n_starts=3"):
        wf.aggregate_mechanistic_evaluation(project, folds=2)

    # Conflicting non-empty git commits are rejected.
    save_table(
        layout.behavior_subject_analysis("H01", "ssmheldout"),
        _subject_heldout("H01", 0),
        metadata={"git_commit": "2" * 40},
    )
    save_table(
        layout.behavior_subject_analysis("H02", "ssmheldout"),
        _subject_heldout("H02", 1),
        metadata={"git_commit": commit},
    )
    with pytest.raises(ValueError, match="different git commits"):
        wf.aggregate_mechanistic_evaluation(project, folds=2)

    # Empty subject held-out table is rejected.
    save_table(
        layout.behavior_subject_analysis("H02", "ssmheldout"),
        _subject_heldout("H02", 1).iloc[:0],
        metadata={"git_commit": "2" * 40},
    )
    with pytest.raises(ValueError, match="empty ssmheldout"):
        wf.aggregate_mechanistic_evaluation(project, folds=2)


def test_aggregate_robustness_stage_records_configuration_settings_and_enforces_gates(
    tmp_path, monkeypatch
):
    """``aggregate_robustness_stage`` writes pooled robustness tables with
    per-configuration settings (no misleading default top-level solver or
    parameter ranges), records repo provenance from any cwd, tolerates an
    empty git_commit, and enforces diagnostics and commit consistency."""
    from meg_tokens.behavior.analyses.sequential_sampling.evaluation import (
        robustness_settings,
    )
    from meg_tokens.core import ProjectConfig
    from meg_tokens.io import DerivativeLayout, load_table, save_table, sidecar_path
    from meg_tokens.workflows import sequential_sampling as wf

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    subjects = ("H01", "H02")
    features = pd.concat(
        [trial_features(subject=[s] * 4, isCorrect=[True, False] * 2) for s in subjects],
        ignore_index=True,
    )
    save_table(layout.behavior_trial_features(), features)

    all_params = sorted({p for params in MODEL_PARAMETERS.values() for p in params})

    def _subject_robustness(
        subject: str,
        subj_index: int,
        configuration: str,
        *,
        n_starts: int = FIT_N_STARTS,
    ) -> pd.DataFrame:
        cfg_settings = robustness_settings(configuration)
        diag = _valid_fit_diagnostics(n_starts=n_starts)
        rows = []
        for condition, offset in (("all", 0.0), ("fast", -0.05), ("slow", 0.05)):
            for m_idx, model in enumerate(MECHANISTIC_MODELS):
                row: dict[str, object] = {
                    "analysis": "ssm_robustness_grid",
                    "configuration": configuration,
                    "subject": subject,
                    "condition": condition,
                    "model": model,
                    "delta_bic": 0.0 if model == "ddm" else -10.0 - m_idx - subj_index,
                    "converged": True,
                    "solver_step_s": cfg_settings.solver_step_s,
                    **diag,
                }
                for param in all_params:
                    lower, upper = cfg_settings.parameter_ranges[param]
                    mid = 0.5 * (lower + upper)
                    row[param] = mid + offset + 0.01 * subj_index
                    row[f"{param}_lower_bound"] = lower
                    row[f"{param}_upper_bound"] = upper
                rows.append(row)
        return pd.DataFrame(rows)

    commit = "3" * 40
    for s_idx, subject in enumerate(subjects):
        for configuration in ROBUSTNESS_CONFIGURATIONS:
            name = "ssmrobustness" + configuration.replace("_", "")
            # Empty git_commit is tolerated when require_commit=False.
            row_commit = "" if (subject == "H01" and configuration == "solver_20ms") else commit
            save_table(
                layout.behavior_subject_analysis(subject, name),
                _subject_robustness(subject, s_idx, configuration),
                metadata={"git_commit": row_commit},
            )

    monkeypatch.chdir(tmp_path)
    result = wf.aggregate_robustness_stage(project)
    assert [p.name for p in result.outputs] == [
        layout.behavior_analysis("ssmrobustness").name,
        layout.behavior_analysis("ssmrobustnessstats").name,
    ]
    merged = load_table(layout.behavior_analysis("ssmrobustness"))
    assert len(merged) == (
        len(subjects) * len(ROBUSTNESS_CONFIGURATIONS) * 3 * len(MECHANISTIC_MODELS)
    )
    stats = load_table(layout.behavior_analysis("ssmrobustnessstats"))
    assert set(stats["analysis"]) == {
        "ssm_robustness_summary",
        "ssm_robustness_parameter_contrast",
    }
    assert set(stats["configuration"]) == set(ROBUSTNESS_CONFIGURATIONS)

    for path in result.outputs:
        meta = json.loads(sidecar_path(path).read_text())["metadata"]
        assert "solver" not in meta
        assert "parameter_ranges" not in meta
        assert "filter_tau_s" not in meta
        cfg_meta = meta["configuration_settings"]
        assert set(cfg_meta) == set(ROBUSTNESS_CONFIGURATIONS)
        assert cfg_meta["solver_20ms"]["solver"]["dt_s"] == 0.02
        assert cfg_meta["solver_20ms"]["solver"]["state_grid_step"] == 0.02
        assert cfg_meta["expanded_bounds"]["parameter_ranges"]["urgency_scale"] == [0.01, 4.0]
        nd_bounds = cfg_meta["nondecision_below_zero"]["parameter_ranges"]["nondecision_s"]
        assert nd_bounds == [-0.3, 1.0]
        assert isinstance(meta["git_commit"], str) and len(meta["git_commit"]) == 40
        assert meta["accepted_subject_count"] == 2
        assert "accepted_subject_source_tree_sha256" not in meta
        assert meta["accepted_subject_git_commit"] == commit
        assert meta["required_n_starts"] == FIT_N_STARTS

    # Multi-configuration run_robustness_stage(configuration=None) records configuration_settings.
    monkeypatch.setattr(
        wf,
        "robustness_grid",
        lambda df, *, n_jobs, n_starts, configurations: pd.concat(
            [
                _subject_robustness("H01", 0, cfg)
                for cfg in (configurations or ROBUSTNESS_CONFIGURATIONS)
            ],
            ignore_index=True,
        ),
    )
    all_cfg_run = wf.run_robustness_stage(project, configuration=None)
    all_cfg_meta = json.loads(sidecar_path(all_cfg_run.outputs[0]).read_text())["metadata"]
    assert "solver" not in all_cfg_meta
    assert "parameter_ranges" not in all_cfg_meta
    assert "filter_tau_s" not in all_cfg_meta
    assert set(all_cfg_meta["configuration_settings"]) == set(ROBUSTNESS_CONFIGURATIONS)

    # Single-start fits are rejected.
    save_table(
        layout.behavior_subject_analysis("H02", "ssmrobustnesssolver20ms"),
        _subject_robustness("H02", 1, "solver_20ms", n_starts=1),
        metadata={"git_commit": commit},
    )
    with pytest.raises(ValueError, match="n_starts=3"):
        wf.aggregate_robustness_stage(project)

    # Conflicting non-empty git commits are rejected.
    save_table(
        layout.behavior_subject_analysis("H02", "ssmrobustnesssolver20ms"),
        _subject_robustness("H02", 1, "solver_20ms"),
        metadata={"git_commit": "4" * 40},
    )
    with pytest.raises(ValueError, match="different git commits"):
        wf.aggregate_robustness_stage(project)


def test_fit_tasks_rejects_zero_n_jobs():
    from meg_tokens.behavior.analyses.sequential_sampling.fitting import fit_tasks

    with pytest.raises(ValueError, match="n_jobs"):
        fit_tasks([], n_jobs=0)
