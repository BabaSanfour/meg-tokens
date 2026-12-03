"""Model-predicted behaviour scored with the real analyses."""

import numpy as np
import pandas as pd
import pytest

from meg_tokens.behavior.analyses.sequential_sampling.predictive import (
    simulated_trial_features,
    tokens_seen,
    urgency_time_course,
)
from meg_tokens.behavior.features import design_spd_at_decision
from tests.behavior.factories import trial_features

SEQUENCES = ("111211121112111", "121212121212121", "211211211221122")


def _fits(model: str, values: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"subject": "H01", "condition": condition, "model": model,
             "converged": True, **values}
            for condition in ("all", "fast", "slow")
        ]
    )


def _features() -> pd.DataFrame:
    directions = [sequence for sequence in SEQUENCES for _ in range(4)]
    n = len(directions)
    return trial_features(
        token_directions=directions,
        condition=["Fast"] * (n // 2) + ["Slow"] * (n - n // 2),
        nCorrectChoice=[1] * n,
        correct_side=[1] * n,
        dt_ms=[1000.0] * (n - 1) + [-5.0],
    )


def test_tokens_are_seen_on_the_model_clock_including_the_jump_at_the_decision():
    assert tokens_seen(0.19, 15) == 0
    assert tokens_seen(0.6, 15) == 3  # 0.6 / 0.2 is 2.9999999999999996 in binary
    assert tokens_seen(9.0, 15) == 15


def test_each_scored_trial_gets_its_replicates_with_evidence_recomputed_at_the_draw():
    values = {"drift_scale": 0.8, "nondecision_s": 0.0,
              "urgency_scale": 0.6, "urgency_onset_s": 0.15}
    features = _features()
    simulated = simulated_trial_features(features, _fits("urgency", values), "urgency",
                                         replicates=3, seed=4)

    # The anticipation (dt <= 0) is not scored by a fit, so it is not simulated.
    assert len(simulated) == (len(features) - 1) * 3
    assert set(simulated["replicate"]) == {0, 1, 2}
    assert simulated["trial_id"].is_unique

    for row in simulated.itertuples():
        seen = tokens_seen(row.dt_ms / 1000.0, 15)
        assert row.decision_token_index == seen
        assert row.choice_side == (1 if row.isCorrect else 2)
        assert row.spd == pytest.approx(design_spd_at_decision(
            row.token_directions, target=row.choice_side, n_tokens_at_decision=seen))

    # Same seed, same draws.
    again = simulated_trial_features(features, _fits("urgency", values), "urgency",
                                     replicates=3, seed=4)
    assert np.array_equal(again["dt_ms"].to_numpy(), simulated["dt_ms"].to_numpy())


def test_a_cell_whose_fit_did_not_converge_is_left_out():
    values = {"drift_scale": 0.8, "nondecision_s": 0.0, "bound": 1.0}
    fits = _fits("ddm", values)
    fits.loc[fits["condition"] == "slow", "converged"] = False
    simulated = simulated_trial_features(_features(), fits, "ddm", replicates=1)
    assert set(simulated["condition"].str.lower()) == {"fast"}


def test_urgency_is_onset_plus_time_over_scale():
    fits = _fits("urgency", {"drift_scale": 1.0, "nondecision_s": 0.0,
                             "urgency_scale": 0.5, "urgency_onset_s": 0.25})
    course = urgency_time_course(fits, times_s=np.array([0.0, 1.0]))
    assert set(course["condition"]) == {"fast", "slow"}
    fast = course.loc[course["condition"] == "fast"].set_index("time_s")["urgency"]
    assert fast[0.0] == pytest.approx(0.5)
    assert fast[1.0] == pytest.approx(2.5)
    with pytest.raises(ValueError):
        urgency_time_course(fits, model="ddm")


def test_urgency_uses_the_solver_floor_of_one_token_step():
    """The solver divides by max(t + t0, 0.2 s); with t0 = 0 the urgency at
    the go cue is 0.2 / s, not 0."""
    fits = _fits("urgency", {"drift_scale": 1.0, "nondecision_s": 0.0,
                             "urgency_scale": 0.5, "urgency_onset_s": 0.0})
    course = urgency_time_course(fits, times_s=np.array([0.0, 0.1, 1.0]))
    fast = course.loc[course["condition"] == "fast"].set_index("time_s")["urgency"]
    assert fast[0.0] == pytest.approx(0.4)
    assert fast[0.1] == pytest.approx(0.4)
    assert fast[1.0] == pytest.approx(2.0)


def test_fast_minus_slow_urgency_is_tested_at_each_requested_time():
    from meg_tokens.behavior.analyses.sequential_sampling.predictive import urgency_time_course_statistics

    rows = []
    for index in range(5):
        for condition, scale in (("fast", 1.0 + 0.02 * index), ("slow", 1.3 + 0.03 * index)):
            rows.append({"subject": f"H{index:02d}", "condition": condition, "model": "urgency",
                         "converged": True, "drift_scale": 1.0, "nondecision_s": 0.0,
                         "urgency_scale": scale, "urgency_onset_s": 0.5})
    course = urgency_time_course(pd.DataFrame(rows))
    stats = urgency_time_course_statistics(course).set_index("time_s")
    assert list(stats.index) == [0.0, 1.0, 2.0]
    # Smaller scale in Fast: higher urgency, and the gap grows with time.
    assert (stats["mean_difference"] > 0).all()
    assert stats.loc[2.0, "mean_difference"] > stats.loc[0.0, "mean_difference"]
    assert (stats["n_subjects"] == 5).all()
