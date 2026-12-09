"""Tests for meg_tokens.behavior.analyses.design_effects.

One test per behaviour, not per assertion. The fixtures are the expensive part
— a counterbalanced twenty-subject session takes as long to build as the whole
analysis takes to run — so every claim a fixture can support is asserted on it.
"""

import numpy as np
import pandas as pd
import pytest

from meg_tokens.behavior.analyses.design_effects import (
    choice_side_statistics,
    choice_side_summary,
    condition_class_contrasts,
    condition_class_statistics,
    condition_order_effects,
    condition_order_statistics,
    extreme_decision_times,
    lapse_summary,
    within_block_decile_profile,
)
from meg_tokens.core.constants import CLASS_NAMES

from tests.behavior.factories import trial_features


# --- condition by class -------------------------------------------------------


def test_a_purely_multiplicative_condition_effect_interacts_on_ms_but_not_on_log():
    """The reason ``log_mean_dt_ms`` is reported alongside ``mean_dt_ms``.

    Slow is exactly 1.2x Fast in every class: a constant *ratio* with no
    interaction to find. Because the classes sit at different baselines it
    nonetheless shows up as a condition-by-class interaction when the test runs
    on raw milliseconds — the scale the effect is not on. Per-subject speed and
    per-cell noise are multiplicative, so the log scale is additive by
    construction and its interaction is pure error; additive noise would leave
    the ms interaction with no error variance and the F undefined.
    """
    rng = np.random.default_rng(0)
    baselines = {1: 800.0, 2: 1400.0, 3: 1200.0}
    rows = [
        {
            "subject": f"H{subject:02d}",
            "condition": condition,
            "trial_class": code,
            "trial_class_name": class_name,
            "n_trials": 50,
            "mean_dt_ms": (
                baselines[code] * subject_scale * factor * float(np.exp(rng.normal(0.0, 0.04)))
            ),
            "accuracy": 0.8,
        }
        for subject in range(20)
        for subject_scale in [float(np.exp(rng.normal(0.0, 0.15)))]
        for condition, factor in (("fast", 1.0), ("slow", 1.2))
        for code, class_name in CLASS_NAMES.items()
    ]

    anova = condition_class_statistics(pd.DataFrame(rows))
    assert {"gg_epsilon", "p_gg"}.issubset(anova.columns)
    condition_rows = anova.loc[anova["effect"] == "condition"]
    assert condition_rows["gg_epsilon"].to_numpy() == pytest.approx(1.0)
    assert condition_rows["p_gg"].to_numpy() == pytest.approx(condition_rows["p"].to_numpy())

    interaction = anova.loc[anova["effect"] == "condition_x_trial_class"].set_index("measure")

    assert interaction.loc["mean_dt_ms", "p"] < 0.05
    assert interaction.loc["mean_dt_ms", "p_gg"] < 0.05
    assert 0.5 <= interaction.loc["mean_dt_ms", "gg_epsilon"] <= 1.0
    assert interaction.loc["log_mean_dt_ms", "p"] > 0.05
    assert interaction.loc["log_mean_dt_ms", "p_gg"] > 0.05
    assert (
        interaction.loc["log_mean_dt_ms", "partial_eta_squared"]
        < interaction.loc["mean_dt_ms", "partial_eta_squared"] / 3
    )


# --- condition x class contrasts ----------------------------------------------


def _scaled_cells(factor=1.20, n_subjects=6, jitter=0.05):
    """Cells where Slow is ``factor`` times Fast in every class.

    A pure multiplicative condition effect: the stretch factor must recover
    ``factor`` for all three classes, whatever the class differs by in level.
    ``jitter`` spreads each subject's own factor around ``factor``
    symmetrically *in log space*, alternating sign, so the geometric mean stays
    exactly ``factor`` while the log ratios carry real between-subject variance.
    Without that variance the interval is undefined, which is a property of the
    fixture rather than of the estimator.
    """
    base = {"easy": 800.0, "ambiguous": 1400.0, "misleading": 1200.0}
    accuracy = {"easy": 0.99, "ambiguous": 0.77, "misleading": 0.37}
    return pd.DataFrame(
        [
            {
                "subject": f"H{index + 1:02d}",
                "condition": condition,
                "trial_class_name": class_name,
                "mean_dt_ms": (level + 20.0 * index)
                * (subject_factor if condition == "slow" else 1.0),
                "accuracy": accuracy[class_name] + 0.005 * index,
            }
            for index in range(n_subjects)
            for subject_factor in [factor * np.exp(jitter * (1 if index % 2 == 0 else -1))]
            for class_name, level in base.items()
            for condition in ("fast", "slow")
        ]
    )


def test_accuracy_is_tested_against_chance_not_zero():
    accuracy = condition_class_contrasts(_scaled_cells())
    accuracy = accuracy.loc[accuracy["term"] == "accuracy_vs_chance"].set_index("trial_class_name")
    # Misleading sits below .5 and easy far above it, with opposite t signs.
    assert accuracy.loc["misleading", "estimate"] < 0.5
    assert accuracy.loc["misleading", "t"] < 0
    assert accuracy.loc["easy", "t"] > 0
    # The interval is in accuracy units, not as a deviation from .5.
    assert 0.0 < accuracy.loc["misleading", "ci_low"] < 0.5


def test_accuracy_is_contrasted_like_decision_time():
    """Slow minus Fast within each class, and each pair of classes with Fast
    and Slow pooled, as paired tests on each participant's difference."""
    cells = _scaled_cells(n_subjects=8)
    rng = np.random.default_rng(1)
    cells["accuracy"] += rng.normal(0.0, 0.01, len(cells))
    cells.loc[cells["condition"] == "slow", "accuracy"] += 0.03
    rows = condition_class_contrasts(cells)

    slow_fast = rows.loc[rows["term"] == "accuracy_slow_minus_fast"].set_index("trial_class_name")
    assert set(slow_fast.index) == set(CLASS_NAMES.values())
    assert slow_fast["estimate"].to_numpy() == pytest.approx(0.03, abs=0.015)
    assert (slow_fast["t"] > 0).all()

    pairs = rows.loc[rows["term"] == "accuracy_class_difference"].set_index("trial_class_name")
    expected = ["easy_vs_ambiguous", "easy_vs_misleading", "ambiguous_vs_misleading"]
    assert list(pairs.index) == expected
    assert pairs.loc["easy_vs_misleading", "estimate"] == pytest.approx(0.62, abs=0.015)
    assert pairs["p"].between(0, 1).all()


# --- choice side --------------------------------------------------------------


def test_choice_side_contrasts_left_minus_right_and_excludes_missing_outcomes():
    """Side 1 is right, side 2 is left; paired tests compare left minus right,
    and missing correctness leaves accuracy denominators without dropping choices."""
    sessions = []
    for index in range(8):
        offset = 10.0 * index
        # 6 left (side 2) vs 4 right (side 1) per condition; left is faster and
        # more accurate; one left trial has missing correctness.
        sides = [2, 2, 2, 2, 2, 2, 1, 1, 1, 1]
        correct = pd.array(
            [True, True, True, True, True, None, True, True, False, False],
            dtype="boolean",
        )
        dts = [900.0 + offset] * 6 + [1020.0 + offset] * 4
        for run, cond in ((1, "Fast"), (2, "Slow")):
            extra = 100.0 if cond == "Slow" else 0.0
            sessions.append(
                trial_features(
                    subject=[f"H{index + 1:02d}"] * 10,
                    condition=[cond] * 10,
                    run=[run] * 10,
                    run_trial_index=list(range(1, 11)),
                    choice_side=sides,
                    correct_side=[1] * 5 + [2] * 5,
                    dt_ms=[
                        d + extra + (index % 3) * (5.0 if s == 2 else 0.0)
                        for d, s in zip(dts, sides)
                    ],
                    isCorrect=correct,
                )
            )
    features = pd.concat(sessions, ignore_index=True)

    summary = choice_side_summary(features)
    h01_fast = summary.loc[(summary["subject"] == "H01") & (summary["condition"] == "fast")].iloc[0]
    assert h01_fast["proportion_left_choices"] == pytest.approx(0.6)
    assert h01_fast["proportion_right_choices"] == pytest.approx(0.4)
    # 5 of 5 defined left choices correct (missing row excluded); 2 of 4 right correct.
    assert h01_fast["accuracy_left"] == pytest.approx(1.0)
    assert h01_fast["accuracy_right"] == pytest.approx(0.5)

    stats_table = choice_side_statistics(summary)
    pooled = stats_table.loc[stats_table["condition"] == "all"].set_index("measure")
    assert (pooled["label_a"] == "left").all() and (pooled["label_b"] == "right").all()
    assert pooled.loc["choice_proportion", "mean_difference"] == pytest.approx(0.2)
    assert pooled.loc["decision_time", "mean_difference"] < -100.0
    assert pooled.loc["decision_time", "p"] < 0.001
    assert pooled.loc["accuracy", "mean_difference"] == pytest.approx(0.5)


# --- condition order ----------------------------------------------------------


def test_condition_order_uses_session_clock_and_tests_between_and_within_groups():
    """First condition comes from initial_time_ms (not row order), and stats
    report Welch group contrasts, a 90% Welch bound, and within-group tests."""
    sessions = []
    # 6 Fast-first subjects (Slow - Fast ~ 200 ms) and 6 Slow-first subjects
    # (Slow - Fast ~ 300 ms); rows are always listed Fast before Slow so row
    # order contradicts chronological order for Slow-first subjects.
    for index in range(12):
        slow_first = index >= 6
        jitter = (index % 3 - 1) * 15.0
        fast_dt = 900.0 + 10.0 * index
        slow_dt = fast_dt + (300.0 if slow_first else 200.0) + jitter
        fast_t0 = 200_000 if slow_first else 100_000
        slow_t0 = 100_000 if slow_first else 200_000
        sessions.append(
            trial_features(
                subject=[f"H{index + 1:02d}"] * 4,
                condition=["Fast", "Fast", "Slow", "Slow"],
                run=[1, 1, 1, 1],
                run_trial_index=[1, 2, 1, 2],
                initial_time_ms=[fast_t0, fast_t0 + 100, slow_t0, slow_t0 + 100],
                dt_ms=[fast_dt, fast_dt, slow_dt, slow_dt],
            )
        )
    order = condition_order_effects(pd.concat(sessions, ignore_index=True))
    assert order.loc[order["subject"] == "H01", "first_condition"].iloc[0] == "fast"
    assert order.loc[order["subject"] == "H07", "first_condition"].iloc[0] == "slow"

    stats_table = condition_order_statistics(order)
    welch = stats_table.loc[
        (stats_table["measure"] == "slow_minus_fast_dt_ms")
        & (stats_table["test"] == "welch_t_test")
    ].iloc[0]
    assert (welch["label_a"], welch["label_b"]) == ("first_fast", "first_slow")
    assert welch["mean_difference"] == pytest.approx(-100.0)
    assert welch["p"] < 0.001

    bound = stats_table.loc[stats_table["test"] == "welch_bound"].iloc[0]
    assert bound["coverage"] == pytest.approx(0.90)
    assert bound["ci_low"] < bound["mean_difference"] < bound["ci_high"]

    within = stats_table.loc[stats_table["test"] == "one_sample_vs_zero"].set_index("label_a")
    assert within.loc["first_fast", "mean"] == pytest.approx(200.0)
    assert within.loc["first_slow", "mean"] == pytest.approx(300.0)
    assert (within["n_positive"] == 6).all()
    assert (within["p"] < 0.001).all()


# --- lapses -------------------------------------------------------------------


def test_lapse_summary_counts_started_no_choice_trials_by_outcome_code():
    """Never-started and RT rows leave the denominator; known and other lapse
    outcome codes partition n_lapse_trials exactly."""
    features = trial_features(
        condition=["RT", "Fast", "Fast", "Fast", "Fast", "Fast", "Slow", "Slow", "Slow"],
        run=[1, 2, 2, 2, 2, 2, 3, 3, 3],
        run_trial_index=[1, 1, 2, 3, 4, 5, 1, 2, 3],
        is_started=[True, True, True, True, True, False, True, True, True],
        has_choice=[True, True, True, False, False, False, True, False, False],
        primary_analysis_eligible=[False, True, True, False, False, False, True, False, False],
        nOutcome=[0, 0, 0, 7006, 7011, 7003, 0, 7006, 7004],
    )

    lapses = lapse_summary(features).set_index("condition")
    # Fast has 4 started trials (the never-started 7003 row is excluded) and 2 lapses.
    assert lapses.loc["fast", "n_started_trials"] == 4
    assert lapses.loc["fast", "n_lapse_trials"] == 2
    assert lapses.loc["fast", "lapse_rate"] == pytest.approx(0.5)
    assert lapses.loc["fast", "n_outcome_7006_reaction_time_too_long"] == 1
    assert lapses.loc["fast", "n_outcome_7011_delay_1_error"] == 1
    assert lapses.loc["fast", "n_lapse_other_outcomes"] == 0

    # Slow has 3 started trials, 1 timeout (7006), and 1 other lapse (7004).
    assert lapses.loc["slow", "n_started_trials"] == 3
    assert lapses.loc["slow", "n_lapse_trials"] == 2
    assert lapses.loc["slow", "n_outcome_7006_reaction_time_too_long"] == 1
    assert lapses.loc["slow", "n_lapse_other_outcomes"] == 1

    # Pooled counts exclude the RT row and match Fast + Slow.
    assert lapses.loc["all", "n_started_trials"] == 7
    assert lapses.loc["all", "n_lapse_trials"] == 4
    assert lapses.loc["all", "lapse_rate"] == pytest.approx(4 / 7)


# --- within-block deciles -----------------------------------------------------


def _scheduled_class_session(subject="H01", n_subjects=1, positional_ms=0.0):
    """Sessions where trial class is confounded with within-block position.

    Each 20-trial block runs easy trials first and ambiguous trials second, and
    decision time is a pure function of class plus an optional genuine
    positional term. The observed profile therefore rises even when
    ``positional_ms`` is zero, and only the class adjustment can tell the two
    sources apart — which is the property panel B of F04 rests on.
    """
    block_length = 20
    sessions = []
    for index in range(n_subjects):
        name = subject if n_subjects == 1 else f"H{index + 1:02d}"
        for run in (1, 2):
            positions = list(range(1, block_length + 1))
            classes = ["easy"] * 10 + ["ambiguous"] * 10
            sessions.append(
                trial_features(
                    subject=[name] * block_length,
                    condition=["Fast" if run == 1 else "Slow"] * block_length,
                    run=[run] * block_length,
                    run_trial_index=positions,
                    initial_time_ms=[100_000 * run + 100 * position for position in positions],
                    trial_class=[1] * 10 + [2] * 10,
                    trial_class_name=classes,
                    dt_ms=[
                        (800.0 if name_ == "easy" else 1200.0)
                        + positional_ms * position
                        + 10.0 * index
                        for name_, position in zip(classes, positions)
                    ],
                )
            )
    return pd.concat(sessions, ignore_index=True)


def test_the_class_adjustment_understates_real_drift_rather_than_inventing_it():
    """Removing per-class means also removes whatever genuine positional drift
    falls between the classes, because that drift is part of the class means.
    Here class and position are *perfectly* confounded, so the adjustment is
    maximally conservative. The direction is what matters: this estimator can
    under-state a real positional effect but never over-state one, so the
    class-adjusted slope is a lower bound and the compositional share of the
    raw slope is an upper bound.
    """
    pooled = within_block_decile_profile(_scheduled_class_session(positional_ms=5.0))
    pooled = pooled.loc[pooled["condition"] == "all"].set_index("decile")

    genuine_rise = 5.0 * 18  # deciles 1 and 10 average positions 1.5 and 19.5
    observed = pooled["dt_ms"]
    assert observed.loc[10] - observed.loc[1] == pytest.approx(400.0 + genuine_rise)
    surviving = pooled["dt_class_adjusted_ms"].loc[10] - pooled["dt_class_adjusted_ms"].loc[1]
    assert 0 < surviving < genuine_rise
    # Exactly the within-class share: half the block spanned at 5 ms/trial.
    assert surviving == pytest.approx(5.0 * 8, abs=1e-6)


# --- extreme decision times ---------------------------------------------------


def test_extreme_decision_times_flags_scaled_mad_outliers_and_handles_zero_mad():
    features = trial_features(
        subject=["H01"] * 5 + ["H02"] * 3,
        run_trial_index=[1, 2, 3, 4, 5, 1, 2, 3],
        dt_ms=[-100.0, 900.0, 1000.0, 1100.0, 1900.0, 800.0, 800.0, 800.0],
    )
    table = extreme_decision_times(features).set_index("subject")
    h01 = table.loc["H01"]
    assert h01["median_dt_ms"] == pytest.approx(1000.0)
    assert h01["mad_dt_ms"] == pytest.approx(148.26, rel=1e-12)
    assert (h01["n_extreme_dt"], h01["n_extreme_fast"], h01["n_extreme_slow"]) == (2, 1, 1)
    assert h01["n_negative_dt"] == 1
    assert (table.loc["H02", "mad_dt_ms"], table.loc["H02", "n_extreme_dt"]) == (0.0, 0)
