"""Unit tests for the behavioural figure helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from scipy import stats as scipy_stats

from meg_tokens.behavior.analyses.sequential_sampling import MECHANISTIC_MODELS
from meg_tokens.behavior.math.probability import (
    TOTAL_TOKENS,
    classify_design_profile,
    success_probability,
)
from behavior_figures import (
    _ci_includes_zero,
    _pairwise_contrast,
    _seconds,
    robustness_vertical_panel,
    urgency_contrast_rows,
    within_subject_error,
)
from behavior_figure1 import (
    CLASS_EXAMPLES,
    MODEL_ORDER,
    class_overlay_panel,
    early_state_panel,
    model_name,
    significance_marker,
)


def test_pairwise_contrast_orients_forward_and_reversed_pairs():
    pairwise = pd.DataFrame(
        [
            {
                "model_a": "filtered_fixed",
                "model_b": "urgency",
                "condition": "all",
                "criterion": "heldout_log_likelihood_per_trial",
                "direction": "a_minus_b_positive_favors_model_a",
                "mean": -0.12,
                "ci95_low": -0.18,
                "ci95_high": -0.06,
                "p": 0.0004,
            },
            {
                "model_a": "filtered_fixed",
                "model_b": "urgency",
                "condition": "fast",
                "criterion": "heldout_log_likelihood_per_trial",
                "direction": "a_minus_b_positive_favors_model_a",
                "mean": -0.99,
                "ci95_low": -1.50,
                "ci95_high": -0.50,
                "p": 0.5,
            },
        ]
    )

    forward = _pairwise_contrast(pairwise, "filtered_fixed", "urgency")
    assert forward == pytest.approx({"mean": -0.12, "ci_low": -0.18, "ci_high": -0.06, "p": 0.0004})

    reversed_row = _pairwise_contrast(pairwise, "urgency", "filtered_fixed")
    assert reversed_row == pytest.approx(
        {"mean": 0.12, "ci_low": 0.06, "ci_high": 0.18, "p": 0.0004}
    )
    assert _pairwise_contrast(pairwise, "ddm", "urgency") is None


def test_pairwise_contrast_rejects_unexpected_direction():
    bad = pd.DataFrame(
        [
            {
                "model_a": "a",
                "model_b": "b",
                "condition": "all",
                "criterion": "heldout_log_likelihood_per_trial",
                "direction": "b_minus_a",
                "mean": 0.1,
                "ci95_low": 0.0,
                "ci95_high": 0.2,
                "p": 0.05,
            }
        ]
    )
    with pytest.raises(AssertionError):
        _pairwise_contrast(bad, "a", "b")


def test_urgency_contrast_rows_select_model():
    stats_table = pd.DataFrame(
        {
            "analysis": ["ssm_urgency_condition_contrast"] * 2 + ["other"],
            "model": ["urgency", "urgency_logodds", "ddm"],
            "parameter": ["urgency_scale"] * 3,
        }
    )
    assert urgency_contrast_rows(stats_table)["model"].tolist() == ["urgency"]
    assert urgency_contrast_rows(stats_table, "urgency_logodds")["model"].tolist() == [
        "urgency_logodds"
    ]


def test_ci_includes_zero():
    assert _ci_includes_zero(-0.1, 0.4)
    assert _ci_includes_zero(0.0, 0.6)
    assert not _ci_includes_zero(0.2, 0.9)
    assert not _ci_includes_zero(-0.8, -0.3)
    assert _ci_includes_zero(np.nan, 0.5)
    assert _ci_includes_zero(0.1, np.nan)


def test_within_subject_error_is_invariant_to_subject_offsets_and_matches_formula():
    # 3 subjects x 2 conditions with different subject baselines and one all-NaN row.
    base = np.array([[1.0, 2.5], [2.0, 4.5], [3.0, 6.0]])
    shifted = np.vstack([base + np.array([[0.0], [100.0], [-50.0]]), [np.nan, np.nan]])

    normalized = base - base.mean(axis=1, keepdims=True) + base.mean()
    expected_sem = normalized.std(axis=0, ddof=1) * np.sqrt(2 / 1) / np.sqrt(3)
    expected_ci95 = expected_sem * scipy_stats.t.ppf(0.975, 2)

    np.testing.assert_allclose(within_subject_error(shifted, kind="sem"), expected_sem)
    np.testing.assert_allclose(within_subject_error(shifted, kind="ci95"), expected_ci95)


def test_robustness_vertical_panel_filters_by_model_and_parameter():
    class _FakeTables:
        def analysis(self, name: str) -> pd.DataFrame:
            if name == "ssmcomparisonstats":
                return pd.DataFrame(
                    [
                        {
                            "analysis": "ssm_urgency_condition_contrast",
                            "model": "urgency",
                            "parameter": "urgency_scale",
                            "mean_difference": -0.20,
                            "ci95_low": -0.25,
                            "ci95_high": -0.15,
                            "p": 1e-5,
                        }
                    ]
                )
            if name == "ssmrobustnessstats":
                return pd.DataFrame(
                    [
                        {
                            "analysis": "ssm_robustness_parameter_contrast",
                            "configuration": "solver_20ms",
                            "model": "urgency",
                            "parameter": "urgency_scale",
                            "mean_difference": -0.18,
                            "ci95_low": -0.23,
                            "ci95_high": -0.13,
                            "p": 1e-4,
                        },
                        {
                            "analysis": "ssm_robustness_parameter_contrast",
                            "configuration": "nondecision_below_zero",
                            "model": "urgency",
                            "parameter": "urgency_scale",
                            "mean_difference": -0.16,
                            "ci95_low": -0.21,
                            "ci95_high": -0.11,
                            "p": 2e-4,
                        },
                        {
                            "analysis": "ssm_robustness_parameter_contrast",
                            "configuration": "expanded_bounds",
                            "model": "urgency",
                            "parameter": "urgency_scale",
                            "mean_difference": -0.24,
                            "ci95_low": -0.30,
                            "ci95_high": -0.18,
                            "p": 5e-5,
                        },
                        {
                            "analysis": "ssm_robustness_parameter_contrast",
                            "configuration": "solver_20ms",
                            "model": "urgency_logodds",
                            "parameter": "urgency_scale",
                            "mean_difference": -0.99,
                            "ci95_low": -1.20,
                            "ci95_high": -0.78,
                            "p": 1e-4,
                        },
                    ]
                )
            raise KeyError(name)

    fig = Figure()
    ax = fig.add_subplot(111)
    robustness_vertical_panel(ax, _FakeTables())
    plotted_y = [float(line.get_ydata()[0]) for line in ax.lines if line.get_marker() == "o"]
    assert plotted_y == pytest.approx([-0.20, -0.18, -0.16, -0.24])
    labels = [tick.get_text() for tick in ax.get_xticklabels()]
    assert labels == ["Main fit", "Solver 20 ms", "Delay to −0.3 s", "Limits doubled"]


def test_single_model_name_table_covers_every_mechanistic_model():
    assert set(MODEL_ORDER) == set(MECHANISTIC_MODELS)
    assert model_name("urgency") == "Multiplicative urgency, token lead"
    assert model_name("filtered_fixed_logodds") == "Filtered, fixed threshold, log odds"
    assert model_name("ddm_variability") == "DDM with variability"
    assert len({model_name(m) for m in MODEL_ORDER}) == len(MECHANISTIC_MODELS)


def test_significance_marker_thresholds_and_missing():
    assert significance_marker(0.0005) == "***"
    assert significance_marker(0.005) == "**"
    assert significance_marker(0.04) == "*"
    assert significance_marker(0.05) == "n.s."
    assert significance_marker(None) == ""
    assert significance_marker(float("nan")) == ""


def test_early_state_panel_omits_incomplete_levels():
    levels = {k: success_probability(k, 3 - k, TOTAL_TOKENS - 3) for k in range(4)}
    subjects = [f"H{i:02d}" for i in range(1, 5)]
    profile_rows = []
    for idx, subject in enumerate(subjects):
        profile_rows.extend(
            [
                {
                    "subject": subject,
                    "condition": "all",
                    "trial_class_name": "easy",
                    "sp_design_early": levels[2],
                    "mean_dt_ms": 1050.0 + 10 * idx,
                    "accuracy": 0.98,
                },
                {
                    "subject": subject,
                    "condition": "all",
                    "trial_class_name": "easy",
                    "sp_design_early": levels[3],
                    "mean_dt_ms": 950.0 + 10 * idx,
                    "accuracy": 0.99,
                },
                {
                    "subject": subject,
                    "condition": "all",
                    "trial_class_name": "ambiguous",
                    "sp_design_early": levels[1],
                    "mean_dt_ms": 1420.0 + 10 * idx,
                    "accuracy": 0.75,
                },
                {
                    "subject": subject,
                    "condition": "all",
                    "trial_class_name": "ambiguous",
                    "sp_design_early": levels[2],
                    "mean_dt_ms": 1410.0 + 10 * idx,
                    "accuracy": 0.78,
                },
                {
                    "subject": subject,
                    "condition": "all",
                    "trial_class_name": "misleading",
                    "sp_design_early": levels[1],
                    "mean_dt_ms": 1350.0 + 10 * idx,
                    "accuracy": 0.38,
                },
            ]
        )
    # Partial-cohort Misleading cell at 0 of 3 tokens (1 of 4 participants).
    profile_rows.append(
        {
            "subject": subjects[0],
            "condition": "all",
            "trial_class_name": "misleading",
            "sp_design_early": levels[0],
            "mean_dt_ms": 780.0,
            "accuracy": 0.0,
        }
    )
    stats_df = pd.DataFrame(
        [
            {
                "term": "class_contrast_at_level",
                "measure": "mean_dt_ms",
                "trial_class_name": "ambiguous_vs_misleading",
                "sp_design_early": levels[1],
                "p": 0.002,
            },
            {
                "term": "class_contrast_at_level",
                "measure": "mean_dt_ms",
                "trial_class_name": "ambiguous_vs_easy",
                "sp_design_early": levels[2],
                "p": 1e-12,
            },
            {
                "term": "class_contrast_at_level",
                "measure": "accuracy",
                "trial_class_name": "ambiguous_vs_misleading",
                "sp_design_early": levels[1],
                "p": 1e-10,
            },
            {
                "term": "class_contrast_at_level",
                "measure": "accuracy",
                "trial_class_name": "ambiguous_vs_easy",
                "sp_design_early": levels[2],
                "p": 1e-12,
            },
        ]
    )

    class _FakeTables:
        def analysis(self, name: str) -> pd.DataFrame:
            if name == "continuousevidenceprofile":
                return pd.DataFrame(profile_rows)
            if name == "continuousevidencestats":
                return stats_df
            raise KeyError(name)

    for measure, ylabel in (("mean_dt_ms", "Decision time (s)"), ("accuracy", "Accuracy")):
        fig = Figure()
        ax = fig.add_subplot(111)
        early_state_panel(ax, _FakeTables(), measure, ylabel)
        plotted_x = np.concatenate(
            [
                np.asarray(line.get_xdata(), dtype=float)
                for line in ax.lines
                if line.get_marker() == "o"
            ]
        )
        assert plotted_x.size == 5
        assert np.all(plotted_x > levels[0] + 0.1)
        np.testing.assert_allclose(ax.get_xticks(), [levels[1], levels[2], levels[3]])
        if measure == "accuracy":
            assert [tick.get_text() for tick in ax.get_xticklabels()] == ["1", "2", "3"]


def test_class_examples_match_classifier_and_early_evidence_states():
    expected = {"easy": (1, 2), "ambiguous": (2, 1), "misleading": (3, 1)}
    for name, (class_id, expected_first_three) in expected.items():
        seq = CLASS_EXAMPLES[name]
        assert sum(1 for jump in seq[:3] if jump > 0) == expected_first_three
        full = seq + [+1] * (TOTAL_TOKENS - len(seq))
        correct = np.cumsum([jump > 0 for jump in full])
        profile = [
            success_probability(int(c), k - int(c), TOTAL_TOKENS - k)
            for k, c in enumerate(correct, start=1)
        ]
        assert classify_design_profile(profile)[0] == class_id

    fig = Figure()
    axes_top = [fig.add_subplot(2, 3, i + 1) for i in range(3)]
    ax = fig.add_subplot(2, 1, 2)
    class_overlay_panel(axes_top, ax)
    misleading_line = ax.lines[2]
    assert float(misleading_line.get_ydata()[3]) == pytest.approx(
        success_probability(1, 2, TOTAL_TOKENS - 3)
    )


def test_seconds_formatter_uses_unicode_minus_and_one_decimal():
    assert _seconds(-200, 0) == "−0.2"
    assert _seconds(-100, 0) == "−0.1"
    assert _seconds(-0.0, 0) == "0.0"
    assert _seconds(-1e-9, 0) == "0.0"
    assert _seconds(0, 0) == "0.0"
    assert _seconds(200, 0) == "0.2"
    assert _seconds(700, 0) == "0.7"
    assert _seconds(1000, 0) == "1.0"
    assert _seconds(1500, 0) == "1.5"
    assert "-" not in _seconds(-200, 0)
