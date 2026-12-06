"""Tests for meg_tokens.behavior.math.inference."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from meg_tokens.behavior.math.inference import (
    confidence_interval,
    one_sample_statistics,
    paired_subject_statistics,
    repeated_measures_anova,
    subject_bootstrap,
)


# --- paired subject statistics ------------------------------------------------


def test_paired_statistics_match_scipy_describe_both_conditions_and_run_a_minus_b():
    first = [1.0, 2.0, 4.0]
    second = [2.0, 4.0, 8.0]
    expected = stats.ttest_rel(first, second)

    result = paired_subject_statistics(pd.Series(first), pd.Series(second))

    assert result["n_subjects"] == 3
    assert result["df"] == 2.0
    assert result["mean_a"] == pytest.approx(7 / 3)
    assert result["mean_b"] == pytest.approx(14 / 3)
    assert result["sem_a"] == pytest.approx(np.std(first, ddof=1) / np.sqrt(3))
    assert result["t"] == pytest.approx(float(expected.statistic))
    assert result["p"] == pytest.approx(float(expected.pvalue))

    differences = np.array(first) - np.array(second)
    assert result["cohens_dz"] == pytest.approx(differences.mean() / differences.std(ddof=1))
    assert result["t"] == pytest.approx(result["cohens_dz"] * np.sqrt(3))
    ci_low, ci_high = confidence_interval(
        float(differences.mean()),
        float(differences.std(ddof=1) / np.sqrt(3)),
        2.0,
    )
    assert result["ci95_low"] == ci_low
    assert result["ci95_high"] == ci_high

    forward = paired_subject_statistics([5.0, 7.0, 9.0], [1.0, 2.0, 6.0])
    assert forward["mean_difference"] == pytest.approx(4.0)
    assert forward["t"] > 0 and forward["cohens_dz"] > 0


# --- one-sample statistics & t-intervals --------------------------------------


def test_one_sample_statistics_match_scipy_and_degrade_explicitly():
    values = [1.0, 2.0, 4.0, 3.0, 2.5]
    expected = stats.ttest_1samp(values, 0.0)

    result = one_sample_statistics(values)

    assert result["n_subjects"] == 5
    assert result["df"] == 4.0
    assert result["mean"] == pytest.approx(2.5)
    assert result["sem"] == pytest.approx(np.std(values, ddof=1) / np.sqrt(5))
    assert result["t"] == pytest.approx(float(expected.statistic))
    assert result["p"] == pytest.approx(float(expected.pvalue))
    assert result["cohens_dz"] == pytest.approx(2.5 / np.std(values, ddof=1))
    ci_low, ci_high = confidence_interval(result["mean"], result["sem"], result["df"])
    assert result["ci95_low"] == ci_low
    assert result["ci95_high"] == ci_high

    dropped = one_sample_statistics([1.0, float("nan"), 3.0, float("inf")])
    assert dropped["n_subjects"] == 2
    assert dropped["mean"] == pytest.approx(2.0)

    empty = one_sample_statistics([])
    assert empty["n_subjects"] == 0
    assert all(
        np.isnan(empty[field]) for field in ("mean", "sem", "t", "p", "df", "cohens_dz")
    )

    single = one_sample_statistics([2.0])
    assert single["n_subjects"] == 1
    assert single["mean"] == pytest.approx(2.0)
    assert all(np.isnan(single[field]) for field in ("sem", "t", "p", "cohens_dz"))

    # Identical values (including floating-point residue like [0.1] * 3) have no test.
    for flat_values in ([2.0, 2.0, 2.0], [0.1, 0.1, 0.1]):
        flat = one_sample_statistics(flat_values)
        assert flat["mean"] == pytest.approx(flat_values[0])
        assert flat["sem"] == 0.0
        assert all(np.isnan(flat[field]) for field in ("t", "p", "cohens_dz"))
    assert np.isfinite(one_sample_statistics([1.0, 1.0, 1.000001])["p"])


def test_confidence_interval_matches_t_quantiles_and_rejects_invalid_df():
    low95, high95 = confidence_interval(10.0, 2.0, 9.0, coverage=0.95)
    hw95 = float(stats.t.ppf(0.975, 9.0)) * 2.0
    assert low95 == 10.0 - hw95
    assert high95 == 10.0 + hw95

    low90, high90 = confidence_interval(10.0, 2.0, 9.0, coverage=0.90)
    hw90 = float(stats.t.ppf(0.95, 9.0)) * 2.0
    assert low90 == 10.0 - hw90
    assert high90 == 10.0 + hw90

    assert all(np.isnan(confidence_interval(1.0, 0.5, 0.0)))
    assert all(np.isnan(confidence_interval(float("nan"), 0.5, 5.0)))


# --- subject bootstrap --------------------------------------------------------


def _mean_of(values):
    return lambda index: values[index].mean(axis=-1)


def test_bootstrap_interval_on_mean_matches_t_interval_and_is_reproducible():
    values = np.linspace(-2.0, 8.0, 60)
    result = subject_bootstrap(_mean_of(values), len(values), n_resamples=8000)
    statistics = one_sample_statistics(values)
    assert result["estimate"] == pytest.approx(statistics["mean"])
    assert result["ci_low"] == pytest.approx(statistics["ci95_low"], abs=0.1)
    assert result["ci_high"] == pytest.approx(statistics["ci95_high"], abs=0.1)

    seeded = np.array([0.3, -0.1, 0.8, 0.2, -0.4, 0.5, 0.1, 0.9])
    run = lambda: subject_bootstrap(_mean_of(seeded), len(seeded), n_resamples=500, seed=7)
    assert run() == run()


def test_two_statistics_share_one_resample_so_their_difference_can_cancel():
    first = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    second = first + 10.0

    difference = subject_bootstrap(
        lambda index: second[index].mean(axis=-1) - first[index].mean(axis=-1),
        len(first), n_resamples=2000,
    )

    assert difference["estimate"] == pytest.approx(10.0)
    assert difference["ci_low"] == pytest.approx(10.0)
    assert difference["ci_high"] == pytest.approx(10.0)


# --- repeated-measures ANOVA & Greenhouse-Geisser sphericity ------------------


def _cells() -> np.ndarray:
    """Five subjects by a 2 x 3 within-subject design, row-major cells."""
    return np.array([
        [10.0, 14.0, 19.0, 12.0, 17.0, 20.0],
        [11.0, 16.0, 18.0, 15.0, 18.0, 24.0],
        [9.0, 13.0, 21.0, 11.0, 16.0, 23.0],
        [12.0, 15.0, 20.0, 14.0, 19.0, 22.0],
        [8.0, 12.0, 17.0, 13.0, 15.0, 21.0],
    ])


def _effects(matrix, levels=(2, 3)):
    return {row["effect"]: row for row in repeated_measures_anova(matrix, levels)}


def test_each_effect_is_tested_against_its_own_error_term_and_carries_none_of_the_others():
    matrix = _cells()
    effects = _effects(matrix)

    assert set(effects) == {"factor1", "factor2", "factor1xfactor2"}
    assert effects["factor1"]["df_effect"] == 1.0
    assert effects["factor2"]["df_effect"] == 2.0
    assert effects["factor1xfactor2"]["df_effect"] == 2.0
    assert effects["factor1xfactor2"]["df_error"] == 8.0

    # A two-level main effect is the squared paired t on the level means.
    paired = stats.ttest_rel(matrix[:, :3].mean(axis=1), matrix[:, 3:].mean(axis=1))
    assert effects["factor1"]["F"] == pytest.approx(float(paired.statistic) ** 2)
    assert effects["factor1"]["p"] == pytest.approx(float(paired.pvalue))

    # The 2x3 interaction equals a one-way test on by-subject level differences.
    differences = matrix[:, :3] - matrix[:, 3:]
    n_subjects, n_levels = differences.shape
    grand = differences.mean()
    level_means = differences.mean(axis=0)
    subject_means = differences.mean(axis=1)
    residual = differences - level_means[None, :] - subject_means[:, None] + grand
    expected = (n_subjects * np.sum((level_means - grand) ** 2) / (n_levels - 1)) / (
        np.sum(residual**2) / ((n_levels - 1) * (n_subjects - 1))
    )
    assert effects["factor1xfactor2"]["F"] == pytest.approx(float(expected))

    shifted = matrix.copy()
    shifted[:, 3:] += 100.0
    moved = _effects(shifted)
    assert moved["factor1"]["F"] > effects["factor1"]["F"]
    assert moved["factor2"]["F"] == pytest.approx(effects["factor2"]["F"])
    assert moved["factor1xfactor2"]["F"] == pytest.approx(effects["factor1xfactor2"]["F"])

    effect = effects["factor2"]
    assert effect["partial_eta_squared"] == pytest.approx(
        effect["sum_squares_effect"]
        / (effect["sum_squares_effect"] + effect["sum_squares_error"])
    )
    assert 0.0 <= effect["partial_eta_squared"] <= 1.0


def test_greenhouse_geisser_matches_abdi_2010_table_1_and_factorial_properties():
    """Verify gg_epsilon and p_gg against a published worked example.

    Source: Abdi, H. (2010). The Greenhouse-Geisser correction. In N. J. Salkind
    (Ed.), Encyclopedia of Research Design (pp. 544-548). Thousand Oaks, CA:
    Sage. Table 1 (S = 5 subjects x A = 4 treatments):
      - SS_A = 1800, SS_AS = 1344, F(3, 12) = 5.36 (exact 75/14), p = .0142
      - Doubly-centered covariance trace = 336, sum of squared entries = 84384
      - GG epsilon = 336^2 / (3 * 84384) = 112896 / 253152 = 0.4460
      - Adjusted df = (1.34, 5.35), p_gg = 0.060 (reported .059 in Abdi 2010)
    """
    abdi_table_1 = np.array([
        [76.0, 64.0, 34.0, 26.0],
        [60.0, 48.0, 46.0, 30.0],
        [58.0, 34.0, 32.0, 28.0],
        [46.0, 46.0, 32.0, 28.0],
        [30.0, 18.0, 36.0, 28.0],
    ])
    [row] = repeated_measures_anova(abdi_table_1, (4,))

    assert row["df_effect"] == 3.0
    assert row["df_error"] == 12.0
    assert row["sum_squares_effect"] == pytest.approx(1800.0)
    assert row["sum_squares_error"] == pytest.approx(1344.0)
    assert row["F"] == pytest.approx(75.0 / 14.0)
    assert row["p"] == pytest.approx(0.014233, abs=1e-5)
    assert row["gg_epsilon"] == pytest.approx(112896.0 / 253152.0)
    assert row["gg_epsilon"] == pytest.approx(0.4460, abs=1e-4)
    assert row["p_gg"] == pytest.approx(0.059995, abs=1e-5)
    assert row["p"] < 0.05 < row["p_gg"]

    # df_effect == 1: sphericity holds identically (gg_epsilon == 1.0, p_gg == p).
    # In a 2 x 3 design, factor2 GG matches the 1-way GG on factor1-averaged
    # profiles, and factor1xfactor2 GG matches the 1-way GG on level differences.
    matrix = _cells()
    effects = _effects(matrix, (2, 3))
    assert effects["factor1"]["gg_epsilon"] == 1.0
    assert effects["factor1"]["p_gg"] == effects["factor1"]["p"]

    [avg_row] = repeated_measures_anova(0.5 * (matrix[:, :3] + matrix[:, 3:]), (3,))
    assert effects["factor2"]["gg_epsilon"] == pytest.approx(avg_row["gg_epsilon"])
    assert effects["factor2"]["p_gg"] == pytest.approx(avg_row["p_gg"])

    [diff_row] = repeated_measures_anova(matrix[:, :3] - matrix[:, 3:], (3,))
    assert effects["factor1xfactor2"]["gg_epsilon"] == pytest.approx(diff_row["gg_epsilon"])
    assert effects["factor1xfactor2"]["p_gg"] == pytest.approx(diff_row["p_gg"])

    # Exactly spherical subject residuals across 3 levels give gg_epsilon == 1.0.
    spherical = np.array([
        [1.0, -1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, 1.0, -2.0],
        [-1.0, -1.0, 2.0],
    ], dtype=float)
    spherical[:2] /= np.sqrt(2.0)
    spherical[2:] /= np.sqrt(6.0)
    spherical = spherical + np.array([0.0, 1.0, 3.0])[None, :]
    [sph_row] = repeated_measures_anova(spherical, (3,))
    assert sph_row["gg_epsilon"] == pytest.approx(1.0)
    assert sph_row["p_gg"] == pytest.approx(sph_row["p"])
