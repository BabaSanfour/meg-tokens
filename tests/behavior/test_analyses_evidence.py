"""Tests for meg_tokens.behavior.analyses.evidence."""

import numpy as np
import pandas as pd
import pytest

from meg_tokens.behavior.analyses.evidence import (
    continuous_evidence_effects,
    continuous_evidence_statistics,
    criterion_scale_comparison,
    criterion_scale_comparison_statistics,
    criterion_time_profile,
    early_evidence_profile,
    reverse_correlation,
    reverse_correlation_statistics,
)
from meg_tokens.behavior.math.evidence import FIRST_ORDER_TOKEN_LOG_LR

from tests.behavior.factories import trial_features


def _pooled(table):
    return table.loc[table["condition"] == "all"]


# --- reverse correlation ------------------------------------------------------


def test_the_kernel_weights_only_tokens_the_subject_had_actually_seen():
    # Every trial commits after two tokens, so jumps 3+ were never visible.
    kernels = _pooled(
        reverse_correlation(
            trial_features(
                decision_token_index=[2] * 6,
                choice_side=[1, 1, 1, 2, 2, 2],
                token_directions=["112" + "2" * 12] * 6,
            ),
            n_jumps=4,
        )
    ).set_index("jump")
    assert kernels.loc[1, "n_trials_token_seen"] == 6
    assert kernels.loc[3, "n_trials_token_seen"] == 0
    assert np.isnan(kernels.loc[3, "mean_signed_direction"])
    # Both early tokens went to target 1: +1 for target-1 choices and -1 for
    # target-2 choices, averaging to zero over an even split.
    assert kernels.loc[1, "mean_signed_direction"] == pytest.approx(0.0)

    # A token that always predicts the choice gets a kernel of exactly one.
    perfect = _pooled(
        reverse_correlation(
            trial_features(
                decision_token_index=[3] * 6,
                choice_side=[1, 1, 1, 2, 2, 2],
                token_directions=["1" * 15] * 3 + ["2" * 15] * 3,
            ),
            n_jumps=3,
        )
    ).set_index("jump")
    assert perfect.loc[1, "mean_signed_direction"] == pytest.approx(1.0)


def test_reverse_correlation_statistics_bonferroni_summary_and_fast_slow_contrast():
    """Tests per-jump significance, all_jumps_vs_zero Bonferroni count/max-p,
    and paired Fast-minus-Slow contrast with SEM, CI, and equivalence bound."""
    rng = np.random.default_rng(7)
    rows = []
    for index in range(12):
        subject = f"H{index + 1:02d}"
        noise = rng.normal(0.0, 0.05, size=3)
        # Jump 1: strong positive weight, Fast > Slow by 0.30 +/- 0.03 across subjects.
        # Jump 2: strong positive weight, Fast ~= Slow (null contrast).
        # Jump 3: near-zero weight (fails Bonferroni).
        j1_delta = 0.30 + (0.03 if index % 2 == 0 else -0.03)
        for cond, fast_boost in (("all", 0.5 * j1_delta), ("fast", j1_delta), ("slow", 0.0)):
            weights = [0.80 + fast_boost + noise[0], 0.60 + noise[1], 0.01 + noise[2]]
            means = [
                0.35 + 0.5 * fast_boost + noise[0] * 0.3,
                0.25 + noise[1] * 0.3,
                noise[2] * 0.2,
            ]
            if cond == "fast":
                weights[1] += float(rng.normal(0.0, 0.01))
                means[1] += float(rng.normal(0.0, 0.01))
            for jump in (1, 2, 3):
                rows.append(
                    {
                        "subject": subject,
                        "condition": cond,
                        "jump": jump,
                        "logistic_weight": weights[jump - 1],
                        "mean_signed_direction": means[jump - 1],
                    }
                )
    stats_table = reverse_correlation_statistics(pd.DataFrame(rows))

    lw = stats_table.loc[stats_table["metric"] == "logistic_weight"]
    summary = lw.loc[(lw["test"] == "all_jumps_vs_zero") & (lw["condition"] == "all")].iloc[0]
    per_jump = lw.loc[(lw["test"] == "one_sample_vs_zero") & (lw["condition"] == "all")].set_index(
        "jump"
    )
    assert summary["n_jumps_tested"] == 3
    assert summary["p_threshold"] == pytest.approx(0.05 / 3)
    assert summary["n_jumps_significant"] == 2
    assert summary["p"] == pytest.approx(float(per_jump["p"].max()))

    paired = lw.loc[lw["test"] == "paired_t_test"].set_index("jump")
    assert paired.loc[1, "mean_difference"] == pytest.approx(0.30, abs=1e-9)
    assert paired.loc[1, "estimate"] == pytest.approx(0.30, abs=1e-9)
    assert paired.loc[1, "p"] < 0.001
    assert paired.loc[1, "ci_low"] < paired.loc[1, "estimate"] < paired.loc[1, "ci_high"]
    assert paired.loc[2, "p"] > 0.05
    assert paired.loc[2, "equivalence_bound"] >= abs(paired.loc[2, "mean_difference"])
    assert paired.loc[2, "equivalence_bound_coverage"] == pytest.approx(0.90)


# --- criterion-scale comparison -----------------------------------------------


def test_criterion_scale_recovers_scale_divergence_sign_flip_and_nonlinearity():
    """First-order SumLogLR flips sign on errors, excludes pre-first-token
    anticipations, separates linear vs. curved profiles via Hotelling T², and
    detects between-scale slope differences."""
    rng = np.random.default_rng(11)
    # Four 200-ms bin centres: 0.5, 0.7, 0.9, 1.1 s.
    times_ms = [500.0, 700.0, 900.0, 1100.0]
    times_s = np.array(times_ms) / 1000.0
    # Paired +/- noise across subjects keeps group means exact while giving
    # full-rank within-bin and between-subject variance.
    half_first = rng.normal(0.0, 0.04, size=(5, 2, len(times_s)))
    first_noise = np.concatenate([half_first, -half_first], axis=0)
    half_linear = rng.normal(0.0, 0.02, size=(5, 2, len(times_s)))
    linear_noise = np.concatenate([half_linear, -half_linear], axis=0)
    frames = []
    for index in range(10):
        subject = f"H{index + 1:02d}"
        subj_shift = rng.normal(0.0, 0.05)
        for cond_idx, (run, cond, slope_delta) in enumerate(((1, "Fast", -0.25), (2, "Slow", 0.0))):
            # First-order lead declines strongly with time AND bends upward
            # quadratically; exact_log_odds stays linear with slope +0.1/s.
            leads = []
            correct_flags = []
            log_odds = []
            for t_idx, t_s in enumerate(times_s):
                target_first = (
                    2.0
                    + (-1.5 + slope_delta) * t_s
                    + 2.5 * (t_s - 0.8) ** 2
                    + subj_shift
                    + float(first_noise[index, cond_idx, t_idx])
                )
                # Make the last trial an error with negated lead so chosen-target
                # lead * (-1) still equals target_first (tests error sign flip).
                if t_idx == 3:
                    leads.append(-target_first / FIRST_ORDER_TOKEN_LOG_LR)
                    correct_flags.append(False)
                else:
                    leads.append(target_first / FIRST_ORDER_TOKEN_LOG_LR)
                    correct_flags.append(True)
                log_odds.append(
                    1.0 + 0.1 * t_s + subj_shift + float(linear_noise[index, cond_idx, t_idx])
                )
            # Add an anticipation row (decision_token_index == 0) with extreme
            # values that would wreck the slope if not excluded.
            frames.append(
                trial_features(
                    subject=[subject] * 5,
                    condition=[cond] * 5,
                    run=[run] * 5,
                    run_trial_index=[1, 2, 3, 4, 5],
                    dt_ms=[*times_ms, 50.0],
                    decision_token_index=[3, 4, 5, 6, 0],
                    token_lead_at_decision=[*leads, 100.0],
                    isCorrect=[*correct_flags, True],
                    spd_log_odds=[*log_odds, 100.0],
                )
            )
    features = pd.concat(frames, ignore_index=True)

    fits = criterion_scale_comparison(features)
    profile = criterion_time_profile(features)
    stats_table = criterion_scale_comparison_statistics(fits, profile)

    # Pre-first-token row excluded: 4 trials per condition, 8 pooled.
    assert (fits.loc[fits["condition"] == "all", "n_trials"] == 8).all()
    assert sorted(profile["time_bin_center_s"].unique()) == pytest.approx([0.5, 0.7, 0.9, 1.1])

    slopes = stats_table.loc[stats_table["term"] == "slope"].set_index("scale")
    assert slopes.loc["first_order", "estimate"] < -1.0
    assert slopes.loc["first_order", "p"] < 0.001
    assert slopes.loc["exact_log_odds", "estimate"] == pytest.approx(0.1, abs=0.05)

    fs = stats_table.loc[stats_table["term"] == "fast_minus_slow"].set_index("scale")
    assert fs.loc["first_order", "estimate"] == pytest.approx(-0.25, abs=0.08)
    assert fs.loc["first_order", "coverage"] == pytest.approx(0.90)
    assert np.isfinite(fs.loc["first_order", "equivalence_bound"])

    nonlin = stats_table.loc[stats_table["term"] == "nonlinearity_omnibus"].set_index("scale")
    curv = stats_table.loc[stats_table["term"] == "curvature_per_s_squared"].set_index("scale")
    assert nonlin.loc["first_order", "p"] < 0.001
    assert curv.loc["first_order", "mean"] == pytest.approx(2.5, abs=1e-9)
    assert nonlin.loc["exact_log_odds", "p"] == pytest.approx(1.0)
    assert curv.loc["exact_log_odds", "mean"] == pytest.approx(0.0, abs=1e-12)

    diff = stats_table.loc[stats_table["term"] == "slope_difference"].iloc[0]
    assert diff["estimate"] < -1.0
    assert diff["p"] < 0.001


def test_criterion_scale_excludes_unaligned_trials():
    """Trials with design_time_alignment_valid=False are excluded from criterion
    slopes and time profiles even when primary_analysis_eligible and post-first-token."""
    features = trial_features(
        run_trial_index=[1, 2, 3, 4],
        dt_ms=[500.0, 700.0, 900.0, 1500.0],
        decision_token_index=[3, 4, 5, 7],
        token_lead_at_decision=[2.0, 2.0, 2.0, 100.0],
        isCorrect=[True, True, True, True],
        spd_log_odds=[1.0, 1.0, 1.0, 100.0],
        design_time_alignment_valid=[True, True, True, False],
    )

    fits = _pooled(criterion_scale_comparison(features)).set_index("scale")
    profile = criterion_time_profile(features)

    assert (fits["n_trials"] == 3).all()
    assert fits.loc["first_order", "slope"] == pytest.approx(0.0, abs=1e-12)
    assert fits.loc["exact_log_odds", "slope"] == pytest.approx(0.0, abs=1e-12)
    assert sorted(profile["time_bin_center_s"].unique()) == pytest.approx([0.5, 0.7, 0.9])
    assert (profile["n_trials"] == 1).all()


# --- continuous early evidence ------------------------------------------------


def test_continuous_evidence_statistics_tests_slopes_level_classes_and_sparse_filter():
    """Tests slope group tests, within-level class contrasts + GG omnibus ANOVA,
    within-class evidence contrasts, and SPARSE_CELL_MIN_TRIALS filtering."""
    rng = np.random.default_rng(19)
    frames = []
    for index in range(10):
        subject = f"H{index + 1:02d}"
        subj_dt = rng.normal(0.0, 25.0)
        rows = []
        trial_idx = 0
        # Level 0.6 holds 3 classes (6 trials each >= SPARSE_CELL_MIN_TRIALS):
        # easy (fast, accurate), unclassified (mid), ambiguous (slow, lower acc).
        # Level 0.8 holds easy (even faster, very accurate) + unclassified.
        # Level 0.2 holds 2 sparse misleading trials (< 5: kept in descriptive
        # level_* rows, excluded from contrasts).
        alt = index % 2
        specs = [
            (0.6, 1, "easy", 6, 850.0, 5 - alt),
            (0.6, 0, "unclassified", 6, 1050.0, 4),
            (0.6, 2, "ambiguous", 6, 1250.0, 3 + alt),
            (0.8, 1, "easy", 6, 700.0, 6 - alt),
            (0.8, 0, "unclassified", 6, 900.0, 5),
            (0.2, 3, "misleading", 2, 1150.0, 0),
        ]
        for run, cond, cond_shift in ((1, "Fast", 0.0), (2, "Slow", 150.0)):
            for level, code, cname, count, base_dt, n_corr in specs:
                for k in range(count):
                    trial_idx += 1
                    rows.append(
                        {
                            "subject": subject,
                            "condition": cond,
                            "run": run,
                            "run_trial_index": trial_idx,
                            "sp_design_early": level,
                            "trial_class": code,
                            "trial_class_name": cname,
                            "dt_ms": base_dt + cond_shift + subj_dt + float(rng.normal(0.0, 20.0)),
                            "isCorrect": k < n_corr,
                        }
                    )
        frame_dict = {key: [row[key] for row in rows] for key in rows[0]}
        frames.append(trial_features(**frame_dict))
    features = pd.concat(frames, ignore_index=True)

    effects = continuous_evidence_effects(features)
    profile = early_evidence_profile(features)
    stats_table = continuous_evidence_statistics(effects, profile)

    # Stronger early evidence speeds DT; higher signed evidence raises accuracy.
    dt_slope = stats_table.loc[
        (stats_table["term"] == "dt_slope_ms_per_unit")
        & (stats_table["predictor"] == "sp_design_early")
        & (stats_table["condition"] == "all")
    ].iloc[0]
    acc_slope = stats_table.loc[
        (stats_table["term"] == "accuracy_log_odds_per_unit")
        & (stats_table["predictor"] == "sp_design_early")
        & (stats_table["condition"] == "all")
    ].iloc[0]
    assert dt_slope["mean"] < 0 and dt_slope["p"] < 0.001
    assert acc_slope["mean"] > 0 and acc_slope["p"] < 0.001

    # Sparse 0.2 misleading cell appears in descriptive rows, never in contrasts.
    desc_02 = stats_table.loc[
        (stats_table["term"] == "level_mean_dt_ms") & (stats_table["sp_design_early"] == 0.2)
    ]
    assert "misleading" in set(desc_02["trial_class_name"])
    within = stats_table.loc[stats_table["term"] == "evidence_contrast_within_class"]
    assert "misleading" not in set(within["trial_class_name"])

    # At level 0.6, the 3-class omnibus carries GG columns and detects the DT gap.
    omnibus = stats_table.loc[
        (stats_table["term"] == "class_omnibus_at_level") & (stats_table["measure"] == "mean_dt_ms")
    ].iloc[0]
    assert omnibus["sp_design_early"] == pytest.approx(0.6)
    assert omnibus["p"] < 0.001 and omnibus["p_gg"] < 0.001
    assert 0.5 <= omnibus["gg_epsilon"] <= 1.0

    # Within easy, level 0.8 is faster than level 0.6 (high minus low < 0).
    easy_dt = within.loc[
        (within["trial_class_name"] == "easy") & (within["measure"] == "mean_dt_ms")
    ].iloc[0]
    assert easy_dt["mean_difference"] == pytest.approx(-150.0, abs=25.0)
    assert easy_dt["p"] < 0.001
    assert np.isfinite(easy_dt["equivalence_bound"])
