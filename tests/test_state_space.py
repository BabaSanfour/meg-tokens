"""Unit tests for the state-space analysis modules on synthetic data with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from meg_tokens.analysis.geometry import compute_band_geometry
from meg_tokens.analysis.pca import fit_pca, pca_replication
from meg_tokens.analysis.trials import build_condition_groups, join_trial_table
from meg_tokens.cli.main import build_parser
from meg_tokens.core import StateSpaceConfig
from meg_tokens.io import DerivativeLayout


def test_fit_pca_recovers_planted_component():
    n_subjects, n_groups, n_times, n_regions = 4, 4, 25, 12
    s1, s2 = 10.0, 3.0
    rng = np.random.default_rng(0)

    basis, _ = np.linalg.qr(rng.standard_normal((n_regions, 2)))
    u1, u2 = basis[:, 0], basis[:, 1]

    idx = np.arange(n_groups * n_times, dtype=np.float64)
    z1 = np.cos(2.0 * np.pi * idx / idx.size)
    z2 = np.sin(2.0 * np.pi * idx / idx.size)
    z1 /= np.linalg.norm(z1)
    z2 /= np.linalg.norm(z2)

    ga = (s1 * np.outer(z1, u1) + s2 * np.outer(z2, u2)).reshape(
        1, n_groups, n_times, n_regions
    )
    # Zero-sum per-subject offsets cancel in grandaverage.
    subj_offsets = rng.standard_normal((n_subjects, n_groups, n_times, n_regions))
    subj_offsets -= subj_offsets.mean(axis=0, keepdims=True)
    means = ga + 0.1 * subj_offsets

    _, summary = fit_pca(means)
    components = summary["components"]

    assert np.isclose(abs(float(components[0] @ u1)), 1.0, atol=1e-12)
    assert np.isclose(abs(float(components[1] @ u2)), 1.0, atol=1e-12)
    expected_evr = np.array([s1**2, s2**2]) / (s1**2 + s2**2)
    assert np.allclose(summary["explained_variance_ratio"][:2], expected_evr, atol=1e-12)
    expected_pr = (s1**2 + s2**2) ** 2 / (s1**4 + s2**4)
    assert np.isclose(float(summary["participation_ratio"]), expected_pr, atol=1e-10)


def test_compute_band_geometry_returns_known_distance_and_speed():
    subjects = ["H01", "H02", "H03"]
    group_names = ["fast-right", "fast-left", "slow-right", "slow-left"]
    times = np.round(np.arange(-1.25, 1.20 + 1e-9, 0.01), 6)
    n_times = times.size
    speed_v = 2.5
    sep_d = 4.0

    # Parallel linear ramps across all 4 coordinates with known speed and separation.
    direction = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    offsets = {
        "fast-right": np.zeros(4, dtype=np.float64),
        "slow-right": sep_d * np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64),
        "fast-left": sep_d * np.array([0.5, 0.5, -0.5, -0.5], dtype=np.float64),
        "slow-left": sep_d * np.array([0.5, -0.5, -0.5, 0.5], dtype=np.float64),
    }
    # Zero-mean symmetric perturbations across 8 trials per group give exact means.
    eps = 0.05
    jitter = np.vstack([eps * np.eye(4), -eps * np.eye(4)])  # (8, 4), mean == 0
    n_per_group = jitter.shape[0]

    scores = []
    trial_groups = []
    for _ in subjects:
        subj_trials = []
        subj_groups: dict[str, np.ndarray] = {}
        cursor = 0
        for name in group_names:
            base = (speed_v * times[:, None]) * direction[None, :] + offsets[name][None, :]
            grp_arr = base[None, :, :] + jitter[:, None, :]
            subj_trials.append(grp_arr)
            subj_groups[name] = np.arange(cursor, cursor + n_per_group, dtype=int)
            cursor += n_per_group
        scores.append(np.concatenate(subj_trials, axis=0))
        trial_groups.append(subj_groups)

    geom = compute_band_geometry(
        scores,
        trial_groups,
        subjects,
        group_names,
        times,
        smooth_sigma_ms=25.0,
        smooth_checks_ms=(),
        equalize_trials=False,
        top_k=4,
    )

    assert "top4" in geom["spaces"]
    sep = geom["pair_metrics"]["top4"]["fast-right_vs_slow-right"]["centroid_separation"]
    assert sep.shape == (len(subjects), n_times)
    assert np.allclose(sep, sep_d, atol=1e-10)

    spd = geom["condition_metrics"]["top4"]["speed_timecourse_sigma25ms"]
    interior = (geom["speed_times"] >= -0.8) & (geom["speed_times"] <= 0.8)
    assert spd.shape == (len(subjects), len(group_names), n_times - 1)
    assert np.allclose(spd[:, :, interior], speed_v, atol=1e-6)


def test_join_trial_table_keeps_every_trial_once():
    meg_trials = pd.DataFrame(
        {
            "trial_id": ["t1", "t2", "t3", "t4"],
            "condition": ["Fast", "Fast", "Slow", "Slow"],
            "trial_class_name": ["easy", "ambiguous", "misleading", "easy"],
            "dt_ms": [900.0, 1100.0, 1400.0, 1600.0],
            "run": ["Fast1", "Fast1", "Slow1", "Slow1"],
            "choice_side": [1, 2, 1, 2],
            "go_onset_s": [10.0, 20.0, 30.0, 40.0],
            "lock_onset_s": [10.9, 21.1, 31.4, 41.6],
        }
    )
    behavior_features = pd.DataFrame(
        {
            "trial_id": ["t1", "t2", "t3", "t4", "t_extra"],
            "condition": ["Fast", "Fast", "Slow", "Slow", "Slow"],
            "trial_class_name": ["easy", "ambiguous", "misleading", "easy", "easy"],
            "dt_ms": [900.0, 1100.0, 1400.0, 1600.0, 1500.0],
            "run": ["Fast1", "Fast1", "Slow1", "Slow1", "Slow1"],
            "choice_side": [1, 2, 1, 2, 1],
            "isCorrect": [True, False, False, False, True],
            "nCorrectChoice": [1, 1, 2, 1, 1],
            "token_lead_at_decision": [3.0, 2.0, 0.0, -2.0, 4.0],
            "primary_analysis_eligible": [True, True, True, True, True],
        }
    )
    ssm_pred = pd.DataFrame(
        {
            "trial_id": ["t1", "t2", "t3", "t4", "t_extra"],
            "model": ["urgency"] * 5,
            "dt_ms": [900.0, 1100.0, 1400.0, 1600.0, 1500.0],
            "criterion_at_decision": [1.0, 0.9, 0.8, 0.7, 0.75],
            "decision_variable_at_decision": [0.5, 0.4, 0.3, 0.2, 0.6],
            "predicted_accuracy": [0.9, 0.7, 0.6, 0.5, 0.85],
        }
    )

    joined, audit = join_trial_table(
        meg_trials, behavior_features, ssm_pred, models=("urgency",)
    )
    assert joined["trial_id"].tolist() == ["t1", "t2", "t3", "t4"]
    assert audit == {
        "n_trials": 4,
        "n_scorable": 4,
        "n_has_choice": 4,
        "n_errors": 3,
        "n_errors_lead_unchosen": 1,
        "n_errors_lead_tied": 1,
        "n_errors_lead_chosen": 1,
        "n_matched_ssm_urgency": 4,
    }

    dup_meg = pd.concat([meg_trials, meg_trials.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate trial_id"):
        join_trial_table(dup_meg, behavior_features, ssm_pred, models=("urgency",))

    missing_beh = behavior_features.loc[behavior_features["trial_id"] != "t3"]
    with pytest.raises(ValueError, match="failed to join"):
        join_trial_table(meg_trials, missing_beh, ssm_pred, models=("urgency",))


def test_build_condition_groups_gives_expected_groups():
    rows = [
        {
            "condition": speed,
            "trial_class_name": tclass,
            "choice_side": side_num,
            "chosen_side_label": side_label,
            "isCorrect": tclass != "misleading",
        }
        for speed in ("Fast", "Slow")
        for tclass in ("easy", "ambiguous", "misleading")
        for side_num, side_label in ((1, "right"), (2, "left"))
    ]
    trials = pd.DataFrame(rows)

    def as_lists(groups: dict[str, np.ndarray]) -> dict[str, list[int]]:
        return {k: v.tolist() for k, v in groups.items()}

    assert as_lists(build_condition_groups(trials, "4groups")) == {
        "fast-right": [0, 2, 4],
        "fast-left": [1, 3, 5],
        "slow-right": [6, 8, 10],
        "slow-left": [7, 9, 11],
    }
    assert as_lists(build_condition_groups(trials, "fast_only")) == {
        "fast-right": [0, 2, 4],
        "fast-left": [1, 3, 5],
    }
    assert as_lists(build_condition_groups(trials, "slow_only")) == {
        "slow-right": [6, 8, 10],
        "slow-left": [7, 9, 11],
    }
    assert as_lists(build_condition_groups(trials, "8groups")) == {
        "fast-right-correct": [0, 2],
        "fast-right-error": [4],
        "fast-left-correct": [1, 3],
        "fast-left-error": [5],
        "slow-right-correct": [6, 8],
        "slow-right-error": [10],
        "slow-left-correct": [7, 9],
        "slow-left-error": [11],
    }
    assert as_lists(build_condition_groups(trials, "12classes")) == {
        "fast-easy-right": [0],
        "fast-easy-left": [1],
        "fast-ambiguous-right": [2],
        "fast-ambiguous-left": [3],
        "fast-misleading-right": [4],
        "fast-misleading-left": [5],
        "slow-easy-right": [6],
        "slow-easy-left": [7],
        "slow-ambiguous-right": [8],
        "slow-ambiguous-left": [9],
        "slow-misleading-right": [10],
        "slow-misleading-left": [11],
    }


def test_pca_replication_recovers_stable_planted_components():
    n_subjects, n_groups, n_times, n_regions = 6, 4, 20, 10
    rng = np.random.default_rng(7)
    basis, _ = np.linalg.qr(rng.standard_normal((n_regions, 4)))
    idx = np.arange(n_groups * n_times, dtype=np.float64)
    z = np.stack(
        [np.cos(2.0 * np.pi * (k + 1) * idx / idx.size) for k in range(4)],
        axis=0,
    )
    scales = np.array([20.0, 12.0, 7.0, 4.0])
    ga = sum(s * np.outer(zk, basis[:, k]) for k, (s, zk) in enumerate(zip(scales, z))).reshape(
        1, n_groups, n_times, n_regions
    )
    means = ga + 0.02 * rng.standard_normal((n_subjects, n_groups, n_times, n_regions))
    _, summary = fit_pca(means)
    loo, sh = pca_replication(means, summary["components"], top_k=4, n_splits=5, seed=0)

    assert loo["abs_cosines"].shape == (n_subjects, 4)
    assert np.all(loo["passed"])
    assert np.all(loo["min_abs_cos"] > 0.999)
    assert sh["abs_cosines"].shape == (5, 4)
    assert np.all(sh["min_abs_cos"] > 0.995)


def test_state_space_config_rejects_invalid_options(tmp_path):
    bids_root = tmp_path / "bids"
    out_root = tmp_path / "out"
    with pytest.raises(ValueError, match="measure"):
        StateSpaceConfig(
            bids_root=bids_root,
            behavior_root=bids_root,
            output_root=out_root,
            measure="invalid",
        )
    with pytest.raises(ValueError, match="condition_set"):
        StateSpaceConfig(
            bids_root=bids_root,
            behavior_root=bids_root,
            output_root=out_root,
            condition_set="invalid",
        )


def test_band_power_subjects_discovers_sorted_ids(tmp_path):
    layout = DerivativeLayout(tmp_path)
    for subject, stream, lock in (
        ("H02", "dss", "enter"),
        ("H01", "dss", "enter"),
        ("H03", "ica", "enter"),
        ("H04", "dss", "go"),
        ("group", "dss", "enter"),
    ):
        path = layout.band_power_trials(subject=subject, stream=stream, lock=lock)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("trial_id\n", encoding="utf-8")

    assert layout.band_power_subjects(stream="dss", lock="enter") == ["H01", "H02"]


def test_state_space_cli_parses_all_three_steps():
    parser = build_parser()
    for step in ("trial-tables", "pca", "geometry"):
        args = parser.parse_args(["--config", "c.toml", "state-space", step, "--n-jobs", "4"])
        assert args.config == "c.toml"
        assert args.domain == "state-space"
        assert args.state_space_command == step
        assert args.n_jobs == 4
