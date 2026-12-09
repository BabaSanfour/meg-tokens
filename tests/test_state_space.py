"""Unit tests for the state-space analysis modules on synthetic data with known answers."""

from __future__ import annotations

from coco_pipe.io import DataContainer
import h5py
import numpy as np
import pandas as pd
import pytest

from meg_tokens.analysis.geometry import compute_band_geometry
from meg_tokens.analysis.pca import fit_pca, pca_replication
from meg_tokens.analysis.trials import join_trial_table
from meg_tokens.cli.main import build_parser
from meg_tokens.core import StateSpaceConfig
from meg_tokens.meg.evoked import (
    build_condition_groups,
    build_error_groups,
    build_quintile_groups,
)
from meg_tokens.workflows.state_space import (
    _aggregate_split_means,
    _load_band_container,
    _project_single_trials_band,
    _subject_run_baselines,
)


def test_fit_pca_recovers_planted_component():
    n_subjects, n_groups, n_times, n_regions = 4, 4, 25, 24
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

    assert set(summary) == {
        "components",
        "mean",
        "explained_variance_ratio",
        "explained_variance",
        "participation_ratio",
    }
    assert "reconstruction_error" not in summary
    assert components.shape == (20, n_regions)
    assert np.isclose(abs(float(components[0] @ u1)), 1.0, atol=1e-12)
    assert np.isclose(abs(float(components[1] @ u2)), 1.0, atol=1e-12)
    expected_evr = np.array([s1**2, s2**2]) / (s1**2 + s2**2)
    assert np.allclose(summary["explained_variance_ratio"][:2], expected_evr, atol=1e-12)
    assert np.allclose(summary["explained_variance_ratio"][2:], 0.0, atol=1e-12)
    expected_pr = (s1**2 + s2**2) ** 2 / (s1**4 + s2**4)
    assert np.isclose(float(summary["participation_ratio"]), expected_pr, atol=1e-10)

    # Default n_components=20 caps at min(20, n_features) on smaller feature spaces.
    _, small_summary = fit_pca(means[..., :8])
    assert small_summary["components"].shape == (8, 8)


def _geometry_container(
    subjects: list[str],
    group_trajectories: dict[str, np.ndarray],
    group_counts: dict[str, int],
    times: np.ndarray,
) -> DataContainer:
    """Build one band-level ``(obs, time, component)`` DataContainer across all subjects."""
    blocks = []
    subj_labels = []
    group_labels = []
    trial_ids = []
    for subj in subjects:
        for name, count in group_counts.items():
            traj = group_trajectories[name]
            blocks.append(np.broadcast_to(traj[None, :, :], (count, *traj.shape)).copy())
            subj_labels.extend([subj] * count)
            group_labels.extend([name] * count)
            trial_ids.extend(f"{subj}_{name}_{i}" for i in range(count))
    X = np.concatenate(blocks, axis=0).astype(np.float64)
    n_comp = X.shape[-1]
    return DataContainer(
        X=X,
        dims=("obs", "time", "component"),
        coords={
            "time": times,
            "component": np.array([f"pc{i + 1}" for i in range(n_comp)], dtype=object),
            "subject": np.array(subj_labels, dtype=object),
            "group": np.array(group_labels, dtype=object),
        },
        ids=np.array(trial_ids, dtype=object),
    )


def test_compute_band_geometry_returns_known_distance_and_speed():
    subjects = ["H01", "H02", "H03"]
    group_names = ["fast-right", "fast-left", "slow-right", "slow-left"]
    group_counts = {"fast-right": 12, "fast-left": 10, "slow-right": 6, "slow-left": 8}
    times = np.round(np.arange(-1.25, 1.20 + 1e-9, 0.01), 6)
    n_times = times.size
    speed_v = 2.5
    sep_d = 4.0

    # Parallel linear ramps across 4 coordinates with known speed and pairwise separation.
    # Identical trials within each unequal-count group make equal-N subsampling and
    # split-half CV exact closed-form numbers regardless of RNG draw.
    direction = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    offsets = {
        "fast-right": np.zeros(4, dtype=np.float64),
        "slow-right": sep_d * np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64),
        "fast-left": sep_d * np.array([0.5, 0.5, -0.5, -0.5], dtype=np.float64),
        "slow-left": sep_d * np.array([0.5, -0.5, -0.5, 0.5], dtype=np.float64),
    }
    trajs = {
        name: (speed_v * times[:, None]) * direction[None, :] + offsets[name][None, :]
        for name in group_names
    }
    container = _geometry_container(subjects, trajs, group_counts, times)

    geom = compute_band_geometry(
        container,
        subjects,
        group_names,
        smooth_sigma_ms=25.0,
        smooth_checks_ms=(),
        equalize_draws=5,
        equalize_seed=0,
    )

    assert "top4" in geom["spaces"]
    pair = geom["pair_metrics"]["top4"]["fast-right_vs_slow-right"]
    np.testing.assert_array_equal(pair["n_a"], [12, 12, 12])
    np.testing.assert_array_equal(pair["n_b"], [6, 6, 6])
    np.testing.assert_array_equal(pair["n_matched"], [6, 6, 6])
    assert pair["centroid_separation"].shape == (len(subjects), n_times)
    np.testing.assert_allclose(pair["centroid_separation"], sep_d, atol=1e-12)
    np.testing.assert_allclose(pair["cv_separation_sq"], sep_d**2, atol=1e-12)
    np.testing.assert_allclose(pair["centroid_peak"], sep_d, atol=1e-12)
    np.testing.assert_allclose(pair["centroid_auc"], sep_d * (times[-1] - times[0]), atol=1e-10)

    interior = (geom["speed_times"] >= -0.8) & (geom["speed_times"] <= 0.8)
    np.testing.assert_allclose(pair["equal_n_speed_a"][:, interior], speed_v, atol=1e-10)
    np.testing.assert_allclose(pair["equal_n_speed_b"][:, interior], speed_v, atol=1e-10)
    np.testing.assert_allclose(pair["cv_speed_sq_a"][:, interior], speed_v**2, atol=1e-10)
    np.testing.assert_allclose(pair["cv_speed_sq_b"][:, interior], speed_v**2, atol=1e-10)

    spd = geom["condition_metrics"]["top4"]["speed_timecourse_sigma25ms"]
    assert spd.shape == (len(subjects), len(group_names), n_times - 1)
    np.testing.assert_allclose(spd[:, :, interior], speed_v, atol=1e-10)


def test_compute_band_geometry_cuts_turn_window_before_smoothing():
    subjects = ["H01", "H02"]
    group_names = ["fast-right", "slow-right"]
    group_counts = {"fast-right": 4, "slow-right": 4}
    times = np.round(np.arange(-1.25, 1.20 + 1e-9, 0.01), 6)

    # Exact 90-degree hinge at tau = -0.30 s inside turn_window_s = (-1.0, 0.13).
    tau_true = -0.30
    hinge = np.column_stack([np.minimum(times - tau_true, 0.0), np.maximum(times - tau_true, 0.0)])
    spiked = hinge.copy()
    spiked[np.isclose(times, 0.15)] += 1e4  # 20 ms after +0.13 s (< 1 sigma for 25 and 50 ms)

    clean_container = _geometry_container(
        subjects, {"fast-right": hinge, "slow-right": hinge + 1.0}, group_counts, times
    )
    spiked_container = _geometry_container(
        subjects, {"fast-right": spiked, "slow-right": spiked + 1.0}, group_counts, times
    )
    kwargs = dict(
        smooth_sigma_ms=25.0,
        smooth_checks_ms=(50.0,),
        equalize_draws=3,
        equalize_seed=0,
        turn_window_s=(-1.0, 0.13),
        turn_margin_s=0.10,
        turn_step_ms=10.0,
        turn_wide_window_s=(-1.0, 0.30),
    )
    clean_cm = compute_band_geometry(clean_container, subjects, group_names, **kwargs)["condition_metrics"]["top2"]
    spiked_cm = compute_band_geometry(spiked_container, subjects, group_names, **kwargs)["condition_metrics"]["top2"]

    for tag in ("sigma25ms", "sigma50ms"):
        np.testing.assert_array_equal(spiked_cm[f"turn_time_hinge_{tag}"], clean_cm[f"turn_time_hinge_{tag}"])
        np.testing.assert_array_equal(spiked_cm[f"turn_angle_hinge_{tag}"], clean_cm[f"turn_angle_hinge_{tag}"])
        np.testing.assert_array_equal(spiked_cm[f"turn_r2_hinge_{tag}"], clean_cm[f"turn_r2_hinge_{tag}"])
        np.testing.assert_allclose(spiked_cm[f"turn_time_hinge_{tag}"], tau_true, atol=1e-12)

    # Confirm the spike at +0.15 s IS inside the wide window (-1.0, 0.30) and shifts it.
    assert not np.allclose(spiked_cm["turn_time_hinge_wide"], clean_cm["turn_time_hinge_wide"])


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
            "trial_id": ["t1", "t2", "t3", "t4", "t_extra"] * 2,
            "model": ["urgency"] * 5 + ["urgency_logodds"] * 5,
            "dt_ms": [900.0, 1100.0, 1400.0, 1600.0, 1500.0] * 2,
            "criterion_at_decision": [1.0, 0.9, 0.8, 0.7, 0.75, 1.1, 1.0, 0.9, 0.8, 0.85],
            "decision_variable_at_decision": [0.5, 0.4, 0.3, 0.2, 0.6, 0.55, 0.45, 0.35, 0.25, 0.65],
            "predicted_accuracy": [0.9, 0.7, 0.6, 0.5, 0.85, 0.91, 0.71, 0.61, 0.51, 0.86],
        }
    )

    joined, audit = join_trial_table(meg_trials, behavior_features, ssm_pred)
    assert joined["trial_id"].tolist() == ["t1", "t2", "t3", "t4"]
    # Decision 6: commitment columns renamed to *_at_decision.
    np.testing.assert_allclose(joined["token_lead_at_decision_correct"], [3.0, 2.0, 0.0, -2.0])
    np.testing.assert_allclose(joined["token_lead_at_decision_chosen"], [3.0, -2.0, 0.0, 2.0])
    assert joined["evidence_side_at_decision"].tolist() == ["right", "right", "tie", "left"]
    for stale in (
        "token_lead_at_commitment_correct",
        "token_lead_at_commitment_chosen",
        "evidence_side_at_commitment",
    ):
        assert stale not in joined.columns
    # Decision 7: behaviour's decision_variable_at_decision renamed to {model}_filtered_evidence_at_decision.
    np.testing.assert_allclose(joined["urgency_filtered_evidence_at_decision"], [0.5, 0.4, 0.3, 0.2])
    np.testing.assert_allclose(joined["urgency_logodds_filtered_evidence_at_decision"], [0.55, 0.45, 0.35, 0.25])
    for model in ("urgency", "urgency_logodds"):
        assert f"{model}_decision_variable_at_decision" not in joined.columns
    assert joined["chosen_side_label"].tolist() == ["right", "left", "right", "left"]
    assert joined["correct_side_label"].tolist() == ["right", "right", "left", "right"]
    assert joined["error_lead_favoured_unchosen"].tolist() == [False, True, False, False]
    assert audit == {
        "n_trials": 4,
        "n_scorable": 4,
        "n_has_choice": 4,
        "n_errors": 3,
        "n_errors_lead_unchosen": 1,
        "n_errors_lead_tied": 1,
        "n_errors_lead_chosen": 1,
        "n_matched_ssm_urgency": 4,
        "n_matched_ssm_urgency_logodds": 4,
    }

    dup_meg = pd.concat([meg_trials, meg_trials.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        join_trial_table(dup_meg, behavior_features, ssm_pred)

    missing_beh = behavior_features.loc[behavior_features["trial_id"] != "t3"]
    with pytest.raises(ValueError, match="failed to join"):
        join_trial_table(meg_trials, missing_beh, ssm_pred)

    missing_ssm = ssm_pred.loc[ssm_pred["trial_id"] != "t2"]
    with pytest.raises(ValueError, match="missing"):
        join_trial_table(meg_trials, behavior_features, missing_ssm)


def test_build_condition_groups_gives_expected_groups():
    rows = [
        {
            "condition": speed,
            "trial_class_name": tclass,
            "choice_side": side_num,
            "chosen_side_label": side_label,
            "isCorrect": tclass != "misleading",
            "primary_analysis_eligible": True,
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


def test_group_builders_exclude_ineligible_trials():
    """Condition, error, and quintile builders all exclude primary_analysis_eligible == False."""
    rows = []
    # 10 eligible Fast trials (indices 0..9) + 10 eligible Slow trials (indices 10..19)
    for idx in range(10):
        rows.append({
            "condition": "Fast",
            "trial_class_name": "easy",
            "choice_side": 1 if idx % 2 == 0 else 2,
            "chosen_side_label": "right" if idx % 2 == 0 else "left",
            "isCorrect": idx != 1,  # index 1 is an eligible Fast error (chosen=left, ev=right)
            "evidence_side_at_decision": "right",
            "dt_ms": 100.0 * (idx + 1),
            "primary_analysis_eligible": True,
        })
    for idx in range(10):
        rows.append({
            "condition": "Slow",
            "trial_class_name": "easy",
            "choice_side": 1 if idx % 2 == 0 else 2,
            "chosen_side_label": "right" if idx % 2 == 0 else "left",
            "isCorrect": idx != 2,  # index 12 is an eligible Slow error (chosen=right, ev=left)
            "evidence_side_at_decision": "left",
            "dt_ms": 1000.0 + 100.0 * (idx + 1),
            "primary_analysis_eligible": True,
        })
    # Ineligible rows at indices 20, 21, 22 that otherwise match Fast/Slow/error/quintile filters.
    rows.extend([
        {
            "condition": "Fast", "trial_class_name": "easy", "choice_side": 1,
            "chosen_side_label": "right", "isCorrect": False,
            "evidence_side_at_decision": "right", "dt_ms": 10.0,
            "primary_analysis_eligible": False,
        },
        {
            "condition": "Slow", "trial_class_name": "easy", "choice_side": 2,
            "chosen_side_label": "left", "isCorrect": False,
            "evidence_side_at_decision": "left", "dt_ms": 5000.0,
            "primary_analysis_eligible": False,
        },
        {
            "condition": "Fast", "trial_class_name": "easy", "choice_side": 2,
            "chosen_side_label": "left", "isCorrect": False,
            "evidence_side_at_decision": "left", "dt_ms": 20.0,
            "primary_analysis_eligible": pd.NA,
        },
    ])
    trials = pd.DataFrame(rows)
    ineligible = {20, 21, 22}

    for condition_set in ("4groups", "8groups", "12classes"):
        groups = build_condition_groups(trials, condition_set)
        all_rows = {int(i) for arr in groups.values() for i in arr}
        assert all_rows.isdisjoint(ineligible)
        assert all_rows == set(range(20))

    err = build_error_groups(trials)
    assert err["by_evidence_side"]["fast-err-ev_right"].tolist() == [1]
    assert err["by_evidence_side"]["fast-err-ev_left"].tolist() == []
    assert err["by_evidence_side"]["slow-err-ev_left"].tolist() == [12]
    assert err["by_chosen_side"]["fast-err-ch_left"].tolist() == [1]
    assert err["by_chosen_side"]["slow-err-ch_right"].tolist() == [12]
    assert err["by_chosen_side"]["slow-err-ch_left"].tolist() == []

    q_groups, q_dt = build_quintile_groups(trials)
    assert q_groups["fast-q1"].tolist() == [0, 1]
    assert q_groups["fast-q5"].tolist() == [8, 9]
    assert q_groups["slow-q1"].tolist() == [10, 11]
    assert q_groups["slow-q5"].tolist() == [18, 19]
    assert q_dt["fast-q1"] == pytest.approx(150.0)
    assert q_dt["fast-q5"] == pytest.approx(950.0)
    assert q_dt["slow-q1"] == pytest.approx(1150.0)
    assert q_dt["slow-q5"] == pytest.approx(1950.0)
    assert {int(i) for arr in q_groups.values() for i in arr}.isdisjoint(ineligible)


def test_load_band_container_rejects_mismatched_trial_count(tmp_path):
    """Decision 4: constructing Step 2 or Step 3 DataContainer with mismatched trial count raises ValueError."""
    h5_path = tmp_path / "band_power.h5"
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("power", data=np.ones((4, 1, 3, 5), dtype=np.float32))
        trials = pd.DataFrame({
            "trial_id": ["t0", "t1", "t2"],  # 3 rows != 4 trials in power dataset
            "condition": ["Fast", "Fast", "Slow"],
            "run": ["1", "1", "1"],
        })
        with pytest.raises(ValueError):
            _load_band_container(
                handle["power"],
                0,
                np.array([True, True, True]),
                trials,
                sources=np.array(["R0", "R1", "R2"]),
                times=np.arange(5, dtype=np.float64),
            )

    with pytest.raises(ValueError):
        DataContainer(
            np.zeros((4, 5, 2), dtype=np.float64),
            dims=("obs", "time", "component"),
            coords={"time": np.arange(5, dtype=np.float64)},
            ids=np.array(["t0", "t1", "t2"], dtype=object),
        )


def test_step2_group_means_db_run_and_log10_handle_nans(tmp_path):
    """Exact Step 2 DataContainer normalization and group averaging for db_run and log10, including NaN and 0."""
    # 6 trials, 1 band, 4 sources (3 cortical + 1 deep volume excluded by cortex_mask), 3 time points.
    power = np.empty((6, 1, 4, 3), dtype=np.float32)
    power[0, 0, :3, :] = 100.0   # group A, run Fast1 (base=10)  -> log10=2, dB=10
    power[1, 0, :3, :] = 1000.0  # group A, run Fast1 (base=10)  -> log10=3, dB=20
    power[2, 0, :3, :] = 1000.0  # group A, run Fast2 (base=100) -> log10=3, dB=10
    power[3, 0, :3, :] = 10.0    # group B, run Slow1 (base=1)   -> log10=1, dB=10
    power[4, 0, :3, :] = 100.0   # group B, run Slow1 (base=1)   -> log10=2, dB=20
    power[5, 0, :3, :] = 1000.0  # group B, run Slow1 (base=1)   -> log10=3, dB=30
    power[:, 0, 3, :] = np.nan   # non-cortical source ignored by cortex_mask
    power[1, 0, 0, 1] = np.nan   # missing sample in trial 1, region 0, time 1
    power[1, 0, 1, 2] = 0.0      # zero power -> log10 = -inf -> converted to NaN

    trials = pd.DataFrame({
        "trial_id": [f"t{i}" for i in range(6)],
        "condition": ["Fast", "Fast", "Fast", "Slow", "Slow", "Slow"],
        "run": ["1", "1", "2", "1", "1", "1"],
        "primary_analysis_eligible": [True] * 6,
    })
    cortex_mask = np.array([True, True, True, False])
    sources = np.array(["R0", "R1", "R2"])
    times = np.array([-0.1, 0.0, 0.1])
    splits = {
        "fit": {
            "A": np.array([0, 1, 2], dtype=int),
            "B": np.array([3, 4, 5], dtype=int),
            "C": np.array([], dtype=int),
        },
        "sparse": {"only": np.array([3], dtype=int)},
        "empty": {"none": np.array([], dtype=int)},
    }
    base_per_trial = np.repeat(np.array([10.0, 10.0, 100.0, 1.0, 1.0, 1.0])[:, None], 3, axis=1)

    h5_path = tmp_path / "step2_means.h5"
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("power", data=power)

        # db_run normalization and group means
        dc_db, center_db = _load_band_container(
            handle["power"], 0, cortex_mask, trials,
            sources=sources, times=times, measure="db_run",
            baseline_ref=base_per_trial, splits=splits,
        )
        assert center_db is None
        means_db, counts_db = _aggregate_split_means(dc_db, "fit", ["A", "B", "C"])
        np.testing.assert_array_equal(counts_db, [3, 3, 0])
        expected_a_db = np.full((3, 3), 40.0 / 3.0)  # (times, regions)
        expected_a_db[1, 0] = 10.0  # trial 1 NaN excluded -> mean([10, 10])
        expected_a_db[2, 1] = 10.0  # trial 1 log10(0) excluded -> mean([10, 10])
        np.testing.assert_allclose(means_db[0], expected_a_db, atol=1e-12)
        np.testing.assert_allclose(means_db[1], 20.0, atol=1e-12)
        assert np.isnan(means_db[2]).all()

        # Sparse split (<50% rows -> select path) and empty split (0 rows -> all NaN).
        sparse_m, sparse_n = _aggregate_split_means(dc_db, "sparse", ["only"])
        np.testing.assert_array_equal(sparse_n, [1])
        np.testing.assert_allclose(sparse_m[0], 10.0, atol=1e-12)
        empty_m, empty_n = _aggregate_split_means(dc_db, "empty", ["none"])
        np.testing.assert_array_equal(empty_n, [0])
        assert empty_m.shape == (1, 3, 3) and np.isnan(empty_m).all()

        # log10 single-pass centering and group means
        dc_log, center_log = _load_band_container(
            handle["power"], 0, cortex_mask, trials,
            sources=sources, times=times, measure="log10",
            baseline_ref=None, splits=splits,
        )
        expected_center = np.array([39.0 / 17.0, 39.0 / 17.0, 42.0 / 18.0])
        np.testing.assert_allclose(center_log, expected_center, atol=1e-12)
        means_log, counts_log = _aggregate_split_means(dc_log, "fit", ["A", "B", "C"])
        np.testing.assert_array_equal(counts_log, [3, 3, 0])
        expected_a_raw = np.full((3, 3), 8.0 / 3.0)
        expected_a_raw[1, 0] = 2.5  # mean([2, 3])
        expected_a_raw[2, 1] = 2.5  # mean([2, 3])
        np.testing.assert_allclose(means_log[0], expected_a_raw - expected_center[None, :], atol=1e-12)
        np.testing.assert_allclose(means_log[1], np.full((3, 3), 2.0) - expected_center[None, :], atol=1e-12)
        assert np.isnan(means_log[2]).all()

        # log10 with precomputed baseline_ref matches single-pass centered values
        dc_log_ref, center_ref = _load_band_container(
            handle["power"], 0, cortex_mask, trials,
            sources=sources, times=times, measure="log10",
            baseline_ref=center_log, splits=splits,
        )
        assert center_ref is None
        np.testing.assert_allclose(dc_log_ref.X, dc_log.X, atol=1e-12, equal_nan=True)


def test_subject_run_baselines_computes_exact_linear_and_log10_baselines(tmp_path):
    """Run baselines average strictly over DB_RUN_BASELINE_S (-0.5 to -0.2 s), handling NaN and zero power."""
    go_times = np.array([-0.6, -0.5, -0.35, -0.2, 0.0, 0.2])  # window selects indices [1, 2, 3]
    # 3 trials, 1 band, 3 sources (2 cortical + 1 volume), 6 times
    go_power = np.full((3, 1, 3, 6), 1e9, dtype=np.float64)  # huge decoy outside (-0.5, -0.2)
    go_power[0, 0, 0, 1:4] = [10.0, 100.0, 1000.0]
    go_power[1, 0, 0, 1:4] = [np.nan, 100.0, 0.0]   # linear: 5 finite sum 1210 -> 242; log10: 4 finite sum 8 -> 2
    go_power[0, 0, 1, 1:4] = [100.0, 100.0, 100.0]
    go_power[1, 0, 1, 1:4] = [100.0, 100.0, 100.0]
    go_power[2, 0, :2, 1:4] = 10.0
    go_power[:, 0, 2, :] = np.nan

    go_trials = pd.DataFrame({
        "trial_id": ["g0", "g1", "g2"],
        "condition": ["Fast", "Fast", "Slow"],
        "run": ["1", "1", "2"],
    })
    h5_path = tmp_path / "go_power.h5"
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("power", data=go_power)
        baselines, records = _subject_run_baselines(
            handle["power"],
            go_trials,
            band_idx=[0],
            cortex_mask=np.array([True, True, False]),
            cortex_sources=np.array(["R0", "R1"]),
            go_times=go_times,
            subject="H01",
        )

    assert sorted(baselines) == [("fast", "1"), ("slow", "2")]
    np.testing.assert_allclose(baselines[("fast", "1")], [[242.0, 100.0]], atol=1e-12)
    np.testing.assert_allclose(baselines[("slow", "2")], [[10.0, 10.0]], atol=1e-12)

    by_run = {(r["condition"], r["run"]): r for r in records}
    assert by_run[("fast", "1")]["subject"] == "H01"
    assert by_run[("fast", "1")]["n_go_trials"] == 2
    np.testing.assert_allclose(by_run[("fast", "1")]["b_run_linear"], [[242.0, 100.0]], atol=1e-12)
    np.testing.assert_allclose(by_run[("fast", "1")]["mean_log10_power"], [[2.0, 2.0]], atol=1e-12)
    assert by_run[("slow", "2")]["n_go_trials"] == 1
    np.testing.assert_allclose(by_run[("slow", "2")]["b_run_linear"], [[10.0, 10.0]], atol=1e-12)
    np.testing.assert_allclose(by_run[("slow", "2")]["mean_log10_power"], [[1.0, 1.0]], atol=1e-12)


def test_project_single_trials_band_preserves_nans_and_float32(tmp_path):
    """Chunked single-trial projection via project_basis preserves float32 dtype and NaN rows across blocks."""
    n_trials, n_cortex, n_times = 20, 4, 5  # 20 > STATE_SPACE_TRIAL_BLOCK (16) -> 2 chunks
    keep_regions = np.array([True, False, True, True])
    components = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]], dtype=np.float32)
    mean = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    rng = np.random.default_rng(42)
    power_band = rng.normal(loc=2.0, scale=0.5, size=(n_trials, n_cortex, n_times)).astype(np.float32)
    power_band[:, 1, :] = np.nan  # dropped region must not contaminate kept-region projection
    power_band[2, 0, 3] = np.nan  # NaN in chunk 1
    power_band[18, 2, 1] = np.nan  # NaN in chunk 2

    kept_ntc = np.swapaxes(power_band[:, keep_regions, :], 1, 2)  # (20, 5, 3)
    expected = ((kept_ntc - mean) @ components.T).astype(np.float32)

    h5_path = tmp_path / "proj.h5"
    with h5py.File(h5_path, "w") as handle:
        src_ds = handle.create_dataset("cache_power", data=np.stack([power_band, power_band], axis=0))
        out_ds = handle.create_dataset("scores", shape=(2, n_trials, n_times, 2), dtype="float32")

        # Band 0 from in-memory ndarray; Band 1 from HDF5 Dataset (fit-lock cache path).
        _project_single_trials_band(
            power_band, out_ds, b_pos=0, keep_regions=keep_regions,
            components=components, mean=mean, n_trials=n_trials,
        )
        _project_single_trials_band(
            src_ds, out_ds, b_pos=1, keep_regions=keep_regions,
            components=components, mean=mean, n_trials=n_trials,
        )
        assert out_ds.dtype == np.float32
        for b_pos in (0, 1):
            got = out_ds[b_pos]
            assert got.dtype == np.float32
            assert np.isnan(got[2, 3]).all()
            assert np.isnan(got[18, 1]).all()
            valid = np.ones((n_trials, n_times), dtype=bool)
            valid[2, 3] = False
            valid[18, 1] = False
            assert np.isfinite(got[valid]).all()
            np.testing.assert_allclose(got[valid], expected[valid], atol=1e-5, rtol=1e-5)


def test_pca_replication_recovers_stable_planted_components():
    n_subjects, n_groups, n_times, n_regions = 6, 4, 20, 24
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
    # Distinct positive per-subject multipliers keep exact rank-4 subspace across all LOO/split-half means.
    subject_scales = np.array([0.8, 0.9, 1.0, 1.1, 1.2, 1.3])[:, None, None, None]
    means = subject_scales * ga
    _, summary = fit_pca(means)
    loo, sh = pca_replication(means, summary["components"], top_k=4, n_splits=5, seed=0)

    assert loo["abs_cosines"].shape == (n_subjects, 4)
    assert np.all(loo["passed"])
    np.testing.assert_allclose(loo["abs_cosines"], 1.0, atol=1e-12)
    np.testing.assert_allclose(loo["min_abs_cos"], 1.0, atol=1e-12)
    np.testing.assert_array_equal(loo["rank_shifts"], 0)
    assert sh["abs_cosines"].shape == (5, 4)
    np.testing.assert_allclose(sh["abs_cosines"], 1.0, atol=1e-12)
    np.testing.assert_allclose(sh["min_abs_cos"], 1.0, atol=1e-12)
    np.testing.assert_array_equal(sh["rank_shifts"], 0)


def test_pca_replication_aligns_split_half_to_full_fit_under_rank_swap():
    """Split-half row i aligns to full-fit PC i even when half 1 swaps PC 0 and PC 1."""
    n_subjects, n_groups, n_times, n_regions = 4, 4, 20, 24
    rng = np.random.default_rng(11)
    basis, _ = np.linalg.qr(rng.standard_normal((n_regions, 5)))
    u0, u1, u2, u3, v1 = (basis[:, k] for k in range(5))
    idx = np.arange(n_groups * n_times, dtype=np.float64)
    z = np.stack(
        [np.cos(2.0 * np.pi * (k + 1) * idx / idx.size) for k in range(4)],
        axis=0,
    )
    z /= np.linalg.norm(z, axis=1, keepdims=True)

    # Full-fit grand average has singular values [10, 9, 5, 2] along [u0, u1, u2, u3].
    # Half {0, 1} has norm sqrt(90) > 6 along (9 u1 + 3 v1) -> swaps PC 0 and PC 1 in half 1.
    # Half {2, 3} has norm 14 > sqrt(90) along u0 vs (9 u1 - 3 v1).
    # True cosine between halves: PC 0 = |u0 . u0| = 1.0; PC 1 = |(3 u1 + v1).(3 u1 - v1)|/10 = 0.8.
    sub_a = (
        6.0 * np.outer(z[0], u0)
        + np.outer(z[1], 9.0 * u1 + 3.0 * v1)
        + 5.0 * np.outer(z[2], u2)
        + 2.0 * np.outer(z[3], u3)
    ).reshape(n_groups, n_times, n_regions)
    sub_b = (
        14.0 * np.outer(z[0], u0)
        + np.outer(z[1], 9.0 * u1 - 3.0 * v1)
        + 5.0 * np.outer(z[2], u2)
        + 2.0 * np.outer(z[3], u3)
    ).reshape(n_groups, n_times, n_regions)
    means = np.stack([sub_a, sub_a, sub_b, sub_b], axis=0)

    _, summary = fit_pca(means)
    loo, sh = pca_replication(means, summary["components"], top_k=4, n_splits=30, seed=0)

    # LOO: dropping any one subject leaves PC 0 exact (1.0) and PC 1 tilted by 9/sqrt(82).
    expected_loo = np.tile([1.0, 9.0 / np.sqrt(82.0), 1.0, 1.0], (n_subjects, 1))
    np.testing.assert_allclose(loo["abs_cosines"], expected_loo, atol=1e-12)

    # Split-half: PC 0 is identically 1.0 in EVERY split (even splits where half 1 swapped PC 0/1);
    # PC 1 drops to exactly 0.8 on {0, 1} vs {2, 3} splits and is 1.0 on balanced splits.
    assert np.any(sh["rank_shifts"][:, 0, 0] == 1)
    assert np.any(sh["rank_shifts"][:, 1, 0] == -1)
    np.testing.assert_allclose(sh["abs_cosines"][:, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(sh["min_abs_cos"], [1.0, 0.8, 1.0, 1.0], atol=1e-12)
    swapped = sh["rank_shifts"][:, 0, 0] == 1
    np.testing.assert_allclose(sh["abs_cosines"][swapped, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(sh["abs_cosines"][swapped, 1], 0.8, atol=1e-12)


def test_state_space_config_accepts_output_root_inside_bids_root(tmp_path):
    bids_root = tmp_path / "BIDS"
    out_root = bids_root / "derivatives" / "state_space"
    cfg = StateSpaceConfig(
        bids_root=bids_root,
        behavior_root=bids_root,
        output_root=out_root,
    )
    assert cfg.output_root == out_root
    assert cfg.n_components == 20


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


def test_state_space_cli_parses_all_three_steps():
    parser = build_parser()
    for step in ("trial-tables", "pca", "geometry"):
        args = parser.parse_args(["--config", "c.toml", "state-space", step, "--n-jobs", "4"])
        assert args.config == "c.toml"
        assert args.domain == "state-space"
        assert args.state_space_command == step
        assert args.n_jobs == 4
