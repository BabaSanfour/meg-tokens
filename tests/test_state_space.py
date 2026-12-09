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
from meg_tokens.meg.evoked import build_condition_groups, build_error_groups, build_quintile_groups
from meg_tokens.workflows.state_space import (
    _aggregate_split_means,
    _load_band_container,
    _project_single_trials_band,
    _subject_run_baselines,
)


def _geometry_container(subjects, group_trajectories, group_counts, times) -> DataContainer:
    blocks, subjs, groups, ids = [], [], [], []
    for s in subjects:
        for name, count in group_counts.items():
            traj = group_trajectories[name]
            blocks.append(np.broadcast_to(traj[None], (count, *traj.shape)).copy())
            subjs.extend([s] * count)
            groups.extend([name] * count)
            ids.extend(f"{s}_{name}_{i}" for i in range(count))
    X = np.concatenate(blocks, axis=0).astype(np.float64)
    return DataContainer(
        X=X,
        dims=("obs", "time", "component"),
        coords={
            "time": times,
            "component": np.array([f"pc{i + 1}" for i in range(X.shape[-1])], dtype=object),
            "subject": np.array(subjs, dtype=object),
            "group": np.array(groups, dtype=object),
        },
        ids=np.array(ids, dtype=object),
    )


def _trials_df(n: int, **cols) -> pd.DataFrame:
    base = {
        "trial_id": [f"t{i}" for i in range(n)],
        "condition": ["Fast"] * n,
        "trial_class_name": ["easy"] * n,
        "run": ["1"] * n,
        "choice_side": [1] * n,
        "chosen_side_label": ["right"] * n,
        "isCorrect": [True] * n,
        "primary_analysis_eligible": [True] * n,
    }
    base.update(cols)
    return pd.DataFrame(base)


def _ortho_waves(n_groups: int = 2, n_times: int = 6, k: int = 4) -> np.ndarray:
    idx = np.arange(n_groups * n_times, dtype=np.float64)
    z = np.stack([np.cos(2.0 * np.pi * (i + 1) * idx / idx.size) for i in range(k)])
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def test_fit_pca_recovers_planted_component():
    n_subjects, n_groups, n_times, n_regions = 4, 2, 12, 22
    s1, s2 = 10.0, 3.0
    rng = np.random.default_rng(0)
    u1, u2 = np.linalg.qr(rng.standard_normal((n_regions, 2)))[0].T
    idx = np.arange(n_groups * n_times, dtype=np.float64)
    z1, z2 = np.cos(2.0 * np.pi * idx / idx.size), np.sin(2.0 * np.pi * idx / idx.size)
    z1, z2 = z1 / np.linalg.norm(z1), z2 / np.linalg.norm(z2)
    ga = (s1 * np.outer(z1, u1) + s2 * np.outer(z2, u2)).reshape(1, n_groups, n_times, n_regions)
    offsets = rng.standard_normal((n_subjects, n_groups, n_times, n_regions))
    means = ga + 0.1 * (offsets - offsets.mean(axis=0, keepdims=True))

    _, summary = fit_pca(means)
    assert set(summary) == {
        "components", "mean", "explained_variance_ratio", "explained_variance", "participation_ratio",
    }
    comp = summary["components"]
    assert comp.shape == (20, n_regions)
    assert np.isclose(abs(float(comp[0] @ u1)), 1.0, atol=1e-12)
    assert np.isclose(abs(float(comp[1] @ u2)), 1.0, atol=1e-12)
    expected_evr = np.array([s1**2, s2**2]) / (s1**2 + s2**2)
    np.testing.assert_allclose(summary["explained_variance_ratio"][:2], expected_evr, atol=1e-12)
    np.testing.assert_allclose(summary["explained_variance_ratio"][2:], 0.0, atol=1e-12)
    expected_pr = (s1**2 + s2**2) ** 2 / (s1**4 + s2**4)
    assert np.isclose(float(summary["participation_ratio"]), expected_pr, atol=1e-10)
    assert fit_pca(means[..., :8])[1]["components"].shape == (8, 8)


def test_compute_band_geometry_returns_known_distance_and_speed():
    subjects = ["H01", "H02"]
    group_names = ["fast-right", "fast-left", "slow-right", "slow-left"]
    group_counts = {"fast-right": 8, "fast-left": 6, "slow-right": 4, "slow-left": 6}
    times = np.round(np.arange(-1.0, 0.40 + 1e-9, 0.01), 6)
    speed_v, sep_d = 2.5, 4.0
    direction = np.full(4, 0.5)
    offsets = {
        "fast-right": np.zeros(4),
        "slow-right": sep_d * np.array([0.5, -0.5, 0.5, -0.5]),
        "fast-left": sep_d * np.array([0.5, 0.5, -0.5, -0.5]),
        "slow-left": sep_d * np.array([0.5, -0.5, -0.5, 0.5]),
    }
    trajs = {g: (speed_v * times[:, None]) * direction + offsets[g] for g in group_names}
    geom = compute_band_geometry(
        _geometry_container(subjects, trajs, group_counts, times),
        subjects,
        group_names,
        smooth_sigma_ms=25.0,
        smooth_checks_ms=(),
        equalize_draws=5,
        equalize_seed=0,
    )

    pair = geom["pair_metrics"]["top4"]["fast-right_vs_slow-right"]
    np.testing.assert_array_equal(pair["n_a"], [8, 8])
    np.testing.assert_array_equal(pair["n_b"], [4, 4])
    np.testing.assert_array_equal(pair["n_matched"], [4, 4])
    np.testing.assert_allclose(pair["centroid_separation"], np.full((2, times.size), sep_d), atol=1e-12)
    np.testing.assert_allclose(pair["cv_separation_sq"], sep_d**2, atol=1e-12)
    np.testing.assert_allclose(pair["centroid_peak"], sep_d, atol=1e-12)
    np.testing.assert_allclose(pair["centroid_auc"], sep_d * (times[-1] - times[0]), atol=1e-10)
    interior = (geom["speed_times"] >= -0.7) & (geom["speed_times"] <= 0.1)
    for key, val in (
        ("equal_n_speed_a", speed_v),
        ("equal_n_speed_b", speed_v),
        ("cv_speed_sq_a", speed_v**2),
        ("cv_speed_sq_b", speed_v**2),
    ):
        np.testing.assert_allclose(pair[key][:, interior], val, atol=1e-10)
    spd = geom["condition_metrics"]["top4"]["speed_timecourse_sigma25ms"]
    np.testing.assert_allclose(spd[:, :, interior], np.full((2, 4, int(interior.sum())), speed_v), atol=1e-10)


def test_compute_band_geometry_cuts_turn_window_before_smoothing():
    subjects, group_names = ["H01"], ["fast-right", "slow-right"]
    counts = {"fast-right": 4, "slow-right": 4}
    times = np.round(np.arange(-1.0, 0.35 + 1e-9, 0.01), 6)
    tau_true = -0.30
    hinge = np.column_stack([np.minimum(times - tau_true, 0.0), np.maximum(times - tau_true, 0.0)])
    spiked = hinge.copy()
    spiked[np.isclose(times, 0.15)] += 1e4  # 20 ms outside turn_window_s, inside turn_wide_window_s
    kwargs = dict(
        smooth_sigma_ms=25.0,
        smooth_checks_ms=(50.0,),
        equalize_draws=2,
        equalize_seed=0,
        turn_window_s=(-1.0, 0.13),
        turn_margin_s=0.10,
        turn_step_ms=10.0,
        turn_wide_window_s=(-1.0, 0.30),
    )
    clean_c = _geometry_container(subjects, {"fast-right": hinge, "slow-right": hinge + 1.0}, counts, times)
    spiked_c = _geometry_container(subjects, {"fast-right": spiked, "slow-right": spiked + 1.0}, counts, times)
    clean_cm = compute_band_geometry(clean_c, subjects, group_names, **kwargs)["condition_metrics"]["top2"]
    spiked_cm = compute_band_geometry(spiked_c, subjects, group_names, **kwargs)["condition_metrics"]["top2"]

    for tag in ("sigma25ms", "sigma50ms"):
        for metric in ("turn_time_hinge", "turn_angle_hinge", "turn_r2_hinge"):
            np.testing.assert_array_equal(spiked_cm[f"{metric}_{tag}"], clean_cm[f"{metric}_{tag}"])
        np.testing.assert_allclose(spiked_cm[f"turn_time_hinge_{tag}"], tau_true, atol=1e-12)
    assert not np.allclose(spiked_cm["turn_time_hinge_wide"], clean_cm["turn_time_hinge_wide"])


def test_join_trial_table_keeps_every_trial_once():
    meg = pd.DataFrame({
        "trial_id": ["t1", "t2", "t3", "t4"],
        "condition": ["Fast", "Fast", "Slow", "Slow"],
        "trial_class_name": ["easy", "ambiguous", "misleading", "easy"],
        "dt_ms": [900.0, 1100.0, 1400.0, 1600.0],
        "run": ["Fast1", "Fast1", "Slow1", "Slow1"],
        "choice_side": [1, 2, 1, 2],
        "go_onset_s": [10.0, 20.0, 30.0, 40.0],
        "lock_onset_s": [10.9, 21.1, 31.4, 41.6],
    })
    beh = pd.DataFrame({
        "trial_id": ["t1", "t2", "t3", "t4", "t_extra"],
        "condition": ["Fast", "Fast", "Slow", "Slow", "Slow"],
        "trial_class_name": ["easy", "ambiguous", "misleading", "easy", "easy"],
        "dt_ms": [900.0, 1100.0, 1400.0, 1600.0, 1500.0],
        "run": ["Fast1", "Fast1", "Slow1", "Slow1", "Slow1"],
        "choice_side": [1, 2, 1, 2, 1],
        "isCorrect": [True, False, False, False, True],
        "nCorrectChoice": [1, 1, 2, 1, 1],
        "token_lead_at_decision": [3.0, 2.0, 0.0, -2.0, 4.0],
        "primary_analysis_eligible": [True] * 5,
    })
    ssm = pd.DataFrame({
        "trial_id": ["t1", "t2", "t3", "t4", "t_extra"] * 2,
        "model": ["urgency"] * 5 + ["urgency_logodds"] * 5,
        "dt_ms": [900.0, 1100.0, 1400.0, 1600.0, 1500.0] * 2,
        "criterion_at_decision": [1.0, 0.9, 0.8, 0.7, 0.75, 1.1, 1.0, 0.9, 0.8, 0.85],
        "decision_variable_at_decision": [0.5, 0.4, 0.3, 0.2, 0.6, 0.55, 0.45, 0.35, 0.25, 0.65],
        "predicted_accuracy": [0.9, 0.7, 0.6, 0.5, 0.85, 0.91, 0.71, 0.61, 0.51, 0.86],
    })

    joined, audit = join_trial_table(meg, beh, ssm)
    assert joined["trial_id"].tolist() == ["t1", "t2", "t3", "t4"]
    np.testing.assert_allclose(joined["token_lead_at_decision_correct"], [3.0, 2.0, 0.0, -2.0])
    np.testing.assert_allclose(joined["token_lead_at_decision_chosen"], [3.0, -2.0, 0.0, 2.0])
    assert joined["evidence_side_at_decision"].tolist() == ["right", "right", "tie", "left"]
    np.testing.assert_allclose(joined["urgency_filtered_evidence_at_decision"], [0.5, 0.4, 0.3, 0.2])
    np.testing.assert_allclose(joined["urgency_logodds_filtered_evidence_at_decision"], [0.55, 0.45, 0.35, 0.25])
    for stale in (
        "token_lead_at_commitment_correct", "token_lead_at_commitment_chosen", "evidence_side_at_commitment",
        "urgency_decision_variable_at_decision", "urgency_logodds_decision_variable_at_decision",
    ):
        assert stale not in joined.columns
    assert joined["chosen_side_label"].tolist() == ["right", "left", "right", "left"]
    assert joined["correct_side_label"].tolist() == ["right", "right", "left", "right"]
    assert joined["error_lead_favoured_unchosen"].tolist() == [False, True, False, False]
    assert audit == {
        "n_trials": 4, "n_scorable": 4, "n_has_choice": 4, "n_errors": 3,
        "n_errors_lead_unchosen": 1, "n_errors_lead_tied": 1, "n_errors_lead_chosen": 1,
        "n_matched_ssm_urgency": 4, "n_matched_ssm_urgency_logodds": 4,
    }

    with pytest.raises(ValueError):
        join_trial_table(pd.concat([meg, meg.iloc[[0]]], ignore_index=True), beh, ssm)
    with pytest.raises(ValueError, match="failed to join"):
        join_trial_table(meg, beh.loc[beh["trial_id"] != "t3"], ssm)
    with pytest.raises(ValueError, match="missing"):
        join_trial_table(meg, beh, ssm.loc[ssm["trial_id"] != "t2"])


def test_build_condition_groups_gives_expected_groups():
    trials = pd.DataFrame([
        {
            "condition": sp, "trial_class_name": tc, "choice_side": sn, "chosen_side_label": sl,
            "isCorrect": tc != "misleading", "primary_analysis_eligible": True,
        }
        for sp in ("Fast", "Slow")
        for tc in ("easy", "ambiguous", "misleading")
        for sn, sl in ((1, "right"), (2, "left"))
    ])

    def as_lists(groups: dict[str, np.ndarray]) -> dict[str, list[int]]:
        return {k: v.tolist() for k, v in groups.items()}

    assert as_lists(build_condition_groups(trials, "4groups")) == {
        "fast-right": [0, 2, 4], "fast-left": [1, 3, 5], "slow-right": [6, 8, 10], "slow-left": [7, 9, 11],
    }
    assert as_lists(build_condition_groups(trials, "fast_only")) == {"fast-right": [0, 2, 4], "fast-left": [1, 3, 5]}
    assert as_lists(build_condition_groups(trials, "slow_only")) == {"slow-right": [6, 8, 10], "slow-left": [7, 9, 11]}
    assert as_lists(build_condition_groups(trials, "8groups")) == {
        "fast-right-correct": [0, 2], "fast-right-error": [4], "fast-left-correct": [1, 3], "fast-left-error": [5],
        "slow-right-correct": [6, 8], "slow-right-error": [10], "slow-left-correct": [7, 9], "slow-left-error": [11],
    }
    assert as_lists(build_condition_groups(trials, "12classes")) == {
        "fast-easy-right": [0], "fast-easy-left": [1], "fast-ambiguous-right": [2], "fast-ambiguous-left": [3],
        "fast-misleading-right": [4], "fast-misleading-left": [5], "slow-easy-right": [6], "slow-easy-left": [7],
        "slow-ambiguous-right": [8], "slow-ambiguous-left": [9], "slow-misleading-right": [10], "slow-misleading-left": [11],
    }


def test_group_builders_exclude_ineligible_trials():
    sides = [1, 2, 1, 2, 1] * 2 + [1, 2, 2]
    trials = _trials_df(
        13,
        condition=["Fast"] * 5 + ["Slow"] * 5 + ["Fast", "Slow", "Fast"],
        choice_side=sides,
        chosen_side_label=["right" if s == 1 else "left" for s in sides],
        isCorrect=[i not in {1, 7, 10, 11, 12} for i in range(13)],
        evidence_side_at_decision=["right"] * 5 + ["left"] * 5 + ["right", "left", "left"],
        dt_ms=[100.0 * (i + 1) for i in range(5)] + [1000.0 + 100.0 * (i + 1) for i in range(5)] + [10.0, 5000.0, 20.0],
        primary_analysis_eligible=[True] * 10 + [False, False, pd.NA],
    )
    for cset in ("4groups", "8groups", "12classes"):
        assert {int(i) for arr in build_condition_groups(trials, cset).values() for i in arr} == set(range(10))

    err = build_error_groups(trials)
    assert err["by_evidence_side"]["fast-err-ev_right"].tolist() == [1]
    assert err["by_evidence_side"]["fast-err-ev_left"].tolist() == []
    assert err["by_evidence_side"]["slow-err-ev_left"].tolist() == [7]
    assert err["by_chosen_side"]["fast-err-ch_left"].tolist() == [1]
    assert err["by_chosen_side"]["slow-err-ch_right"].tolist() == [7]
    assert err["by_chosen_side"]["slow-err-ch_left"].tolist() == []

    q_groups, q_dt = build_quintile_groups(trials)
    assert {int(i) for arr in q_groups.values() for i in arr} == set(range(10))
    assert (q_groups["fast-q1"].tolist(), q_groups["fast-q5"].tolist()) == ([0], [4])
    assert (q_groups["slow-q1"].tolist(), q_groups["slow-q5"].tolist()) == ([5], [9])
    assert [q_dt[k] for k in ("fast-q1", "fast-q5", "slow-q1", "slow-q5")] == pytest.approx([100.0, 500.0, 1100.0, 1500.0])


def test_load_band_container_rejects_mismatched_trial_count(tmp_path):
    with h5py.File(tmp_path / "bp.h5", "w") as h:
        h.create_dataset("power", data=np.ones((3, 1, 2, 2), dtype=np.float32))
        with pytest.raises(ValueError):
            _load_band_container(
                h["power"], 0, np.array([True, True]), _trials_df(2),
                sources=np.array(["R0", "R1"]), times=np.array([0.0, 0.1]),
            )
    with pytest.raises(ValueError):
        DataContainer(
            np.zeros((3, 2, 1)), dims=("obs", "time", "component"),
            coords={"time": np.array([0.0, 0.1])}, ids=np.array(["t0", "t1"], dtype=object),
        )


def test_step2_group_means_db_run_and_log10_handle_nans(tmp_path):
    # 4 trials, 1 band, 3 sources (2 cortical + 1 excluded volume), 2 times.
    power = np.empty((4, 1, 3, 2), dtype=np.float32)
    power[0, 0, :2, :] = 100.0     # A, base=10  -> log10=2, dB=10
    power[1, 0, :2, :] = 10000.0   # A, base=100 -> log10=4, dB=20
    power[2, 0, :2, :] = 10.0      # B, base=1   -> log10=1, dB=10
    power[3, 0, 0, :], power[3, 0, 1, :] = 1000.0, 100.0  # B, base=1 -> log10=(3, 2), dB=(30, 20)
    power[:, 0, 2, :] = np.nan
    power[1, 0, 0, 0] = np.nan     # NaN in trial 1, R0, t0
    power[1, 0, 1, 1] = 0.0        # zero -> log10=-inf -> NaN in trial 1, R1, t1

    trials = _trials_df(4, condition=["Fast", "Fast", "Slow", "Slow"], run=["1", "2", "1", "1"])
    mask, sources, times = np.array([True, True, False]), np.array(["R0", "R1"]), np.array([0.0, 0.1])
    splits = {
        "fit": {"A": np.array([0, 1]), "B": np.array([2, 3]), "C": np.array([], dtype=int)},
        "sparse": {"only": np.array([2])},
        "empty": {"none": np.array([], dtype=int)},
    }
    base = np.repeat(np.array([10.0, 100.0, 1.0, 1.0])[:, None], 2, axis=1)

    with h5py.File(tmp_path / "means.h5", "w") as h:
        h.create_dataset("power", data=power)
        dc_db, center_db = _load_band_container(
            h["power"], 0, mask, trials, sources=sources, times=times, measure="db_run", baseline_ref=base, splits=splits,
        )
        assert center_db is None
        means_db, counts_db = _aggregate_split_means(dc_db, "fit", ["A", "B", "C"])
        np.testing.assert_array_equal(counts_db, [2, 2, 0])
        np.testing.assert_allclose(means_db[0], [[10.0, 15.0], [15.0, 10.0]], atol=1e-12)
        np.testing.assert_allclose(means_db[1], [[20.0, 15.0], [20.0, 15.0]], atol=1e-12)
        assert np.isnan(means_db[2]).all()

        sparse_m, sparse_n = _aggregate_split_means(dc_db, "sparse", ["only"])
        np.testing.assert_array_equal(sparse_n, [1])
        np.testing.assert_allclose(sparse_m[0], np.full((2, 2), 10.0), atol=1e-12)
        empty_m, empty_n = _aggregate_split_means(dc_db, "empty", ["none"])
        np.testing.assert_array_equal(empty_n, [0])
        assert empty_m.shape == (1, 2, 2) and np.isnan(empty_m).all()

        dc_log, center_log = _load_band_container(
            h["power"], 0, mask, trials, sources=sources, times=times, measure="log10", splits=splits,
        )
        expected_center = np.array([16.0 / 7.0, 2.0])
        np.testing.assert_allclose(center_log, expected_center, atol=1e-12)
        means_log, counts_log = _aggregate_split_means(dc_log, "fit", ["A", "B", "C"])
        np.testing.assert_array_equal(counts_log, [2, 2, 0])
        np.testing.assert_allclose(means_log[0], np.array([[2.0, 3.0], [3.0, 2.0]]) - expected_center, atol=1e-12)
        np.testing.assert_allclose(means_log[1], np.array([[2.0, 1.5], [2.0, 1.5]]) - expected_center, atol=1e-12)
        assert np.isnan(means_log[2]).all()

        dc_ref, center_ref = _load_band_container(
            h["power"], 0, mask, trials, sources=sources, times=times, measure="log10", baseline_ref=center_log, splits=splits,
        )
        assert center_ref is None
        np.testing.assert_allclose(dc_ref.X, dc_log.X, atol=1e-12, equal_nan=True)


def test_subject_run_baselines_computes_exact_linear_and_log10_baselines(tmp_path):
    go_times = np.array([-0.6, -0.5, -0.35, -0.2, 0.0])  # (-0.5, -0.2) selects indices [1, 2, 3]
    go_power = np.full((3, 1, 3, 5), 1e9, dtype=np.float64)
    go_power[0, 0, 0, 1:4] = [10.0, 100.0, 1000.0]
    go_power[1, 0, 0, 1:4] = [np.nan, 100.0, 0.0]  # linear: 1210/5=242; log10: 8/4=2
    go_power[:2, 0, 1, 1:4] = 100.0
    go_power[2, 0, :2, 1:4] = 10.0
    go_power[:, 0, 2, :] = np.nan
    go_trials = _trials_df(3, condition=["Fast", "Fast", "Slow"], run=["1", "1", "2"])

    with h5py.File(tmp_path / "go.h5", "w") as h:
        h.create_dataset("power", data=go_power)
        baselines, records = _subject_run_baselines(
            h["power"], go_trials, band_idx=[0], cortex_mask=np.array([True, True, False]),
            cortex_sources=np.array(["R0", "R1"]), go_times=go_times, subject="H01",
        )
    assert sorted(baselines) == [("fast", "1"), ("slow", "2")]
    np.testing.assert_allclose(baselines[("fast", "1")], [[242.0, 100.0]], atol=1e-12)
    np.testing.assert_allclose(baselines[("slow", "2")], [[10.0, 10.0]], atol=1e-12)
    by_run = {(r["condition"], r["run"]): r for r in records}
    assert by_run[("fast", "1")]["subject"] == "H01" and by_run[("fast", "1")]["n_go_trials"] == 2
    assert by_run[("slow", "2")]["n_go_trials"] == 1
    np.testing.assert_allclose(by_run[("fast", "1")]["mean_log10_power"], [[2.0, 2.0]], atol=1e-12)
    np.testing.assert_allclose(by_run[("slow", "2")]["mean_log10_power"], [[1.0, 1.0]], atol=1e-12)


def test_project_single_trials_band_preserves_nans_and_float32(tmp_path):
    n_trials = 18  # > STATE_SPACE_TRIAL_BLOCK (16) -> 2 chunks
    keep = np.array([True, False, True, True])
    comp = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]], dtype=np.float32)
    mean = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    power = np.empty((n_trials, 4, 2), dtype=np.float32)
    power[:, [0, 2, 3], 0], power[:, [0, 2, 3], 1] = [3.0, 7.0, 13.0], [5.0, 2.0, 3.0]
    power[17, [0, 2, 3], 0] = [4.0, 7.0, 3.0]
    power[:, 1, :] = np.nan  # dropped region must not contaminate
    power[2, 0, 0] = power[17, 2, 1] = np.nan

    with h5py.File(tmp_path / "proj.h5", "w") as h:
        src_ds = h.create_dataset("cache", data=np.stack([power, power], axis=0))
        out_ds = h.create_dataset("scores", shape=(2, n_trials, 2, 2), dtype="float32")
        _project_single_trials_band(power, out_ds, b_pos=0, keep_regions=keep, components=comp, mean=mean, n_trials=n_trials)
        _project_single_trials_band(src_ds, out_ds, b_pos=1, keep_regions=keep, components=comp, mean=mean, n_trials=n_trials)
        assert out_ds.dtype == np.float32
        for b_pos in (0, 1):
            got = out_ds[b_pos]
            assert got.dtype == np.float32 and np.isnan(got[2, 0]).all() and np.isnan(got[17, 1]).all()
            np.testing.assert_allclose(got[[0, 16]], [[[2.0, 11.0], [4.0, 0.0]]] * 2, atol=1e-6)
            np.testing.assert_allclose(got[2, 1], [4.0, 0.0], atol=1e-6)
            np.testing.assert_allclose(got[17, 0], [3.0, 3.0], atol=1e-6)


def test_pca_replication_recovers_stable_planted_components():
    z = _ortho_waves()
    ga = sum(s * np.outer(zk, u) for s, zk, u in zip((20.0, 12.0, 7.0, 4.0), z, np.eye(5)[:4])).reshape(1, 2, 6, 5)
    means = np.array([0.8, 0.9, 1.1, 1.2])[:, None, None, None] * ga
    _, summary = fit_pca(means)
    loo, sh = pca_replication(means, summary["components"], top_k=4, n_splits=5, seed=0)

    assert np.all(loo["passed"])
    np.testing.assert_allclose(loo["abs_cosines"], np.ones((4, 4)), atol=1e-12)
    np.testing.assert_allclose(loo["min_abs_cos"], 1.0, atol=1e-12)
    np.testing.assert_array_equal(loo["rank_shifts"], 0)
    np.testing.assert_allclose(sh["abs_cosines"], np.ones((5, 4)), atol=1e-12)
    np.testing.assert_allclose(sh["min_abs_cos"], 1.0, atol=1e-12)
    np.testing.assert_array_equal(sh["rank_shifts"], 0)


def test_pca_replication_aligns_split_half_to_full_fit_under_rank_swap():
    z = _ortho_waves()
    u0, u1, u2, u3, v1 = np.eye(5)
    # Full GA singular values [10, 9, 5, 2]; half {0,1} has norm sqrt(90) > 6 on PC1 -> swaps PC0/PC1.
    sub_a = (
        6.0 * np.outer(z[0], u0) + np.outer(z[1], 9.0 * u1 + 3.0 * v1)
        + 5.0 * np.outer(z[2], u2) + 2.0 * np.outer(z[3], u3)
    ).reshape(2, 6, 5)
    sub_b = (
        14.0 * np.outer(z[0], u0) + np.outer(z[1], 9.0 * u1 - 3.0 * v1)
        + 5.0 * np.outer(z[2], u2) + 2.0 * np.outer(z[3], u3)
    ).reshape(2, 6, 5)
    means = np.stack([sub_a, sub_a, sub_b, sub_b])
    _, summary = fit_pca(means)
    loo, sh = pca_replication(means, summary["components"], top_k=4, n_splits=30, seed=0)

    np.testing.assert_allclose(loo["abs_cosines"], np.tile([1.0, 9.0 / np.sqrt(82.0), 1.0, 1.0], (4, 1)), atol=1e-12)
    swapped = sh["rank_shifts"][:, 0, 0] == 1
    assert np.any(swapped) and np.any(sh["rank_shifts"][:, 1, 0] == -1)
    np.testing.assert_allclose(sh["abs_cosines"][:, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(sh["min_abs_cos"], [1.0, 0.8, 1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(sh["abs_cosines"][swapped, 1], 0.8, atol=1e-12)


def test_state_space_config_defaults_and_validation(tmp_path):
    bids = tmp_path / "BIDS"
    out = bids / "derivatives" / "state_space"
    cfg = StateSpaceConfig(bids_root=bids, behavior_root=bids, output_root=out)
    assert cfg.output_root == out and cfg.n_components == 20
    with pytest.raises(ValueError, match="measure"):
        StateSpaceConfig(bids_root=bids, behavior_root=bids, output_root=out, measure="invalid")
    with pytest.raises(ValueError, match="condition_set"):
        StateSpaceConfig(bids_root=bids, behavior_root=bids, output_root=out, condition_set="invalid")


def test_state_space_cli_parses_all_three_steps():
    parser = build_parser()
    for step in ("trial-tables", "pca", "geometry"):
        args = parser.parse_args(["--config", "c.toml", "state-space", step, "--n-jobs", "4"])
        assert (args.config, args.domain, args.state_space_command, args.n_jobs) == ("c.toml", "state-space", step, 4)
