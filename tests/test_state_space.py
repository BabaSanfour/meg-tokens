"""Unit tests for the state-space analysis modules on synthetic data with known answers."""

from __future__ import annotations

from coco_pipe.io import DataContainer
import h5py
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

from meg_tokens.analysis.geometry import compute_band_geometry
from meg_tokens.analysis.pca import fit_pca, pca_replication
from meg_tokens.analysis.trials import join_trial_table
from meg_tokens.core import StateSpaceConfig, constants as C
from meg_tokens.io import DerivativeLayout, StateSpaceLayout
from meg_tokens.meg.evoked import build_quintile_groups
from meg_tokens.meg.sources import VOLUME_LABELS
from meg_tokens.workflows.state_space import (
    _load_band_container,
    fit_state_space_basis,
    project_state_space_locks,
)


def _config(tmp_path, **overrides) -> StateSpaceConfig:
    bids = tmp_path / "BIDS"
    return StateSpaceConfig(
        bids_root=bids, behavior_root=bids,
        output_root=bids / "derivatives" / "state_space", **overrides,
    )


def _geometry_inputs(subjects, group_names, trajs, counts, times):
    rows = [(s, g, i, trajs[g]) for s in subjects for g in group_names for i in range(counts[g])]
    x = np.stack([r[3] for r in rows]).astype(np.float64)
    container = DataContainer(
        X=x, dims=("obs", "time", "component"),
        coords={
            "time": times,
            "component": np.array([f"pc{i + 1}" for i in range(x.shape[-1])], dtype=object),
            "subject": np.array([r[0] for r in rows], dtype=object),
            "group": np.array([r[1] for r in rows], dtype=object),
        },
        ids=np.array([f"{r[0]}_{r[1]}_{r[2]}" for r in rows], dtype=object),
    )
    per_group = np.stack([trajs[g] for g in group_names])
    cond_means = np.broadcast_to(per_group[None], (len(subjects), *per_group.shape))
    return cond_means.astype(np.float64, copy=True), container


def _trials_df(n: int, **cols) -> pd.DataFrame:
    base = {
        "trial_id": [f"t{i}" for i in range(n)],
        "condition": ["Fast"] * n,
        "trial_class_name": ["easy"] * n,
        "run": ["1"] * n,
        "choice_side": [1] * n,
        "chosen_side_label": ["right"] * n,
        "evidence_side_at_decision": ["right"] * n,
        "isCorrect": [True] * n,
        "primary_analysis_eligible": [True] * n,
    }
    base.update(cols)
    return pd.DataFrame(base)


def test_fit_pca_recovers_planted_component():
    rng = np.random.default_rng(0)
    u1, u2 = np.linalg.qr(rng.standard_normal((22, 2)))[0].T
    idx = np.arange(24, dtype=np.float64)
    z1 = np.cos(2.0 * np.pi * idx / idx.size)
    z2 = np.sin(2.0 * np.pi * idx / idx.size)
    ga = 10.0 * np.outer(z1 / np.linalg.norm(z1), u1) + 3.0 * np.outer(z2 / np.linalg.norm(z2), u2)
    offsets = rng.standard_normal((4, 2, 12, 22))
    means = ga.reshape(1, 2, 12, 22) + 0.1 * (offsets - offsets.mean(axis=0, keepdims=True))

    summary = fit_pca(means, n_components=C.PCA_N_COMPONENTS)
    assert set(summary) == {
        "components", "mean", "explained_variance_ratio",
        "explained_variance", "participation_ratio",
    }
    comp = summary["components"]
    assert comp.shape == (C.PCA_N_COMPONENTS, 22)
    assert np.isclose(abs(float(comp[0] @ u1)), 1.0, atol=1e-12)
    assert np.isclose(abs(float(comp[1] @ u2)), 1.0, atol=1e-12)
    assert_allclose(summary["explained_variance_ratio"][:2], [100 / 109, 9 / 109], atol=1e-12)
    assert_allclose(summary["explained_variance_ratio"][2:], 0.0, atol=1e-12)
    assert np.isclose(float(summary["participation_ratio"]), 109**2 / (100**2 + 9**2), atol=1e-10)
    assert fit_pca(means[..., :8], n_components=C.PCA_N_COMPONENTS)["components"].shape == (8, 8)


def test_compute_band_geometry_returns_known_distance_and_speed(tmp_path):
    subjects = ["H01", "H02"]
    group_names = ["fast-right", "fast-left", "slow-right", "slow-left"]
    counts = {"fast-right": 8, "fast-left": 6, "slow-right": 4, "slow-left": 6}
    times = np.round(np.arange(-1.0, 0.40 + C.WINDOW_TOL_S, 0.01), 6)
    speed_v = 2.5
    sep_d = 4.0
    direction = np.full(C.TOP_K_COMPONENTS, 0.5)
    offsets = {
        "fast-right": np.zeros(C.TOP_K_COMPONENTS),
        "slow-right": sep_d * np.array([0.5, -0.5, 0.5, -0.5]),
        "fast-left": sep_d * np.array([0.5, 0.5, -0.5, -0.5]),
        "slow-left": sep_d * np.array([0.5, -0.5, -0.5, 0.5]),
    }
    trajs = {g: (speed_v * times[:, None]) * direction + offsets[g] for g in group_names}
    cond_means, container = _geometry_inputs(subjects, group_names, trajs, counts, times)
    cfg = _config(tmp_path, smooth_sigmas_ms=(25.0,), equalize_draws=5, equalize_seed=0)
    geom = compute_band_geometry(cond_means, container, subjects, group_names, config=cfg)

    assert set(geom["pair_metrics"]["top4"]) == {name for name, _, _ in C.GEOMETRY_PAIR_SPECS}
    pair = geom["pair_metrics"]["top4"]["fast-right_vs_slow-right"]
    for k, v in (("n_a", 8), ("n_b", 4), ("n_matched", 4)):
        assert_array_equal(pair[k], [v, v])
    assert_allclose(pair["centroid_separation"], np.full((2, times.size), sep_d), atol=1e-12)
    assert_allclose(pair["cv_separation_sq"], sep_d**2, atol=1e-12)
    assert_allclose(pair["centroid_peak"], sep_d, atol=1e-12)
    assert_allclose(pair["centroid_auc"], sep_d * (times[-1] - times[0]), atol=1e-10)
    interior = (geom["speed_times"] >= -0.7) & (geom["speed_times"] <= 0.1)
    for key, val in (
        ("equal_n_speed_a", speed_v), ("equal_n_speed_b", speed_v),
        ("cv_speed_sq_a", speed_v**2), ("cv_speed_sq_b", speed_v**2),
    ):
        assert_allclose(pair[key][:, interior], val, atol=1e-10)
    cm = geom["condition_metrics"]["top4"]
    spd = cm["speed_timecourse_sigma25ms"]
    assert_allclose(spd[:, :, interior], np.full((2, 4, int(interior.sum())), speed_v), atol=1e-10)
    assert_allclose(cm["mean_curvature"], 0.0, atol=1e-6)
    assert_allclose(cm["mean_turning_angle"], 0.0, atol=1e-6)
    assert_allclose(cm["tortuosity"], 1.0, atol=1e-12)


def test_compute_band_geometry_cuts_turn_window_before_smoothing(tmp_path):
    subjects = ["H01"]
    group_names = list(C.FIT_GROUP_QUERIES)
    counts = {g: 4 for g in group_names}
    times = np.round(np.arange(-1.0, 0.35 + C.WINDOW_TOL_S, 0.01), 6)
    tau_true = -0.30
    hinge = np.column_stack([np.minimum(times - tau_true, 0.0), np.maximum(times - tau_true, 0.0)])
    spiked = hinge.copy()
    spiked[np.isclose(times, 0.15)] += 1e4  # outside TURN_WINDOW_S, inside TURN_WIDE_WINDOW_S
    cfg = _config(tmp_path, smooth_sigmas_ms=(25.0, 50.0), equalize_draws=2, equalize_seed=0)

    def run(traj):
        trajs = {g: traj + i for i, g in enumerate(group_names)}
        m, c = _geometry_inputs(subjects, group_names, trajs, counts, times)
        geom = compute_band_geometry(m, c, subjects, group_names, config=cfg)
        return geom["condition_metrics"]["top2"]

    clean_cm = run(hinge)
    spiked_cm = run(spiked)
    for tag in ("sigma25ms", "sigma50ms"):
        for metric in ("turn_time_hinge", "turn_angle_hinge", "turn_r2_hinge"):
            assert_array_equal(spiked_cm[f"{metric}_{tag}"], clean_cm[f"{metric}_{tag}"])
        assert_allclose(spiked_cm[f"turn_time_hinge_{tag}"], tau_true, atol=1e-12)
    assert not np.allclose(spiked_cm["turn_time_hinge_wide"], clean_cm["turn_time_hinge_wide"])


def test_join_trial_table_keeps_every_trial_once():
    meg = pd.DataFrame({
        "trial_id": ["t1", "t2", "t3", "t4"], "condition": ["Fast", "Fast", "Slow", "Slow"],
        "trial_class_name": ["easy", "ambiguous", "misleading", "easy"],
        "dt_ms": [900.0, 1100.0, 1400.0, 1600.0], "run": ["Fast1", "Fast1", "Slow1", "Slow1"],
        "choice_side": [1, 2, 1, 2], "go_onset_s": [10.0, 20.0, 30.0, 40.0],
        "lock_onset_s": [10.9, 21.1, 31.4, 41.6],
    })
    extra = dict(
        trial_id="t_extra", condition="Slow", trial_class_name="easy",
        dt_ms=1500.0, run="Slow1", choice_side=1,
    )
    beh = pd.concat([meg.iloc[:, :6], pd.DataFrame([extra])], ignore_index=True).assign(
        isCorrect=[True, False, False, False, True], nCorrectChoice=[1, 1, 2, 1, 1],
        token_lead_at_decision=[3.0, 2.0, 0.0, -2.0, 4.0], primary_analysis_eligible=[True] * 5,
    )
    ssm = pd.DataFrame({
        "trial_id": beh["trial_id"].tolist() * len(C.LATENT_MODELS),
        "model": [m for m in C.LATENT_MODELS for _ in range(5)],
        "dt_ms": beh["dt_ms"].tolist() * len(C.LATENT_MODELS),
        "criterion_at_decision": [1.0, 0.9, 0.8, 0.7, 0.75, 1.1, 1.0, 0.9, 0.8, 0.85],
        "decision_variable_at_decision": [0.5, 0.4, 0.3, 0.2, 0.6, 0.55, 0.45, 0.35, 0.25, 0.65],
        "predicted_accuracy": [0.9, 0.7, 0.6, 0.5, 0.85, 0.91, 0.71, 0.61, 0.51, 0.86],
    })

    joined, audit = join_trial_table(meg, beh, ssm)
    assert joined["trial_id"].tolist() == ["t1", "t2", "t3", "t4"]
    assert_allclose(joined["token_lead_at_decision_correct"], [3.0, 2.0, 0.0, -2.0])
    assert_allclose(joined["token_lead_at_decision_chosen"], [3.0, -2.0, 0.0, 2.0])
    assert joined["evidence_side_at_decision"].tolist() == ["right", "right", "tie", "left"]
    for m, exp in zip(C.LATENT_MODELS, ([0.5, 0.4, 0.3, 0.2], [0.55, 0.45, 0.35, 0.25])):
        assert_allclose(joined[f"{m}_filtered_evidence_at_decision"], exp)
    assert joined["chosen_side_label"].tolist() == ["right", "left", "right", "left"]
    assert joined["correct_side_label"].tolist() == ["right", "right", "left", "right"]
    assert joined["error_lead_favoured_unchosen"].tolist() == [False, True, False, False]
    assert audit == {
        "n_trials": 4, "n_scorable": 4, "n_has_choice": 4, "n_errors": 3,
        "n_errors_lead_unchosen": 1, "n_errors_lead_tied": 1, "n_errors_lead_chosen": 1,
        f"n_matched_ssm_{C.URGENCY_MODEL}": 4, "n_matched_ssm_urgency_logodds": 4,
    }

    with pytest.raises(ValueError):
        join_trial_table(pd.concat([meg, meg.iloc[[0]]], ignore_index=True), beh, ssm)
    with pytest.raises(ValueError, match="failed to join"):
        join_trial_table(meg, beh.loc[beh["trial_id"] != "t3"], ssm)
    with pytest.raises(ValueError, match="missing"):
        join_trial_table(meg, beh, ssm.loc[ssm["trial_id"] != "t2"])


def test_condition_group_queries_select_expected_trials():
    trials = pd.DataFrame([
        {
            "condition": sp, "trial_class_name": tc, "choice_side": sn, "chosen_side_label": sl,
            "evidence_side_at_decision": "left" if sl == "right" else "right",
            "isCorrect": tc != "misleading", "primary_analysis_eligible": True,
        }
        for sp in ("Fast", "Slow")
        for tc in C.TRIAL_CLASSES
        for sn, sl in C.SIDE_NAMES.items()
    ])

    def select(queries: dict[str, str]) -> dict[str, list[int]]:
        return {k: trials.query(q).index.tolist() for k, q in queries.items()}

    assert select(C.FIT_GROUP_QUERIES) == {
        "fast-right": [0, 2, 4], "fast-left": [1, 3, 5],
        "slow-right": [6, 8, 10], "slow-left": [7, 9, 11],
    }
    assert select(C.TWELVE_CONDITION_QUERIES) == {
        name: [i] for i, name in enumerate(C.TWELVE_CONDITIONS)
    }
    assert select(C.ERROR_EVIDENCE_SIDE_QUERIES) == {
        "fast-err-ev_right": [5], "fast-err-ev_left": [4],
        "slow-err-ev_right": [11], "slow-err-ev_left": [10],
    }
    assert select(C.ERROR_CHOSEN_SIDE_QUERIES) == {
        "fast-err-ch_right": [4], "fast-err-ch_left": [5],
        "slow-err-ch_right": [10], "slow-err-ch_left": [11],
    }


def test_queries_and_quintiles_exclude_ineligible_trials():
    sides = [1, 2, 1, 2, 1] * 2 + [1, 2, 2]
    dts = [100.0 * (i + 1) for i in range(5)] + [1100.0 + 100.0 * i for i in range(5)]
    trials = _trials_df(
        13,
        condition=["Fast"] * 5 + ["Slow"] * 5 + ["Fast", "Slow", "Fast"],
        choice_side=sides,
        chosen_side_label=["right" if s == 1 else "left" for s in sides],
        isCorrect=[i not in {1, 7, 10, 11, 12} for i in range(13)],
        evidence_side_at_decision=["right"] * 5 + ["left"] * 5 + ["right", "left", "left"],
        dt_ms=dts + [10.0, 5000.0, 20.0],
        primary_analysis_eligible=[True] * 10 + [False, False, pd.NA],
    )
    for query_map in (C.FIT_GROUP_QUERIES, C.TWELVE_CONDITION_QUERIES):
        selected = {int(i) for q in query_map.values() for i in trials.query(q).index}
        assert selected == set(range(10))

    ev = {k: trials.query(q).index.tolist() for k, q in C.ERROR_EVIDENCE_SIDE_QUERIES.items()}
    ch = {k: trials.query(q).index.tolist() for k, q in C.ERROR_CHOSEN_SIDE_QUERIES.items()}
    assert ev == {
        "fast-err-ev_right": [1], "fast-err-ev_left": [],
        "slow-err-ev_right": [], "slow-err-ev_left": [7],
    }
    assert ch == {
        "fast-err-ch_right": [], "fast-err-ch_left": [1],
        "slow-err-ch_right": [7], "slow-err-ch_left": [],
    }

    q_groups, q_dt = build_quintile_groups(trials)
    assert {int(i) for arr in q_groups.values() for i in arr} == set(range(10))
    assert (q_groups["fast-q1"].tolist(), q_groups["fast-q5"].tolist()) == ([0], [4])
    assert (q_groups["slow-q1"].tolist(), q_groups["slow-q5"].tolist()) == ([5], [9])
    got_dt = [q_dt[k] for k in ("fast-q1", "fast-q5", "slow-q1", "slow-q5")]
    assert got_dt == pytest.approx([100.0, 500.0, 1100.0, 1500.0])


def test_load_band_container_log10_centers_and_masks_nonfinite(tmp_path):
    power = np.array(
        [
            [[[100.0, 100.0], [10.0, 10.0], [np.nan, np.nan]]],
            [[[np.nan, 10000.0], [10000.0, 0.0], [np.nan, np.nan]]],
        ],
        dtype=np.float32,
    )
    trials = _trials_df(2)
    mask = np.array([True, True, False])
    with h5py.File(tmp_path / "bp.h5", "w") as h:
        h["power"] = power
        dc, center = _load_band_container(h["power"], 0, mask, trials, measure="log10")
        assert_allclose(center, [8.0 / 3.0, 2.0], atol=1e-12)
        expected = [
            [[-2.0 / 3.0, -2.0 / 3.0], [-1.0, -1.0]],
            [[np.nan, 4.0 / 3.0], [2.0, np.nan]],
        ]
        assert_allclose(dc.X, expected, atol=1e-12, equal_nan=True)
        dc_ref, c_ref = _load_band_container(
            h["power"], 0, mask, trials, measure="log10", baseline_ref=center,
        )
        assert c_ref is None
        assert_allclose(dc_ref.X, dc.X, atol=1e-12, equal_nan=True)


def test_step2_fit_and_project_end_to_end(tmp_path):
    subjects = ["H01", "H02", "H03", "H04"]
    cfg = _config(
        tmp_path, bands=("alpha",), fit_lock="enter", project_locks=("go", "enter"),
        fit_window_s=(-0.5, 0.5), n_components=2, single_trial_components=2,
        top_k=2, split_half_n=2,
    )
    meg_layout = DerivativeLayout(cfg.bids_root, task=cfg.task)
    run_layout = StateSpaceLayout(cfg.output_root)
    sources = np.array(["R0", "R1", "R2", "R3", VOLUME_LABELS[0]], dtype="S")
    bands = np.array(["alpha"], dtype="S")
    go_times = np.array([-0.5, -0.2, 0.2])
    enter_times = np.array([-0.5, 0.5, 1.0])
    # Group means in dB: (4 groups, 4 cortical regions, 3 enter times); t=1.0 is outside fit_window.
    group_db = np.zeros((4, 4, 3), dtype=np.float64)
    group_db[:, 0, :] = [[30, 30, 20], [30, 30, 20], [-10, -10, 20], [-10, -10, 20]]
    group_db[:, 1, :] = [[20, 0, 10], [0, 20, 10], [20, 0, 10], [0, 20, 10]]
    trial_db = np.repeat(group_db, 2, axis=0)
    trial_db[:, 0, :] += np.array([10.0, -10.0] * 4)[:, None]
    base_by_trial = np.array([10.0] * 4 + [100.0] * 4)[:, None, None]
    shifts = [0.0, 10.0, 0.0, 10.0]

    for sub, shift in zip(subjects, shifts, strict=True):
        trials = _trials_df(
            8, trial_id=[f"{sub}_t{i}" for i in range(8)], condition=["Fast"] * 4 + ["Slow"] * 4,
            run=["Fast1"] * 4 + ["Slow1"] * 4, choice_side=[1, 1, 2, 2, 1, 1, 2, 2],
            dt_ms=[500.0, 600.0, 700.0, 800.0, 1100.0, 1200.0, 1300.0, 1400.0],
        )
        go_power = np.full((8, 1, 5, 3), np.nan, dtype=np.float32)
        go_power[:, 0, :4, :2] = base_by_trial
        go_power[:, 0, :4, 2] = 1e6
        enter_db = trial_db.copy()
        enter_db[:, 0, :] += shift
        enter_power = np.full((8, 1, 5, 3), np.nan, dtype=np.float32)
        enter_power[:, 0, :4, :] = (base_by_trial * (10.0 ** (enter_db / 10.0))).astype(np.float32)
        for lock, times, power in (("go", go_times, go_power), ("enter", enter_times, enter_power)):
            bp = meg_layout.band_power(
                subject=sub, stream=cfg.stream, lock=lock, space=C.PARCELLATION,
            )
            bp.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(bp, "w") as h:
                h["power"] = power
                h["times"] = times
                h["sources"] = sources
                h["bands"] = bands
            tp = run_layout.trial_table(subject=sub, lock=lock)
            tp.parent.mkdir(parents=True, exist_ok=True)
            trials.to_csv(tp, sep="\t", index=False)

    _, health, basis = fit_state_space_basis(cfg, meg_layout, run_layout, subjects, workers=1)
    _, locks = project_state_space_locks(cfg, meg_layout, run_layout, subjects, **basis, workers=1)
    assert locks == ["go", "enter"]
    assert health["n_runs_total"] == 8
    assert health["n_runs_below_min_trials"] == 8

    mu = np.array([15.0, 10.0, 0.0, 0.0])
    comp = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    expected_fit = np.stack([
        (np.transpose(group_db, (0, 2, 1)) + np.array([s, 0.0, 0.0, 0.0]) - mu) @ comp.T
        for s in shifts
    ])
    with h5py.File(run_layout.pca_band(band="alpha"), "r") as h:
        assert_allclose(h["mean"][:], mu, atol=1e-12)
        assert_allclose(h["components"][:], comp, atol=1e-12)
        assert_allclose(h["explained_variance_ratio"][:], [0.8, 0.2], atol=1e-12)
        fit_ds = h["projections/enter/fit_scores"]
        assert fit_ds.dtype == np.float64
        assert_allclose(fit_ds[:], expected_fit, atol=1e-12)
        assert_array_equal(h["projections/enter/fit_counts"][:], np.full((4, 4), 2))
        pvr = h["projections/enter/projected_variance_ratio"][:]
        assert_allclose(pvr, [9.0 / 11.0, 2.0 / 11.0], atol=1e-12)

    expected_h01 = (np.transpose(trial_db, (0, 2, 1)) - mu) @ comp.T
    with h5py.File(run_layout.pca_single_trials(subject="H01", lock="enter"), "r") as h:
        st_ds = h["scores"]
        assert st_ds.dtype == np.float32
        assert_allclose(st_ds[:], expected_h01[None], atol=1e-5)

    with h5py.File(run_layout.pca_run_baselines(), "r") as h:
        conds = h["condition"].asstr()[:]
        b_lin = h["b_run_linear"][:]
        assert set(conds) == {"Fast", "Slow"}
        assert_allclose(b_lin[conds == "Fast"], 10.0, atol=1e-12)
        assert_allclose(b_lin[conds == "Slow"], 100.0, atol=1e-12)


def test_pca_replication_applies_pass_thresholds():
    z0 = np.array([1.0, 1.0, -1.0, -1.0])
    z1 = np.array([1.0, -1.0, 1.0, -1.0])
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    e0, e1 = np.eye(5)[:2]
    means = np.stack([
        (20 * np.outer(z0, e0) + np.outer(z1, 3 * e1 + 3 * np.r_[0, 0, v])).reshape(2, 2, 5)
        for v in tet
    ])
    comp = fit_pca(means, n_components=2)["components"]
    loo, sh = pca_replication(
        means, comp, n_components=2, top_k=2, loo_median_min=0.90, loo_min_min=0.80,
        n_splits=2, seed=0, split_half_median_min=0.80, split_half_q05_min=0.60,
    )
    assert_array_equal(loo["passed"], [True, False])
    assert_array_equal(sh["passed"], [True, False])


def test_state_space_config_validation(tmp_path):
    for bad in (
        {"measure": "invalid"},
        {"top_k": 0},
        {"split_half_n": 0},
        {"smooth_sigmas_ms": ()},
        {"smooth_sigmas_ms": (-1.0,)},
    ):
        with pytest.raises(ValueError):
            _config(tmp_path, **bad)
