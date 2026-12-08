"""Public contract tests for meg_tokens.workflows.deep_closed_loop."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from meg_tokens.io import DerivativeLayout
from meg_tokens.meg.sources import VOLUME_LABELS
from meg_tokens.workflows import deep_closed_loop as dcl
from meg_tokens.workflows import deep_validation as dv


def test_estimate_cortical_weights_exact_and_rejects_nonfinite():
    base = np.array([[4.0, 9.0], [16.0, 9.0]])
    targ = np.array([[1.0, 25.0], [9.0, 25.0]])
    wb, wt = dcl.estimate_cortical_weights(base, targ)
    np.testing.assert_allclose(wb, [np.sqrt(10.0), 3.0], rtol=1e-12)
    np.testing.assert_allclose(wt, [np.sqrt(5.0), 5.0], rtol=1e-12)
    with pytest.raises(ValueError, match="Non-finite"):
        dcl.estimate_cortical_weights(np.array([[1.0, np.nan], [1.0, 2.0]]), targ)
    with pytest.raises(ValueError, match="Non-finite"):
        dcl.estimate_cortical_weights(base, np.array([[1.0, np.nan], [2.0, np.nan]]))


def test_extract_deep_unit_metrics_merged_striatum_pallidum():
    n_ctx = 4
    base, targ = np.ones((2, n_ctx + 17)), np.ones((2, n_ctx + 17))
    for name, bval, tval in (("Left-Pallidum", 2.0, 20.0), ("Left-Caudate", 3.0, 30.0), ("Left-Putamen", 5.0, 50.0)):
        col = n_ctx + VOLUME_LABELS.index(name)
        base[:, col], targ[:, col] = bval, tval
    base[:, n_ctx + VOLUME_LABELS.index("Left-Accumbens-area")] = 999.0
    ub, ut, udb = dcl.extract_deep_unit_metrics(base, targ, n_ctx)
    assert ub.shape == (2, 19)
    l_idx, r_idx = dcl.DEEP_UNITS.index("Left-Striatum-Pallidum"), dcl.DEEP_UNITS.index("Right-Striatum-Pallidum")
    np.testing.assert_allclose(ub[:, l_idx], 10.0, rtol=1e-12)
    np.testing.assert_allclose(ut[:, l_idx], 100.0, rtol=1e-12)
    np.testing.assert_allclose(udb[:, l_idx], 10.0, rtol=1e-12)
    np.testing.assert_allclose(udb[:, r_idx], 0.0, atol=1e-12)


def test_deep_unit_structures_union_and_centroid(synth_deep_mixed):
    s = synth_deep_mixed
    u_structs = dcl.deep_unit_structures(s.structures)
    expected = np.unique(np.concatenate([s.structures[m] for m in ("Left-Pallidum", "Left-Caudate", "Left-Putamen")]))
    np.testing.assert_array_equal(u_structs["Left-Striatum-Pallidum"], expected)
    vert, pos = dv.select_deep_dipole(s.fwd, u_structs, "Left-Striatum-Pallidum", locus="centroid")
    assert vert in set(expected.tolist()) and pos.shape == (3,) and np.all(np.isfinite(pos))


def test_er_segment_and_cyclic_shifts_decorrelated():
    er = np.arange(20, dtype=np.float64)[None, :]
    np.testing.assert_array_equal(dv.emptyroom_segment(er, 8, shift=4), np.arange(4, 12, dtype=np.float64)[None, :])
    np.testing.assert_array_equal(dv.emptyroom_segment(er, 8, shift=16), np.array([[16, 17, 18, 19, 0, 1, 2, 3]], dtype=np.float64))
    cf = dv.emptyroom_segment(er, 10, shift=16, crossfade_samples=4)
    theta = np.linspace(0.0, 0.5 * np.pi, 4)
    np.testing.assert_allclose(cf[0, :4], np.cos(theta) * np.arange(16, 20) + np.sin(theta) * np.arange(0, 4), rtol=1e-12)
    all_shifts = []
    for b in range(5):
        obs_s, leak_s = dv.closed_loop_null_shifts(40800, b, 5, 5)
        all_shifts.extend([obs_s, *leak_s])
        for ls in leak_s:
            assert min((ls - obs_s) % 40800, (obs_s - ls) % 40800) >= 40800 // 6
    assert len(set(all_shifts)) == 30


def test_closed_loop_leakage_ignores_true_cortical_weights(synth_deep_mixed, tmp_path):
    s = synth_deep_mixed
    layouts = []
    for tag, val in (("a", 1.0), ("b", 100.0)):
        lay = DerivativeLayout(tmp_path / tag, task="tokens")
        for lock in ("go", "enter"):
            p = lay.band_power_means(subject="H01", stream="dss", lock=lock)
            p.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(p, "w") as h:
                h.create_dataset("bands", data=np.array([b"beta"]))
                h.create_dataset("times", data=np.linspace(-0.5, 0.0, 6))
                h.create_dataset("condition_n", data=np.array([10]))
                h.create_dataset("condition_power", data=np.full((1, 1, 377, 6), val))
        layouts.append(lay)
    wb_a, _ = dv.cortical_task_weights(layouts[0], "H01", "dss", "beta")
    wb_b, _ = dv.cortical_task_weights(layouts[1], "H01", "dss", "beta")
    assert not np.allclose(wb_a, wb_b)

    onsets, bl, tl = dv.make_trial_grid(s.sfreq, s.er_clean.shape[1], 100, n_trials=50)
    raw_obs, _ = dv.simulate_cortical_null_raw(
        s.info, s.fwd_ctx_mag, s.labels, 1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels)),
        s.er_clean, 1.8, "beta", onsets, bl, tl, np.random.default_rng(101),
    )
    out_a = dcl.run_closed_loop_recording(
        raw_obs, replace(s.assets, layout=layouts[0]), band="beta", onsets=onsets, base_len=bl, targ_len=tl,
        leak_er_shifts=[2000, 5000], leak_rngs=[np.random.default_rng(1), np.random.default_rng(2)],
    )
    out_b = dcl.run_closed_loop_recording(
        raw_obs, replace(s.assets, layout=layouts[1]), band="beta", onsets=onsets, base_len=bl, targ_len=tl,
        leak_er_shifts=[2000, 5000], leak_rngs=[np.random.default_rng(1), np.random.default_rng(2)],
    )
    np.testing.assert_array_equal(out_a["w_base_hat"], out_b["w_base_hat"])
    np.testing.assert_array_equal(out_a["w_targ_hat"], out_b["w_targ_hat"])
    for m in dv.OSC_METHODS:
        np.testing.assert_array_equal(out_a["methods"][m]["leak_db_mean"], out_b["methods"][m]["leak_db_mean"])
        np.testing.assert_array_equal(out_a["methods"][m]["surplus_db"], out_b["methods"][m]["surplus_db"])
        np.testing.assert_allclose(out_a["methods"][m]["surplus_db"], out_a["methods"][m]["obs_db_mean"] - out_a["methods"][m]["leak_db_mean"].mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(out_a["methods"][m]["leak_db_sd"], out_a["methods"][m]["leak_db_mean"].std(axis=0, ddof=1), rtol=1e-12)


def test_closed_loop_subject_band_blind_outputs_and_tier2b_default(synth_deep_mixed, tmp_path, capsys):
    assert "tier1d" not in dcl.CLOSED_LOOP_TIERS and set(dcl.CLOSED_LOOP_TIERS) == {"tier2b"}
    assert len(dcl.CLOSED_LOOP_TIERS["tier2b"]["injections"]) == 10
    s = synth_deep_mixed
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    with pytest.raises(ValueError, match="Unknown tier"):
        dcl.run_closed_loop_subject_band(proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, tier="tier1d", assets=s.assets)
    res = dcl.run_closed_loop_subject_band(
        proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, r_leak=1, seed=20261207,
        assets=s.assets, cortical_weights=(1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels))),
    )
    out_text = capsys.readouterr().out
    assert all(tok not in out_text for tok in ("surplus_db", "obs_db_mean", "leak_db_mean"))
    jp, hp = res.outputs
    meta = json.loads(jp.read_text(encoding="utf-8"))
    assert meta["tier"] == "tier2b" and set(meta) <= dcl.BLIND_CLOSED_LOOP_JSON_KEYS
    with h5py.File(hp, "r") as h:
        assert h["null/sloreta/surplus_db"].shape == (5, 19)
        assert h["injections/sloreta/surplus_db"].shape == (10, 19)
        assert "obs_db" not in h["null/sloreta"] and "leak_db" not in h["null/sloreta"]


def test_closed_loop_hard_failures_short_er_missing_cp4_and_bad_snr(synth_deep_mixed, tmp_path):
    s = synth_deep_mixed
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    w = (1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels)))
    for bad_snr in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="snr_rec"):
            dcl.run_closed_loop_subject_band(proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, assets=replace(s.assets, snr_rec=bad_snr), cortical_weights=w)
    short_assets = replace(s.assets, er_clean=s.er_clean[:, :4000])
    with pytest.raises(ValueError, match="shorter than 64 s"):
        dcl.run_closed_loop_subject_band(proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, assets=short_assets, cortical_weights=w)
    with pytest.raises(ValueError, match="shorter than 64 s"):
        dv.run_null_blocks(short_assets, subject="H01", stream="dss", band="beta", seed=1, cortical_weights=w)
    with pytest.raises(FileNotFoundError, match="osc.json"):
        dcl.run_closed_loop_subject_band(proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, cp4_dir=tmp_path / "missing_cp4")


def test_resolve_v5_parcels_and_nearest_opercular_distance(synth_deep_mixed):
    v5 = dcl.resolve_v5_parcels(synth_deep_mixed.labels)
    assert (len(v5["insula_idx"]), len(v5["opercular_lid_idx"]), len(v5["medial_all_idx"])) == (6, 20, 16)
    with pytest.raises(KeyError, match="Missing HCP-MMP1 labels"):
        dcl.resolve_v5_parcels(synth_deep_mixed.labels[1:])
    rr = np.array([[0.0, 0.0, 0.0], [0.020, 0.0, 0.0], [0.005, 0.0, 0.0], [0.012, 0.0, 0.0]])
    v_op, p_op, _, dist_mm = dcl.select_nearest_opercular_vertex(rr, np.zeros(3), [1, 2], [[0], [1], [2, 3]])
    assert (v_op, p_op) == (2, 2) and dist_mm == pytest.approx(5.0, abs=1e-12)


def test_v5_schedule_includes_10_20_40_for_insula_and_operculum(synth_deep_mixed):
    v5 = dcl.resolve_v5_parcels(synth_deep_mixed.labels)
    z6, p6, z16, p16 = np.arange(6, dtype=np.int32), np.zeros((6, 3)), np.arange(16, dtype=np.int32), np.zeros((16, 3))
    sched = dcl.build_v5_schedule(v5, z6, p6, z6 + 10, z6, p6, z16, p16)
    assert len(sched) == 52
    assert sorted({row[6] for row in sched if row[0] == "insula"}) == [10.0, 20.0, 40.0]
    assert sorted({row[6] for row in sched if row[0] == "opercular"}) == [10.0, 20.0, 40.0]
    assert sorted({row[6] for row in sched if row[0] in ("medial_roi", "medial_neighbour")}) == [20.0]


def test_v5_pools_null_threshold_over_five_blocks(synth_deep_mixed, tmp_path):
    s = synth_deep_mixed
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    res = dcl.run_v5_buried_cortex_controls(
        proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, seed=20261207,
        assets=s.assets, cortical_weights=(1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels))),
    )
    jp, hp = res.outputs
    meta = json.loads(jp.read_text(encoding="utf-8"))
    assert meta["n_null_blocks"] == 5 and meta["n_injections"] == 52 and set(meta) <= dcl.BLIND_V5_JSON_KEYS
    with h5py.File(hp, "r") as h:
        tp = h["sloreta/null_ctx_targ_power"][:]
        assert tp.shape == (250, len(s.labels))
        np.testing.assert_allclose(h["sloreta/tau_pow_ctx"][:], np.percentile(tp, 95.0, axis=0), rtol=1e-12, atol=1e-12)
        assert "null_ctx_db" not in h["sloreta"] and "ctf_insula_opercular" not in h["sloreta"] and "medial_spillover_fpr" not in h["sloreta"]


def test_check_blind_outputs_default_tier2b_and_failure_modes(tmp_path):
    cl_dir = tmp_path / "closed_loop"
    cl_dir.mkdir(parents=True)
    stem = "sub-H01_proc-dss_band-beta_tier-tier2b_closedloop"
    jp, hp = cl_dir / f"{stem}.json", cl_dir / f"{stem}.h5"
    meta = {"subject": "H01", "stream": "dss", "band": "beta", "tier": "tier2b", "snr_rec": 2.0, "lcmv_imag_ratio_max": 0.0, "wall_s": 1.0}
    jp.write_text(json.dumps(meta), encoding="utf-8")
    with h5py.File(hp, "w") as h:
        h.create_dataset("x", data=np.array([1.0, 2.0]))
    ok_rep = dcl.check_blind_outputs(tmp_path, band="beta", subjects=("H01",), streams=("dss",), suites=("closed_loop",))
    assert ok_rep["ok"] is True and ok_rep["tier"] == "tier2b" and "suite-closed_loop" in ok_rep["report_path"]

    jp.write_text(json.dumps({**meta, "snr_rec": 0.0}), encoding="utf-8")
    assert dcl.check_blind_outputs(tmp_path, band="beta", subjects=("H01",), streams=("dss",), suites=("closed_loop",))["ok"] is False

    jp.write_text(json.dumps({**meta, "surplus_db": 0.1}), encoding="utf-8")
    assert dcl.check_blind_outputs(tmp_path, band="beta", subjects=("H01",), streams=("dss",), suites=("closed_loop",))["ok"] is False

    jp.write_text(json.dumps(meta), encoding="utf-8")
    with h5py.File(hp, "w") as h:
        h.create_dataset("x", data=np.array([1.0, np.nan]))
    assert dcl.check_blind_outputs(tmp_path, band="beta", subjects=("H01",), streams=("dss",), suites=("closed_loop",))["ok"] is False
