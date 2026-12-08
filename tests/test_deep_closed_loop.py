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


def _write_pattern_layout(root, w_base: np.ndarray, w_targ: np.ndarray) -> DerivativeLayout:
    lay = DerivativeLayout(root, task="tokens")
    for lock, w in (("go", w_base), ("enter", w_targ)):
        arr = np.full((1, 1, 377, 6), 1e-22, dtype=np.float64)
        arr[0, 0, : len(w), :] = (w ** 2)[:, None]
        p = lay.band_power_means(subject="H01", stream="dss", lock=lock)
        p.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(p, "w") as h:
            h.create_dataset("bands", data=np.array([b"beta"]))
            h.create_dataset("times", data=np.linspace(-0.5, 0.0, 6))
            h.create_dataset("condition_n", data=np.array([10]))
            h.create_dataset("condition_power", data=arr)
    return lay


def _step3_leak_oracle(assets, w_base, w_targ, onsets, bl, tl, shifts, seeds):
    n_sim = int(round(64.0 * assets.sim_info["sfreq"]))
    out = {m: [] for m in dv.OSC_METHODS}
    crossfade = max(int(round(0.05 * float(assets.sim_info["sfreq"]))), 0)
    for shift, seed in zip(shifts, seeds):
        er = dv.emptyroom_segment(assets.er_clean, n_sim, shift=shift, crossfade_samples=crossfade)
        raw_l, _ = dv.simulate_cortical_null_raw(
            assets.sim_info, assets.fwd_ctx_mag, assets.labels, w_base, w_targ,
            er, assets.snr_rec, "beta", onsets, bl, tl, np.random.default_rng(seed),
        )
        rec = dv.reconstruct_oscillatory(raw_l, assets, "beta", onsets, bl, tl)
        for m in dv.OSC_METHODS:
            _, _, udb = dcl.extract_deep_unit_metrics(rec[m]["base_power"], rec[m]["targ_power"], len(assets.labels))
            out[m].append(udb.mean(axis=0))
    return {m: np.asarray(rows, dtype=np.float64) for m, rows in out.items()}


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


def test_closed_loop_leakage_uses_estimated_not_true_weights(synth_deep_mixed, tmp_path):
    s = synth_deep_mixed
    is_lh = np.array([lbl.hemi == "lh" for lbl in s.labels])
    w_a_base = np.where(is_lh, 1e-9, 1e-11)
    w_a_targ = np.where(is_lh, 4e-9, 1e-11)
    w_b_base = np.where(is_lh, 1e-11, 1e-9)
    w_b_targ = np.where(is_lh, 1e-11, 4e-9)
    lay_a = _write_pattern_layout(tmp_path / "a", w_a_base, w_a_targ)
    lay_b = _write_pattern_layout(tmp_path / "b", w_b_base, w_b_targ)

    onsets, bl, tl = dv.make_trial_grid(s.sfreq, s.er_clean.shape[1], 100, n_trials=50)
    raw_obs_a, _ = dv.simulate_cortical_null_raw(
        s.info, s.fwd_ctx_mag, s.labels, w_a_base, w_a_targ, s.er_clean, 1.8, "beta", onsets, bl, tl, np.random.default_rng(101),
    )
    raw_obs_b, _ = dv.simulate_cortical_null_raw(
        s.info, s.fwd_ctx_mag, s.labels, w_b_base, w_b_targ, s.er_clean, 1.8, "beta", onsets, bl, tl, np.random.default_rng(101),
    )
    shifts, seeds = [2000, 5000], [1, 2]
    out_a = dcl.run_closed_loop_recording(
        raw_obs_a, replace(s.assets, layout=lay_a), band="beta", onsets=onsets, base_len=bl, targ_len=tl,
        leak_er_shifts=shifts, leak_rngs=[np.random.default_rng(sd) for sd in seeds],
    )
    out_a_alt = dcl.run_closed_loop_recording(
        raw_obs_a, replace(s.assets, layout=lay_b), band="beta", onsets=onsets, base_len=bl, targ_len=tl,
        leak_er_shifts=shifts, leak_rngs=[np.random.default_rng(sd) for sd in seeds],
    )
    out_b = dcl.run_closed_loop_recording(
        raw_obs_b, replace(s.assets, layout=lay_b), band="beta", onsets=onsets, base_len=bl, targ_len=tl,
        leak_er_shifts=shifts, leak_rngs=[np.random.default_rng(sd) for sd in seeds],
    )
    ref_hat = _step3_leak_oracle(s.assets, out_a["w_base_hat"], out_a["w_targ_hat"], onsets, bl, tl, shifts, seeds)
    ref_true = _step3_leak_oracle(s.assets, w_a_base, w_a_targ, onsets, bl, tl, shifts, seeds)

    np.testing.assert_array_equal(out_a["w_base_hat"], out_a_alt["w_base_hat"])
    np.testing.assert_array_equal(out_a["w_targ_hat"], out_a_alt["w_targ_hat"])
    assert not np.allclose(out_a["w_targ_hat"], out_b["w_targ_hat"])
    for m in dv.OSC_METHODS:
        np.testing.assert_allclose(out_a["methods"][m]["leak_db_mean"], ref_hat[m], rtol=1e-12)
        assert float(np.max(np.abs(out_a["methods"][m]["leak_db_mean"] - ref_true[m]))) > 1e-2
        np.testing.assert_array_equal(out_a["methods"][m]["leak_db_mean"], out_a_alt["methods"][m]["leak_db_mean"])
        assert not np.allclose(out_a["methods"][m]["leak_db_mean"], out_b["methods"][m]["leak_db_mean"])
        np.testing.assert_allclose(out_a["methods"][m]["surplus_db"], out_a["methods"][m]["obs_db_mean"] - out_a["methods"][m]["leak_db_mean"].mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(out_a["methods"][m]["leak_db_sd"], out_a["methods"][m]["leak_db_mean"].std(axis=0, ddof=1), rtol=1e-12)


def test_closed_loop_subject_band_blind_outputs(synth_deep_mixed, tmp_path, capsys):
    assert len(dcl.CLOSED_LOOP_INJECTIONS) == 10
    s = synth_deep_mixed
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    res = dcl.run_closed_loop_subject_band(
        proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, seed=20261207,
        assets=s.assets, cortical_weights=(1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels))),
    )
    out_text = capsys.readouterr().out
    assert all(tok not in out_text for tok in ("surplus_db", "obs_db_mean", "leak_db_mean"))
    jp, hp = res.outputs
    meta = json.loads(jp.read_text(encoding="utf-8"))
    assert set(meta) == dcl.BLIND_CLOSED_LOOP_JSON_KEYS and meta["n_injections"] == 10
    with h5py.File(hp, "r") as h:
        assert h["null/sloreta/surplus_db"].shape == (5, 19)
        assert h["injections/sloreta/surplus_db"].shape == (10, 19)
        assert "obs_db" not in h["null/sloreta"] and "leak_db" not in h["null/sloreta"]
    rep = dcl.check_blind_outputs(tmp_path, band="beta", subjects=("H01",), streams=("dss",), suites=("closed_loop",))
    cl = rep["closed_loop"]
    assert rep["ok"] is True and cl["n_found"] == 1 and cl["n_bad_keys"] == 0 and cl["n_bad_injections"] == 0


@pytest.mark.parametrize("bad_snr", [0.0, -1.0, float("nan"), float("inf")])
def test_closed_loop_rejects_invalid_snr(synth_deep_mixed, tmp_path, bad_snr):
    s = synth_deep_mixed
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    w = (1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels)))
    with pytest.raises(ValueError, match="snr_rec"):
        dcl.run_closed_loop_subject_band(proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, assets=replace(s.assets, snr_rec=bad_snr), cortical_weights=w)


@pytest.mark.parametrize("bad_snr", [0.0, -1.0, float("nan"), float("inf")])
def test_v5_rejects_invalid_snr(synth_deep_mixed, tmp_path, bad_snr):
    s = synth_deep_mixed
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    w = (1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels)))
    with pytest.raises(ValueError, match="snr_rec"):
        dcl.run_v5_buried_cortex_controls(proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, assets=replace(s.assets, snr_rec=bad_snr), cortical_weights=w)


def test_closed_loop_rejects_short_emptyroom(synth_deep_mixed, tmp_path):
    s = synth_deep_mixed
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    w = (1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels)))
    with pytest.raises(ValueError, match="shorter than 64 s"):
        dcl.run_closed_loop_subject_band(proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, assets=replace(s.assets, er_clean=s.er_clean[:, :4000]), cortical_weights=w)


def test_closed_loop_rejects_missing_cp4_osc(tmp_path):
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    with pytest.raises(FileNotFoundError, match="osc.json"):
        dcl.run_closed_loop_subject_band(proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, cp4_dir=tmp_path / "missing_cp4")


def test_closed_loop_rejects_invalid_cp4_snr(tmp_path):
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    osc_path = tmp_path / "cp4" / "osc" / "sub-H01_proc-dss_band-beta_osc.json"
    osc_path.parent.mkdir(parents=True)
    osc_path.write_text(json.dumps({"snr_rec": -1.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid snr_rec"):
        dcl.run_closed_loop_subject_band(proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, cp4_dir=tmp_path / "cp4")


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
    assert meta["n_null_blocks"] == 5 and meta["n_injections"] == 52 and set(meta) == dcl.BLIND_V5_JSON_KEYS
    with h5py.File(hp, "r") as h:
        for m in dv.OSC_METHODS:
            tp = h[f"{m}/null_ctx_targ_power"][:]
            assert tp.shape == (250, len(s.labels))
            np.testing.assert_allclose(h[f"{m}/tau_pow_ctx"][:], np.percentile(tp, 95.0, axis=0), rtol=1e-12, atol=0.0)
            assert "null_ctx_db" not in h[m] and "ctf_insula_opercular" not in h[m] and "medial_spillover_fpr" not in h[m]
    rep = dcl.check_blind_outputs(tmp_path, band="beta", subjects=("H01",), streams=("dss",), suites=("v5_controls",))
    v5 = rep["v5_controls"]
    assert rep["ok"] is True and v5["n_found"] == 1 and v5["n_bad_keys"] == 0 and v5["n_bad_injections"] == 0


def test_check_blind_outputs_rejects_invalid_suites(tmp_path):
    for bad in ((), ("unknown_suite",)):
        with pytest.raises(ValueError, match="suites"):
            dcl.check_blind_outputs(tmp_path, band="beta", subjects=("H01",), streams=("dss",), suites=bad)


def test_check_blind_outputs_valid_and_failure_modes(tmp_path):
    commit = str(dv.provenance_metadata(hdf5=True)["git_commit"])
    cl_dir, v5_dir = tmp_path / "closed_loop", tmp_path / "v5_controls"
    cl_dir.mkdir(parents=True)
    v5_dir.mkdir(parents=True)
    cl_jp = cl_dir / "sub-H01_proc-dss_band-beta_closedloop.json"
    cl_hp = cl_dir / "sub-H01_proc-dss_band-beta_closedloop.h5"
    v5_jp = v5_dir / "sub-H01_proc-dss_band-beta_v5controls.json"
    v5_hp = v5_dir / "sub-H01_proc-dss_band-beta_v5controls.h5"

    common = {
        "subject": "H01", "stream": "dss", "band": "beta", "seed": 20261207, "snr_source": "osc_json",
        "n_null_blocks": 5, "n_recons": 10, "n_sim": 12800, "sfreq": 200.0, "rank": 20,
        "lcmv_imag_ratio_max": 0.0, "wall_s": 1.0, "git_commit": commit, "git_dirty": False, "mne_version": "1.0",
    }
    cl_meta = {**common, "snr_rec": 2.0, "n_injections": 10, "h5_file": cl_hp.name, "r_leak": 5, "n_trials_per_block": 50, "n_deep_units": 19, "n_er_samples": 12800}
    v5_meta = {**common, "snr_rec": 2.5, "n_injections": 52, "h5_file": v5_hp.name, "mode": "buried_and_medial", "buried_moments_nam": [10.0, 20.0, 40.0], "n_trials": 50}

    def _reset():
        cl_jp.write_text(json.dumps(cl_meta), encoding="utf-8")
        v5_jp.write_text(json.dumps(v5_meta), encoding="utf-8")
        for hp in (cl_hp, v5_hp):
            with h5py.File(hp, "w") as h:
                h.create_dataset("x", data=np.array([1.0, 2.0]))

    def _run(suites=("closed_loop", "v5_controls")):
        return dcl.check_blind_outputs(tmp_path, band="beta", subjects=("H01",), streams=("dss",), suites=suites)

    _reset()
    rep = _run()
    assert rep["ok"] is True and rep["n_partial_or_tmp"] == 0
    for name, snr_exp in (("closed_loop", 2.0), ("v5_controls", 2.5)):
        s = rep[name]
        assert s["ok"] is True and s["n_expected"] == 1 and s["n_found"] == 1
        assert (s["n_bad_keys"], s["n_bad_commit"], s["n_bad_injections"], s["n_bad_snr"], s["n_nan"], s["n_inf"]) == (0, 0, 0, 0, 0, 0)
        assert s["snr_rec_min"] == pytest.approx(snr_exp) and s["snr_rec_max"] == pytest.approx(snr_exp)

    cl_jp.write_text(json.dumps({k: v for k, v in cl_meta.items() if k != "wall_s"}), encoding="utf-8")
    r = _run(("closed_loop",))
    assert r["ok"] is False and r["closed_loop"]["n_bad_keys"] == 1

    cl_jp.write_text(json.dumps({**cl_meta, "surplus_db": 0.1}), encoding="utf-8")
    r = _run(("closed_loop",))
    assert r["ok"] is False and r["closed_loop"]["n_bad_keys"] == 1

    cl_jp.write_text(json.dumps({**cl_meta, "git_commit": "0000000"}), encoding="utf-8")
    r = _run(("closed_loop",))
    assert r["ok"] is False and r["closed_loop"]["n_bad_commit"] == 1

    v5_jp.write_text(json.dumps({**v5_meta, "n_injections": 40}), encoding="utf-8")
    r = _run(("v5_controls",))
    assert r["ok"] is False and r["v5_controls"]["n_bad_injections"] == 1

    cl_jp.write_text(json.dumps({**cl_meta, "snr_rec": 0.0}), encoding="utf-8")
    r = _run(("closed_loop",))
    assert r["ok"] is False and r["closed_loop"]["n_bad_snr"] == 1

    _reset()
    with h5py.File(cl_hp, "w") as h:
        h.create_dataset("x", data=np.array([1.0, np.nan]))
    r = _run(("closed_loop",))
    assert r["ok"] is False and r["closed_loop"]["n_nan"] == 1

    _reset()
    with h5py.File(cl_hp, "w") as h:
        h.create_dataset("x", data=np.array([1.0, np.inf]))
    r = _run(("closed_loop",))
    assert r["ok"] is False and r["closed_loop"]["n_inf"] == 1

    _reset()
    stray = cl_dir / "sub-H01_proc-dss_band-beta_closedloop.h5.partial"
    stray.write_text("partial", encoding="utf-8")
    r = _run(("closed_loop",))
    assert r["ok"] is False and r["n_partial_or_tmp"] == 1
    stray.unlink()
