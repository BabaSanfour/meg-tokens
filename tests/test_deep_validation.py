"""Public contract tests for meg_tokens.workflows.deep_validation and meg_tokens.io.atomic."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import replace
from types import SimpleNamespace

import h5py
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from scipy import signal

from meg_tokens.core import STREAMS
from meg_tokens.io import DerivativeLayout
from meg_tokens.io.atomic import atomic_save_figure, atomic_write_hdf5, atomic_write_json, atomic_write_tsv
from meg_tokens.meg.sources import VOLUME_LABELS, cleaned_noise, empirical_band_covariance, resolution_matrix
from meg_tokens.workflows import deep_validation as dv


def _decision_rows(struct: str = "Right-Cerebellum-Cortex", method: str = "sloreta", band: str = "beta", *, dss: dict | None = None, ica: dict | None = None):
    base1 = {"structure": struct, "method": method, "band": band, "n_subjects": 32, "leakage_gain_med": 0.05, "n_valid_gain": 32}
    base2 = {
        "structure": struct, "locus": "centroid", "method": method, "band": band, "moment_nam": 20.0,
        "n_subjects": 32, "inj_sensor_power_ratio_med": 2.0, "cohort_auc_db": 0.90,
        "single_win_auc_pow_med": 0.85, "single_win_auc_db_med": 0.85,
        "single_win_auc_db_q25": 0.75, "dle_excess_mm_med": 8.0, "peak_in_target_n": 24,
        "peak_in_target_frac": 0.75, "max_incoming_fpr": 0.05, "max_other_deep_fpr": 0.95,
    }
    t1, t2 = [], []
    for stream, ov in (("dss", dss or {}), ("ica", ica or {})):
        t1.append({**base1, "stream": stream, **{k: v for k, v in ov.items() if k in base1}})
        t2.append({**base2, "stream": stream, **{k: v for k, v in ov.items() if k in base2}})
    return t1, t2


def _expected_burst_wave(sfreq: float, n_times: int, onsets: np.ndarray, base_len: int, targ_len: int, band: str, moment_nam: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ramp = int(round(0.1 * sfreq))
    win = signal.windows.tukey(targ_len, alpha=min(1.0, (2.0 * ramp) / float(targ_len))).astype(np.float64)
    t_win = np.arange(targ_len, dtype=np.float64) / sfreq
    wave = np.zeros(n_times, dtype=np.float64)
    for onset in onsets:
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        t0 = int(onset) + base_len
        wave[t0 : t0 + targ_len] = (moment_nam * 1e-9) * win * np.sin(2.0 * np.pi * dv.DEEP_VAL_CARRIERS_HZ[band] * t_win + phi)
    return wave


def _write_powermeans(layout: DerivativeLayout, subject: str, stream: str, lock: str, arr: np.ndarray, cond_n: list[int]) -> None:
    path = layout.band_power_means(subject=subject, stream=stream, lock=lock)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h:
        h.create_dataset("bands", data=np.array([b"beta"]))
        h.create_dataset("times", data=np.linspace(-0.5, 0.0, arr.shape[-1]))
        h.create_dataset("condition_n", data=np.array(cond_n))
        h.create_dataset("condition_power", data=arr)


def test_atomic_writers_roundtrip_and_rollback(tmp_path):
    jp = atomic_write_json(tmp_path / "a.json", {"x": np.float64(1.5), "v": np.array([1, 2])})
    assert json.loads(jp.read_text(encoding="utf-8")) == {"x": 1.5, "v": [1, 2]}
    tp = atomic_write_tsv(tmp_path / "a.tsv", [{"a": 1, "b": float("nan"), "c": None, "d": True}])
    assert tp.read_text(encoding="utf-8") == "a\tb\tc\td\n1\tNaN\tn/a\tTrue\n"
    hp = atomic_write_hdf5(tmp_path / "a.h5", lambda h: h.create_dataset("v", data=np.array([1.0, 2.0])))
    with pytest.raises(RuntimeError, match="abort"):
        atomic_write_hdf5(hp, lambda h: (_ for _ in ()).throw(RuntimeError("abort")))
    with h5py.File(hp, "r") as handle:
        np.testing.assert_array_equal(handle["v"][:], np.array([1.0, 2.0]))
    fig, _ = plt.subplots()
    fp = atomic_save_figure(fig, tmp_path / "f.png", dpi=50)
    plt.close(fig)
    assert fp.stat().st_size > 0 and not list(tmp_path.glob("*.tmp*"))


def test_slice_cortical_forward_exact_cleaned_gain(synth_deep_mixed):
    s = synth_deep_mixed
    fwd_ctx = dv.slice_cortical_forward(s.fwd_clean, s.info["ch_names"])
    assert fwd_ctx["nsource"] == s.n_cortex and len(fwd_ctx["src"]) == 2
    expected_free = s.M @ s.fwd["sol"]["data"][:, : 3 * s.n_cortex]
    np.testing.assert_allclose(fwd_ctx["sol"]["data"], expected_free, rtol=1e-12, atol=0.0)
    for use_cps in (False, True):
        surf_direct = mne.convert_forward_solution(fwd_ctx, surf_ori=True, use_cps=use_cps, copy=True, verbose=False)
        surf_ref = mne.convert_forward_solution(dv.slice_cortical_forward(s.fwd, s.info["ch_names"]), surf_ori=True, use_cps=use_cps, copy=True, verbose=False)
        expected_surf = s.M @ surf_ref["sol"]["data"]
        np.testing.assert_allclose(surf_direct["sol"]["data"], expected_surf, rtol=1e-12, atol=1e-12 * np.max(np.abs(expected_surf)))


def test_cortical_task_weights_trial_weighted_excludes_deep(tmp_path):
    layout = DerivativeLayout(tmp_path, task="tokens")
    for lock, c0, c1, deep_val in (("go", 10.0, 22.0, 9999.0), ("enter", 18.0, 30.0, 8888.0)):
        arr = np.zeros((3, 1, 377, 11), dtype=np.float64)
        arr[0, 0, :360, :], arr[1, 0, :360, :], arr[2, 0, :360, :], arr[:, 0, 360:, :] = c0, c1, np.nan, deep_val
        _write_powermeans(layout, "H01", "dss", lock, arr, [30, 10, 0])
    w_base, w_targ = dv.cortical_task_weights(layout, "H01", "dss", "beta")
    np.testing.assert_allclose(w_base, np.full(360, np.sqrt(13.0)), rtol=1e-12)
    np.testing.assert_allclose(w_targ, np.full(360, np.sqrt(21.0)), rtol=1e-12)


def test_cortical_task_weights_raises_on_nonfinite_active_parcel(tmp_path):
    layout = DerivativeLayout(tmp_path, task="tokens")
    for lock in ("go", "enter"):
        arr = np.full((2, 1, 377, 6), 4.0, dtype=np.float64)
        if lock == "go":
            arr[0, 0, 5, :] = np.nan
        _write_powermeans(layout, "H01", "dss", lock, arr, [10, 5])
    with pytest.raises(ValueError, match="Non-finite cortical"):
        dv.cortical_task_weights(layout, "H01", "dss", "beta")


def test_recorded_band_snr_exact_excess_and_floor():
    sfreq, n_ch = 200.0, 8
    t = np.arange(int(20.0 * sfreq), dtype=np.float64) / sfreq
    info = mne.create_info([f"M{i}" for i in range(n_ch)], sfreq=sfreq, ch_types="mag")
    er = np.zeros((n_ch, t.size))
    er[: n_ch // 2] = 1e-13 * np.sin(2.0 * np.pi * 20.0 * t)
    brain = np.zeros((n_ch, t.size))
    brain[n_ch // 2 :] = 2.0e-13 * np.sin(2.0 * np.pi * 20.0 * t)
    er_raw = mne.io.RawArray(er, info.copy(), verbose=False)
    assert dv.recorded_band_snr(mne.io.RawArray(er + brain, info.copy(), verbose=False), er_raw, "beta") == pytest.approx(4.0, rel=1e-12)
    assert dv.recorded_band_snr(er_raw, er_raw, "beta") == pytest.approx(0.1, abs=1e-12)
    with pytest.raises(ValueError, match="positive"):
        dv.recorded_band_snr(er_raw, mne.io.RawArray(np.zeros_like(er), info.copy(), verbose=False), "beta")


def test_make_trial_grid_geometry():
    onsets, base_len, targ_len = dv.make_trial_grid(200.0, 12800, 100, n_trials=50)
    assert (base_len, targ_len, len(onsets)) == (100, 100, 50)
    assert onsets[0] == 140 and np.all(np.diff(onsets) >= 200) and onsets[-1] + 200 <= 12800 - 140


def test_make_trial_grid_rejects_nonpositive_trials():
    with pytest.raises(ValueError, match="n_trials must be >= 1"):
        dv.make_trial_grid(200.0, 12800, 100, n_trials=0)


def test_make_trial_grid_rejects_short_span():
    with pytest.raises(ValueError, match="cannot fit 50 trials"):
        dv.make_trial_grid(200.0, 6000, 100, n_trials=50)


def test_emptyroom_segment_raises_when_block_exceeds_length():
    er = np.zeros((2, 10), dtype=np.float64)
    with pytest.raises(ValueError, match="exceeds empty-room length"):
        dv.emptyroom_segment(er, 11, shift=0)


def test_simulate_cortical_null_raw_matches_target_snr(synth_deep_mixed):
    s = synth_deep_mixed
    er_seg = s.er_clean[:, :2400]
    onsets, bl, tl = dv.make_trial_grid(s.sfreq, 2400, 100, n_trials=8)
    raw_null, scale_ctx = dv.simulate_cortical_null_raw(
        s.info, s.fwd_ctx_mag, s.labels, 1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels)),
        er_seg, 10.0, "beta", onsets, bl, tl, np.random.default_rng(11),
    )
    assert scale_ctx > 0.0
    cov_ctx, _ = empirical_band_covariance(mne.io.RawArray(raw_null.get_data() - er_seg, s.info.copy(), verbose=False), "beta", n_jobs=1)
    cov_er, _ = empirical_band_covariance(mne.io.RawArray(er_seg, s.info.copy(), verbose=False), "beta", n_jobs=1)
    assert float(np.trace(cov_ctx.data)) / float(np.trace(cov_er.data)) == pytest.approx(10.0, rel=1e-12)


@pytest.mark.parametrize("bad_snr", [0.0, -1.0, float("nan"), float("inf")])
def test_simulate_cortical_null_raw_rejects_invalid_snr(synth_deep_mixed, bad_snr):
    s = synth_deep_mixed
    er_seg = s.er_clean[:, :2400]
    onsets, bl, tl = dv.make_trial_grid(s.sfreq, 2400, 100, n_trials=8)
    with pytest.raises(ValueError, match="snr_rec"):
        dv.simulate_cortical_null_raw(
            s.info, s.fwd_ctx_mag, s.labels, np.ones(len(s.labels)), np.ones(len(s.labels)),
            er_seg, bad_snr, "beta", onsets, bl, tl, np.random.default_rng(11),
        )


def test_simulate_burst_raw_mixed_volume_dipole(synth_deep_mixed):
    s = synth_deep_mixed
    onsets = np.array([100, 400], dtype=int)
    ori = np.array([0.6, -0.8, 0.0], dtype=np.float64)
    raw = dv.simulate_burst_raw(s.info, s.fwd_clean, 0, 20.0, "beta", 800, onsets, 50, 60, np.random.default_rng(5), ori_unit=ori)
    wave = _expected_burst_wave(s.sfreq, 800, onsets, 50, 60, "beta", 20.0, 5)
    expected = (s.M @ s.fwd["sol"]["data"][:, 3 * s.n_cortex : 3 * s.n_cortex + 3] @ ori)[:, None] * wave[None, :]
    np.testing.assert_allclose(raw.get_data(), expected, rtol=1e-12, atol=1e-12 * np.max(np.abs(expected)))
    assert np.all(raw.get_data()[:, :150] == 0.0)


def test_simulate_burst_raw_volume_only_dipole(synth_deep_mixed):
    s = synth_deep_mixed
    onsets = np.array([100, 400], dtype=int)
    ori = np.array([0.0, 0.6, 0.8], dtype=np.float64)
    vol_src = mne.setup_volume_source_space(subject=None, pos=20.0, sphere=(0.0, 0.0, 0.0, 0.03), add_interpolator=False, verbose=False)
    fwd_vol, v_idx, _ = dv.build_omitted_structure_forward(s.info, vol_src, s.sphere, s.trans, s.M)
    raw = dv.simulate_burst_raw(s.info, fwd_vol, v_idx, 20.0, "beta", 800, onsets, 50, 60, np.random.default_rng(6), ori_unit=ori)
    wave = _expected_burst_wave(s.sfreq, 800, onsets, 50, 60, "beta", 20.0, 6)
    expected = (fwd_vol["sol"]["data"][:, 3 * v_idx : 3 * v_idx + 3] @ ori)[:, None] * wave[None, :]
    np.testing.assert_allclose(raw.get_data(), expected, rtol=1e-12, atol=1e-12 * np.max(np.abs(expected)))


def test_simulate_burst_raw_cortical_vertex(synth_deep_mixed):
    s = synth_deep_mixed
    onsets = np.array([100, 400], dtype=int)
    raw = dv.simulate_burst_raw(s.info, s.fwd_ctx_mag, 3, 20.0, "beta", 800, onsets, 50, 60, np.random.default_rng(7))
    wave = _expected_burst_wave(s.sfreq, 800, onsets, 50, 60, "beta", 20.0, 7)
    fwd_fix = mne.convert_forward_solution(s.fwd_ctx_mag, surf_ori=True, force_fixed=True, use_cps=True, copy=True, verbose=False)
    expected = fwd_fix["sol"]["data"][:, 3:4] * wave[None, :]
    np.testing.assert_allclose(raw.get_data(), expected, rtol=1e-12, atol=1e-12 * np.max(np.abs(expected)))


def test_run_null_blocks_same_seed_reproducibility(synth_deep_mixed):
    s = synth_deep_mixed
    w = (1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels)))
    res_a = dv.run_null_blocks(s.assets, subject="H01", stream="dss", band="beta", seed=42, n_null_blocks=2, cortical_weights=w)
    res_b = dv.run_null_blocks(s.assets, subject="H01", stream="dss", band="beta", seed=42, n_null_blocks=2, cortical_weights=w)
    res_c = dv.run_null_blocks(s.assets, subject="H01", stream="dss", band="beta", seed=43, n_null_blocks=2, cortical_weights=w)
    np.testing.assert_array_equal(res_a["y_null_0"], res_b["y_null_0"])
    assert res_a["scale_ctx_0"] == res_b["scale_ctx_0"]
    for m in dv.OSC_METHODS:
        np.testing.assert_array_equal(res_a["null_pooled"][m]["tau_pow"], res_b["null_pooled"][m]["tau_pow"])
    assert not np.array_equal(res_a["y_null_0"], res_c["y_null_0"])


def test_run_null_blocks_rejects_short_emptyroom(synth_deep_mixed):
    s = synth_deep_mixed
    w = (1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels)))
    with pytest.raises(ValueError, match="shorter than 64 s"):
        dv.run_null_blocks(replace(s.assets, er_clean=s.er_clean[:, :4000]), subject="H01", stream="dss", band="beta", seed=1, cortical_weights=w)


def test_load_band_assets_cp4_snr_missing_and_invalid(tmp_path):
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    with pytest.raises(FileNotFoundError, match="osc.json"):
        dv.load_band_assets(proj, "H01", "dss", "beta", cp4_dir=tmp_path / "missing_cp4")
    osc_path = tmp_path / "cp4" / "osc" / "sub-H01_proc-dss_band-beta_osc.json"
    osc_path.parent.mkdir(parents=True)
    for bad in (0.0, -2.0, "bad", None):
        osc_path.write_text(json.dumps({"snr_rec": bad}), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid snr_rec"):
            dv.load_band_assets(proj, "H01", "dss", "beta", cp4_dir=tmp_path / "cp4")


def test_full_brain_target_power_matches_direct_average():
    rng = np.random.default_rng(7)
    sig = rng.standard_normal((10, 40)) + 1j * rng.standard_normal((10, 40))
    w_s, w_v = rng.standard_normal((12, 10)), rng.standard_normal((4 + 3 * 3, 10))
    np.testing.assert_allclose(dv.full_brain_target_power(w_s, sig, n_vol=0), np.mean(np.abs(w_s @ sig) ** 2, axis=1), rtol=1e-12)
    src_v = np.mean(np.abs(w_v @ sig) ** 2, axis=1)
    expected_v = np.concatenate([src_v[:4], src_v[4:].reshape(3, 3).sum(axis=1)])
    np.testing.assert_allclose(dv.full_brain_target_power(w_v, sig, n_vol=3), expected_v, rtol=1e-12)


def test_cortical_ctf_weights_exact_and_unit_sum(synth_deep_mixed):
    s = synth_deep_mixed
    n_tot = s.n_cortex + s.n_vol
    l0 = int(s.avg_mat.getrow(0).indices[0])
    l1 = int(s.avg_mat.getrow(1).indices[0])
    res_vec = np.zeros((3 * n_tot, 3 * n_tot))
    res_vec[3 * s.n_cortex, 3 * l0], res_vec[3 * s.n_cortex + 1, 3 * l1] = 3.0, 4.0
    w_d, e_d = dv.cortical_ctf_weights(res_vec, s.fwd["src"], s.labels, {"S0": np.array([0])}, avg_mat=s.avg_mat, return_row_energy=True)
    assert (float(e_d[0]), float(w_d[0, 0]), float(w_d[0, 1])) == pytest.approx((25.0, 0.36, 0.64), abs=1e-12)
    res_sc = np.zeros((n_tot, n_tot))
    res_sc[0, l0], res_sc[0, l1] = 3.0, 4.0
    w_c, e_c = dv.cortical_ctf_weights(res_sc, s.fwd["src"], s.labels, [np.array([0])], avg_mat=s.avg_mat, return_row_energy=True)
    assert (float(e_c[0]), float(w_c[0, 0]), float(w_c[0, 1])) == pytest.approx((25.0, 0.36, 0.64), abs=1e-12)
    real_w = dv.cortical_ctf_weights(resolution_matrix(s.info, s.inv, s.fwd, s.M), s.inv["src"], s.labels, s.structures, avg_mat=s.avg_mat)
    assert real_w.shape == (len(VOLUME_LABELS), len(s.labels)) and np.all(real_w >= 0.0)
    np.testing.assert_allclose(real_w.sum(axis=1), 1.0, atol=1e-12)


def test_compute_leakage_gain_signed_fallback_and_nan():
    res = dv.compute_leakage_gain(
        np.array([-0.20, 0.30, 0.40]), np.array([5.0, -5.0]), np.array([[0.75, 0.25], [0.5, 0.5], [0.0, 0.0]]), floor_db=0.05
    )
    assert res["leakage_gain"][0] == pytest.approx(0.08, abs=1e-12)
    assert res["leakage_gain"][1] == pytest.approx(0.06, abs=1e-12)
    assert np.isnan(res["leakage_gain"][2])
    assert res["used_abs_fallback"].tolist() == [False, True, False] and res["is_nan_denom"].tolist() == [False, False, True]


@pytest.mark.parametrize("bad_deep,bad_ctx", [(np.array([np.nan]), np.array([1.0, 2.0])), (np.array([0.5]), np.array([1.0, np.inf]))])
def test_compute_leakage_gain_rejects_nonfinite_inputs(bad_deep, bad_ctx):
    with pytest.raises(ValueError, match="Non-finite"):
        dv.compute_leakage_gain(bad_deep, bad_ctx, np.array([[0.5, 0.5]]))


def test_score_injection_exact_snr_auc_fpr_and_dle():
    rng = np.random.default_rng(3)
    y_null = rng.standard_normal((4, 20))
    null_rec = {"targ_power": np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 1.0]]), "db": np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), "full_targ_power": np.array([10.0, 1.0, 1.0])}
    inj_rec = {"targ_power": np.array([[1.0, 1.0, 0.5], [1.0, 2.0, 3.0]]), "db": np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 1.0]]), "full_targ_power": np.array([11.0, 5.0, 2.0])}
    all_rr = np.array([[0.012, 0.0, 0.0], [0.005, 0.0, 0.0], [0.020, 0.0, 0.0]])
    sc = dv.score_injection(
        null_rec, inj_rec, 2.0 * y_null, y_null, target_col=1, pos_head=np.zeros(3), all_rr=all_rr, n_cortex=1,
        target_vertices=np.array([1]), targ_idx=np.arange(20).reshape(2, 10), tau_pow=np.array([2.0, 1.0, 1.0]), n_ctx_labels=1,
    )
    assert sc["inj_sensor_power_ratio"] == pytest.approx(4.0, abs=1e-12)
    assert sc["inj_sensor_snr_db"] == pytest.approx(10.0 * np.log10(4.0), abs=1e-12)
    assert sc["single_win_auc_db"] == pytest.approx(0.875, abs=1e-12)
    assert sc["deep_fpr"].tolist() == [0.5, 0.5]
    assert (sc["dle_excess_mm"], sc["dle_raw_mm"]) == pytest.approx((5.0, 12.0), abs=1e-12)
    assert sc["peak_in_target"] is True and sc["peak_in_cortex"] is False


def test_gamma_map_evoked_exact_energy_and_dle(synth_deep_mixed):
    s = synth_deep_mixed
    times = np.arange(-20, 41, dtype=np.float64) / s.sfreq
    cov_scaled = cleaned_noise(s.info, s.cov_broad, s.M)
    cov_scaled["data"] = cov_scaled["data"] / 10000.0
    all_rr = np.asarray(s.fwd["source_rr"], dtype=np.float64)
    t_idx = VOLUME_LABELS.index("Right-Cerebellum-Cortex")
    v_vol, pos = dv.select_deep_dipole(s.fwd, s.structures, "Right-Cerebellum-Cortex")
    pulse = 5e-8 * np.exp(-0.5 * (times / 0.02) ** 2)
    stc_in = mne.MixedVectorSourceEstimate(
        (np.array([1.0, 0.0, 0.0])[:, None] * pulse[None, :])[None, :, :],
        vertices=[np.array([], dtype=int), np.array([], dtype=int), np.array([int(s.fwd["src"][2]["vertno"][v_vol])], dtype=int)],
        tmin=float(times[0]), tstep=1.0 / s.sfreq,
    )
    ev = mne.simulation.simulate_evoked(s.fwd_clean, stc_in, s.info, cov=None, verbose=False)
    ref_stc = mne.inverse_sparse.gamma_map(
        ev, s.fwd_clean, cov_scaled, alpha=0.5, loose=1.0, depth=0.8, xyz_same_gamma=True,
        maxit=500, tol=1e-5, rank={"mag": s.rank}, return_residual=False, verbose=False,
    )
    res_inj = dv.run_gamma_map_evoked(
        ev, s.fwd_clean, cov_scaled, s.rank, 0.5, s.structures, all_rr, s.n_cortex,
        target_struct_idx=t_idx, pos_head=pos,
    )
    assert res_inj["active_in_target"] is True and res_inj["converged"] is True
    assert res_inj["total_energy"] == pytest.approx(float(np.sum(ref_stc.data ** 2)), rel=1e-12)
    assert int(np.argmax(res_inj["structure_energies"])) == t_idx
    assert res_inj["dle_all_mm"] == pytest.approx(0.0, abs=1e-12)
    assert res_inj["dle_vol_mm"] == pytest.approx(0.0, abs=1e-12)
    res_null = dv.run_gamma_map_evoked(ev, s.fwd_clean, cov_scaled, s.rank, 0.5, s.structures, all_rr, s.n_cortex)
    assert res_null["dle_all_mm"] is None and res_null["dle_vol_mm"] is None and res_null["active_in_target"] is None
    np.testing.assert_allclose(res_null["structure_energies"], res_inj["structure_energies"], rtol=1e-12)


def test_omitted_and_nearest_cortex_controls_exact_values(synth_deep_mixed, tmp_path):
    s = synth_deep_mixed
    vol_src = mne.setup_volume_source_space(subject=None, pos=20.0, sphere=(0.0, 0.0, 0.0, 0.03), add_interpolator=False, verbose=False)
    fwd_omit, v_omit, pos_omit = dv.build_omitted_structure_forward(s.info, vol_src, s.sphere, s.trans, s.M)
    fwd_raw = mne.make_forward_solution(s.info, trans=s.trans, src=vol_src, bem=s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False)
    np.testing.assert_allclose(fwd_omit["sol"]["data"], s.M @ fwd_raw["sol"]["data"], rtol=1e-12)

    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    w = (1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels)))
    res = dv.run_omitted_and_nearest_controls(
        proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path, seed=17,
        assets=replace(s.assets, er_clean=s.er_clean), bem=s.sphere, trans=s.trans,
        omitted_sources={name: vol_src for name in dv.OMITTED_CONTROL_STRUCTURES},
        cortical_weights=w, n_null_blocks=1,
    )
    payload = json.loads(res.outputs[0].read_text(encoding="utf-8"))
    assert len(payload["omitted_controls"]) == len(dv.OMITTED_CONTROL_STRUCTURES) * len(dv.OSC_METHODS)
    assert len(payload["nearest_cortex_controls"]) == len(dv.NEAREST_CORTEX_TARGETS) * 2 * len(dv.OSC_METHODS)
    assert all("nearest_cortex_dist_mm" not in item for item in payload["nearest_cortex_controls"])

    null_bundle = dv.run_null_blocks(s.assets, subject="H01", stream="dss", band="beta", seed=17, n_null_blocks=1, cortical_weights=w)
    omit_name = dv.OMITTED_CONTROL_STRUCTURES[0]
    ori_omit = dv.random_unit_vector(dv.child_rng(17, "H01", "dss", "beta", "omitted_ori", omit_name))
    raw_omit = dv.simulate_burst_raw(
        s.info, fwd_omit, v_omit, dv.BENCHMARK_MOMENT_NAM, "beta", null_bundle["n_sim"], null_bundle["onsets"], null_bundle["base_len"], null_bundle["targ_len"],
        dv.child_rng(17, "H01", "dss", "beta", "omitted_wave", omit_name), ori_unit=ori_omit,
    )
    rec_inj, _ = dv.inject_and_reconstruct(s.assets, null_bundle["y_null_0"], raw_omit, "beta", null_bundle["onsets"], null_bundle["base_len"], null_bundle["targ_len"], return_sig_band=False)
    ref_fpr = np.mean(rec_inj["sloreta"]["targ_power"][:, len(s.labels) :] > null_bundle["null_pooled"]["sloreta"]["tau_pow"][None, len(s.labels) :], axis=0)
    rec0 = next(r for r in payload["omitted_controls"] if r["injected_locus"] == omit_name and r["method"] == "sloreta")
    for idx_s, name_s in enumerate(VOLUME_LABELS):
        assert rec0["fpr_by_structure"][name_s] == pytest.approx(float(ref_fpr[idx_s]), abs=1e-12)
    ref_dle = float(np.linalg.norm(s.fwd["source_rr"][int(np.argmax(rec_inj["sloreta"]["full_targ_power"] - null_bundle["null_pooled"]["sloreta"]["full_targ_power"]))] - pos_omit) * 1000.0)
    assert rec0["dle_excess_mm"] == pytest.approx(ref_dle, abs=1e-12)


def test_decision_rule_requires_both_streams_and_uses_db_auc():
    v_pass = dv.evaluate_decision_rule(*_decision_rows())[0]
    assert (v_pass["verdict"], v_pass["failing_criteria"], v_pass["c5_coreg"]) == ("INTERPRETABLE", "none", "not run")
    v_ica_c2 = dv.evaluate_decision_rule(*_decision_rows(ica={"leakage_gain_med": 0.25}))[0]
    assert (v_ica_c2["verdict"], v_ica_c2["failing_criteria"]) == ("LEAKAGE_CONTROL_ONLY", "C2")
    v_dss_c1 = dv.evaluate_decision_rule(*_decision_rows(dss={"single_win_auc_db_med": 0.69, "single_win_auc_pow_med": 0.99}))[0]
    assert (v_dss_c1["verdict"], v_dss_c1["failing_criteria"]) == ("LEAKAGE_CONTROL_ONLY", "C1")
    v_c2_c4 = dv.evaluate_decision_rule(*_decision_rows(dss={"n_valid_gain": 15, "max_incoming_fpr": float("nan")}))[0]
    assert v_c2_c4["failing_criteria"] == "C2;C4"


def test_decision_rule_exploratory_thresholds_and_tolerance():
    ov = {"cohort_auc_db": 0.70 - 5e-16, "single_win_auc_db_med": 0.60, "single_win_auc_db_q25": 0.55,
          "leakage_gain_med": 0.50 + 5e-16, "dle_excess_mm_med": 20.0, "peak_in_target_n": 11,
          "peak_in_target_frac": 11.0 / 32.0, "max_incoming_fpr": 0.25}
    v_ok = dv.evaluate_decision_rule(*_decision_rows(dss=ov, ica=ov), rule=dv.EXPLORATORY_RULE, pass_label="EXPLORATORY_PASS", fail_label="EXPLORATORY_FAIL")[0]
    assert (v_ok["verdict"], v_ok["c5_coreg"]) == ("EXPLORATORY_PASS", "not run")
    v_fail = dv.evaluate_decision_rule(*_decision_rows(dss={**ov, "max_incoming_fpr": 0.25 + 1e-6}, ica=ov), rule=dv.EXPLORATORY_RULE, pass_label="EXPLORATORY_PASS", fail_label="EXPLORATORY_FAIL")[0]
    assert (v_fail["verdict"], v_fail["failing_criteria"]) == ("EXPLORATORY_FAIL", "C4")


def test_compute_centroid_distances_exact_136_pairs():
    c1, c2, c3 = np.zeros((17, 3)), np.zeros((17, 3)), np.zeros((17, 3))
    c1[1] = [0.003, 0.004, 0.0]
    c2[1] = [0.006, 0.008, 0.0]
    c3[1] = [0.015, 0.020, 0.0]
    rows = dv.compute_centroid_distances({"H01": c1, "H02": c2, "H03": c3})
    assert len(rows) == 136
    pair = next(r for r in rows if {r["structure_a"], r["structure_b"]} == {VOLUME_LABELS[0], VOLUME_LABELS[1]})
    assert (pair["centroid_dist_mm_med"], pair["centroid_dist_mm_min"], pair["centroid_dist_mm_max"], pair["centroid_dist_mm_iqr"]) == pytest.approx((10.0, 5.0, 25.0, 10.0), abs=1e-12)
    with pytest.raises(ValueError, match="centroids shape"):
        dv.compute_centroid_distances({"H01": np.zeros((5, 3))})


def test_validation_tables_exact_values_and_schema():
    s0, s1 = VOLUME_LABELS[0], VOLUME_LABELS[1]
    osc_recs = []
    for sub, g0, fb0, nd0, db_n, db_i, fpr_01, fpr_10 in (
        ("H01", 0.02, False, False, 0.1, 1.1, 0.20, 0.01),
        ("H02", 0.04, True, False, 0.2, 1.2, 0.30, 0.02),
        ("H03", 0.20, False, False, 0.4, 1.4, 0.50, 0.04),
        ("H04", float("nan"), False, True, 2.0, 3.0, 0.90, 0.20),
    ):
        null_m = {"null_db_mean": [db_n] * 17, "null_b0_db_mean": [db_n] * 17, "ctx_driver_db": [2.0] * 17,
                  "leakage_gain": [g0] + [0.1] * 16, "used_abs_fallback": [fb0] + [False] * 16, "is_nan_denom": [nd0] + [False] * 16}
        injs = []
        for s_name, f_vec in ((s0, [0.9, fpr_01] + [0.0] * 15), (s1, [fpr_10, 0.9] + [0.0] * 15)):
            injs.append({
                "structure": s_name, "locus": "centroid", "method": "sloreta", "moment_nam": 20.0,
                "inj_sensor_power_ratio": 2.0, "inj_sensor_snr_db": 3.0, "inj_db_mean": db_i,
                "single_win_auc_pow": 0.80, "single_win_auc_db": 0.75, "dle_excess_mm": 10.0, "dle_raw_mm": 12.0,
                "peak_in_target": True, "peak_in_cortex": False, "deep_fpr": f_vec, "max_cortex_fpr": 0.05, "worst_cortex_roi": "L_V1_ROI-lh",
            })
        osc_recs.append({"subject": sub, "stream": "dss", "band": "beta", "snr_rec": 5.0, "n_null_blocks": 5, "n_null_trials": 250,
                         "null": {"sloreta": null_m, "lcmv": null_m}, "injections": injs})
    gmap_recs = [{
        "subject": sub, "stream": "dss", "calls": [
            {"kind": "null", "hand": "right", "alpha": 0.5, "structure": "null", "moment_nam": 0.0, "converged": True, "n_iterations": 10, "total_energy": 10.0, "structure_energies": [e_n] + [0.0] * 16},
            {"kind": "injected", "hand": "right", "alpha": 0.5, "structure": s0, "moment_nam": 20.0, "converged": True, "n_iterations": 20, "total_energy": 20.0, "structure_energies": [5.0] + [0.0] * 16, "dle_all_mm": d_all, "dle_vol_mm": d_vol, "active_in_target": True},
        ],
    } for sub, e_n, d_all, d_vol in (("H01", 0.0, 4.0, float("nan")), ("H02", 1.0, 6.0, 6.0), ("H03", 0.0, 20.0, 14.0))]
    ctrl_recs = [{
        "subject": sub, "stream": "dss", "band": "beta",
        "omitted_controls": [{"injected_locus": "Right-VentralDC", "method": "sloreta", "dle_excess_mm": 14.0, "global_peak_structure": s0, "peak_deep_structure": s0, "fpr_by_structure": {n: (f_v if n == s0 else 0.0) for n in VOLUME_LABELS}}],
        "nearest_cortex_controls": [{"control_type": "nearest_cortex", "injected_locus": "near", "target_structure": "Left-Hippocampus", "method": "sloreta", "inj_db_mean": 1.0, "null_b0_db_mean": 0.0, "fpr_at_p95": 0.20, "dle_excess_mm": 9.0, "peak_in_target": False}],
    } for sub, f_v in (("H01", 0.10), ("H02", 0.20), ("H03", 0.90))]

    t1, t2, sp_med, _, t4, t5 = dv.build_validation_tables(osc_recs, gmap_recs, ctrl_recs)
    r1 = next(r for r in t1 if r["structure"] == s0 and r["method"] == "sloreta")
    assert r1["null_db_med"] == pytest.approx(0.3, abs=1e-12)
    assert r1["leakage_gain_med"] == pytest.approx(0.04, abs=1e-12)
    assert (r1["n_valid_gain"], r1["n_fallback_abs_denom"], r1["n_nan_denom"]) == (3, 1, 1)
    r2 = next(r for r in t2 if r["structure"] == s0 and r["method"] == "sloreta")
    assert (r2["cohort_auc_db"], r2["max_incoming_fpr"], r2["max_other_deep_fpr"]) == pytest.approx((13.0 / 16.0, 0.03, 0.40), abs=1e-12)
    assert sp_med[("sloreta", "dss", "beta", 20.0)][0, 1] == pytest.approx(0.40, abs=1e-12)
    r4 = next(r for r in t4 if r["structure"] == s0)
    assert (r4["converged_frac"], r4["null_active_frac"], r4["cohort_auc_energy"], r4["dle_all_mm_med"], r4["dle_vol_mm_med"]) == pytest.approx((1.0, 1.0 / 3.0, 1.0, 6.0, 10.0), abs=1e-12)
    r5_omit = next(r for r in t5 if r["control_type"] == "omitted_structure" and r["target_structure"] == s0)
    assert (r5_omit["cohort_auc_or_attr_frac"], r5_omit["fpr_at_p95"]) == pytest.approx((1.0, 0.20), abs=1e-12)
    assert all("fiducial_sd_mm" not in r and "mean_disp_mm" not in r for r in t5)


def _write_full_cohort_fixture(in_dir):
    s0 = VOLUME_LABELS[0]
    for d in ("osc", "gmap", "ctrl"):
        (in_dir / d).mkdir(parents=True, exist_ok=True)
    centroids = np.column_stack([np.arange(17) * 0.010, np.zeros(17), np.zeros(17)]).tolist()
    null_m = {"null_db_mean": [0.1] * 17, "null_b0_db_mean": [0.1] * 17, "ctx_driver_db": [2.0] * 17,
              "leakage_gain": [0.05] * 17, "used_abs_fallback": [False] * 17, "is_nan_denom": [False] * 17}
    injs = [{
        "structure": s_name, "locus": "centroid", "method": m, "moment_nam": 20.0,
        "inj_sensor_power_ratio": 2.0, "inj_sensor_snr_db": 3.0, "inj_db_mean": 1.5,
        "single_win_auc_pow": 0.85, "single_win_auc_db": 0.85, "dle_excess_mm": 8.0, "dle_raw_mm": 9.0,
        "peak_in_target": True, "peak_in_cortex": False, "deep_fpr": [0.9 if k == i else 0.05 for k in range(17)],
        "max_cortex_fpr": 0.02, "worst_cortex_roi": "L_V1_ROI-lh",
    } for m in dv.OSC_METHODS for i, s_name in enumerate(VOLUME_LABELS)]
    for sub in dv.ALL_SUBJECTS:
        for stream in STREAMS:
            for band in dv.DEEP_VAL_BANDS:
                osc_payload = {"subject": sub, "stream": stream, "band": band, "snr_rec": 2.0,
                               "n_null_blocks": 5, "n_null_trials": 250, "centroids_head_m": centroids,
                               "null": {m: null_m for m in dv.OSC_METHODS}, "injections": injs}
                (in_dir / "osc" / f"sub-{sub}_proc-{stream}_band-{band}_osc.json").write_text(json.dumps(osc_payload), encoding="utf-8")
            gmap_payload = {"subject": sub, "stream": stream, "calls": [
                {"kind": "null", "hand": "right", "alpha": 0.5, "structure": "null", "moment_nam": 0.0, "converged": True, "n_iterations": 10, "total_energy": 1.0, "structure_energies": [0.0] * 17},
                {"kind": "injected", "hand": "right", "alpha": 0.5, "structure": s0, "moment_nam": 20.0, "converged": True, "n_iterations": 15, "total_energy": 10.0, "structure_energies": [5.0] + [0.0] * 16, "dle_all_mm": 5.0, "dle_vol_mm": 5.0, "active_in_target": True},
            ]}
            (in_dir / "gmap" / f"sub-{sub}_proc-{stream}_gmap.json").write_text(json.dumps(gmap_payload), encoding="utf-8")
    for sub in dv.CTRL_SUBJECTS:
        for stream in STREAMS:
            for band in dv.DEEP_VAL_BANDS:
                ctrl_payload = {
                    "subject": sub, "stream": stream, "band": band,
                    "omitted_controls": [{"injected_locus": "Right-VentralDC", "method": "sloreta", "dle_excess_mm": 12.0, "global_peak_structure": s0, "peak_deep_structure": s0, "fpr_by_structure": {n: (0.2 if n == s0 else 0.0) for n in VOLUME_LABELS}}],
                    "nearest_cortex_controls": [{"control_type": "nearest_cortex", "injected_locus": "near", "target_structure": "Left-Hippocampus", "method": "sloreta", "inj_db_mean": 1.0, "null_b0_db_mean": 0.0, "fpr_at_p95": 0.15, "dle_excess_mm": 8.0, "peak_in_target": False}],
                }
                (in_dir / "ctrl" / f"sub-{sub}_proc-{stream}_band-{band}_ctrl.json").write_text(json.dumps(ctrl_payload), encoding="utf-8")


def test_aggregate_and_decide_full_cohort_writes_tables_h5_and_figures(tmp_path):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_full_cohort_fixture(in_dir)
    res = dv.aggregate_and_decide(in_dir, out_dir)
    assert res.stage == "deep_validation_aggregate"
    rep = out_dir / "report"
    for name in (
        "table1_cortex_only_null.tsv", "table2_injected_detection.tsv", "table4_gamma_map_evoked.tsv",
        "table5_literature_controls.tsv", "table6_decision_verdict.tsv", "table6b_exploratory_verdict.tsv", "table8_structure_centroid_distances.tsv",
    ):
        assert (rep / name).is_file() and (rep / name).stat().st_size > 0
    assert not (rep / "table7_compute.tsv").exists() and not list(rep.glob("table*.json"))
    with (rep / "table6_decision_verdict.tsv").open(encoding="utf-8") as handle:
        t6_rows = list(csv.DictReader(handle, delimiter="\t"))
    assert len(t6_rows) == 170 and all(r["verdict"] == "INTERPRETABLE" for r in t6_rows)
    with h5py.File(rep / "table3_spillover_matrices.h5", "r") as h:
        med = h["sloreta/dss/beta/20/fpr_median"][:]
        assert med.shape == (17, 17) and med[0, 1] == pytest.approx(0.05, abs=1e-12)
    for stem in ("fig1_cortex_only_null", "fig2_detection_curves", "fig3_beta_localisation_and_spillover", "fig4_gamma_map_evoked", "fig5_beta_literature_controls"):
        for ext in ("png", "pdf"):
            p = rep / f"{stem}.{ext}"
            assert p.is_file() and p.stat().st_size > 0


def test_aggregate_rejects_incomplete_osc(tmp_path):
    in_dir = tmp_path / "in"
    _write_full_cohort_fixture(in_dir)
    (in_dir / "osc" / "sub-H19_proc-dss_band-gamma_osc.json").unlink()
    with pytest.raises(ValueError, match=r"osc\(dss, gamma\).*H19"):
        dv.aggregate_and_decide(in_dir, tmp_path / "out")


def test_aggregate_rejects_missing_or_incomplete_gmap(tmp_path):
    in_dir = tmp_path / "in"
    _write_full_cohort_fixture(in_dir)
    (in_dir / "gmap" / "sub-H05_proc-ica_gmap.json").unlink()
    with pytest.raises(ValueError, match=r"gmap\(ica\).*H05"):
        dv.aggregate_and_decide(in_dir, tmp_path / "out")


def test_aggregate_rejects_missing_or_incomplete_ctrl(tmp_path):
    in_dir = tmp_path / "in"
    _write_full_cohort_fixture(in_dir)
    (in_dir / "ctrl" / "sub-H26_proc-dss_band-beta_ctrl.json").unlink()
    with pytest.raises(ValueError, match=r"ctrl\(dss, beta\).*H26"):
        dv.aggregate_and_decide(in_dir, tmp_path / "out")


def test_build_validation_figures_sparse_and_two_panel_fig5():
    t1, t2 = _decision_rows()
    t1[0].update({"null_db_med": 0.1, "n_fallback_abs_denom": 0})
    t2[0]["inj_sensor_power_ratio_med"] = 2.0
    t4 = [{"structure": "Right-Cerebellum-Cortex", "hand": "right", "stream": "dss", "alpha": 0.5, "moment_nam": 20.0,
           "null_active_frac": 0.1, "converged_frac": 1.0, "cohort_auc_energy": 0.9, "dle_all_mm_med": float("nan"), "active_in_target_frac": 0.8}]
    t5 = [{"control_type": "omitted_structure", "injected_locus": "Right-VentralDC", "method": "sloreta", "stream": "dss",
           "band": "beta", "target_structure": "Right-Cerebellum-Cortex", "fpr_at_p95": 0.2}]
    figs = dv.build_validation_figures([], t1, t2, {}, t4, t5)
    assert {"fig1_cortex_only_null", "fig2_detection_curves", "fig3_beta_localisation_and_spillover", "fig4_gamma_map_evoked", "fig5_beta_literature_controls"} <= set(figs)
    fig5 = figs["fig5_beta_literature_controls"]
    assert len(fig5.axes) == 2 and all("Fiducial" not in ax.get_title() for ax in fig5.axes)
    for fig in figs.values():
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=50)
        assert buf.tell() > 0
        plt.close(fig)
