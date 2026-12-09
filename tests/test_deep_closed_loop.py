"""Core contract tests for meg_tokens.workflows.deep_closed_loop."""

from __future__ import annotations

from dataclasses import replace

import h5py
import mne
import numpy as np
import pytest

from meg_tokens.io import DerivativeLayout
from meg_tokens.meg.sources import VOLUME_LABELS
from meg_tokens.workflows import deep_closed_loop as dcl
from meg_tokens.workflows import deep_validation as dv


# 1. Closed-loop isolation (LH/RH patterns, oracle match on w_hat, differs from w_true, layout-invariant, recording-sensitive)
def test_closed_loop_isolation(synth_deep_mixed, tmp_path):
    s = synth_deep_mixed
    is_lh = np.array([lbl.hemi == "lh" for lbl in s.labels])
    w_a = (np.where(is_lh, 1e-9, 1e-11), np.where(is_lh, 4e-9, 1e-11))
    w_b = (np.where(is_lh, 1e-11, 1e-9), np.where(is_lh, 1e-11, 4e-9))

    def _layout(sub_dir, wb, wt):
        lay = DerivativeLayout(sub_dir, task="tokens")
        for lock, w in (("go", wb), ("enter", wt)):
            arr = np.full((1, 1, 377, 6), 1e-22)
            arr[0, 0, : len(w), :] = (w ** 2)[:, None]
            p = lay.band_power_means(subject="H01", stream="dss", lock=lock)
            p.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(p, "w") as h:
                h.create_dataset("bands", data=np.array([b"beta"]))
                h.create_dataset("times", data=np.linspace(-0.5, 0.0, 6))
                h.create_dataset("condition_n", data=np.array([10]))
                h.create_dataset("condition_power", data=arr)
        return lay

    lay_a, lay_b = _layout(tmp_path / "a", *w_a), _layout(tmp_path / "b", *w_b)
    onsets, bl, tl = dv.make_trial_grid(s.sfreq, s.er_clean.shape[1], 100)
    raw_a, _ = dv.simulate_cortical_null_raw(s.info, s.fwd_ctx_mag, s.labels, *w_a, s.er_clean, 1.8, "beta", onsets, bl, tl, np.random.default_rng(101))
    raw_b, _ = dv.simulate_cortical_null_raw(s.info, s.fwd_ctx_mag, s.labels, *w_b, s.er_clean, 1.8, "beta", onsets, bl, tl, np.random.default_rng(101))
    er_seeds, sim_seeds = (11, 12), (21, 22)

    def _run(raw, lay):
        return dcl.run_closed_loop_recording(
            raw, replace(s.assets, layout=lay), band="beta", onsets=onsets, base_len=bl, targ_len=tl,
            leak_er_rngs=[np.random.default_rng(k) for k in er_seeds],
            leak_rngs=[np.random.default_rng(k) for k in sim_seeds],
        )

    out_a, out_a_alt, out_b = _run(raw_a, lay_a), _run(raw_a, lay_b), _run(raw_b, lay_b)
    snr_a, snr_a_raw = dv.recorded_band_snr(raw_a, mne.io.RawArray(s.er_clean, s.info.copy(), verbose=False), "beta")
    assert (out_a["snr_meas"], out_a["snr_meas_raw"]) == pytest.approx((snr_a, snr_a_raw), abs=1e-12)

    def _oracle(wb, wt):
        out = {m: [] for m in dv.OSC_METHODS}
        for es, ss in zip(er_seeds, sim_seeds):
            er = dcl.phase_randomised_emptyroom(s.er_clean, s.er_clean.shape[1], np.random.default_rng(es))
            raw_l, _ = dv.simulate_cortical_null_raw(s.info, s.fwd_ctx_mag, s.labels, wb, wt, er, snr_a, "beta", onsets, bl, tl, np.random.default_rng(ss))
            rec = dv.reconstruct_oscillatory(raw_l, s.assets, "beta", onsets, bl, tl)
            for m in dv.OSC_METHODS:
                out[m].append(dcl.extract_deep_unit_metrics(rec[m], len(s.labels), s.structures)[2].mean(axis=0))
        return {m: np.asarray(rows) for m, rows in out.items()}

    ref_hat, ref_true = _oracle(out_a["w_base_hat"], out_a["w_targ_hat"]), _oracle(*w_a)
    np.testing.assert_array_equal(out_a["w_base_hat"], out_a_alt["w_base_hat"])
    np.testing.assert_array_equal(out_a["w_targ_hat"], out_a_alt["w_targ_hat"])
    assert not np.allclose(out_a["w_targ_hat"], out_b["w_targ_hat"])
    for m in dv.OSC_METHODS:
        np.testing.assert_allclose(out_a["methods"][m]["leak_db_mean"], ref_hat[m], rtol=1e-12)
        assert float(np.max(np.abs(out_a["methods"][m]["leak_db_mean"] - ref_true[m]))) > 1e-2
        np.testing.assert_array_equal(out_a["methods"][m]["leak_db_mean"], out_a_alt["methods"][m]["leak_db_mean"])
        assert not np.allclose(out_a["methods"][m]["leak_db_mean"], out_b["methods"][m]["leak_db_mean"])

    raw_hi = mne.io.RawArray(2.0 * raw_a.get_data(), s.info.copy(), verbose=False)
    out_hi = _run(raw_hi, lay_a)
    assert out_hi["snr_meas"] > out_a["snr_meas"] and out_hi["snr_meas_raw"] > out_a["snr_meas_raw"]


# 16. Step 2b: phase-randomised empty-room surrogate
def test_phase_randomised_emptyroom_preserves_spectrum_and_cov():
    rng = np.random.default_rng(7)
    mix = np.array([[1.0, 0.4, -0.2, 0.1], [0.3, 1.2, 0.5, -0.3], [-0.5, 0.2, 0.9, 0.6], [0.2, -0.4, 0.3, 1.1]])
    er = mix @ rng.standard_normal((4, 256)) + np.array([[1.0], [-2.0], [0.5], [3.0]])
    s1 = dcl.phase_randomised_emptyroom(er, 256, np.random.default_rng(1))
    s2 = dcl.phase_randomised_emptyroom(er, 256, np.random.default_rng(2))
    s1_crop = dcl.phase_randomised_emptyroom(er, 128, np.random.default_rng(1))
    np.testing.assert_allclose(np.abs(np.fft.rfft(s1, axis=1)), np.abs(np.fft.rfft(er, axis=1)), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.cov(s1), np.cov(er), rtol=1e-10, atol=1e-10)
    assert not np.allclose(s1, s2)
    np.testing.assert_array_equal(s1_crop, s1[:, :128])


# 17. Step 2c: vertex-weighted striatopallidal unit power (members of unequal sizes)
def test_extract_deep_unit_metrics_vertex_weighted():
    n_ctx = 4
    base, targ = np.ones((2, n_ctx + 17)), np.ones((2, n_ctx + 17))
    structures = {name: np.arange(2) for name in VOLUME_LABELS}
    for name, n_v, bv, tv in (("Left-Pallidum", 1, 2.0, 4.0), ("Left-Caudate", 3, 6.0, 18.0), ("Left-Putamen", 6, 10.0, 100.0)):
        col = n_ctx + VOLUME_LABELS.index(name)
        base[:, col], targ[:, col], structures[name] = bv, tv, np.arange(n_v)
    base[:, n_ctx + VOLUME_LABELS.index("Left-Accumbens-area")] = 999.0
    rec_m = {"base_power": base, "targ_power": targ, "db": 10.0 * np.log10(targ / base)}
    ub, ut, udb = dcl.extract_deep_unit_metrics(rec_m, n_ctx, structures)
    l_idx, r_idx = dcl.DEEP_UNITS.index("Left-Striatum-Pallidum"), dcl.DEEP_UNITS.index("Right-Striatum-Pallidum")
    np.testing.assert_allclose(ub[:, l_idx], 8.0, rtol=1e-12)
    np.testing.assert_allclose(ut[:, l_idx], 65.8, rtol=1e-12)
    np.testing.assert_allclose(udb[:, l_idx], 10.0 * np.log10(65.8 / 8.0), rtol=1e-12)
    np.testing.assert_allclose(udb[:, r_idx], 0.0, atol=1e-12)


# 18. Compact check_blind_outputs counter test on HDF5 files
def test_check_blind_outputs_counters(tmp_path, monkeypatch):
    monkeypatch.setattr(dcl, "ALL_SUBJECTS", ("H01", "H02", "H03", "H04"))
    monkeypatch.setattr(dcl, "STREAMS", ("dss",))
    cl_dir = tmp_path / "closed_loop"
    cl_dir.mkdir()
    for sub, snr, vals in (("H01", 1.0, [1.0, 2.0]), ("H02", 2.0, [1.0, np.nan]), ("H03", 10.0, [1.0, np.inf])):
        with h5py.File(cl_dir / f"sub-{sub}_proc-dss_band-beta_closedloop.h5", "w") as h:
            h.attrs["snr_rec"] = snr
            h.create_dataset("x", data=np.array(vals))
    rep = dcl.check_blind_outputs(tmp_path, band="beta")
    cl, v5 = rep["closed_loop"], rep["v5_controls"]
    assert (cl["present"], cl["missing"], cl["n_nan"], cl["n_inf"]) == (3, 1, 1, 1)
    assert (cl["snr_rec_min"], cl["snr_rec_median"], cl["snr_rec_max"]) == pytest.approx((1.0, 2.0, 10.0), abs=1e-12)
    assert (v5["present"], v5["missing"], v5["n_nan"], v5["n_inf"]) == (0, 4, 0, 0)
    assert (v5["snr_rec_min"], v5["snr_rec_median"], v5["snr_rec_max"]) == (None, None, None)
