"""Contract tests for meg_tokens.workflows.deep_closed_loop."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import h5py
import mne
import numpy as np
import pytest

from meg_tokens.meg.sources import VOLUME_LABELS
from meg_tokens.workflows import deep_closed_loop as dcl
from meg_tokens.workflows import deep_validation as dv


def test_closed_loop_isolation(synth_deep_mixed):
    s = synth_deep_mixed
    is_lh = np.array([lbl.hemi == "lh" for lbl in s.labels])
    w_a = (np.where(is_lh, 1e-9, 1e-11), np.where(is_lh, 4e-9, 1e-11))
    w_b = (np.where(is_lh, 1e-11, 1e-9), np.where(is_lh, 1e-11, 4e-9))
    onsets, bl, tl = dv.make_trial_grid(s.sfreq, s.er_clean.shape[1], 100)
    raw_a, _ = dv.simulate_cortical_null_raw(s.info, s.fwd_ctx_mag, s.labels, *w_a, s.er_clean, 1.8, "beta", onsets, bl, tl, np.random.default_rng(101))
    raw_b, _ = dv.simulate_cortical_null_raw(s.info, s.fwd_ctx_mag, s.labels, *w_b, s.er_clean, 1.8, "beta", onsets, bl, tl, np.random.default_rng(101))
    er_seeds, sim_seeds = (11, 12), (21, 22)
    poison_lay = SimpleNamespace(band_power_means=lambda **kw: (_ for _ in ()).throw(AssertionError("layout read")))
    def _run(raw, lay):
        return dcl.run_closed_loop_recording(raw, replace(s.assets, layout=lay), band="beta", onsets=onsets, base_len=bl, targ_len=tl,
                                             leak_er_rngs=[np.random.default_rng(k) for k in er_seeds], leak_rngs=[np.random.default_rng(k) for k in sim_seeds])
    out_a, out_a_alt, out_b = _run(raw_a, None), _run(raw_a, poison_lay), _run(raw_b, poison_lay)
    def _oracle(wb, wt):
        out = {m: [] for m in dv.OSC_METHODS}
        for es, ss in zip(er_seeds, sim_seeds):
            er = dcl.phase_randomised_emptyroom(s.er_clean, s.er_clean.shape[1], np.random.default_rng(es))
            rec = dv.reconstruct_oscillatory(dv.simulate_cortical_null_raw(s.info, s.fwd_ctx_mag, s.labels, wb, wt, er, 1.8, "beta", onsets, bl, tl, np.random.default_rng(ss))[0], s.assets, "beta", onsets, bl, tl)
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


def test_closed_loop_w_hat_exact(synth_deep_mixed, monkeypatch):
    s, n_ctx = synth_deep_mixed, len(synth_deep_mixed.labels)
    sl_b, sl_t = np.vstack([np.full(n_ctx + 17, 1.0), np.full(n_ctx + 17, 7.0)]), np.vstack([np.full(n_ctx + 17, 16.0), np.full(n_ctx + 17, 34.0)])
    sl_b[:, 1], sl_t[:, 1], lc_p = [9.0, 9.0], [0.0, 2.0], np.full_like(sl_b, 999.0)
    fake_rec = dict(sloreta=dict(base_power=sl_b, targ_power=sl_t, db=np.zeros_like(sl_b)), lcmv=dict(base_power=lc_p, targ_power=lc_p, db=np.zeros_like(lc_p), imag_ratio=0.0))
    for attr, fn in (("reconstruct_oscillatory", lambda *a, **kw: fake_rec), ("phase_randomised_emptyroom", lambda er, n, rng: er[:, :n]), ("simulate_cortical_null_raw", lambda *a, **kw: (a[0], 1.0))):
        monkeypatch.setattr(dcl, attr, fn)
    out = dcl.run_closed_loop_recording(SimpleNamespace(n_times=200), s.assets, band="beta", onsets=np.array([0]), base_len=10, targ_len=10,
                                        leak_er_rngs=[np.random.default_rng(0)], leak_rngs=[np.random.default_rng(1)])
    exp_b, exp_t = np.full(n_ctx, 2.0), np.full(n_ctx, 5.0)
    exp_b[1], exp_t[1] = 3.0, 1.0
    np.testing.assert_allclose(out["w_base_hat"], exp_b, rtol=1e-12, atol=0)
    np.testing.assert_allclose(out["w_targ_hat"], exp_t, rtol=1e-12, atol=0)


def test_run_closed_loop_subject_band_exact(synth_deep_mixed, tmp_path, monkeypatch):
    s = synth_deep_mixed
    n_ctx, n_mag, n_sim = len(s.labels), len(s.info.ch_names), int(round(64.0 * s.sfreq))
    zero_raw, seen_tags = mne.io.RawArray(np.zeros((n_mag, n_sim)), s.info.copy(), verbose=False), []
    stub_m = dict(obs_base_power=np.ones((2, 19)), obs_targ_power=np.full((2, 19), 2.0), obs_db_mean=np.full(19, 3.0),
                  leak_base_power=np.ones((1, 2, 19)), leak_targ_power=np.ones((1, 2, 19)), leak_db_mean=np.zeros((1, 19)))
    stub_rec = dict(w_base_hat=np.ones(n_ctx), w_targ_hat=np.ones(n_ctx), scale_ctx_leak=np.ones(1), lcmv_imag_ratio_max=0.01, methods={m: stub_m for m in dv.OSC_METHODS})
    for attr, fn in (("load_band_assets", lambda *a, **kw: s.assets), ("cortical_task_weights", lambda *a, **kw: (np.ones(n_ctx), np.ones(n_ctx))),
                     ("DEFAULT_N_NULL_BLOCKS", 1), ("DEFAULT_R_LEAK", 1), ("child_rng", lambda b, *t: (seen_tags.append(t), dv.child_rng(b, *t))[1]),
                     ("phase_randomised_emptyroom", lambda er, n, rng: np.zeros((n_mag, n))), ("simulate_cortical_null_raw", lambda *a, **kw: (zero_raw, 1.5)),
                     ("simulate_burst_raw", lambda *a, **kw: zero_raw), ("run_closed_loop_recording", lambda *a, **kw: stub_rec)):
        monkeypatch.setattr(dcl, attr, fn)
    res = dcl.run_closed_loop_subject_band(SimpleNamespace(), subject="H01", stream="dss", band="beta", out_dir=tmp_path)
    exp_tags = [("H01", "dss", "beta", "er_surrogate", "cl_null", 0, "obs"), ("H01", "dss", "beta", "cl_null_obs", 0),
                ("H01", "dss", "beta", "er_surrogate", "cl_null", 0, "leak", 0), ("H01", "dss", "beta", "cl_null_leak", 0, 0)]
    exp_rows = []
    for unit in dcl.CLOSED_LOOP_UNITS:
        for member in dcl.MERGED_DEEP_UNITS.get(unit, (unit,)):
            tag = unit if member == unit else f"cl_inj_{unit}_{member}"
            exp_tags.append(("H01", "dss", "beta", "cl_inj_ori", tag))
            for q in dcl.CLOSED_LOOP_MOMENTS_NAM:
                exp_tags.extend([("H01", "dss", "beta", "cl_inj_wave", tag, float(q)), ("H01", "dss", "beta", "er_surrogate", "cl_inj", tag, float(q), 0), ("H01", "dss", "beta", "cl_inj_leak", tag, float(q), 0)])
                exp_rows.append((unit, member, float(q)))
    assert seen_tags == exp_tags and len(exp_rows) == 18
    with h5py.File(res.outputs[0], "r") as h:
        assert (h.attrs["subject"], h.attrs["stream"], h.attrs["band"], float(h.attrs["snr_rec"])) == ("H01", "dss", "beta", pytest.approx(1.8, abs=1e-12))
        got_rows = list(zip(h["injections/unit_names"].asstr()[:], h["injections/member_names"].asstr()[:], h["injections/moments_nam"][:].tolist()))
        assert got_rows == exp_rows and sum(u == "Left-Striatum-Pallidum" for u, _, _ in got_rows) == 6 and sum(u == "Right-Striatum-Pallidum" for u, _, _ in got_rows) == 6
        for m in dv.OSC_METHODS:
            assert h[f"null/{m}/obs_db_mean"].shape == (1, 19) and h[f"null/{m}/leak_db_mean"].shape == (1, 1, 19)
            assert h[f"injections/{m}/obs_db_mean"].shape == (18, 19) and h[f"injections/{m}/leak_db_mean"].shape == (18, 1, 19)
            assert h[f"injections/{m}/obs_targ_power"].shape == (18, 2, 19) and h[f"injections/{m}/leak_base_power"].shape == (18, 1, 2, 19)


def test_v5_parcels_and_nearest_opercular_vertex(synth_deep_mixed):
    rev_labels = list(reversed(synth_deep_mixed.labels))
    idx_of, v5 = {lbl.name: i for i, lbl in enumerate(rev_labels)}, dcl.resolve_v5_parcels(rev_labels)
    assert v5["insula_names"] == ["L_AVI_ROI-lh", "R_AVI_ROI-rh", "L_AAIC_ROI-lh", "R_AAIC_ROI-rh", "L_MI_ROI-lh", "R_MI_ROI-rh"]
    assert v5["insula_idx"].tolist() == [idx_of[n] for n in v5["insula_names"]] and v5["medial_all_idx"].tolist() == [idx_of[n] for n in v5["medial_all_names"]]
    assert (len(v5["opercular_lid_idx"]), len(v5["medial_roi_idx"]), len(v5["medial_all_idx"])) == (20, 8, 16)
    all_rr = np.array([[0.0, 0.0, 0.0], [0.010, 0.0, 0.0], [0.003, 0.004, 0.0], [0.0, 0.006, 0.0]])
    v_op, p_idx, pos, dist_mm = dcl.select_nearest_opercular_vertex(all_rr, np.zeros(3), np.array([1, 2, 3]), np.array([10, 11, 22, 33]))
    assert (v_op, p_idx) == (2, 22) and dist_mm == pytest.approx(5.0, abs=1e-12)
    np.testing.assert_allclose(pos, [0.003, 0.004, 0.0], atol=1e-12)


def test_phase_randomised_emptyroom_preserves_spectrum_and_cov():
    mix = np.array([[1.0, 0.4, -0.2, 0.1], [0.3, 1.2, 0.5, -0.3], [-0.5, 0.2, 0.9, 0.6], [0.2, -0.4, 0.3, 1.1]])
    er = mix @ np.random.default_rng(7).standard_normal((4, 256)) + np.array([[1.0], [-2.0], [0.5], [3.0]])
    s1, s2 = dcl.phase_randomised_emptyroom(er, 256, np.random.default_rng(1)), dcl.phase_randomised_emptyroom(er, 256, np.random.default_rng(2))
    np.testing.assert_allclose(np.abs(np.fft.rfft(s1, axis=1)), np.abs(np.fft.rfft(er, axis=1)), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.cov(s1), np.cov(er), rtol=1e-10, atol=1e-10)
    assert not np.allclose(s1, s2)
    np.testing.assert_array_equal(dcl.phase_randomised_emptyroom(er, 128, np.random.default_rng(1)), s1[:, :128])


def test_extract_deep_unit_metrics_vertex_weighted():
    n_ctx, base, targ = 4, np.ones((2, 21)), np.ones((2, 21))
    structures = {name: np.arange(2) for name in VOLUME_LABELS}
    for name, n_v, bv, tv in (("Left-Pallidum", 1, 2.0, 4.0), ("Left-Caudate", 3, 6.0, 18.0), ("Left-Putamen", 6, 10.0, 100.0)):
        col = n_ctx + VOLUME_LABELS.index(name)
        base[:, col], targ[:, col], structures[name] = bv, tv, np.arange(n_v)
    base[:, n_ctx + VOLUME_LABELS.index("Left-Accumbens-area")] = 999.0
    ub, ut, udb = dcl.extract_deep_unit_metrics(dict(base_power=base, targ_power=targ, db=10.0 * np.log10(targ / base)), n_ctx, structures)
    l_idx, r_idx = dcl.DEEP_UNITS.index("Left-Striatum-Pallidum"), dcl.DEEP_UNITS.index("Right-Striatum-Pallidum")
    np.testing.assert_allclose(ub[:, l_idx], 8.0, rtol=1e-12)
    np.testing.assert_allclose(ut[:, l_idx], 65.8, rtol=1e-12)
    np.testing.assert_allclose(udb[:, l_idx], 10.0 * np.log10(65.8 / 8.0), rtol=1e-12)
    np.testing.assert_allclose(udb[:, r_idx], 0.0, atol=1e-12)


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
    assert (cl["present"], cl["missing"], cl["n_nan"], cl["n_inf"]) == (3, 1, 1, 1) and (v5["present"], v5["missing"], v5["n_nan"], v5["n_inf"]) == (0, 4, 0, 0)
    assert (cl["snr_rec_min"], cl["snr_rec_median"], cl["snr_rec_max"]) == pytest.approx((1.0, 2.0, 10.0), abs=1e-12) and (v5["snr_rec_min"], v5["snr_rec_median"], v5["snr_rec_max"]) == (None, None, None)
