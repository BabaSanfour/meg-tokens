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


def _read_tsv(path):
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    cols = lines[0].split("\t")
    return [dict(zip(cols, row.split("\t"))) for row in lines[1:]]


def test_aggregate_closed_loop_and_v5_exact(tmp_path, monkeypatch):
    from meg_tokens.cli.main import build_parser

    subs = tuple(f"H{i:02d}" for i in range(1, 9))
    monkeypatch.setattr(dcl, "ALL_SUBJECTS", subs)
    n_blocks, n_leak, n_units = 5, 2, len(dcl.DEEP_UNITS)
    u_idx = {u: i for i, u in enumerate(dcl.DEEP_UNITS)}
    inj_rows = [
        (u, mem, mom)
        for u in dcl.CLOSED_LOOP_UNITS
        for mem in dcl.MERGED_DEEP_UNITS.get(u, (u,))
        for mom in dcl.CLOSED_LOOP_MOMENTS_NAM
    ]
    n_inj, inj_pos = len(inj_rows), {row: j for j, row in enumerate(inj_rows)}

    skew_pos = np.array([0.2, 0.2, 0.2, 0.4, 0.6, 1.0, 2.0, 10.0])  # median=0.5, mean=1.825
    sym_zero = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    for s_i, sub in enumerate(subs):
        for stream in dcl.STREAMS:
            null_m, inj_m = {}, {}
            for m in dv.OSC_METHODS:
                n_s = np.full((n_blocks, n_units), sym_zero[s_i], dtype=np.float64)
                if m == "sloreta" and stream == "dss":
                    n_s[:, u_idx["Brain-Stem"]] = [skew_pos[s_i], 0.0, 0.0, 0.0, 0.0]
                    n_s[:, u_idx["Left-Cerebellum-Cortex"]] = [-skew_pos[s_i], 0.0, 0.0, 0.0, 0.0]
                if m == "lcmv" and stream == "dss":
                    for u_name in ("Brain-Stem", "Left-Thalamus-Proper", "Right-Thalamus-Proper"):
                        n_s[:, u_idx[u_name]] = 2.0
                    n_s[0, u_idx["Left-Hippocampus"]] = 2.0
                null_m[m] = {
                    "obs_db_mean": n_s + 3.0,
                    "leak_db_mean": np.broadcast_to(np.array([2.0, 4.0])[None, :, None], (n_blocks, n_leak, n_units)).copy(),
                }
                i_s = np.zeros((n_inj, n_units), dtype=np.float64)
                for u_cb in ("Left-Cerebellum-Cortex", "Right-Cerebellum-Cortex"):
                    i_s[inj_pos[(u_cb, u_cb, 20.0)], u_idx[u_cb]] = 3.0
                    i_s[inj_pos[(u_cb, u_cb, 40.0)], u_idx[u_cb]] = 6.0
                if m == "lcmv" and stream == "ica":
                    i_s[inj_pos[("Right-Cerebellum-Cortex", "Right-Cerebellum-Cortex", 20.0)], u_idx["Right-Cerebellum-Cortex"]] = 0.0
                for (u_name, mem, mom), val in (
                    (("Left-Striatum-Pallidum", "Left-Putamen", 20.0), 4.0),
                    (("Left-Striatum-Pallidum", "Left-Putamen", 40.0), 8.0),
                    (("Left-Striatum-Pallidum", "Left-Caudate", 40.0), 5.0),
                    (("Left-Striatum-Pallidum", "Left-Pallidum", 20.0), -1.0),
                    (("Left-Striatum-Pallidum", "Left-Pallidum", 40.0), -0.5),
                    (("Right-Striatum-Pallidum", "Right-Putamen", 20.0), 4.0),
                    (("Right-Striatum-Pallidum", "Right-Putamen", 40.0), 8.0),
                    (("Right-Striatum-Pallidum", "Right-Caudate", 20.0), 3.0),
                    (("Right-Striatum-Pallidum", "Right-Caudate", 40.0), 6.0),
                    (("Right-Striatum-Pallidum", "Right-Pallidum", 40.0), 4.0),
                ):
                    i_s[inj_pos[(u_name, mem, mom)], u_idx[u_name]] = val
                inj_m[m] = {
                    "obs_db_mean": i_s + 2.0,
                    "leak_db_mean": np.broadcast_to(np.array([1.0, 3.0])[None, :, None], (n_inj, n_leak, n_units)).copy(),
                }
            dv.write_hdf5_tree(
                tmp_path / "closed_loop" / f"sub-{sub}_proc-{stream}_band-beta_closedloop.h5",
                {
                    "null": null_m,
                    "injections": {
                        "unit_names": [r[0] for r in inj_rows], "member_names": [r[1] for r in inj_rows],
                        "moments_nam": np.asarray([r[2] for r in inj_rows], dtype=np.float64), **inj_m,
                    },
                },
                attrs={"snr_rec": 2.0},
            )

    labels = [
        "L_AVI_ROI-lh", "R_AVI_ROI-rh", "L_FOP4_ROI-lh", "R_FOP4_ROI-rh",
        "L_8BM_ROI-lh", "R_8BM_ROI-rh", "L_24dv_ROI-lh", "R_24dv_ROI-rh",
        "L_6ma_ROI-lh", "R_6ma_ROI-rh", "L_24dd_ROI-lh", "R_24dd_ROI-rh",
    ]
    v5_sched = [
        ("insula", "L_AVI_ROI-lh", 0, 0, 20.0), ("insula", "R_AVI_ROI-rh", 1, 1, 20.0),
        ("opercular", "op_near_L_AVI_ROI-lh", 2, 0, 20.0), ("opercular", "op_near_R_AVI_ROI-rh", 3, 1, 20.0),
        ("medial_roi", "L_8BM_ROI-lh", 4, 4, 20.0), ("medial_roi", "R_8BM_ROI-rh", 5, 5, 20.0),
        ("medial_roi", "L_24dv_ROI-lh", 6, 6, 20.0), ("medial_roi", "R_24dv_ROI-rh", 7, 7, 20.0),
        ("medial_neighbour", "L_6ma_ROI-lh", 8, 8, 20.0), ("medial_neighbour", "R_6ma_ROI-rh", 9, 9, 20.0),
        ("medial_neighbour", "L_24dd_ROI-lh", 10, 10, 20.0), ("medial_neighbour", "R_24dd_ROI-rh", 11, 11, 20.0),
    ]
    n_ctx, n_v5, n_tr = len(labels), len(v5_sched), 4
    d_io_sub = np.array([10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 100.0])  # median=17.0
    d_hemi_sub = np.array([8.0, 8.0, 9.0, 10.0, 12.0, 14.0, 16.0, 50.0])    # median=11.0
    # Split peak_in_cortex vs peak_parcel_idx == -1 across 8 subjects for L_AVI: 3 target, 2 unassigned cortex, 2 deep, 1 other parcel.
    pk_pidx_lavi = np.array([0, 0, 0, -1, -1, -1, -1, 2], dtype=np.int32)
    pk_ctx_lavi = np.array([True, True, True, True, True, False, False, True], dtype=bool)
    for s_i, sub in enumerate(subs):
        for stream in dcl.STREAMS:
            v5_m = {}
            for m in dv.OSC_METHODS:
                null_b = np.ones((n_tr * 2, n_ctx), dtype=np.float64)
                inj_b, inj_t = np.ones((n_v5, n_tr, n_ctx)), np.ones((n_v5, n_tr, n_ctx))
                inj_t[0, :, 0], inj_t[2, :, 0] = (2.0 if s_i < 6 else 1.0), 4.0  # L_AVI cohort AUC 0.875 vs op 1.0
                inj_t[1, :, 1], inj_t[3, :, 1] = 4.0, 1.0                        # R_AVI cohort AUC 1.0 vs op 0.5
                fpr = np.full((n_v5, n_ctx), 0.05)
                fpr[0, 0], fpr[2, 0], fpr[1, 1], fpr[3, 1] = 0.30, 0.45, 0.60, 0.20
                fpr[4, 5], fpr[4, 8] = 0.42, 0.19
                sw_auc = np.full(n_v5, 0.50)
                sw_auc[0], sw_auc[2], sw_auc[1], sw_auc[3] = 0.70, 0.80, 0.90, 0.55
                dle = np.full(n_v5, 12.0)
                dle[0] = 15.0 + s_i
                pk_pidx, pk_ctx = np.array([r[3] for r in v5_sched], dtype=np.int32), np.ones(n_v5, dtype=bool)
                pk_pidx[0], pk_ctx[0], pk_pidx[4] = pk_pidx_lavi[s_i], pk_ctx_lavi[s_i], (5 if s_i < 4 else 4)
                ctf_ins, ctf_med = np.zeros((2, n_ctx)), np.zeros((8, n_ctx))
                ctf_ins[0, 2], ctf_ins[0, 3], ctf_ins[0, 0] = 0.35, 0.05, 0.60
                ctf_ins[1, 3], ctf_ins[1, 1] = 0.15, 0.85
                ctf_med[1, 4], ctf_med[4, 4] = 0.28, 0.14
                v5_m[m] = {
                    "null_ctx_base_power": null_b, "null_ctx_targ_power": null_b,
                    "inj_ctx_base_power": inj_b, "inj_ctx_targ_power": inj_t,
                    "fpr_at_p95": fpr, "single_win_auc_db_target": sw_auc, "dle_excess_mm": dle,
                    "peak_parcel_idx": pk_pidx, "peak_in_cortex": pk_ctx,
                    "ctf_insula_ctx360": ctf_ins, "ctf_medial_ctx360": ctf_med,
                }
            dv.write_hdf5_tree(
                tmp_path / "v5_controls" / f"sub-{sub}_proc-{stream}_band-beta_v5controls.h5",
                {
                    "meta": {
                        "label_names": labels, "insula_parcel_idx": np.array([0, 1], dtype=np.int32),
                        "opercular_lid_parcel_idx": np.array([2, 3], dtype=np.int32),
                        "medial_all_parcel_idx": np.arange(4, 12, dtype=np.int32),
                        "inj_kind": [r[0] for r in v5_sched], "inj_name": [r[1] for r in v5_sched],
                        "inj_parcel_idx": np.array([r[2] for r in v5_sched], dtype=np.int32),
                        "target_parcel_idx": np.array([r[3] for r in v5_sched], dtype=np.int32),
                        "inj_moment_nam": np.array([r[4] for r in v5_sched], dtype=np.float64),
                        "d_ins_op_mm": np.array([d_io_sub[s_i], 14.0]),
                        "d_hemi_mm": np.array([d_hemi_sub[s_i], 10.0, 10.0, 10.0]),
                    },
                    **v5_m,
                },
                attrs={"snr_rec": 2.0},
            )

    res = dcl.aggregate_closed_loop_and_v5(tmp_path, band="beta", n_boot=500, n_perm=10000)
    rep = tmp_path / "report"
    assert len(res.outputs) == 7

    # V1 exact checks: sloreta PASS (2/190 <= 0.08, overall 18/380 <= 0.05), lcmv FAIL_UNCALIBRATED (16/190 > 0.08).
    v1 = {r["method"]: r for r in _read_tsv(rep / "cl_beta_v1_null_calibration.tsv")}
    assert (v1["sloreta"]["v1_verdict"], v1["lcmv"]["v1_verdict"]) == ("PASS", "FAIL_UNCALIBRATED")
    assert float(v1["sloreta"]["fpr"]) == pytest.approx(2.0 / 190.0, abs=1e-6)
    assert float(v1["sloreta"]["fpr_one_sided"]) == pytest.approx(1.0 / 190.0, abs=1e-6)
    assert float(v1["lcmv"]["fpr"]) == pytest.approx(16.0 / 190.0, abs=1e-6)
    assert float(v1["sloreta"]["overall_fpr"]) == pytest.approx(18.0 / 380.0, abs=1e-6)

    # V2 exact skewed-median checks: Brain-Stem (+0.1 FAIL_POSITIVE_BIAS, mean=0.365) vs Left-Cerebellum (-0.1 PASS).
    v2 = {(r["method"], r["stream"], r["unit"]): r for r in _read_tsv(rep / "cl_beta_v2_null_surplus.tsv")}
    bs, cb_l = v2[("sloreta", "dss", "Brain-Stem")], v2[("sloreta", "dss", "Left-Cerebellum-Cortex")]
    assert float(bs["surplus_med_db"]) == pytest.approx(0.1, abs=1e-6)
    assert float(bs["surplus_mean_db"]) == pytest.approx(0.365, abs=1e-6)
    assert float(bs["leak_sd_med_db"]) == pytest.approx(np.sqrt(2.0), abs=1e-5)
    assert (bs["v2_verdict"], cb_l["v2_verdict"]) == ("FAIL_POSITIVE_BIAS", "PASS")
    assert float(cb_l["surplus_med_db"]) == pytest.approx(-0.1, abs=1e-6)

    # V3 & V4 checks + merged striatopallidal per-member and worst-of-three.
    v3 = {r["method"]: r for r in _read_tsv(rep / "cl_beta_v3_verdict.tsv")}
    assert (v3["sloreta"]["v3_verdict"], v3["lcmv"]["v3_verdict"]) == ("PASS", "FAIL_POSITIVE_CONTROL")
    assert (float(v3["lcmv"]["cb_min_det_20"]), float(v3["lcmv"]["cb_min_det_40"])) == pytest.approx((0.0, 1.0), abs=1e-12)

    v34 = {
        (r["method"], r["stream"], r["unit"], r["member"], float(r["moment_nam"])): r
        for r in _read_tsv(rep / "cl_beta_v3_v4_sensitivity.tsv")
    }
    assert v34[("sloreta", "dss", "Left-Striatum-Pallidum", "Left-Putamen", 20.0)]["q80_nam"] == "20.0"
    assert v34[("sloreta", "dss", "Left-Striatum-Pallidum", "Left-Caudate", 40.0)]["q80_nam"] == "40.0"
    w_l40 = v34[("sloreta", "dss", "Left-Striatum-Pallidum", "worst_of_three", 40.0)]
    assert (w_l40["q80_nam"], w_l40["worst_member"], w_l40["v4_flag"]) == (">40", "Left-Pallidum", "UNDERPOWERED")
    assert (float(w_l40["detection_rate"]), float(w_l40["surplus_med_db"])) == pytest.approx((0.0, -0.5), abs=1e-12)
    w_r20 = v34[("sloreta", "dss", "Right-Striatum-Pallidum", "worst_of_three", 20.0)]
    assert (w_r20["q80_nam"], w_r20["worst_member"], w_r20["v4_flag"]) == ("40.0", "Right-Pallidum", "UNDERPOWERED")

    # V5 exact summary (separate peak_in_cortex vs peak_parcel_idx == -1), verdict, and medial spillover.
    v5_sum = {
        (r["method"], r["stream"], r["kind"], r["target_parcel"]): r
        for r in _read_tsv(rep / "v5_beta_buried_cortex_summary.tsv")
    }
    lavi = v5_sum[("sloreta", "dss", "insula", "L_AVI_ROI-lh")]
    assert float(lavi["cohort_auc_db"]) == pytest.approx(0.875, abs=1e-12)
    assert float(lavi["dle_excess_mm_med"]) == pytest.approx(18.5, abs=1e-12)
    assert float(lavi["peak_in_target_frac"]) == pytest.approx(3.0 / 8.0, abs=1e-12)
    assert float(lavi["peak_cortex_unassigned_frac"]) == pytest.approx(2.0 / 8.0, abs=1e-12)
    assert float(lavi["peak_in_deep_frac"]) == pytest.approx(2.0 / 8.0, abs=1e-12)
    assert (float(lavi["d_ins_op_mm_med"]), float(lavi["opercular_ctf_frac_med"])) == pytest.approx((17.0, 0.40), abs=1e-12)

    v5_ins = {(r["method"], r["stream"], r["target_parcel"]): r for r in _read_tsv(rep / "v5_beta_insula_verdict.tsv")}
    assert (v5_ins[("sloreta", "dss", "L_AVI_ROI-lh")]["v5_verdict"], v5_ins[("sloreta", "dss", "R_AVI_ROI-rh")]["v5_verdict"]) == (
        "REQUIRES_LEAVE_ROI_OUT", "SEPARABLE",
    )

    v5_med = {
        (r["method"], r["stream"], r["inj_parcel"], r["measured_parcel"]): r
        for r in _read_tsv(rep / "v5_beta_medial_spillover.tsv")
    }
    hom = v5_med[("sloreta", "dss", "L_8BM_ROI-lh", "R_8BM_ROI-rh")]
    assert hom["relation"] == "contralateral_homologue"
    assert (float(hom["fpr_at_p95_med"]), float(hom["ctf_weight_med"]), float(hom["peak_in_measured_frac"]), float(hom["d_hemi_mm_med"])) == pytest.approx(
        (0.42, 0.28, 0.50, 11.0), abs=1e-12,
    )
    nbr = v5_med[("sloreta", "dss", "L_8BM_ROI-lh", "L_6ma_ROI-lh")]
    assert (nbr["relation"], nbr["d_hemi_mm_med"]) == ("neighbour", "NaN")
    assert (float(nbr["fpr_at_p95_med"]), float(nbr["ctf_weight_med"])) == pytest.approx((0.19, 0.14), abs=1e-12)

    # Monte Carlo sign-flip branch, incomplete cohort / empty directory errors, and CLI aggregate-blind wiring.
    p_mc_two, p_mc_one = dcl._sign_flip_pvalues(np.ones(8), 100, dv.child_rng(7, "mc"))
    assert 0.0 < p_mc_one <= p_mc_two < 0.05
    (tmp_path / "closed_loop" / "sub-H08_proc-ica_band-beta_closedloop.h5").unlink()
    with pytest.raises(ValueError, match="Incomplete blind validation cohort"):
        dcl.aggregate_closed_loop_and_v5(tmp_path, band="beta")
    with pytest.raises(ValueError, match="No closed_loop or v5_controls"):
        dcl.aggregate_closed_loop_and_v5(tmp_path / "empty", band="beta")
    parsed = build_parser().parse_args(
        ["--config", "p.toml", "meg", "deep-validation", "aggregate-blind", "--band", "beta", "--out-dir", str(tmp_path)]
    )
    assert (parsed.mode, parsed.band) == ("aggregate-blind", "beta")
