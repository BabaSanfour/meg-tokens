"""Contract tests for meg_tokens.workflows.deep_validation."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import mne
import numpy as np
import pytest
from scipy import signal

from meg_tokens.core import STREAMS
from meg_tokens.io import DerivativeLayout
from meg_tokens.meg.band_power import BANDS, band_passed
from meg_tokens.meg.sources import DEPTH, LOOSE, VOLUME_LABELS, cleaned_forward, cleaned_noise, resolution_matrix, valid_sample_mask
from meg_tokens.workflows import deep_validation as dv


def _inj(sn, method, deep_fpr, db=1.5, sw_db=0.85, dle=8.0):
    return dict(structure=sn, locus="centroid", method=method, moment_nam=20.0, inj_sensor_power_ratio=2.0,
                inj_sensor_snr_db=3.0, inj_db_mean=db, single_win_auc_pow=0.85, single_win_auc_db=sw_db,
                dle_excess_mm=dle, dle_raw_mm=dle + 1.0, peak_in_target=True, peak_in_cortex=False,
                deep_fpr=deep_fpr, max_cortex_fpr=0.05, worst_cortex_roi="L_V1_ROI-lh")


def _null_m(db=0.1, g0=0.05, fb0=False, nd0=False):
    return dict(null_db_mean=[db] * 17, null_b0_db_mean=[db] * 17, ctx_driver_db=[2.0] * 17,
                leakage_gain=[g0] + [0.1] * 16, used_abs_fallback=[fb0] + [False] * 16, is_nan_denom=[nd0] + [False] * 16)


def _ctrl_rec(sub, st, band, fv=0.2):
    s0 = VOLUME_LABELS[0]
    return dict(subject=sub, stream=st, band=band,
                omitted_controls=[dict(injected_locus="Right-VentralDC", method="sloreta", dle_excess_mm=14.0, global_peak_structure=s0, peak_deep_structure=s0, fpr_by_structure={n: (fv if n == s0 else 0.0) for n in VOLUME_LABELS})],
                nearest_cortex_controls=[dict(control_type="nearest_cortex", injected_locus="near", target_structure="Left-Hippocampus", method="sloreta", inj_db_mean=1.0, null_b0_db_mean=0.0, fpr_at_p95=0.2, dle_excess_mm=9.0, peak_in_target=False)])


def test_decision_rule_five_cases():
    b1 = dict(structure="Right-Cerebellum-Cortex", method="sloreta", band="beta", n_subjects=32, leakage_gain_med=0.05, n_valid_gain=32)
    b2 = dict(structure="Right-Cerebellum-Cortex", locus="centroid", method="sloreta", band="beta", moment_nam=20.0, n_subjects=32,
              inj_sensor_power_ratio_med=2.0, cohort_auc_db=0.90, single_win_auc_pow_med=0.85, single_win_auc_db_med=0.85,
              single_win_auc_db_q25=0.75, dle_excess_mm_med=8.0, peak_in_target_n=24, peak_in_target_frac=0.75, max_incoming_fpr=0.05, max_other_deep_fpr=0.95)
    def _eval(dss=None, ica=None, **kw):
        t1 = [{**b1, "stream": s, **{k: v for k, v in (ov or {}).items() if k in b1}} for s, ov in (("dss", dss), ("ica", ica))]
        t2 = [{**b2, "stream": s, **{k: v for k, v in (ov or {}).items() if k in b2}} for s, ov in (("dss", dss), ("ica", ica))]
        return dv.evaluate_decision_rule(t1, t2, **kw)[0]
    v1, v2 = _eval(), _eval(ica={"leakage_gain_med": 0.25})
    assert (v1["verdict"], v1["failing_criteria"], v1["c5_coreg"]) == ("PASSES_C1_C4_C5_NOT_RUN", "none", "not run")
    assert (v2["verdict"], v2["failing_criteria"]) == ("LEAKAGE_CONTROL_ONLY", "C2")
    v3 = _eval(dss={"single_win_auc_db_med": 0.69, "single_win_auc_pow_med": 0.99})
    assert (v3["verdict"], v3["failing_criteria"]) == ("LEAKAGE_CONTROL_ONLY", "C1")
    assert _eval(dss={"n_valid_gain": 15, "max_incoming_fpr": float("nan")})["failing_criteria"] == "C2;C4"
    ov = dict(cohort_auc_db=0.70 - 5e-16, single_win_auc_db_med=0.60, single_win_auc_db_q25=0.55, leakage_gain_med=0.50 + 5e-16,
              dle_excess_mm_med=20.0, peak_in_target_n=11, peak_in_target_frac=11.0 / 32.0, max_incoming_fpr=0.25)
    ex = dict(rule=dv.EXPLORATORY_RULE, pass_label="EXPLORATORY_PASS", fail_label="EXPLORATORY_FAIL")
    v5_no = _eval({**ov, "max_incoming_fpr": 0.25 + 1e-6}, ov, **ex)
    assert (_eval(ov, ov, **ex)["verdict"], v5_no["verdict"], v5_no["failing_criteria"]) == ("EXPLORATORY_PASS", "EXPLORATORY_FAIL", "C4")


def test_cortical_ctf_weights_exact(synth_deep_mixed):
    s = synth_deep_mixed
    n_tot, l0, l1 = s.n_cortex + s.n_vol, int(s.avg_mat.getrow(0).indices[0]), int(s.avg_mat.getrow(1).indices[0])
    rv, rs = np.zeros((3 * n_tot, 3 * n_tot)), np.zeros((n_tot, n_tot))
    rv[3 * s.n_cortex, 3 * l0], rv[3 * s.n_cortex + 1, 3 * l1], rs[0, l0], rs[0, l1] = 3.0, 4.0, 3.0, 4.0
    for mat, grp in ((rv, [[s.n_cortex]]), (rs, [[0]])):
        w, e = dv.cortical_ctf_weights(mat, s.fwd["src"], s.labels, grp, s.avg_mat)
        assert (float(e[0]), float(w[0, 0]), float(w[0, 1])) == pytest.approx((25.0, 0.36, 0.64), abs=1e-12)
    real_w, _ = dv.cortical_ctf_weights(resolution_matrix(s.info, s.inv, s.fwd, s.M), s.inv["src"], s.labels, [(s.n_cortex + s.structures[n]).tolist() for n in VOLUME_LABELS], s.avg_mat)
    assert real_w.shape == (len(VOLUME_LABELS), len(s.labels)) and np.all(real_w >= 0.0)
    np.testing.assert_allclose(real_w.sum(axis=1), 1.0, atol=1e-12)


def test_validation_tables_exact_skewed():
    s0, s1 = VOLUME_LABELS[0], VOLUME_LABELS[1]
    osc = [dict(subject=sub, stream="dss", band="beta", snr_rec=5.0, n_null_blocks=5, n_null_trials=250,
                null={m: _null_m(db_n, g0, fb0, nd0) for m in dv.OSC_METHODS},
                injections=[_inj(s0, "sloreta", [0.9, f01] + [0.0] * 15, db=db_i, sw_db=0.75, dle=10.0),
                            _inj(s1, "sloreta", [f10, 0.9] + [0.0] * 15, db=db_i, sw_db=0.75, dle=10.0)])
           for sub, g0, fb0, nd0, db_n, db_i, f01, f10 in (("H01", 0.02, False, False, 0.1, 1.1, 0.20, 0.01), ("H02", 0.04, True, False, 0.2, 1.2, 0.30, 0.02),
                                                           ("H03", 0.20, False, False, 0.4, 1.4, 0.50, 0.04), ("H04", float("nan"), False, True, 2.0, 3.0, 0.90, 0.20))]
    gmap = [dict(subject=sub, stream="dss", **({"n_iterations_base": base} if base is not None else {}), calls=[
        dict(kind="null", hand="right", alpha=0.5, structure="null", moment_nam=0.0, converged=True, n_iterations=10, total_energy=10.0, structure_energies=[en] + [0.0] * 16),
        dict(kind="injected", hand="right", alpha=0.5, structure=s0, moment_nam=20.0, converged=conv, n_iterations=n_it, total_energy=20.0, structure_energies=[5.0] + [0.0] * 16, dle_all_mm=da, dle_vol_mm=dv_, active_in_target=True),
    ]) for sub, en, da, dv_, conv, n_it, base in (("H01", 0.0, 4.0, float("nan"), True, 19, None), ("H02", 1.0, 6.0, 6.0, True, 20, None),
                                                  ("H03", 0.0, 20.0, 14.0, True, 25, 1), ("H04", 0.0, 30.0, 22.0, False, 9100, None))]
    t1, (t2, sp_med, _), t4, t5 = dv._build_table1({("dss", "beta"): osc}), dv._build_spillover_and_table2({("dss", "beta"): osc}), dv._build_table4(gmap), dv._build_table5([_ctrl_rec(s, "dss", "beta", fv) for s, fv in (("H01", 0.10), ("H02", 0.20), ("H03", 0.90))])
    r1 = next(r for r in t1 if r["structure"] == s0 and r["method"] == "sloreta")
    r2 = next(r for r in t2 if r["structure"] == s0 and r["method"] == "sloreta")
    r4 = next(r for r in t4 if r["structure"] == s0)
    r5 = next(r for r in t5 if r["control_type"] == "omitted_structure" and r["target_structure"] == s0)
    assert (r1["null_db_med"], r1["leakage_gain_med"]) == pytest.approx((0.3, 0.04), abs=1e-12) and (r1["n_valid_gain"], r1["n_fallback_abs_denom"], r1["n_nan_denom"]) == (3, 1, 1)
    assert (r2["cohort_auc_db"], r2["max_incoming_fpr"], r2["max_other_deep_fpr"], sp_med[("sloreta", "dss", "beta", 20.0)][0, 1]) == pytest.approx((13.0 / 16.0, 0.03, 0.40, 0.40), abs=1e-12)
    assert (r4["converged_frac"], r4["n_iter_med"], r4["null_active_frac"], r4["cohort_auc_energy"], r4["dle_all_mm_med"], r4["dle_vol_mm_med"]) == pytest.approx((0.75, 23.0, 0.25, 1.0, 13.0, 14.0), abs=1e-12)
    assert np.isnan(r4["max_incoming_active_frac"]) and np.isnan(r4["worst_incoming_source"])
    assert (r5["cohort_auc_or_attr_frac"], r5["fpr_at_p95"]) == pytest.approx((1.0, 0.20), abs=1e-12)


def test_aggregate_full_cohort_and_incomplete_raises(tmp_path):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    for d in ("osc", "gmap", "ctrl"):
        (in_dir / d).mkdir(parents=True)
    centroids = np.column_stack([np.arange(17) * 0.010, np.zeros(17), np.zeros(17)]).tolist()
    injs = [_inj(sn, m, [0.9 if k == i else 0.05 for k in range(17)]) for m in dv.OSC_METHODS for i, sn in enumerate(VOLUME_LABELS)]
    gmap = [dict(kind="null", hand="right", alpha=0.5, structure="null", moment_nam=0.0, converged=True, n_iterations=10, total_energy=1.0, structure_energies=[0.0] * 17),
            *[dict(kind="injected", hand="right", alpha=0.5, structure=sn, moment_nam=20.0, converged=True, n_iterations=15, total_energy=10.0,
                   structure_energies=[5.0 if k == i else 0.0 for k in range(17)], dle_all_mm=5.0, dle_vol_mm=5.0, active_in_target=True) for i, sn in enumerate(VOLUME_LABELS)]]
    for sub in dv.ALL_SUBJECTS:
        for st in STREAMS:
            for band in BANDS:
                (in_dir / "osc" / f"sub-{sub}_proc-{st}_band-{band}_osc.json").write_text(json.dumps(dict(subject=sub, stream=st, band=band, snr_rec=2.0, n_null_blocks=5, n_null_trials=250, centroids_head_m=centroids, null={m: _null_m() for m in dv.OSC_METHODS}, injections=injs)), encoding="utf-8")
            (in_dir / "gmap" / f"sub-{sub}_proc-{st}_gmap.json").write_text(json.dumps(dict(subject=sub, stream=st, n_iterations_base=1, calls=gmap)), encoding="utf-8")
    for sub in dv.CTRL_SUBJECTS:
        for st in STREAMS:
            for band in BANDS:
                (in_dir / "ctrl" / f"sub-{sub}_proc-{st}_band-{band}_ctrl.json").write_text(json.dumps(_ctrl_rec(sub, st, band)), encoding="utf-8")
    assert dv.aggregate_and_decide(in_dir, out_dir).stage == "deep_validation_aggregate"
    rep = out_dir / "report"
    assert all((rep / f"{n}.tsv").stat().st_size > 0 for n in ("table1_cortex_only_null", "table2_injected_detection", "table4_gamma_map_evoked", "table5_literature_controls", "table6_decision_verdict", "table6b_exploratory_verdict", "table8_structure_centroid_distances"))
    with (rep / "table6_decision_verdict.tsv").open(encoding="utf-8") as f:
        t6 = list(csv.DictReader(f, delimiter="\t"))
    assert len(t6) == 170 and all(r["verdict"] == "PASSES_C1_C4_C5_NOT_RUN" for r in t6)
    with h5py.File(rep / "table3_spillover_matrices.h5", "r") as h:
        assert h["sloreta/dss/beta/20/fpr_median"].shape == (17, 17) and h["sloreta/dss/beta/20/fpr_median"][0, 1] == pytest.approx(0.05, abs=1e-12)
    assert all((rep / f"{stem}.{ext}").stat().st_size > 0 for stem in ("fig1_cortex_only_null", "fig2_detection_curves", "fig3_beta_localisation_and_spillover", "fig4_gamma_map_evoked", "fig5_beta_literature_controls") for ext in ("png", "pdf"))
    for rel, pat in (("osc/sub-H19_proc-dss_band-gamma_osc.json", r"osc\(dss, gamma\).*H19"), ("gmap/sub-H05_proc-ica_gmap.json", r"gmap\(ica\).*H05"), ("ctrl/sub-H26_proc-dss_band-beta_ctrl.json", r"ctrl\(dss, beta\).*H26")):
        p = in_dir / rel
        saved = p.read_bytes()
        p.unlink()
        with pytest.raises(ValueError, match=pat):
            dv.aggregate_and_decide(in_dir, out_dir)
        p.write_bytes(saved)


def test_gamma_map_evoked_exact_and_floor(synth_deep_mixed, tmp_path, monkeypatch):
    s = synth_deep_mixed
    times, cov_s = np.arange(-20, 41, dtype=np.float64) / s.sfreq, cleaned_noise(s.info, s.cov_broad, s.M)
    cov_s["data"] /= 10000.0
    all_rr, t_idx = np.asarray(s.fwd["source_rr"], dtype=np.float64), VOLUME_LABELS.index("Right-Cerebellum-Cortex")
    v_vol, pos = dv.select_deep_dipole(s.fwd, s.structures, "Right-Cerebellum-Cortex")
    pulse = 5e-8 * np.exp(-0.5 * (times / 0.02) ** 2)
    stc_in = mne.MixedVectorSourceEstimate((np.array([1.0, 0.0, 0.0])[:, None] * pulse[None, :])[None, :, :],
                                           vertices=[np.array([], dtype=int), np.array([], dtype=int), np.array([int(s.fwd["src"][2]["vertno"][v_vol])], dtype=int)],
                                           tmin=float(times[0]), tstep=1.0 / s.sfreq)
    ev = mne.simulation.simulate_evoked(s.fwd_clean, stc_in, s.info, cov=None, verbose=False)
    with mne.utils.catch_logging("INFO") as ref_log:
        ref = mne.inverse_sparse.gamma_map(ev, s.fwd_clean, cov_s, alpha=0.5, loose=LOOSE, depth=DEPTH, xyz_same_gamma=True, tol=dv.GAMMA_MAP_TOL, maxit=dv.GAMMA_MAP_MAXIT, pca=True, rank={"mag": s.rank}, verbose="INFO")
    ref_it = int(dv._GMAP_ITER_RE.findall(ref_log.getvalue())[-1][0]) + 1
    res = dv.run_gamma_map_evoked(ev, s.fwd_clean, cov_s, s.rank, 0.5, s.structures, all_rr, s.n_cortex, target_struct_idx=t_idx, pos_head=pos)
    assert res["converged"] is True and res["active_in_target"] is True and res["n_iterations"] == ref_it and res["final_convergence_err"] <= dv.GAMMA_MAP_TOL and res["warnings_captured"] == 0
    assert res["total_energy"] == pytest.approx(float(np.sum(ref.data ** 2)), rel=1e-12, abs=0) and int(np.argmax(res["structure_energies"])) == t_idx
    assert (res["dle_all_mm"], res["dle_vol_mm"]) == pytest.approx((0.0, 0.0), abs=1e-12)
    null = dv.run_gamma_map_evoked(ev, s.fwd_clean, cov_s, s.rank, 0.5, s.structures, all_rr, s.n_cortex)
    assert (null["dle_all_mm"], null["dle_vol_mm"], null["active_in_target"]) == (None, None, None)
    np.testing.assert_allclose(null["structure_energies"], res["structure_energies"], rtol=1e-12, atol=0)
    orig_gm, seen_maxit = mne.inverse_sparse.gamma_map, []
    monkeypatch.setattr(dv, "GAMMA_MAP_MAXIT", 1)
    monkeypatch.setattr(mne.inverse_sparse, "gamma_map", lambda *a, **kw: (seen_maxit.append(kw["maxit"]), orig_gm(*a, **kw))[1])
    nc = dv.run_gamma_map_evoked(ev, s.fwd_clean, cov_s, s.rank, 0.5, s.structures, all_rr, s.n_cortex)
    assert seen_maxit == [1] and nc["converged"] is False and nc["n_iterations"] == 1 and nc["warnings_captured"] >= 1 and np.isfinite(nc["final_convergence_err"])

    lay = DerivativeLayout(tmp_path, task="tokens")
    erp_p, cov_p = lay.evoked(subject="H01", stream="dss", lock="enter", space="HCPMMP1"), lay.source_models(subject="H01")["cov"]
    for p in (erp_p, cov_p):
        p.parent.mkdir(parents=True, exist_ok=True)
    cov_p.touch()
    t_erp = np.arange(-40, 61, dtype=np.float64) / s.sfreq
    with h5py.File(erp_p, "w") as h:
        for k, v in (("conditions", np.array([b"fast-right", b"fast-left"])), ("n_trials", np.array([10.0, 10.0])), ("times", t_erp), ("erp", np.broadcast_to(np.sin(2.0 * np.pi * 5.0 * t_erp), (2, len(s.labels), t_erp.size)).copy())):
            h.create_dataset(k, data=v)
    er_avg = s.er_clean[:, : 100 * t_erp.size].reshape(s.er_clean.shape[0], 100, t_erp.size).mean(axis=1)
    rms_er = float(np.sqrt(np.mean(er_avg * er_avg)))
    monkeypatch.setattr(dv, "_real_button_press_sensor_rms", lambda *a: 2.0 * rms_er)
    ev_hi, n_hi, hit_hi = dv.simulate_button_press_evoked(lay, "H01", "dss", s.fwd_ctx_mag, s.labels, s.er_clean, s.info, "right")
    monkeypatch.setattr(dv, "_real_button_press_sensor_rms", lambda *a: 0.5 * rms_er)
    ev_lo, n_lo, hit_lo = dv.simulate_button_press_evoked(lay, "H01", "dss", s.fwd_ctx_mag, s.labels, s.er_clean, s.info, "left")
    assert (n_hi, hit_hi, n_lo, hit_lo) == (100, False, 100, True)
    assert float(np.sqrt(np.mean((ev_hi.data - er_avg) ** 2))) == pytest.approx(np.sqrt(3.0) * rms_er, rel=1e-12, abs=0)
    assert float(np.sqrt(np.mean((ev_lo.data - er_avg) ** 2))) == pytest.approx(0.05 * rms_er, rel=1e-12, abs=0)
    monkeypatch.setattr(dv, "load_run1_assets", lambda *a, **kw: replace(s.assets, layout=lay))
    monkeypatch.setattr(mne, "read_cov", lambda *a, **kw: s.cov_broad)
    monkeypatch.setattr(dv, "simulate_button_press_evoked", lambda *a: (ev_hi, 100, a[-1] == "right"))
    monkeypatch.setattr(dv, "run_gamma_map_evoked", lambda *a, **kw: null)
    payload = json.loads(dv.run_gamma_map_subject(SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens"), subject="H01", stream="dss", out_dir=tmp_path).outputs[0].read_text(encoding="utf-8"))
    assert payload["n_iterations_base"] == 1 and payload["evoked_floor_hits"] == 1 and len(payload["calls"]) == 83


def test_omitted_and_nearest_controls_exact(synth_deep_mixed, tmp_path, monkeypatch):
    s, lay = synth_deep_mixed, DerivativeLayout(tmp_path, task="tokens")
    for p in (lay.source_models(subject="H01")["bem"], lay.trans(subject="H01", run="1", condition="Fast")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    vol_src = mne.setup_volume_source_space(subject=None, pos=20.0, sphere=(0.0, 0.0, 0.0, 0.03), add_interpolator=False, verbose=False)
    n_ctx, n_tot, all_rr = len(s.labels), s.n_cortex + s.n_vol, np.asarray(s.fwd["source_rr"], dtype=np.float64)
    null_m = dict(targ_power=np.ones((2, n_ctx + 17)), db=np.zeros((2, n_ctx + 17)), full_targ_power=np.zeros(n_tot), tau_pow=np.ones(n_ctx + 17), block0_db_mean=np.full(n_ctx + 17, 0.25))
    y_ramp = np.tile(np.arange(40, dtype=np.float64), (len(s.info.ch_names), 1))
    null_res = dict(n_sim=40, onsets=np.array([0, 20]), base_len=10, targ_len=10, y_null_0=y_ramp, y_null_0_band=y_ramp, null_pooled={m: null_m for m in dv.OSC_METHODS})
    calls, hipp_idx = [], VOLUME_LABELS.index("Left-Hippocampus")
    v_d1, v_d2 = s.n_cortex + int(s.structures[VOLUME_LABELS[1]][0]), s.n_cortex + int(s.structures[VOLUME_LABELS[2]][0])
    v_hipp, pos_hipp = dv.select_deep_dipole(s.fwd, s.structures, "Left-Hippocampus")
    v_near_exp = int(np.argmin(np.linalg.norm(all_rr[: s.n_cortex] - pos_hipp[None, :], axis=1)))
    def _burst(info, fwd_m, v_idx, mom, *a, ori_unit=None):
        calls.append((int(v_idx), float(mom), ori_unit))
        return SimpleNamespace(tag=len(calls) - 1)
    def _inj_rec(assets, y_n, raw_sig, *a, **kw):
        sl_tp, lc_tp, sl_db, lc_db, sl_f, lc_f = np.full((2, n_ctx + 17), 0.5), np.full((2, n_ctx + 17), 0.5), np.zeros((2, n_ctx + 17)), np.zeros((2, n_ctx + 17)), np.zeros(n_tot), np.zeros(n_tot)
        if raw_sig.tag == 0:
            sl_tp[:, n_ctx], sl_f[0], sl_f[v_d1], lc_f[v_d2] = [2.0, 0.5], 10.0, 5.0, 8.0
        elif raw_sig.tag == 2:
            sl_tp[:, n_ctx + hipp_idx], sl_db[:, n_ctx + hipp_idx], sl_f[v_near_exp] = [2.0, 2.0], [1.0, 3.0], 9.0
        elif raw_sig.tag == 3:
            sl_tp[:, n_ctx + hipp_idx], sl_db[:, n_ctx + hipp_idx], sl_f[s.n_cortex + v_hipp] = [0.5, 2.0], [4.0, 6.0], 9.0
        return (dict(sloreta=dict(targ_power=sl_tp, db=sl_db, full_targ_power=sl_f), lcmv=dict(targ_power=lc_tp, db=lc_db, full_targ_power=lc_f)), 2.0 * y_ramp)
    for obj, attr, fn in ((dv, "load_run1_assets", lambda *a, **kw: replace(s.assets, layout=lay)), (mne, "read_bem_solution", lambda *a, **kw: s.sphere),
                          (mne, "read_trans", lambda *a, **kw: s.trans), (mne, "setup_volume_source_space", lambda *a, **kw: vol_src),
                          (dv, "run_null_blocks", lambda *a, **kw: null_res), (dv, "simulate_burst_raw", _burst), (dv, "inject_and_reconstruct", _inj_rec)):
        monkeypatch.setattr(obj, attr, fn)
    payload = json.loads(dv.run_omitted_and_nearest_controls(SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens"), subject="H01", stream="dss", band="beta", out_dir=tmp_path).outputs[0].read_text(encoding="utf-8"))
    assert (len(payload["omitted_controls"]), len(payload["nearest_cortex_controls"])) == (len(dv.OMITTED_CONTROL_STRUCTURES) * 2, len(dv.NEAREST_CORTEX_TARGETS) * 4)
    _, pos_omit = dv.nearest_centroid_vertex(mne.make_forward_solution(s.info, trans=s.trans, src=vol_src, bem=s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False)["source_rr"])
    o_sl, o_lc = (next(r for r in payload["omitted_controls"] if r["injected_locus"] == dv.OMITTED_CONTROL_STRUCTURES[0] and r["method"] == m) for m in dv.OSC_METHODS)
    assert (o_sl["global_peak_structure"], o_sl["peak_deep_structure"], o_sl["fpr_by_structure"][VOLUME_LABELS[0]], o_sl["fpr_by_structure"][VOLUME_LABELS[1]]) == ("cortex", VOLUME_LABELS[1], pytest.approx(0.5, abs=1e-12), 0.0)
    assert (o_sl["dle_excess_mm"], o_lc["dle_excess_mm"]) == pytest.approx((float(1000.0 * np.linalg.norm(all_rr[0] - pos_omit)), float(1000.0 * np.linalg.norm(all_rr[v_d2] - pos_omit))), abs=1e-12)
    assert (o_lc["global_peak_structure"], o_lc["peak_deep_structure"]) == (VOLUME_LABELS[2], VOLUME_LABELS[2])
    assert calls[2][0] == v_near_exp and calls[2][2] is None and calls[3][0] == v_hipp and np.linalg.norm(calls[3][2]) == pytest.approx(1.0, abs=1e-12)
    n_c, n_d = (next(r for r in payload["nearest_cortex_controls"] if r["control_type"] == ct and r["target_structure"] == "Left-Hippocampus" and r["method"] == "sloreta") for ct in ("nearest_cortex", "nearest_cortex_true_deep"))
    assert (n_c["inj_db_mean"], n_c["null_b0_db_mean"], n_c["fpr_at_p95"], n_c["dle_excess_mm"], n_c["peak_in_target"]) == (pytest.approx(2.0, abs=1e-12), pytest.approx(0.25, abs=1e-12), pytest.approx(1.0, abs=1e-12), pytest.approx(0.0, abs=1e-12), False)
    assert (n_d["inj_db_mean"], n_d["fpr_at_p95"], n_d["dle_excess_mm"], n_d["peak_in_target"]) == (pytest.approx(5.0, abs=1e-12), pytest.approx(0.5, abs=1e-12), pytest.approx(0.0, abs=1e-12), True)


def test_omitted_forward_applies_ctf_compensation(synth_deep_mixed, tmp_path, monkeypatch):
    from mne.io.constants import FIFF

    s = synth_deep_mixed
    mag_names, ref_names = list(s.info.ch_names), [f"REF{i}" for i in range(4)]
    all_mags = [*mag_names, "MAG_BAD"]
    raw_info = mne.create_info(all_mags + ref_names, sfreq=s.sfreq, ch_types=["mag"] * len(all_mags) + ["ref_meg"] * 4)
    comp_mat = np.linspace(-0.4, 0.8, len(all_mags) * 4).reshape(len(all_mags), 4)
    ref_locs = [np.array([*p, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]) for p in ((0.18, 0.0, 0.05), (-0.18, 0.0, 0.05), (0.0, 0.18, 0.05), (0.0, -0.18, 0.05))]
    mag_locs = [ch["loc"].copy() for ch in s.info["chs"]] + [np.array([0.0, 0.0, 0.12, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])]
    with raw_info._unlock():
        raw_info["dev_head_t"], raw_info["bads"] = s.info["dev_head_t"], ["MAG_BAD"]
        for i, ch in enumerate(raw_info["chs"]):
            ch["coord_frame"] = FIFF.FIFFV_COORD_DEVICE
            ch["loc"] = mag_locs[i] if i < len(all_mags) else ref_locs[i - len(all_mags)]
            ch["coil_type"] = int(FIFF.FIFFV_COIL_POINT_MAGNETOMETER) | ((3 << 16) if i < len(all_mags) else 0)
        raw_info["comps"] = [{"ctfkind": 3, "kind": 3, "save_calibrated": False, "rowcals": np.ones(len(all_mags)), "colcals": np.ones(4), "data": {"data": comp_mat.copy(), "nrow": len(all_mags), "ncol": 4, "row_names": list(all_mags), "col_names": list(ref_names)}}]
    sim_info = mne.pick_info(raw_info, list(range(len(mag_names))), copy=True, verbose=False)
    sim_info["bads"] = []
    lay = DerivativeLayout(tmp_path, task="tokens")
    for p in (lay.source_models(subject="H01")["bem"], lay.trans(subject="H01", run="1", condition="Fast")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    vol_src = mne.setup_volume_source_space(subject=None, pos=20.0, sphere=(0.0, 0.0, 0.0, 0.03), add_interpolator=False, verbose=False)
    captured_fwds = []
    monkeypatch.setattr(dv, "load_run1_assets", lambda *a, **kw: replace(s.assets, layout=lay, raw_info=raw_info, sim_info=sim_info))
    monkeypatch.setattr(mne, "read_bem_solution", lambda *a, **kw: s.sphere)
    monkeypatch.setattr(mne, "read_trans", lambda *a, **kw: s.trans)
    monkeypatch.setattr(mne, "setup_volume_source_space", lambda *a, **kw: vol_src)
    monkeypatch.setattr(dv, "OMITTED_CONTROL_STRUCTURES", (dv.OMITTED_CONTROL_STRUCTURES[0],))
    monkeypatch.setattr(dv, "NEAREST_CORTEX_TARGETS", ())
    monkeypatch.setattr(dv, "run_null_blocks", lambda *a, **kw: dict(onsets=np.array([0]), base_len=1, targ_len=1, n_sim=10, y_null_0=np.zeros((len(mag_names), 10)), y_null_0_band=np.zeros((len(mag_names), 10)), null_pooled={m: dict(tau_pow=np.zeros(len(s.labels) + 17), full_targ_power=np.zeros(s.n_cortex + s.n_vol)) for m in dv.OSC_METHODS}))
    monkeypatch.setattr(dv, "simulate_burst_raw", lambda info, fwd, *a, **kw: (captured_fwds.append(fwd), mne.io.RawArray(np.zeros((len(mag_names), 10)), info, verbose=False))[1])
    monkeypatch.setattr(dv, "inject_and_reconstruct", lambda *a, **kw: ({m: dict(targ_power=np.zeros((1, len(s.labels) + 17)), full_targ_power=np.zeros(s.n_cortex + s.n_vol)) for m in dv.OSC_METHODS}, np.zeros((len(mag_names), 10))))
    dv.run_omitted_and_nearest_controls(SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens"), subject="H01", stream="dss", band="beta", out_dir=tmp_path)
    fwd_used = captured_fwds[0]
    assert fwd_used["sol"]["row_names"] == mag_names and np.array_equal(fwd_used["sol"]["data"], fwd_used["_orig_sol"])
    g_uncomp = mne.make_forward_solution(s.info, trans=s.trans, src=vol_src, bem=s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False)["sol"]["data"]
    ref_info = mne.pick_info(raw_info, list(range(len(all_mags), len(all_mags) + 4)), copy=True, verbose=False)
    for ch in ref_info["chs"]:
        ch["kind"] = FIFF.FIFFV_MEG_CH
    g_ref = mne.make_forward_solution(ref_info, trans=s.trans, src=vol_src, bem=s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False)["sol"]["data"]
    g_expected = s.M @ (g_uncomp - comp_mat[: len(mag_names)] @ g_ref)
    np.testing.assert_allclose(fwd_used["sol"]["data"], g_expected, rtol=1e-12, atol=0.0)
    assert np.linalg.norm(fwd_used["sol"]["data"] - s.M @ g_uncomp) / np.linalg.norm(g_expected) > 0.05


def test_run_null_blocks_reproducibility_and_short_er(synth_deep_mixed, monkeypatch):
    s = synth_deep_mixed
    monkeypatch.setattr(dv, "cortical_task_weights", lambda *a, **kw: (1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels))))
    monkeypatch.setattr(dv, "DEFAULT_N_NULL_BLOCKS", 2)
    ra, rb, rc = (dv.run_null_blocks(s.assets, subject="H01", stream="dss", band="beta", seed=k) for k in (42, 42, 43))
    np.testing.assert_array_equal(ra["y_null_0"], rb["y_null_0"])
    assert not np.array_equal(ra["y_null_0"], rc["y_null_0"])
    for m in dv.OSC_METHODS:
        np.testing.assert_array_equal(ra["null_pooled"][m]["tau_pow"], rb["null_pooled"][m]["tau_pow"])
    with pytest.raises(ValueError, match="shorter than 64 s"):
        replace(s.assets, er_clean=s.er_clean[:, :4000])


def test_simulate_burst_raw_three_regimes(synth_deep_mixed):
    s = synth_deep_mixed
    onsets, bl, tl, n_t, f0 = np.array([100, 400]), 50, 60, 800, 0.5 * sum(BANDS["beta"])
    win, t_win = signal.windows.tukey(tl, alpha=min(1.0, 2.0 * int(round(0.1 * s.sfreq)) / tl)).astype(np.float64), np.arange(tl, dtype=np.float64) / s.sfreq
    def _wave(seed):
        rng, w = np.random.default_rng(seed), np.zeros(n_t)
        for o in onsets:
            w[o + bl : o + bl + tl] = 20e-9 * win * np.sin(2.0 * np.pi * f0 * t_win + float(rng.uniform(0.0, 2.0 * np.pi)))
        return w
    ori_m, ori_v = np.array([0.6, -0.8, 0.0]), np.array([0.0, 0.6, 0.8])
    vol_src = mne.setup_volume_source_space(subject=None, pos=20.0, sphere=(0.0, 0.0, 0.0, 0.03), add_interpolator=False, verbose=False)
    fwd_v = cleaned_forward(s.info, mne.make_forward_solution(s.info, trans=s.trans, src=vol_src, bem=s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False), s.M)
    for fwd_u, v_i, seed, ori, exp in (
        (s.fwd_clean, 0, 5, ori_m, (s.M @ s.fwd["sol"]["data"][:, 3 * s.n_cortex : 3 * s.n_cortex + 3] @ ori_m)[:, None] * _wave(5)[None, :]),
        (fwd_v, 0, 6, ori_v, (fwd_v["sol"]["data"][:, :3] @ ori_v)[:, None] * _wave(6)[None, :]),
        (s.fwd_ctx_mag, 3, 7, None, mne.convert_forward_solution(s.fwd_ctx_mag, surf_ori=True, force_fixed=True, use_cps=True, copy=True, verbose=False)["sol"]["data"][:, 3:4] * _wave(7)[None, :]),
    ):
        got = dv.simulate_burst_raw(s.info, fwd_u, v_i, 20.0, "beta", n_t, onsets, bl, tl, np.random.default_rng(seed), ori_unit=ori).get_data()
        np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-12 * np.max(np.abs(exp)))


def test_simulate_cortical_null_snr_scaling(synth_deep_mixed):
    s = synth_deep_mixed
    w_b, w_t, (onsets, bl, tl) = np.ones(len(s.labels)), 2.0 * np.ones(len(s.labels)), dv.make_trial_grid(s.sfreq, s.er_clean.shape[1], 100)
    raw_a, sc_a = dv.simulate_cortical_null_raw(s.info, s.fwd_ctx_mag, s.labels, w_b, w_t, s.er_clean, 2.5, "beta", onsets, bl, tl, np.random.default_rng(9))
    _, sc_b = dv.simulate_cortical_null_raw(s.info, s.fwd_ctx_mag, s.labels, w_b, w_t, s.er_clean, 0.5, "beta", onsets, bl, tl, np.random.default_rng(9))
    er_raw = mne.io.RawArray(s.er_clean.copy(), s.info.copy(), verbose=False)
    mask = valid_sample_mask(er_raw, "beta")
    xc = band_passed(mne.io.RawArray(raw_a.get_data() - s.er_clean, s.info.copy(), verbose=False), "beta", n_jobs=1).get_data()[:, mask]
    xe = band_passed(er_raw, "beta", n_jobs=1).get_data()[:, mask]
    xc, xe = xc - xc.mean(axis=1, keepdims=True), xe - xe.mean(axis=1, keepdims=True)
    assert float(np.sum(xc * xc) / np.sum(xe * xe)) == pytest.approx(2.5, rel=1e-12, abs=0) and sc_b / sc_a == pytest.approx(np.sqrt(0.5 / 2.5), rel=1e-12, abs=0)


def test_recorded_band_snr_exact_floor_and_bads():
    t, info = np.arange(4000, dtype=np.float64) / 200.0, mne.create_info(["M0", "M1"], 200.0, "mag")
    er = np.vstack([np.sin(2.0 * np.pi * 20.0 * t), np.cos(2.0 * np.pi * 20.0 * t)])
    sig = np.vstack([2.0 * np.cos(2.0 * np.pi * 20.0 * t), -2.0 * np.sin(2.0 * np.pi * 20.0 * t)])
    oob = np.vstack([5.0 * np.sin(2.0 * np.pi * 3.0 * t), 5.0 * np.cos(2.0 * np.pi * 3.0 * t)])
    raw_er = mne.io.RawArray(er, info.copy(), verbose=False)
    assert dv.recorded_band_snr(mne.io.RawArray(er + sig, info.copy(), verbose=False), raw_er, "beta") == pytest.approx((4.0, 4.0), rel=1e-10, abs=0)
    assert dv.recorded_band_snr(mne.io.RawArray(er + sig + oob, info.copy(), verbose=False), raw_er, "beta") == pytest.approx((4.0, 4.0), rel=1e-4, abs=0)
    assert dv.recorded_band_snr(mne.io.RawArray(0.8 * er, info.copy(), verbose=False), raw_er, "beta") == pytest.approx((0.1, -0.36), abs=1e-10)
    assert dv.recorded_band_snr(raw_er, raw_er, "beta") == pytest.approx((0.1, 0.0), abs=1e-12)
    info_r, info_e = mne.create_info(["M0", "M1", "M2", "REF0"], 200.0, ["mag", "mag", "mag", "ref_meg"]), mne.create_info(["M0", "M1", "M2"], 200.0, "mag")
    info_r["bads"], info_e["bads"] = ["M0"], ["M2"]
    assert dv.recorded_band_snr(mne.io.RawArray(np.vstack([1000.0 * er[0], 3.0 * er[0], 50.0 * er[0], er[0]]), info_r, verbose=False),
                                mne.io.RawArray(np.vstack([100.0 * er[0], er[0], 100.0 * er[0]]), info_e, verbose=False), "beta") == pytest.approx((8.0, 8.0), rel=1e-12, abs=0.0)
    with pytest.raises(ValueError, match="must be positive"):
        dv.recorded_band_snr(raw_er, mne.io.RawArray(np.zeros_like(er), info.copy(), verbose=False), "beta")


def test_cortical_task_weights_exact_and_nonfinite(tmp_path):
    lay, times = DerivativeLayout(tmp_path, task="tokens"), np.array([-0.5, -0.3, -0.2, -0.1, 0.0, 0.1])
    for lock, c0, c1, oob_idx in (("go", 1.0, 5.0, [0, 1, 5]), ("enter", 3.0, 11.0, [5])):
        arr = np.full((2, 1, 377, times.size), 999.0)
        arr[0, 0, :360, :], arr[1, 0, :360, :], arr[:, 0, :360, oob_idx] = c0, c1, 999.0
        p = lay.band_power_means(subject="H01", stream="dss", lock=lock)
        p.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(p, "w") as h:
            for k, v in (("bands", np.array([b"beta"])), ("times", times), ("condition_n", np.array([10, 30])), ("condition_power", arr)):
                h.create_dataset(k, data=v)
    wb, wt = dv.cortical_task_weights(lay, "H01", "dss", "beta")
    assert wb.shape == (360,) and wt.shape == (360,)
    np.testing.assert_allclose(wb, 2.0, rtol=1e-12, atol=0)
    np.testing.assert_allclose(wt, 3.0, rtol=1e-12, atol=0)
    with h5py.File(lay.band_power_means(subject="H01", stream="dss", lock="go"), "r+") as h:
        h["condition_power"][0, 0, 5, 2] = np.nan
    with pytest.raises(ValueError, match="Non-finite cortical"):
        dv.cortical_task_weights(lay, "H01", "dss", "beta")


def test_select_deep_dipole_lateral_vs_centroid():
    l_rr = np.array([[-0.01, 0.0, 0.0], [-0.02, 0.0, 0.0], [-0.03, 0.0, 0.0], [-0.04, 0.002, 0.0], [-0.05, 0.004, 0.0]])
    r_rr = np.array([[0.01, 0.0, 0.0], [0.02, 0.0, 0.0], [0.03, 0.0, 0.0], [0.04, 0.002, 0.0], [0.05, 0.004, 0.0]])
    fwd = {"src": [{"nuse": 1}, {"nuse": 1}], "source_rr": np.vstack([np.zeros((2, 3)), l_rr, r_rr])}
    structs = {"Left-Cerebellum-Cortex": np.arange(5), "Right-Cerebellum-Cortex": np.arange(5, 10)}
    (vc_l, pc_l), (vl_l, pl_l) = (dv.select_deep_dipole(fwd, structs, "Left-Cerebellum-Cortex", locus=l) for l in ("centroid", "lateral"))
    (vc_r, pc_r), (vl_r, pl_r) = (dv.select_deep_dipole(fwd, structs, "Right-Cerebellum-Cortex", locus=l) for l in ("centroid", "lateral"))
    assert (vc_l, vl_l, vc_r, vl_r) == (2, 3, 7, 8)
    assert (float(pc_l[0]), float(pl_l[0]), float(pc_r[0]), float(pl_r[0])) == pytest.approx((-0.03, -0.04, 0.03, 0.04), abs=1e-12)


def test_load_band_assets_cp4_snr_raises(tmp_path):
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    with pytest.raises(FileNotFoundError, match="osc.json"):
        dv.load_band_assets(proj, "H01", "dss", "beta", cp4_dir=tmp_path / "missing")
    osc = tmp_path / "cp4" / "osc" / "sub-H01_proc-dss_band-beta_osc.json"
    osc.parent.mkdir(parents=True)
    for bad in (0.0, -2.0, "bad", None):
        osc.write_text(json.dumps({"snr_rec": bad}), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid snr_rec"):
            dv.load_band_assets(proj, "H01", "dss", "beta", cp4_dir=tmp_path / "cp4")


def test_score_injection_and_leakage_gain_exact():
    y_null = np.random.default_rng(3).standard_normal((4, 20))
    null_rec = dict(targ_power=np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 1.0]]), db=np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), full_targ_power=np.array([10.0, 1.0, 1.0]), tau_pow=np.array([2.0, 1.0, 1.0]))
    inj_rec = dict(targ_power=np.array([[1.0, 1.0, 0.5], [1.0, 2.0, 3.0]]), db=np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 1.0]]), full_targ_power=np.array([11.0, 5.0, 2.0]))
    sc = dv.score_injection(null_rec, inj_rec, 2.0 * y_null, y_null, target_col=1, pos_head=np.zeros(3), all_rr=np.array([[0.012, 0.0, 0.0], [0.005, 0.0, 0.0], [0.020, 0.0, 0.0]]), n_cortex=1, target_vertices=np.array([1]), targ_idx=np.arange(20).reshape(2, 10), n_ctx_labels=1)
    assert (sc["inj_sensor_power_ratio"], sc["inj_sensor_snr_db"], sc["single_win_auc_db"], sc["dle_excess_mm"], sc["dle_raw_mm"]) == pytest.approx((4.0, 10.0 * np.log10(4.0), 0.875, 5.0, 12.0), abs=1e-12)
    assert sc["deep_fpr"].tolist() == [0.5, 0.5] and sc["peak_in_target"] is True and sc["peak_in_cortex"] is False
    lg = dv.compute_leakage_gain(np.array([-0.20, 0.30, 0.40, np.nan]), np.array([5.0, -5.0]), np.array([[0.75, 0.25], [0.5, 0.5], [0.0, 0.0], [0.75, 0.25]]), floor_db=0.05)
    assert (lg["leakage_gain"][0], lg["leakage_gain"][1]) == pytest.approx((0.08, 0.06), abs=1e-12) and np.isnan(lg["leakage_gain"][2]) and np.isnan(lg["leakage_gain"][3])
    assert lg["used_abs_fallback"].tolist() == [False, True, False, False] and lg["is_nan_denom"].tolist() == [False, False, True, False]


def test_decode_task_id_slurm_common():
    repo = Path(__file__).resolve().parents[1]
    common = repo / "scripts" / "_slurm_common.sh"
    def _run(tid: int, bands: str = "theta beta gamma"):
        return subprocess.run(["bash", "-c", f'REPO="{repo}"; PY="{sys.executable}"; source "{common}"; SUBJECTS=(H01 H02 H03); SLURM_ARRAY_TASK_ID={tid}; decode_task_id "{bands}"; echo "$SUB $STREAM ${{BAND:-none}}"'], capture_output=True, text=True, check=False)
    for tid, bands, exp in ((0, "theta beta gamma", "H01 dss theta"), (10, "theta beta gamma", "H02 ica beta"), (17, "theta beta gamma", "H03 ica gamma"), (5, "", "H03 ica none")):
        p = _run(tid, bands)
        assert p.returncode == 0 and p.stdout.strip() == exp
    for bad in (-1, 18):
        p = _run(bad)
        assert p.returncode != 0 and "out of range" in p.stderr
