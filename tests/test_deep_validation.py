"""Core contract tests for meg_tokens.workflows.deep_validation."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import h5py
import mne
import numpy as np
import pytest
from scipy import signal

from meg_tokens.core import STREAMS
from meg_tokens.io import DerivativeLayout
from meg_tokens.meg.band_power import BANDS
from meg_tokens.meg.sources import VOLUME_LABELS, cleaned_forward, cleaned_noise, resolution_matrix
from meg_tokens.workflows import deep_validation as dv


def _decision_rows(dss=None, ica=None):
    b1 = {"structure": "Right-Cerebellum-Cortex", "method": "sloreta", "band": "beta", "n_subjects": 32, "leakage_gain_med": 0.05, "n_valid_gain": 32}
    b2 = {
        "structure": "Right-Cerebellum-Cortex", "locus": "centroid", "method": "sloreta", "band": "beta", "moment_nam": 20.0,
        "n_subjects": 32, "inj_sensor_power_ratio_med": 2.0, "cohort_auc_db": 0.90, "single_win_auc_pow_med": 0.85,
        "single_win_auc_db_med": 0.85, "single_win_auc_db_q25": 0.75, "dle_excess_mm_med": 8.0, "peak_in_target_n": 24,
        "peak_in_target_frac": 0.75, "max_incoming_fpr": 0.05, "max_other_deep_fpr": 0.95,
    }
    return (
        [{**b1, "stream": s, **{k: v for k, v in (ov or {}).items() if k in b1}} for s, ov in (("dss", dss), ("ica", ica))],
        [{**b2, "stream": s, **{k: v for k, v in (ov or {}).items() if k in b2}} for s, ov in (("dss", dss), ("ica", ica))],
    )


def _write_cohort(in_dir):
    s0 = VOLUME_LABELS[0]
    for d in ("osc", "gmap", "ctrl"):
        (in_dir / d).mkdir(parents=True, exist_ok=True)
    centroids = np.column_stack([np.arange(17) * 0.010, np.zeros(17), np.zeros(17)]).tolist()
    null_m = {"null_db_mean": [0.1] * 17, "null_b0_db_mean": [0.1] * 17, "ctx_driver_db": [2.0] * 17,
              "leakage_gain": [0.05] * 17, "used_abs_fallback": [False] * 17, "is_nan_denom": [False] * 17}
    injs = [{
        "structure": sn, "locus": "centroid", "method": m, "moment_nam": 20.0, "inj_sensor_power_ratio": 2.0,
        "inj_sensor_snr_db": 3.0, "inj_db_mean": 1.5, "single_win_auc_pow": 0.85, "single_win_auc_db": 0.85,
        "dle_excess_mm": 8.0, "dle_raw_mm": 9.0, "peak_in_target": True, "peak_in_cortex": False,
        "deep_fpr": [0.9 if k == i else 0.05 for k in range(17)], "max_cortex_fpr": 0.02, "worst_cortex_roi": "L_V1_ROI-lh",
    } for m in dv.OSC_METHODS for i, sn in enumerate(VOLUME_LABELS)]
    gmap_calls = [
        {"kind": "null", "hand": "right", "alpha": 0.5, "structure": "null", "moment_nam": 0.0, "converged": True, "n_iterations": 10, "total_energy": 1.0, "structure_energies": [0.0] * 17},
        *[{"kind": "injected", "hand": "right", "alpha": 0.5, "structure": sn, "moment_nam": 20.0, "converged": True, "n_iterations": 15, "total_energy": 10.0,
           "structure_energies": [5.0 if k == i else 0.0 for k in range(17)], "dle_all_mm": 5.0, "dle_vol_mm": 5.0, "active_in_target": True}
          for i, sn in enumerate(VOLUME_LABELS)],
    ]
    for sub in dv.ALL_SUBJECTS:
        for st in STREAMS:
            for band in BANDS:
                (in_dir / "osc" / f"sub-{sub}_proc-{st}_band-{band}_osc.json").write_text(json.dumps({
                    "subject": sub, "stream": st, "band": band, "snr_rec": 2.0, "n_null_blocks": 5, "n_null_trials": 250,
                    "centroids_head_m": centroids, "null": {m: null_m for m in dv.OSC_METHODS}, "injections": injs,
                }), encoding="utf-8")
            (in_dir / "gmap" / f"sub-{sub}_proc-{st}_gmap.json").write_text(json.dumps({"subject": sub, "stream": st, "n_iterations_base": 1, "evoked_floor_hits": 0, "calls": gmap_calls}), encoding="utf-8")
    for sub in dv.CTRL_SUBJECTS:
        for st in STREAMS:
            for band in BANDS:
                (in_dir / "ctrl" / f"sub-{sub}_proc-{st}_band-{band}_ctrl.json").write_text(json.dumps({
                    "subject": sub, "stream": st, "band": band,
                    "omitted_controls": [{"injected_locus": "Right-VentralDC", "method": "sloreta", "dle_excess_mm": 12.0, "global_peak_structure": s0, "peak_deep_structure": s0, "fpr_by_structure": {n: (0.2 if n == s0 else 0.0) for n in VOLUME_LABELS}}],
                    "nearest_cortex_controls": [{"control_type": "nearest_cortex", "injected_locus": "near", "target_structure": "Left-Hippocampus", "method": "sloreta", "inj_db_mean": 1.0, "null_b0_db_mean": 0.0, "fpr_at_p95": 0.15, "dle_excess_mm": 8.0, "peak_in_target": False}],
                }), encoding="utf-8")


# 2. Decision rule (5 cases)
def test_decision_rule_five_cases():
    v1 = dv.evaluate_decision_rule(*_decision_rows())[0]
    assert (v1["verdict"], v1["failing_criteria"], v1["c5_coreg"]) == ("PASSES_C1_C4_C5_NOT_RUN", "none", "not run")
    v2 = dv.evaluate_decision_rule(*_decision_rows(ica={"leakage_gain_med": 0.25}))[0]
    assert (v2["verdict"], v2["failing_criteria"]) == ("LEAKAGE_CONTROL_ONLY", "C2")
    v3 = dv.evaluate_decision_rule(*_decision_rows(dss={"single_win_auc_db_med": 0.69, "single_win_auc_pow_med": 0.99}))[0]
    assert (v3["verdict"], v3["failing_criteria"]) == ("LEAKAGE_CONTROL_ONLY", "C1")
    v4 = dv.evaluate_decision_rule(*_decision_rows(dss={"n_valid_gain": 15, "max_incoming_fpr": float("nan")}))[0]
    assert v4["failing_criteria"] == "C2;C4"
    ov = {"cohort_auc_db": 0.70 - 5e-16, "single_win_auc_db_med": 0.60, "single_win_auc_db_q25": 0.55,
          "leakage_gain_med": 0.50 + 5e-16, "dle_excess_mm_med": 20.0, "peak_in_target_n": 11,
          "peak_in_target_frac": 11.0 / 32.0, "max_incoming_fpr": 0.25}
    v5_ok = dv.evaluate_decision_rule(*_decision_rows(ov, ov), rule=dv.EXPLORATORY_RULE, pass_label="EXPLORATORY_PASS", fail_label="EXPLORATORY_FAIL")[0]
    v5_no = dv.evaluate_decision_rule(*_decision_rows({**ov, "max_incoming_fpr": 0.25 + 1e-6}, ov), rule=dv.EXPLORATORY_RULE, pass_label="EXPLORATORY_PASS", fail_label="EXPLORATORY_FAIL")[0]
    assert (v5_ok["verdict"], v5_no["verdict"], v5_no["failing_criteria"]) == ("EXPLORATORY_PASS", "EXPLORATORY_FAIL", "C4")


# 3. Exact CTF
def test_cortical_ctf_weights_exact(synth_deep_mixed):
    s = synth_deep_mixed
    n_tot = s.n_cortex + s.n_vol
    l0, l1 = int(s.avg_mat.getrow(0).indices[0]), int(s.avg_mat.getrow(1).indices[0])
    res_vec = np.zeros((3 * n_tot, 3 * n_tot))
    res_vec[3 * s.n_cortex, 3 * l0], res_vec[3 * s.n_cortex + 1, 3 * l1] = 3.0, 4.0
    w_d, e_d = dv.cortical_ctf_weights(res_vec, s.fwd["src"], s.labels, [[s.n_cortex]], s.avg_mat)
    assert (float(e_d[0]), float(w_d[0, 0]), float(w_d[0, 1])) == pytest.approx((25.0, 0.36, 0.64), abs=1e-12)
    res_sc = np.zeros((n_tot, n_tot))
    res_sc[0, l0], res_sc[0, l1] = 3.0, 4.0
    w_c, e_c = dv.cortical_ctf_weights(res_sc, s.fwd["src"], s.labels, [[0]], s.avg_mat)
    assert (float(e_c[0]), float(w_c[0, 0]), float(w_c[0, 1])) == pytest.approx((25.0, 0.36, 0.64), abs=1e-12)
    deep_groups = [(s.n_cortex + s.structures[n]).tolist() for n in VOLUME_LABELS]
    real_w, _ = dv.cortical_ctf_weights(resolution_matrix(s.info, s.inv, s.fwd, s.M), s.inv["src"], s.labels, deep_groups, s.avg_mat)
    assert real_w.shape == (len(VOLUME_LABELS), len(s.labels)) and np.all(real_w >= 0.0)
    np.testing.assert_allclose(real_w.sum(axis=1), 1.0, atol=1e-12)


# 4. Exact tables with skewed inputs (median != mean, abs=1e-12)
def test_validation_tables_exact_skewed():
    s0, s1 = VOLUME_LABELS[0], VOLUME_LABELS[1]
    osc_recs = []
    for sub, g0, fb0, nd0, db_n, db_i, f01, f10 in (
        ("H01", 0.02, False, False, 0.1, 1.1, 0.20, 0.01), ("H02", 0.04, True, False, 0.2, 1.2, 0.30, 0.02),
        ("H03", 0.20, False, False, 0.4, 1.4, 0.50, 0.04), ("H04", float("nan"), False, True, 2.0, 3.0, 0.90, 0.20),
    ):
        nm = {"null_db_mean": [db_n] * 17, "null_b0_db_mean": [db_n] * 17, "ctx_driver_db": [2.0] * 17,
              "leakage_gain": [g0] + [0.1] * 16, "used_abs_fallback": [fb0] + [False] * 16, "is_nan_denom": [nd0] + [False] * 16}
        injs = [{
            "structure": sn, "locus": "centroid", "method": "sloreta", "moment_nam": 20.0, "inj_sensor_power_ratio": 2.0,
            "inj_sensor_snr_db": 3.0, "inj_db_mean": db_i, "single_win_auc_pow": 0.80, "single_win_auc_db": 0.75,
            "dle_excess_mm": 10.0, "dle_raw_mm": 12.0, "peak_in_target": True, "peak_in_cortex": False,
            "deep_fpr": fv, "max_cortex_fpr": 0.05, "worst_cortex_roi": "L_V1_ROI-lh",
        } for sn, fv in ((s0, [0.9, f01] + [0.0] * 15), (s1, [f10, 0.9] + [0.0] * 15))]
        osc_recs.append({"subject": sub, "stream": "dss", "band": "beta", "snr_rec": 5.0, "n_null_blocks": 5, "n_null_trials": 250,
                         "null": {"sloreta": nm, "lcmv": nm}, "injections": injs})
    gmap_recs = [{"subject": sub, "stream": "dss", **meta, "calls": [
        {"kind": "null", "hand": "right", "alpha": 0.5, "structure": "null", "moment_nam": 0.0, "converged": True, "n_iterations": 10, "total_energy": 10.0, "structure_energies": [en] + [0.0] * 16},
        {"kind": "injected", "hand": "right", "alpha": 0.5, "structure": s0, "moment_nam": 20.0, "converged": conv, "n_iterations": nit, "total_energy": 20.0, "structure_energies": [5.0] + [0.0] * 16, "dle_all_mm": da, "dle_vol_mm": dv_, "active_in_target": True},
    ]} for sub, meta, conv, nit, en, da, dv_ in (
        ("H01", {}, True, 20, 0.0, 4.0, float("nan")),
        ("H02", {"n_iterations_base": 1}, True, 24, 1.0, 6.0, 6.0),
        ("H03", {}, False, 5, 0.0, 20.0, 14.0),
        ("H04", {"n_iterations_base": 1}, True, 8, 0.0, 30.0, 26.0),
    )]
    ctrl_recs = [{"subject": sub, "stream": "dss", "band": "beta",
                  "omitted_controls": [{"injected_locus": "Right-VentralDC", "method": "sloreta", "dle_excess_mm": 14.0, "global_peak_structure": s0, "peak_deep_structure": s0, "fpr_by_structure": {n: (fv if n == s0 else 0.0) for n in VOLUME_LABELS}}],
                  "nearest_cortex_controls": [{"control_type": "nearest_cortex", "injected_locus": "near", "target_structure": "Left-Hippocampus", "method": "sloreta", "inj_db_mean": 1.0, "null_b0_db_mean": 0.0, "fpr_at_p95": 0.20, "dle_excess_mm": 9.0, "peak_in_target": False}]}
                 for sub, fv in (("H01", 0.10), ("H02", 0.20), ("H03", 0.90))]

    osc_by_sb = {("dss", "beta"): osc_recs}
    t1 = dv._build_table1(osc_by_sb)
    t2, sp_med, _ = dv._build_spillover_and_table2(osc_by_sb)
    t4, t5 = dv._build_table4(gmap_recs), dv._build_table5(ctrl_recs)
    r1 = next(r for r in t1 if r["structure"] == s0 and r["method"] == "sloreta")
    assert (r1["null_db_med"], r1["leakage_gain_med"]) == pytest.approx((0.3, 0.04), abs=1e-12)
    assert (r1["n_valid_gain"], r1["n_fallback_abs_denom"], r1["n_nan_denom"]) == (3, 1, 1)
    r2 = next(r for r in t2 if r["structure"] == s0 and r["method"] == "sloreta")
    assert (r2["cohort_auc_db"], r2["max_incoming_fpr"], r2["max_other_deep_fpr"]) == pytest.approx((13.0 / 16.0, 0.03, 0.40), abs=1e-12)
    assert sp_med[("sloreta", "dss", "beta", 20.0)][0, 1] == pytest.approx(0.40, abs=1e-12)
    r4 = next(r for r in t4 if r["structure"] == s0)
    assert (r4["converged_frac"], r4["n_iter_med"], r4["null_active_frac"], r4["cohort_auc_energy"], r4["dle_all_mm_med"], r4["dle_vol_mm_med"]) == pytest.approx((0.75, 22.5, 0.25, 1.0, 13.0, 14.0), abs=1e-12)
    assert np.isnan(r4["max_incoming_active_frac"]) and np.isnan(r4["worst_incoming_source"])
    r5 = next(r for r in t5 if r["control_type"] == "omitted_structure" and r["target_structure"] == s0)
    assert (r5["cohort_auc_or_attr_frac"], r5["fpr_at_p95"]) == pytest.approx((1.0, 0.20), abs=1e-12)
    assert all("fiducial_sd_mm" not in r and "mean_disp_mm" not in r for r in t5)


# 5. Full-cohort aggregation writes every file
def test_aggregate_and_decide_full_cohort(tmp_path):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_cohort(in_dir)
    assert dv.aggregate_and_decide(in_dir, out_dir).stage == "deep_validation_aggregate"
    rep = out_dir / "report"
    for name in ("table1_cortex_only_null.tsv", "table2_injected_detection.tsv", "table4_gamma_map_evoked.tsv",
                 "table5_literature_controls.tsv", "table6_decision_verdict.tsv", "table6b_exploratory_verdict.tsv", "table8_structure_centroid_distances.tsv"):
        assert (rep / name).is_file() and (rep / name).stat().st_size > 0
    assert not (rep / "table7_compute.tsv").exists() and not list(rep.glob("table*.json"))
    with (rep / "table6_decision_verdict.tsv").open(encoding="utf-8") as f:
        t6 = list(csv.DictReader(f, delimiter="\t"))
    assert len(t6) == 170 and all(r["verdict"] == "PASSES_C1_C4_C5_NOT_RUN" for r in t6)
    with h5py.File(rep / "table3_spillover_matrices.h5", "r") as h:
        med = h["sloreta/dss/beta/20/fpr_median"][:]
        assert med.shape == (17, 17) and med[0, 1] == pytest.approx(0.05, abs=1e-12)
    for stem in ("fig1_cortex_only_null", "fig2_detection_curves", "fig3_beta_localisation_and_spillover", "fig4_gamma_map_evoked", "fig5_beta_literature_controls"):
        assert all((rep / f"{stem}.{ext}").stat().st_size > 0 for ext in ("png", "pdf"))


# 6. Gamma-MAP exact against MNE (converged, null, and non-converged maxit/warnings)
def test_gamma_map_evoked_exact(synth_deep_mixed, monkeypatch):
    s = synth_deep_mixed
    times = np.arange(-20, 41, dtype=np.float64) / s.sfreq
    cov_s = cleaned_noise(s.info, s.cov_broad, s.M)
    cov_s["data"] = cov_s["data"] / 10000.0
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
    with mne.utils.catch_logging("INFO") as ref_log:
        ref = mne.inverse_sparse.gamma_map(ev, s.fwd_clean, cov_s, alpha=0.5, loose=dv.LOOSE, depth=dv.DEPTH, xyz_same_gamma=True, maxit=dv.GAMMA_MAP_MAXIT, tol=dv.GAMMA_MAP_TOL, rank={"mag": s.rank}, verbose="INFO")
    ref_it = int(dv._GMAP_ITER_RE.findall(ref_log.getvalue())[-1][0]) + 1
    res = dv.run_gamma_map_evoked(ev, s.fwd_clean, cov_s, s.rank, 0.5, s.structures, all_rr, s.n_cortex, target_struct_idx=t_idx, pos_head=pos)
    assert res["converged"] is True and res["active_in_target"] is True and res["n_iterations"] == ref_it
    assert res["final_convergence_err"] <= 1e-6 and res["warnings_captured"] == 0
    assert res["total_energy"] == pytest.approx(float(np.sum(ref.data ** 2)), rel=1e-12, abs=0)
    assert int(np.argmax(res["structure_energies"])) == t_idx and (res["dle_all_mm"], res["dle_vol_mm"]) == pytest.approx((0.0, 0.0), abs=1e-12)
    null = dv.run_gamma_map_evoked(ev, s.fwd_clean, cov_s, s.rank, 0.5, s.structures, all_rr, s.n_cortex)
    assert null["dle_all_mm"] is None and null["dle_vol_mm"] is None and null["active_in_target"] is None
    np.testing.assert_allclose(null["structure_energies"], res["structure_energies"], rtol=1e-12)
    monkeypatch.setattr(dv, "GAMMA_MAP_MAXIT", 1)
    nc = dv.run_gamma_map_evoked(ev, s.fwd_clean, cov_s, s.rank, 0.5, s.structures, all_rr, s.n_cortex)
    assert nc["converged"] is False and nc["n_iterations"] == 1 and nc["warnings_captured"] >= 1 and np.isfinite(nc["final_convergence_err"])


# 7. Omitted/nearest controls exact (monkeypatch only, no test-only parameters)
def test_omitted_and_nearest_controls_exact(synth_deep_mixed, tmp_path, monkeypatch):
    s = synth_deep_mixed
    lay = DerivativeLayout(tmp_path, task="tokens")
    for p in (lay.source_models(subject="H01")["bem"], lay.trans(subject="H01", run="1", condition="Fast")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    vol_src = mne.setup_volume_source_space(subject=None, pos=20.0, sphere=(0.0, 0.0, 0.0, 0.03), add_interpolator=False, verbose=False)
    assets = replace(s.assets, layout=lay)
    monkeypatch.setattr(dv, "load_run1_assets", lambda *a, **kw: assets)
    monkeypatch.setattr(mne, "read_bem_solution", lambda *a, **kw: s.sphere)
    monkeypatch.setattr(mne, "read_trans", lambda *a, **kw: s.trans)
    monkeypatch.setattr(mne, "setup_volume_source_space", lambda *a, **kw: vol_src)
    monkeypatch.setattr(dv, "cortical_task_weights", lambda *a, **kw: (1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels))))
    monkeypatch.setattr(dv, "DEFAULT_N_NULL_BLOCKS", 1)

    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    res = dv.run_omitted_and_nearest_controls(proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path)
    payload = json.loads(res.outputs[0].read_text(encoding="utf-8"))
    assert len(payload["omitted_controls"]) == len(dv.OMITTED_CONTROL_STRUCTURES) * len(dv.OSC_METHODS)
    assert len(payload["nearest_cortex_controls"]) == len(dv.NEAREST_CORTEX_TARGETS) * 2 * len(dv.OSC_METHODS)

    nb = dv.run_null_blocks(assets, subject="H01", stream="dss", band="beta", seed=dv.DEFAULT_SEED)
    omit_name = dv.OMITTED_CONTROL_STRUCTURES[0]
    fwd_omit = cleaned_forward(s.info, mne.make_forward_solution(s.info, trans=s.trans, src=vol_src, bem=s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False), s.M)
    v_omit, pos_omit = dv.nearest_centroid_vertex(fwd_omit["source_rr"])
    ori = dv.random_unit_vector(dv.child_rng(dv.DEFAULT_SEED, "H01", "dss", "beta", "omitted_ori", omit_name))
    raw_omit = dv.simulate_burst_raw(s.info, fwd_omit, v_omit, dv.BENCHMARK_MOMENT_NAM, "beta", nb["n_sim"], nb["onsets"], nb["base_len"], nb["targ_len"], dv.child_rng(dv.DEFAULT_SEED, "H01", "dss", "beta", "omitted_wave", omit_name), ori_unit=ori)
    rec_inj, _ = dv.inject_and_reconstruct(assets, nb["y_null_0"], raw_omit, "beta", nb["onsets"], nb["base_len"], nb["targ_len"])
    ref_fpr = np.mean(rec_inj["sloreta"]["targ_power"][:, len(s.labels):] > nb["null_pooled"]["sloreta"]["tau_pow"][None, len(s.labels):], axis=0)
    rec0 = next(r for r in payload["omitted_controls"] if r["injected_locus"] == omit_name and r["method"] == "sloreta")
    assert [rec0["fpr_by_structure"][n] for n in VOLUME_LABELS] == pytest.approx(ref_fpr.tolist(), abs=1e-12)
    ref_dle = float(np.linalg.norm(s.fwd["source_rr"][int(np.argmax(rec_inj["sloreta"]["full_targ_power"] - nb["null_pooled"]["sloreta"]["full_targ_power"]))] - pos_omit) * 1000.0)
    assert rec0["dle_excess_mm"] == pytest.approx(ref_dle, abs=1e-12)


# 8. run_null_blocks same seed (monkeypatching cortical_task_weights)
def test_run_null_blocks_same_seed(synth_deep_mixed, monkeypatch):
    s = synth_deep_mixed
    monkeypatch.setattr(dv, "cortical_task_weights", lambda *a, **kw: (1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels))))
    monkeypatch.setattr(dv, "DEFAULT_N_NULL_BLOCKS", 2)
    ra = dv.run_null_blocks(s.assets, subject="H01", stream="dss", band="beta", seed=42)
    rb = dv.run_null_blocks(s.assets, subject="H01", stream="dss", band="beta", seed=42)
    rc = dv.run_null_blocks(s.assets, subject="H01", stream="dss", band="beta", seed=43)
    np.testing.assert_array_equal(ra["y_null_0"], rb["y_null_0"])
    assert not np.array_equal(ra["y_null_0"], rc["y_null_0"])
    for m in dv.OSC_METHODS:
        np.testing.assert_array_equal(ra["null_pooled"][m]["tau_pow"], rb["null_pooled"][m]["tau_pow"])


# 9. simulate_burst_raw (3 cases: mixed volume, volume-only, cortical surface)
def test_simulate_burst_raw_three_regimes(synth_deep_mixed):
    s = synth_deep_mixed
    onsets, bl, tl, n_t, f0 = np.array([100, 400]), 50, 60, 800, 0.5 * sum(BANDS["beta"])
    win = signal.windows.tukey(tl, alpha=min(1.0, 2.0 * int(round(0.1 * s.sfreq)) / tl)).astype(np.float64)
    t_win = np.arange(tl, dtype=np.float64) / s.sfreq

    def _wave(seed):
        rng, w = np.random.default_rng(seed), np.zeros(n_t)
        for o in onsets:
            w[o + bl : o + bl + tl] = 20e-9 * win * np.sin(2.0 * np.pi * f0 * t_win + float(rng.uniform(0.0, 2.0 * np.pi)))
        return w

    ori_m = np.array([0.6, -0.8, 0.0])
    raw_m = dv.simulate_burst_raw(s.info, s.fwd_clean, 0, 20.0, "beta", n_t, onsets, bl, tl, np.random.default_rng(5), ori_unit=ori_m)
    exp_m = (s.M @ s.fwd["sol"]["data"][:, 3 * s.n_cortex : 3 * s.n_cortex + 3] @ ori_m)[:, None] * _wave(5)[None, :]
    np.testing.assert_allclose(raw_m.get_data(), exp_m, rtol=1e-12, atol=1e-12 * np.max(np.abs(exp_m)))

    ori_v = np.array([0.0, 0.6, 0.8])
    vol_src = mne.setup_volume_source_space(subject=None, pos=20.0, sphere=(0.0, 0.0, 0.0, 0.03), add_interpolator=False, verbose=False)
    fwd_v = cleaned_forward(s.info, mne.make_forward_solution(s.info, trans=s.trans, src=vol_src, bem=s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False), s.M)
    raw_v = dv.simulate_burst_raw(s.info, fwd_v, 0, 20.0, "beta", n_t, onsets, bl, tl, np.random.default_rng(6), ori_unit=ori_v)
    exp_v = (fwd_v["sol"]["data"][:, :3] @ ori_v)[:, None] * _wave(6)[None, :]
    np.testing.assert_allclose(raw_v.get_data(), exp_v, rtol=1e-12, atol=1e-12 * np.max(np.abs(exp_v)))

    raw_c = dv.simulate_burst_raw(s.info, s.fwd_ctx_mag, 3, 20.0, "beta", n_t, onsets, bl, tl, np.random.default_rng(7))
    fwd_fix = mne.convert_forward_solution(s.fwd_ctx_mag, surf_ori=True, force_fixed=True, use_cps=True, copy=True, verbose=False)
    exp_c = fwd_fix["sol"]["data"][:, 3:4] * _wave(7)[None, :]
    np.testing.assert_allclose(raw_c.get_data(), exp_c, rtol=1e-12, atol=1e-12 * np.max(np.abs(exp_c)))


# 10. Non-finite cortical raise
def test_cortical_task_weights_raises_on_nonfinite(tmp_path):
    lay = DerivativeLayout(tmp_path, task="tokens")
    for lock in ("go", "enter"):
        arr = np.full((2, 1, 377, 6), 4.0)
        if lock == "go":
            arr[0, 0, 5, :] = np.nan
        p = lay.band_power_means(subject="H01", stream="dss", lock=lock)
        p.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(p, "w") as h:
            h.create_dataset("bands", data=np.array([b"beta"]))
            h.create_dataset("times", data=np.linspace(-0.5, 0.0, 6))
            h.create_dataset("condition_n", data=np.array([10, 5]))
            h.create_dataset("condition_power", data=arr)
    with pytest.raises(ValueError, match="Non-finite cortical"):
        dv.cortical_task_weights(lay, "H01", "dss", "beta")


# 11. Invalid CP4 snr_rec raise (missing file + invalid value)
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


# 12. Short empty-room raise
def test_run_null_blocks_rejects_short_emptyroom(synth_deep_mixed, monkeypatch):
    s = synth_deep_mixed
    monkeypatch.setattr(dv, "cortical_task_weights", lambda *a, **kw: (np.ones(len(s.labels)), np.ones(len(s.labels))))
    with pytest.raises(ValueError, match="shorter than 64 s"):
        dv.run_null_blocks(replace(s.assets, er_clean=s.er_clean[:, :4000]), subject="H01", stream="dss", band="beta", seed=1)


# 13. Incomplete-cohort raise (3 kinds: osc, gmap, ctrl)
@pytest.mark.parametrize("rel,pat", [
    ("osc/sub-H19_proc-dss_band-gamma_osc.json", r"osc\(dss, gamma\).*H19"),
    ("gmap/sub-H05_proc-ica_gmap.json", r"gmap\(ica\).*H05"),
    ("ctrl/sub-H26_proc-dss_band-beta_ctrl.json", r"ctrl\(dss, beta\).*H26"),
])
def test_aggregate_rejects_incomplete_cohort(tmp_path, rel, pat):
    _write_cohort(tmp_path / "in")
    (tmp_path / "in" / rel).unlink()
    with pytest.raises(ValueError, match=pat):
        dv.aggregate_and_decide(tmp_path / "in", tmp_path / "out")


# 14. score_injection exact
def test_score_injection_exact():
    y_null = np.random.default_rng(3).standard_normal((4, 20))
    null_rec = {"targ_power": np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 1.0]]), "db": np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
                "full_targ_power": np.array([10.0, 1.0, 1.0]), "tau_pow": np.array([2.0, 1.0, 1.0])}
    inj_rec = {"targ_power": np.array([[1.0, 1.0, 0.5], [1.0, 2.0, 3.0]]), "db": np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 1.0]]),
               "full_targ_power": np.array([11.0, 5.0, 2.0])}
    all_rr = np.array([[0.012, 0.0, 0.0], [0.005, 0.0, 0.0], [0.020, 0.0, 0.0]])
    sc = dv.score_injection(null_rec, inj_rec, 2.0 * y_null, y_null, target_col=1, pos_head=np.zeros(3), all_rr=all_rr,
                            n_cortex=1, target_vertices=np.array([1]), targ_idx=np.arange(20).reshape(2, 10), n_ctx_labels=1)
    assert (sc["inj_sensor_power_ratio"], sc["inj_sensor_snr_db"], sc["single_win_auc_db"]) == pytest.approx((4.0, 10.0 * np.log10(4.0), 0.875), abs=1e-12)
    assert sc["deep_fpr"].tolist() == [0.5, 0.5] and (sc["dle_excess_mm"], sc["dle_raw_mm"]) == pytest.approx((5.0, 12.0), abs=1e-12)
    assert sc["peak_in_target"] is True and sc["peak_in_cortex"] is False


# 15. compute_leakage_gain exact
def test_compute_leakage_gain_exact():
    res = dv.compute_leakage_gain(np.array([-0.20, 0.30, 0.40, np.nan]), np.array([5.0, -5.0]),
                                  np.array([[0.75, 0.25], [0.5, 0.5], [0.0, 0.0], [0.75, 0.25]]), floor_db=0.05)
    assert (res["leakage_gain"][0], res["leakage_gain"][1]) == pytest.approx((0.08, 0.06), abs=1e-12)
    assert np.isnan(res["leakage_gain"][2]) and np.isnan(res["leakage_gain"][3])
    assert res["used_abs_fallback"].tolist() == [False, True, False, False]
    assert res["is_nan_denom"].tolist() == [False, False, True, False]


# Omitted-structure forward applies CTF grade-3 compensation from raw_info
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
        raw_info["comps"] = [{
            "ctfkind": 3, "kind": 3, "save_calibrated": False, "rowcals": np.ones(len(all_mags)), "colcals": np.ones(4),
            "data": {"nrow": len(all_mags), "ncol": 4, "row_names": all_mags, "col_names": ref_names, "data": comp_mat},
        }]
    sim_info = mne.pick_info(raw_info, list(range(len(mag_names))), copy=True, verbose=False)
    sim_info["bads"] = []
    assert len(raw_info["comps"]) == 1 and len(sim_info["comps"]) == 0

    lay = DerivativeLayout(tmp_path, task="tokens")
    for p in (lay.source_models(subject="H01")["bem"], lay.trans(subject="H01", run="1", condition="Fast")):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    vol_src = mne.setup_volume_source_space(subject=None, pos=20.0, sphere=(0.0, 0.0, 0.0, 0.03), add_interpolator=False, verbose=False)
    fwd_comp = mne.make_forward_solution(raw_info, trans=s.trans, src=s.src, bem=s.sphere, meg=True, eeg=False, verbose=False)
    fwd_comp_clean = cleaned_forward(raw_info, fwd_comp, s.M)
    assets = replace(
        s.assets, layout=lay, raw_info=raw_info, sim_info=sim_info, fwd=fwd_comp, fwd_clean=fwd_comp_clean,
        fwd_mag=mne.pick_channels_forward(fwd_comp_clean, mag_names, ordered=True, verbose=False),
        fwd_ctx_mag=dv.slice_cortical_forward(fwd_comp_clean, mag_names),
    )
    captured, orig_sim_burst = [], dv.simulate_burst_raw
    monkeypatch.setattr(dv, "load_run1_assets", lambda *a, **kw: assets)
    monkeypatch.setattr(mne, "read_bem_solution", lambda *a, **kw: s.sphere)
    monkeypatch.setattr(mne, "read_trans", lambda *a, **kw: s.trans)
    monkeypatch.setattr(mne, "setup_volume_source_space", lambda *a, **kw: vol_src)
    monkeypatch.setattr(dv, "cortical_task_weights", lambda *a, **kw: (1e-9 * np.ones(len(s.labels)), 2e-9 * np.ones(len(s.labels))))
    monkeypatch.setattr(dv, "DEFAULT_N_NULL_BLOCKS", 1)
    monkeypatch.setattr(dv, "OMITTED_CONTROL_STRUCTURES", ("Right-VentralDC",))
    monkeypatch.setattr(dv, "NEAREST_CORTEX_TARGETS", ())
    monkeypatch.setattr(dv, "simulate_burst_raw", lambda info, fwd_mag, *a, **kw: (captured.append(fwd_mag), orig_sim_burst(info, fwd_mag, *a, **kw))[1])

    dv.run_omitted_and_nearest_controls(SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens"), subject="H01", stream="dss", band="beta", out_dir=tmp_path, seed=17)
    fwd_used = captured[0]
    assert len(captured) == 1 and fwd_used["sol"]["row_names"] == mag_names and np.array_equal(fwd_used["sol"]["data"], fwd_used["_orig_sol"])

    g_uncomp = mne.make_forward_solution(sim_info, trans=s.trans, src=vol_src, bem=s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False)["sol"]["data"]
    ref_info = mne.pick_info(raw_info, list(range(len(all_mags), len(all_mags) + 4)), copy=True, verbose=False)
    for ch in ref_info["chs"]:
        ch["kind"] = FIFF.FIFFV_MEG_CH
    g_ref = mne.make_forward_solution(ref_info, trans=s.trans, src=vol_src, bem=s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False)["sol"]["data"]
    g_expected = s.M @ (g_uncomp - comp_mat[: len(mag_names)] @ g_ref)
    np.testing.assert_allclose(fwd_used["sol"]["data"], g_expected, rtol=1e-12, atol=0.0)
    assert np.linalg.norm(fwd_used["sol"]["data"] - s.M @ g_uncomp) / np.linalg.norm(g_expected) > 0.05


# 17. recorded_band_snr excludes bad channels from both sides
def test_recorded_band_snr_excludes_bads_both_sides():
    sfreq, n_t = 200.0, 2000
    beta = np.sin(2.0 * np.pi * 20.0 * np.arange(n_t) / sfreq)
    info_r = mne.create_info(["M0", "M1", "M2", "REF0"], sfreq, ["mag", "mag", "mag", "ref_meg"])
    info_r["bads"] = ["M0"]
    info_e = mne.create_info(["M0", "M1", "M2"], sfreq, ["mag", "mag", "mag"])
    info_e["bads"] = ["M2"]
    raw_r = mne.io.RawArray(np.vstack([1000.0 * beta, 3.0 * beta, 50.0 * beta, beta]), info_r, verbose=False)
    raw_e = mne.io.RawArray(np.vstack([100.0 * beta, beta, 100.0 * beta]), info_e, verbose=False)
    # Only M1 is good on both sides: power ratio = 3^2 / 1^2 = 9 -> excess SNR = 8.0.
    assert dv.recorded_band_snr(raw_r, raw_e, "beta") == pytest.approx((8.0, 8.0), rel=1e-12, abs=0.0)


# Evoked simulation floor hit and gmap JSON metadata
def test_evoked_floor_hit_and_gmap_subject_json(synth_deep_mixed, tmp_path, monkeypatch):
    s = synth_deep_mixed
    lay = DerivativeLayout(tmp_path, task="tokens")
    erp_path = lay.evoked(subject="H01", stream="dss", lock="enter", space="HCPMMP1")
    erp_path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(-40, 61, dtype=np.float64) / s.sfreq
    with h5py.File(erp_path, "w") as h:
        h.create_dataset("conditions", data=np.array([b"fast-right", b"fast-left"]))
        h.create_dataset("n_trials", data=np.array([10.0, 10.0]))
        h.create_dataset("times", data=times)
        h.create_dataset("erp", data=np.broadcast_to(np.sin(2.0 * np.pi * 5.0 * times), (2, len(s.labels), times.size)).copy())
    er_avg = s.er_clean[:, : 100 * times.size].reshape(s.er_clean.shape[0], 100, times.size).mean(axis=1)
    rms_er = float(np.sqrt(np.mean(er_avg * er_avg)))

    monkeypatch.setattr(dv, "_real_button_press_sensor_rms", lambda *a: 2.0 * rms_er)
    ev_hi, n_hi, hit_hi = dv.simulate_button_press_evoked(lay, "H01", "dss", s.fwd_ctx_mag, s.labels, s.er_clean, s.info, "right")
    monkeypatch.setattr(dv, "_real_button_press_sensor_rms", lambda *a: 0.5 * rms_er)
    ev_lo, n_lo, hit_lo = dv.simulate_button_press_evoked(lay, "H01", "dss", s.fwd_ctx_mag, s.labels, s.er_clean, s.info, "left")
    assert (n_hi, hit_hi, n_lo, hit_lo) == (100, False, 100, True)
    assert float(np.sqrt(np.mean((ev_hi.data - er_avg) ** 2))) == pytest.approx(np.sqrt(3.0) * rms_er, rel=1e-12, abs=0)
    assert float(np.sqrt(np.mean((ev_lo.data - er_avg) ** 2))) == pytest.approx(0.05 * rms_er, rel=1e-12, abs=0)

    cov_path = lay.source_models(subject="H01")["cov"]
    cov_path.parent.mkdir(parents=True, exist_ok=True)
    cov_path.touch()
    monkeypatch.setattr(dv, "load_run1_assets", lambda *a, **kw: replace(s.assets, layout=lay))
    monkeypatch.setattr(mne, "read_cov", lambda *a, **kw: s.cov_broad)
    monkeypatch.setattr(dv, "simulate_button_press_evoked", lambda *a: (ev_hi, 100, a[-1] == "right"))
    stub = {"converged": True, "n_iterations": 1, "final_convergence_err": 0.0, "warnings_captured": 0, "total_energy": 0.0, "structure_energies": [0.0] * 17, "dle_all_mm": None, "dle_vol_mm": None, "active_in_target": None}
    monkeypatch.setattr(dv, "run_gamma_map_evoked", lambda *a, **kw: stub)
    res = dv.run_gamma_map_subject(SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens"), subject="H01", stream="dss", out_dir=tmp_path)
    payload = json.loads(res.outputs[0].read_text(encoding="utf-8"))
    assert payload["n_iterations_base"] == 1 and payload["evoked_floor_hits"] == 1 and len(payload["calls"]) == 83


# recorded_band_snr exact (above floor, floor binding, shared good magnetometers)
def test_recorded_band_snr_exact():
    sfreq, n_t = 200.0, 4000
    t = np.arange(n_t, dtype=np.float64) / sfreq
    base = np.vstack([np.sin(2.0 * np.pi * 20.0 * t), np.cos(2.0 * np.pi * 20.0 * t)]) * 1e-13
    info = mne.create_info(["MAG0", "MAG1"], sfreq, "mag")
    er_raw = mne.io.RawArray(base, info.copy(), verbose=False)
    assert dv.recorded_band_snr(mne.io.RawArray(2.0 * base, info.copy(), verbose=False), er_raw, "beta") == pytest.approx((3.0, 3.0), abs=1e-12)
    assert dv.recorded_band_snr(mne.io.RawArray(0.5 * base, info.copy(), verbose=False), er_raw, "beta") == pytest.approx((0.1, -0.75), abs=1e-12)
    bad_info = info.copy()
    bad_info["bads"] = ["MAG1"]
    bad_data = np.vstack([2.0 * base[0], 100.0 * base[1]])
    assert dv.recorded_band_snr(mne.io.RawArray(bad_data, bad_info, verbose=False), er_raw, "beta") == pytest.approx((3.0, 3.0), abs=1e-12)
