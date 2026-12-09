"""Contract and mutation tests for meg_tokens.workflows.deep_validation."""

from __future__ import annotations

import inspect
import json
from dataclasses import replace
from types import SimpleNamespace

import mne
import numpy as np
import pytest
from mne.io.constants import FIFF
from scipy import stats

from meg_tokens.io import DerivativeLayout
from meg_tokens.meg.sources import DEPTH, LOOSE, VOLUME_LABELS, cleaned_noise
from meg_tokens.workflows import deep_constants as dc
from meg_tokens.workflows import deep_validation as dv


def test_constants_and_decision_rule(tmp_path):
    exp_fpr = int(stats.binom.ppf(0.95, 190, 0.05)) / 190
    assert dc.binomial_fpr_upper_bound(190, 0.05) == pytest.approx(exp_fpr, abs=1e-12)
    np.testing.assert_allclose(
        dc.power_to_db(np.array([10.0, 0.0]), np.array([1.0, 1.0])), [10.0, -3000.0], atol=1e-12,
    )
    assert dc.passes_criterion2(0.10, 16, dc.STRICT_RULE) is True
    assert dc.passes_criterion2(0.25, 16, dc.STRICT_RULE) is False
    assert dc.passes_criterion2(0.25, 16, dc.LENIENT_RULE) is True
    assert dc.passes_criterion2(0.05, 15, dc.LENIENT_RULE) is False
    hdr = dict(structure="Right-Cerebellum-Cortex", method="sloreta", band="beta", n_subjects=32)
    b1 = {**hdr, "leakage_gain_med": 0.05, "n_valid_gain": 32}
    b2 = {
        **hdr, "locus": "centroid", "moment_nam": 20.0, "inj_sensor_power_ratio_med": 2.0,
        "cohort_auc_db": 0.90, "single_win_auc_db_med": 0.85, "single_win_auc_db_q25": 0.75,
        "dle_excess_mm_med": 8.0, "peak_in_target_n": 24, "peak_in_target_frac": 0.75,
        "max_incoming_fpr": 0.05, "max_other_deep_fpr": 0.95,
    }

    def _ev(dss=None, ica=None, **kw):
        t1 = [{**b1, "stream": s, **{k: v for k, v in (o or {}).items() if k in b1}}
              for s, o in (("dss", dss), ("ica", ica))]
        t2 = [{**b2, "stream": s, **{k: v for k, v in (o or {}).items() if k in b2}}
              for s, o in (("dss", dss), ("ica", ica))]
        return dv.evaluate_decision_rule(t1, t2, **kw)[0]

    v_ok = _ev()
    assert (v_ok["verdict"], v_ok["failing_criteria"]) == ("PASSES_C1_C4", "none")
    assert "c5_coreg" not in v_ok
    assert _ev(ica={"leakage_gain_med": 0.25})["failing_criteria"] == "C2"
    assert _ev(dss={"single_win_auc_db_med": 0.69})["failing_criteria"] == "C1"
    assert _ev(dss={"n_valid_gain": 15, "max_incoming_fpr": np.nan})["failing_criteria"] == "C2;C4"
    ov = dict(
        cohort_auc_db=0.70 - 5e-16, single_win_auc_db_med=0.60, single_win_auc_db_q25=0.55,
        leakage_gain_med=0.50 + 5e-16, dle_excess_mm_med=20.0, peak_in_target_n=11,
        peak_in_target_frac=11.0 / 32.0, max_incoming_fpr=0.25,
    )
    lkw = dict(rule=dc.LENIENT_RULE, pass_label="LENIENT_PASS", fail_label="LENIENT_FAIL")
    assert _ev(ov, ov, **lkw)["verdict"] == "LENIENT_PASS"
    assert _ev({**ov, "max_incoming_fpr": 0.25 + 1e-6}, ov, **lkw)["verdict"] == "LENIENT_FAIL"
    with pytest.raises(ValueError):
        dv.aggregate_and_decide(tmp_path, tmp_path / "out")


def test_omitted_ctf_and_nearest_controls(synth_deep_mixed, tmp_path, monkeypatch):
    s = synth_deep_mixed
    mags = list(s.info.ch_names)
    raw_info = mne.create_info([*mags, "REF0"], s.sfreq, ["mag"] * len(mags) + ["ref_meg"])
    comp = np.linspace(-2.0, 4.0, len(mags)).reshape(len(mags), 1)
    ref_loc = np.array([0.18, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    with raw_info._unlock():
        raw_info["dev_head_t"] = s.info["dev_head_t"]
        for i, ch in enumerate(raw_info["chs"]):
            ch["coord_frame"] = FIFF.FIFFV_COORD_DEVICE
            ch["loc"] = s.info["chs"][i]["loc"].copy() if i < len(mags) else ref_loc
            ch["coil_type"] = int(FIFF.FIFFV_COIL_POINT_MAGNETOMETER) | (
                (3 << 16) if i < len(mags) else 0
            )
        raw_info["comps"] = [{
            "ctfkind": 3, "kind": 3, "save_calibrated": False, "rowcals": np.ones(len(mags)),
            "colcals": np.ones(1),
            "data": {"data": comp.copy(), "nrow": len(mags), "ncol": 1,
                     "row_names": mags, "col_names": ["REF0"]},
        }]
    lay = DerivativeLayout(tmp_path, task="tokens")
    for p in (
        lay.source_models(subject="H01")["bem"],
        lay.trans(subject="H01", run="1", condition="Fast"),
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    vol = mne.setup_volume_source_space(
        None, pos=20.0, sphere=(0.0, 0.0, 0.0, 0.03), add_interpolator=False, verbose=False,
    )
    rr = np.asarray(s.fwd["source_rr"], dtype=np.float64)
    n_ctx = len(s.labels)
    n_tot = s.n_cortex + s.n_vol
    hipp_i = VOLUME_LABELS.index("Left-Hippocampus")
    hipp_v = np.asarray(s.structures["Left-Hippocampus"], dtype=int)
    hipp_rr = rr[s.n_cortex + hipp_v]
    hipp_k = int(np.argmin(np.linalg.norm(hipp_rr - hipp_rr.mean(axis=0), axis=1)))
    v_hipp = int(hipp_v[hipp_k])
    v_near = int(np.argmin(np.linalg.norm(rr[: s.n_cortex] - hipp_rr[hipp_k], axis=1)))
    fwd_u = mne.make_forward_solution(
        s.info, s.trans, vol, s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False,
    )
    o_rr = fwd_u["source_rr"]
    pos_omit = o_rr[int(np.argmin(np.linalg.norm(o_rr - o_rr.mean(axis=0), axis=1)))]
    v_d1 = s.n_cortex + int(s.structures[VOLUME_LABELS[1]][0])
    y_r = np.tile(np.arange(20, dtype=np.float64), (len(mags), 1))
    nm = dict(
        targ_power=np.ones((2, n_ctx + 17)), db=np.zeros((2, n_ctx + 17)),
        full_targ_power=np.zeros(n_tot), tau_pow=np.ones(n_ctx + 17),
        block0_db_mean=np.full(n_ctx + 17, 0.25),
    )
    null_res = dict(
        n_sim=20, onsets=np.array([0, 10]), base_len=5, targ_len=5, er_rolled=False,
        y_null_0=y_r, y_null_0_band=y_r, null_pooled={"sloreta": nm, "lcmv": nm},
    )
    calls = []
    fwds = []

    def _burst(info, fwd_m, v_idx, mom, *a, ori_unit=None):
        calls.append((int(v_idx), float(mom), ori_unit))
        fwds.append(fwd_m)
        return SimpleNamespace(tag=len(calls) - 1)

    def _inj(assets, y_n, raw_sig, *a, **kw):
        rm = {m: dict(targ_power=np.full((2, n_ctx + 17), 0.5), db=np.zeros((2, n_ctx + 17)),
                      full_targ_power=np.zeros(n_tot)) for m in ("sloreta", "lcmv")}
        sl = rm["sloreta"]
        if raw_sig.tag == 0:
            sl["full_targ_power"][[0, v_d1]] = [10.0, 5.0]
        elif raw_sig.tag in (2, 3):
            is_n = raw_sig.tag == 2
            sl["db"][:, n_ctx + hipp_i] = [1.0, 3.0] if is_n else [4.0, 6.0]
            sl["full_targ_power"][v_near if is_n else s.n_cortex + v_hipp] = 9.0
        return rm, 2.0 * y_r

    assets = replace(s.assets, layout=lay, raw_info=raw_info, snr_rec=1.8, snr_rec_raw=1.4)
    for obj, attr, fn in (
        (dv, "load_run1_assets", lambda *a, **kw: assets),
        (mne, "read_bem_solution", lambda *a, **kw: s.sphere),
        (mne, "read_trans", lambda *a, **kw: s.trans),
        (mne, "setup_volume_source_space", lambda *a, **kw: vol),
        (dv, "run_null_blocks", lambda *a, **kw: null_res),
        (dv, "simulate_burst_raw", _burst),
        (dv, "inject_and_reconstruct", _inj),
    ):
        monkeypatch.setattr(obj, attr, fn)
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    out = dv.run_omitted_and_nearest_controls(
        proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path,
    )
    payload = json.loads(out.outputs[0].read_text(encoding="utf-8"))
    ref_info = mne.pick_info(raw_info, [len(mags)], copy=True, verbose=False)
    ref_info["chs"][0]["kind"] = FIFF.FIFFV_MEG_CH
    g_ref = mne.make_forward_solution(
        ref_info, s.trans, vol, s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False,
    )["sol"]["data"]
    g_u = fwd_u["sol"]["data"]
    g_exp = s.M @ (g_u - comp @ g_ref)
    np.testing.assert_allclose(fwds[0]["sol"]["data"], g_exp, rtol=1e-12, atol=0.0)
    assert np.linalg.norm(fwds[0]["sol"]["data"] - s.M @ g_u) / np.linalg.norm(g_exp) > 0.05
    assert (payload["snr_rec"], payload["snr_rec_raw"]) == pytest.approx((1.8, 1.4), abs=1e-12)
    o_sl = next(r for r in payload["omitted_controls"] if r["method"] == "sloreta")
    assert (o_sl["global_peak_structure"], o_sl["peak_deep_structure"]) == (
        "cortex", VOLUME_LABELS[1],
    )
    assert o_sl["dle_excess_mm"] == pytest.approx(1000.0 * np.linalg.norm(rr[0] - pos_omit))
    assert calls[2][0] == v_near and calls[2][2] is None and calls[3][0] == v_hipp
    nc = {
        r["control_type"]: r
        for r in payload["nearest_cortex_controls"]
        if r["method"] == "sloreta" and r["target_structure"] == "Left-Hippocampus"
    }
    assert (nc["nearest_cortex"]["inj_db_mean"], nc["nearest_cortex"]["peak_in_target"]) == (
        pytest.approx(2.0), False,
    )
    assert (
        nc["nearest_cortex_true_deep"]["inj_db_mean"],
        nc["nearest_cortex_true_deep"]["peak_in_target"],
    ) == (pytest.approx(5.0), True)


def test_gamma_map_iterations_and_empty_log(synth_deep_mixed, monkeypatch):
    from mne.inverse_sparse._gamma_map import _gamma_map_opt

    assert "range(maxit)" in inspect.getsource(_gamma_map_opt)
    s = synth_deep_mixed
    times = np.arange(-20, 41, dtype=np.float64) / s.sfreq
    cov_s = cleaned_noise(s.info, s.cov_broad, s.M)
    cov_s["data"] /= 10000.0
    rr = np.asarray(s.fwd["source_rr"], dtype=np.float64)
    t_idx = VOLUME_LABELS.index("Right-Cerebellum-Cortex")
    cb_v = np.asarray(s.structures["Right-Cerebellum-Cortex"], dtype=int)
    cb_rr = rr[s.n_cortex + cb_v]
    cb_k = int(np.argmin(np.linalg.norm(cb_rr - cb_rr.mean(axis=0), axis=1)))
    pulse = 5e-8 * np.exp(-0.5 * (times / 0.02) ** 2)
    vno = np.array([int(s.fwd["src"][2]["vertno"][int(cb_v[cb_k])])], dtype=int)
    stc_in = mne.MixedVectorSourceEstimate(
        (np.array([1.0, 0.0, 0.0])[:, None] * pulse[None, :])[None, :, :],
        vertices=[np.array([], dtype=int), np.array([], dtype=int), vno],
        tmin=float(times[0]), tstep=1.0 / s.sfreq,
    )
    ev = mne.simulation.simulate_evoked(s.fwd_clean, stc_in, s.info, cov=None, verbose=False)
    gm_kw = dict(
        alpha=0.5, loose=LOOSE, depth=DEPTH, xyz_same_gamma=True,
        tol=1e-6, pca=True, rank={"mag": s.rank}, verbose="INFO",
    )
    with mne.utils.catch_logging("INFO") as one_log:
        mne.inverse_sparse.gamma_map(ev, s.fwd_clean, cov_s, maxit=1, **gm_kw)
    assert "Iteration: 0" in one_log.getvalue()
    with mne.utils.catch_logging("INFO") as ref_log:
        ref = mne.inverse_sparse.gamma_map(ev, s.fwd_clean, cov_s, maxit=10000, **gm_kw)
    iter_lines = [ln for ln in ref_log.getvalue().splitlines() if "Iteration:" in ln]
    last_k = int(iter_lines[-1].split("Iteration:")[1].split()[0].rstrip("."))
    gm_args = (ev, s.fwd_clean, cov_s, s.rank, 0.5, s.structures, rr, s.n_cortex)
    res = dv.run_gamma_map_evoked(*gm_args, target_struct_idx=t_idx, pos_head=cb_rr[cb_k])
    assert res["converged"] is True and res["n_iterations"] == last_k + 1
    assert res["convergence_error"] <= 1e-6 and "final_convergence_err" not in res
    assert res["total_energy"] == pytest.approx(float(np.sum(ref.data ** 2)), rel=1e-12)
    assert (res["dle_all_mm"], res["dle_vol_mm"]) == pytest.approx((0.0, 0.0), abs=1e-12)
    for mod in (dc, dv):
        if hasattr(mod, "GAMMA_MAP_MAXIT"):
            monkeypatch.setattr(mod, "GAMMA_MAP_MAXIT", 1)
    nc = dv.run_gamma_map_evoked(*gm_args)
    assert nc["converged"] is False and nc["n_iterations"] == 1
    monkeypatch.setattr(mne.inverse_sparse, "gamma_map", lambda *a, **kw: ref)
    with pytest.raises(ValueError):
        dv.run_gamma_map_evoked(*gm_args)
