"""Contract and mutation tests for meg_tokens.workflows.deep_closed_loop."""

from __future__ import annotations

import csv
from dataclasses import replace
from types import SimpleNamespace

import h5py
import mne
import numpy as np
import pytest
from scipy import stats

from meg_tokens.core import STREAMS
from meg_tokens.meg.sources import VOLUME_LABELS
from meg_tokens.workflows import deep_closed_loop as dcl
from meg_tokens.workflows import deep_constants as dc
from meg_tokens.workflows import deep_validation as dv


def _write_h5(path, tree, attrs=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(attrs or {})

        def _put(grp, mapping):
            for k, v in mapping.items():
                if isinstance(v, dict):
                    _put(grp.require_group(k), v)
                else:
                    is_str = isinstance(v, (list, tuple)) and isinstance(v[0], str)
                    grp.create_dataset(k, data=np.asarray(v, dtype="S" if is_str else None))

        _put(handle, tree)


def test_closed_loop_snr_option_b_and_parallel(synth_deep_mixed, monkeypatch):
    s = synth_deep_mixed
    n_ctx = len(s.labels)
    onsets, bl, tl = dv.make_trial_grid(s.sfreq, s.er_clean.shape[1], 100)
    raw_obs, _ = dv.simulate_cortical_null_raw(
        s.info, s.fwd_ctx_mag, s.labels, np.full(n_ctx, 1e-9), np.full(n_ctx, 3e-9),
        s.er_clean, 1.8, "beta", onsets, bl, tl, np.random.default_rng(101),
    )
    er_raw = mne.io.RawArray(s.er_clean, s.info.copy(), verbose=False)
    snr_exp, snr_raw_exp = dv.recorded_band_snr(raw_obs, er_raw, "beta")
    assert abs(snr_exp - 9.99) > 1.0
    seen_snrs = []
    orig_sim = dcl.simulate_cortical_null_raw

    def _spy(*args, **kwargs):
        seen_snrs.append(float(args[6]))
        return orig_sim(*args, **kwargs)

    monkeypatch.setattr(dcl, "simulate_cortical_null_raw", _spy)
    poison = SimpleNamespace(
        band_power_means=lambda **kw: (_ for _ in ()).throw(AssertionError("layout read")),
    )
    assets = replace(s.assets, layout=poison, snr_rec=9.99, snr_rec_raw=9.99)

    def _run(n_jobs):
        return dcl.run_closed_loop_recording(
            raw_obs, assets, band="beta", onsets=onsets, base_len=bl, targ_len=tl, n_jobs=n_jobs,
            leak_er_rngs=[np.random.default_rng(11), np.random.default_rng(12)],
            leak_rngs=[np.random.default_rng(21), np.random.default_rng(22)],
        )

    out1 = _run(1)
    assert (out1["snr_meas"], out1["snr_meas_raw"]) == pytest.approx((snr_exp, snr_raw_exp))
    np.testing.assert_allclose(seen_snrs, [snr_exp, snr_exp], rtol=1e-12, atol=0)
    monkeypatch.setattr(dcl, "simulate_cortical_null_raw", orig_sim)
    out2 = _run(2)
    np.testing.assert_array_equal(out1["w_base_hat"], out2["w_base_hat"])
    np.testing.assert_array_equal(out1["w_targ_hat"], out2["w_targ_hat"])
    for m in ("sloreta", "lcmv"):
        np.testing.assert_array_equal(
            out1["methods"][m]["leak_db_mean"], out2["methods"][m]["leak_db_mean"],
        )
    with pytest.raises(ValueError):
        dcl.phase_randomised_emptyroom(s.er_clean[:, :64], 128, np.random.default_rng(1))
    rev = list(reversed(s.labels))
    bc = dcl.resolve_buried_cortex_parcels(rev)
    idx_of = {x.name: i for i, x in enumerate(rev)}
    assert bc["insula_idx"].tolist() == [idx_of[n] for n in bc["insula_names"]]


def test_aggregate_closed_loop_n32_mutations(tmp_path):
    from meg_tokens.cli.main import build_parser

    z = np.arange(32, dtype=np.float64) - 15.5
    z /= float(np.std(z, ddof=1))
    n_u = len(dc.DEEP_UNITS)
    u_idx = {u: i for i, u in enumerate(dc.DEEP_UNITS)}
    inj_rows = [
        (u, mem, mom) for u in dc.CLOSED_LOOP_UNITS
        for mem in dc.MERGED_DEEP_UNITS.get(u, (u,))
        for mom in ((40.0,) if u == "Brain-Stem" else (20.0, 40.0))
    ]
    inj_pos = {row: j for j, row in enumerate(inj_rows)}
    lcb_v = VOLUME_LABELS.index("Left-Cerebellum-Cortex")
    rcb_key = ("Right-Cerebellum-Cortex", "Right-Cerebellum-Cortex", 20.0)
    overrides = (
        (("Left-Striatum-Pallidum", "Left-Putamen", 40.0), 0.0),
        (("Left-Striatum-Pallidum", "Left-Caudate", 20.0), 0.0),
        (("Right-Striatum-Pallidum", "Right-Putamen", 20.0), 0.42),
    )
    lp = np.array([1.0, 3.0])[None, :, None]
    leak_n = np.broadcast_to(lp, (5, 2, n_u)).copy()
    leak_i = np.broadcast_to(lp, (len(inj_rows), 2, n_u)).copy()
    null_db = np.full((250, 17), 1.0)
    null_db[:50] = 99.0
    fpr = np.full((6, 6), 0.05)
    for (r, c), v in (
        ((0, 0), 0.30), ((2, 0), 0.45), ((1, 1), 0.60), ((3, 1), 0.20), ((4, 5), 0.42),
    ):
        fpr[r, c] = v
    bc_static = dict(
        null_ctx_base_power=np.ones((4, 6)), null_ctx_targ_power=np.ones((4, 6)),
        inj_ctx_base_power=np.ones((6, 2, 6)), fpr_at_p95=fpr,
        single_win_auc_db_target=np.array([0.70, 0.90, 0.80, 0.55, 0.50, 0.50]),
        dle_excess_mm=np.full(6, 12.0), peak_in_cortex=np.ones(6, dtype=bool),
        peak_parcel_idx=np.int32([0, 1, 0, 1, 4, 5]),
        ctf_insula_ctx360=np.array([[0.05, 0, 0.25, 0.70, 0, 0], [0, 0.05, 0.80, 0.15, 0, 0]]),
        ctf_medial_ctx360=np.array([[0.0] * 6, [0.0, 0.0, 0.0, 0.0, 0.28, 0.0]]),
    )
    bc_meta = dict(
        label_names=[
            "L_AVI_ROI-lh", "R_AVI_ROI-rh", "L_FOP4_ROI-lh",
            "R_FOP4_ROI-rh", "L_8BM_ROI-lh", "R_8BM_ROI-rh",
        ],
        insula_parcel_idx=np.int32([0, 1]), opercular_lid_parcel_idx=np.int32([2, 3]),
        medial_all_parcel_idx=np.int32([4, 5]),
        inj_kind=["insula", "insula", "opercular", "opercular", "medial_roi", "medial_roi"],
        inj_name=[
            "L_AVI_ROI-lh", "R_AVI_ROI-rh", "op_near_L_AVI_ROI-lh",
            "op_near_R_AVI_ROI-rh", "L_8BM_ROI-lh", "R_8BM_ROI-rh",
        ],
        inj_parcel_idx=np.int32([0, 1, 2, 3, 4, 5]), target_parcel_idx=np.int32([0, 1, 0, 1, 4, 5]),
        inj_moment_nam=np.full(6, 20.0), d_ins_op_mm=np.array([15.0, 14.0]),
        d_hemi_mm=np.array([11.0]),
    )
    inj_meta = dict(
        unit_names=[r[0] for r in inj_rows], member_names=[r[1] for r in inj_rows],
        moments_nam=np.array([r[2] for r in inj_rows], dtype=np.float64),
    )
    subs = [f"H{s_i + 1:02d}" for s_i in range(32)]
    for s_i, sub in enumerate(subs):
        zi = float(z[s_i])
        it = np.ones((6, 2, 6))
        it[0, :, 0] = 2.0 if s_i < 24 else 1.0
        it[2, :, 0] = 4.0
        it[1, :, 1] = 4.0
        inj_db = np.full((4, 17), 1.0 + zi)
        inj_db[2, lcb_v] = 5.0 + zi
        inj_db[3, lcb_v] = 9.0 + zi
        osc_m = {"null_deep_db": null_db, "inj_deep_db_mean": inj_db}
        osc_tree = {
            "structures": list(VOLUME_LABELS), "moments_nam": np.array([5.0, 10.0, 20.0, 40.0]),
            "sloreta": osc_m, "lcmv": osc_m,
        }
        bc_m = {**bc_static, "inj_ctx_targ_power": it}
        bc_tree = {"meta": bc_meta, "sloreta": bc_m, "lcmv": bc_m}
        for st in STREAMS:
            null_m = {}
            inj_m = {}
            for m in ("sloreta", "lcmv"):
                ns = np.full((5, n_u), zi)
                if m == "sloreta" and st == "dss":
                    ns[0, u_idx["Brain-Stem"]] = 2.0 + zi
                    ns[0, u_idx["Left-Cerebellum-Cortex"]] = -2.0 + zi
                if m == "lcmv" and st == "dss":
                    ns[:, :6] = 2.0 + zi
                null_m[m] = {"obs_db_mean": ns + 2.0, "leak_db_mean": leak_n}
                is_arr = np.full((len(inj_rows), n_u), 2.0 + zi)
                if m == "lcmv" and st == "ica":
                    is_arr[inj_pos[rcb_key], u_idx["Right-Cerebellum-Cortex"]] = -2.0 + zi
                for key, mu in overrides:
                    is_arr[inj_pos[key], u_idx[key[0]]] = mu + zi
                inj_m[m] = {"obs_db_mean": is_arr + 2.0, "leak_db_mean": leak_i}
            _write_h5(
                tmp_path / "closed_loop" / f"sub-{sub}_proc-{st}_band-beta_closed_loop.h5",
                {"null": null_m, "injections": {**inj_meta, **inj_m}}, attrs={"snr_rec": 2.0},
            )
            _write_h5(
                tmp_path / "osc" / f"sub-{sub}_proc-{st}_band-beta_osc.h5",
                osc_tree, attrs={"n_trials_per_block": 50},
            )
            _write_h5(
                tmp_path / "buried_cortex" / f"sub-{sub}_proc-{st}_band-beta_buried_cortex.h5",
                bc_tree, attrs={"snr_rec": 2.0},
            )

    res = dcl.aggregate_closed_loop(
        tmp_path, bands=("beta",), osc_dir=tmp_path, subjects=subs, n_boot=200, n_perm=2000,
    )
    rep = tmp_path / "report"
    assert len(res.outputs) == 7

    def _tbl(name, *cols):
        with (rep / name).open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        return {tuple(float(r[c]) if c == "moment_nam" else r[c] for c in cols): r for r in rows}

    nc = _tbl("closed_loop_null_calibration.tsv", "method")
    exp_thr = int(stats.binom.ppf(0.95, 380, 0.05)) / 380
    assert nc[("sloreta",)]["null_calibration_verdict"] == "PASS"
    assert nc[("lcmv",)]["null_calibration_verdict"] == "FAIL_UNCALIBRATED"
    assert nc[("sloreta",)]["overall_fpr_pass"].lower() == "false"
    assert (
        float(nc[("sloreta",)]["overall_fpr"]), float(nc[("sloreta",)]["overall_fpr_threshold"]),
    ) == pytest.approx((32.0 / 380.0, exp_thr), abs=1e-6)
    bs_n = _tbl("closed_loop_null_surplus.tsv", "method", "stream", "unit")[
        ("sloreta", "dss", "Brain-Stem")
    ]
    assert "v2_verdict" not in bs_n and "verdict" not in bs_n
    assert float(bs_n["surplus_med_db"]) == pytest.approx(0.4, abs=1e-5)
    pc = _tbl("closed_loop_cerebellum_positive_control.tsv", "method")
    assert pc[("sloreta",)]["positive_control_verdict"] == "PASS"
    assert pc[("lcmv",)]["positive_control_verdict"] == "FAIL_POSITIVE_CONTROL"
    sens = _tbl("closed_loop_sensitivity.tsv", "method", "stream", "unit", "member", "moment_nam")
    pos_cb = sens[("sloreta", "dss", "Left-Cerebellum-Cortex", "Left-Cerebellum-Cortex", 20.0)]
    assert float(pos_cb["detection_rate_one_sided"]) >= 0.95
    assert float(pos_cb["detection_rate_two_sided"]) >= 0.95
    assert float(pos_cb["detection_rate_fdr"]) >= 0.90
    assert (
        float(pos_cb["open_loop_surplus_med_db"]), float(pos_cb["attenuation_ratio"]),
    ) == pytest.approx((4.0, 0.5), abs=1e-5)
    assert float(pos_cb["open_loop_detection_rate"]) >= 0.95
    assert pos_cb["open_loop_q80_nam"] == "20.0"
    neg_cb = sens[("lcmv", "ica", "Right-Cerebellum-Cortex", "Right-Cerebellum-Cortex", 20.0)]
    assert float(neg_cb["detection_rate_one_sided"]) <= 0.02
    assert float(neg_cb["detection_rate_two_sided"]) >= 0.95
    mid_r = sens[("sloreta", "dss", "Right-Striatum-Pallidum", "Right-Putamen", 20.0)]
    assert 0.45 < float(mid_r["detection_rate_one_sided"]) < 0.95
    assert float(mid_r["detection_rate_fdr"]) < float(mid_r["detection_rate_one_sided"]) - 0.20
    w3 = sens[("sloreta", "dss", "Left-Striatum-Pallidum", "worst_of_three", 40.0)]
    assert sens[("sloreta", "dss", "Left-Striatum-Pallidum", "Left-Caudate", 40.0)]["q80_nam"] == (
        "40.0"
    )
    assert (w3["q80_nam"], w3["worst_member"]) == (">40", "Left-Putamen")
    assert sens[("sloreta", "dss", "Brain-Stem", "Brain-Stem", 40.0)]["sensitivity_flag"] == (
        "not computed"
    )
    bc_s = _tbl("buried_cortex_summary.tsv", "method", "stream", "kind", "target_parcel")
    l_ctf = float(bc_s[("sloreta", "dss", "insula", "L_AVI_ROI-lh")]["opercular_ctf_frac_med"])
    r_ctf = float(bc_s[("sloreta", "dss", "insula", "R_AVI_ROI-rh")]["opercular_ctf_frac_med"])
    assert (l_ctf, r_ctf) == pytest.approx((0.25, 0.15), abs=1e-12)
    bc_i = _tbl("buried_cortex_insula_verdict.tsv", "method", "stream", "target_parcel")
    assert bc_i[("sloreta", "dss", "L_AVI_ROI-lh")]["buried_cortex_verdict"] == (
        "REQUIRES_LEAVE_ROI_OUT"
    )
    assert bc_i[("sloreta", "dss", "R_AVI_ROI-rh")]["buried_cortex_verdict"] == "SEPARABLE"
    bc_m = _tbl(
        "buried_cortex_medial_spillover.tsv", "method", "stream", "inj_parcel", "measured_parcel",
    )
    assert bc_m[("sloreta", "dss", "L_8BM_ROI-lh", "R_8BM_ROI-rh")]["relation"] == (
        "contralateral_homologue"
    )
    h01_p = tmp_path / "closed_loop" / "sub-H01_proc-dss_band-beta_closed_loop.h5"
    for ds_key in ("null/sloreta/obs_db_mean", "injections/sloreta/obs_db_mean"):
        with h5py.File(h01_p, "r+") as handle:
            saved = float(handle[ds_key][0, 0])
            handle[ds_key][0, 0] = np.nan
        with pytest.raises(ValueError):
            dcl.aggregate_closed_loop(
                tmp_path, bands=("beta",), subjects=subs, n_boot=20, n_perm=100,
            )
        with h5py.File(h01_p, "r+") as handle:
            handle[ds_key][0, 0] = saved
    parsed = build_parser().parse_args([
        "--config", "p.toml", "meg", "deep-validation",
        "aggregate-closed-loop", "--band", "beta", "--out-dir", str(tmp_path),
    ])
    assert (parsed.mode, parsed.band) == ("aggregate-closed-loop", "beta")
