"""Contract and mutation tests for meg_tokens.workflows.deep_sources_leakage_test."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from meg_tokens.analysis import deep_sources_simulation as dss
from meg_tokens.core import STREAMS
from meg_tokens.core.constants import (
    CEREBELLUM_STRUCTURES,
    CLOSED_LOOP_UNITS,
    DEEP_UNITS,
    MERGED_DEEP_UNITS,
    SOURCE_METHODS,
    VOLUME_LABELS,
)
from meg_tokens.workflows import deep_sources_leakage_test as dslt


def _write_h5(path, tree, attrs=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.attrs.update(attrs or {})

        def _put(grp, mapping):
            for key, val in mapping.items():
                if isinstance(val, dict):
                    _put(grp.require_group(key), val)
                else:
                    is_str = isinstance(val, (list, tuple)) and isinstance(val[0], str)
                    grp.create_dataset(key, data=np.asarray(val, dtype="S" if is_str else None))

        _put(handle, tree)


def _read_tsv(rep, name, *cols):
    with (rep / name).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    return {tuple(float(r[c]) if c == "moment_nam" else r[c] for c in cols): r for r in rows}


def test_sign_flip_pvalue_exact():
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    p_one = dslt._sign_flip_pvalue(
        vals,
        alternative="greater",
        n_perm=1000,
        rng=np.random.default_rng(0),
    )
    p_two = dslt._sign_flip_pvalue(
        vals,
        alternative="two-sided",
        n_perm=1000,
        rng=np.random.default_rng(0),
    )
    assert p_one == pytest.approx(1 / 32, abs=1e-12)
    assert p_two == pytest.approx(1 / 16, abs=1e-12)


def test_leakage_test_snr_option_b(synth_deep_mixed, monkeypatch):
    s = synth_deep_mixed
    n_ctx = len(s.labels)
    onsets, bl, tl, _ = dss.make_trial_grid(s.sfreq, s.er_clean.shape[1], 100)
    raw_obs = dss.simulate_cortical_null_raw(
        s.info,
        s.fwd_ctx_mag,
        s.labels,
        np.full(n_ctx, 1e-9),
        np.full(n_ctx, 3e-9),
        s.er_clean,
        1.8,
        "beta",
        onsets,
        bl,
        tl,
        np.random.default_rng(101),
    )
    snr_exp = dss.recorded_band_snr(raw_obs, s.er_band_power, "beta")
    assert abs(snr_exp - 9.99) > 1.0
    seen_snrs = []
    orig_sim = dslt.simulate_cortical_null_raw

    def _spy(*args, **kwargs):
        seen_snrs.append(float(args[6]))
        return orig_sim(*args, **kwargs)

    monkeypatch.setattr(dslt, "simulate_cortical_null_raw", _spy)
    poison = SimpleNamespace(
        band_power_means=lambda **kw: (_ for _ in ()).throw(AssertionError("layout read")),
    )
    assets = replace(s.assets, layout=poison, snr_rec=9.99)
    out = dslt.run_leakage_test_recording(
        raw_obs,
        assets,
        band="beta",
        onsets=onsets,
        base_len=bl,
        targ_len=tl,
        er_rfft=s.er_rfft,
        n_jobs=1,
        leak_er_rngs=[np.random.default_rng(11), np.random.default_rng(12)],
        leak_rngs=[np.random.default_rng(21), np.random.default_rng(22)],
    )
    assert out["snr_meas"] == pytest.approx(snr_exp)
    np.testing.assert_allclose(seen_snrs, [snr_exp, snr_exp], rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        replace(s.assets, er_clean=s.er_clean[:, :64])


def test_verified_benchmark_dir_required_for_leakage_test(tmp_path):
    bench_dir = tmp_path / "unverified_benchmark"
    bench_dir.mkdir()
    out_dir = tmp_path / "out"
    with pytest.raises(FileNotFoundError, match="VERIFIED_"):
        dslt.aggregate_leakage_test(
            out_dir,
            benchmark_dir=bench_dir,
            closed_loop_bands=("beta",),
            buried_cortex_bands=("beta",),
            subjects=("H01",),
        )
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    with pytest.raises(FileNotFoundError, match="VERIFIED_"):
        dss.load_run1_assets(proj, "H01", "dss", band="beta", benchmark_dir=bench_dir)


@pytest.fixture(scope="module")
def leakage_test_n32_report(tmp_path_factory):
    root = tmp_path_factory.mktemp("leakage_test_n32")
    (root / "VERIFIED_test").write_text("verified for unit test\n", encoding="utf-8")
    bench_json_dir = root / "osc"
    bench_json_dir.mkdir(parents=True, exist_ok=True)
    z = np.arange(32, dtype=np.float64) - 15.5
    z /= float(np.std(z, ddof=1))
    n_u = len(DEEP_UNITS)
    u_idx = {u: i for i, u in enumerate(DEEP_UNITS)}
    inj_rows = [
        (u, mem, mom)
        for u in CLOSED_LOOP_UNITS
        for mem in MERGED_DEEP_UNITS.get(u, (u,))
        for mom in ((40.0,) if u == "Brain-Stem" else (20.0, 40.0))
    ]
    inj_pos = {row: j for j, row in enumerate(inj_rows)}
    rcb_key = ("Right-Cerebellum-Cortex", "Right-Cerebellum-Cortex", 20.0)
    overrides = (
        (("Left-Striatum-Pallidum", "Left-Putamen", 40.0), 0.0),
        (("Left-Striatum-Pallidum", "Left-Caudate", 20.0), 0.0),
        (("Right-Striatum-Pallidum", "Right-Putamen", 20.0), 0.42),
    )
    lp = np.array([1.0, 3.0])[None, :, None]
    leak_n = np.broadcast_to(lp, (5, 2, n_u)).copy()
    leak_i = np.broadcast_to(lp, (len(inj_rows), 2, n_u)).copy()
    null_bench = {
        "null_db_mean": [20.6] * len(VOLUME_LABELS),
        "null_b0_db_mean": [99.0] * len(VOLUME_LABELS),
    }
    moms = (5.0, 10.0, 20.0, 40.0)
    bench_cells = [
        (name, loc, mom, method)
        for loc, names in (("centroid", VOLUME_LABELS), ("lateral", CEREBELLUM_STRUCTURES))
        for name in names
        for mom in moms
        for method in SOURCE_METHODS
    ]
    fpr = np.full((6, 6), 0.05)
    for (row_i, col_i), val in (
        ((0, 0), 0.30),
        ((2, 0), 0.45),
        ((1, 1), 0.60),
        ((3, 1), 0.20),
        ((4, 5), 0.42),
    ):
        fpr[row_i, col_i] = val
    bc_static = dict(
        null_ctx_base_power=np.ones((4, 6)),
        null_ctx_targ_power=np.ones((4, 6)),
        inj_ctx_base_power=np.ones((6, 2, 6)),
        fpr_at_p95=fpr,
        single_win_auc_db_target=np.array([0.70, 0.90, 0.80, 0.55, 0.50, 0.50]),
        dle_excess_mm=np.full(6, 12.0),
        peak_in_cortex=np.ones(6, dtype=bool),
        peak_parcel_idx=np.int32([0, 1, 0, 1, 4, 5]),
        ctf_insula_ctx360=np.array(
            [[0.05, 0, 0.25, 0.70, 0, 0], [0, 0.05, 0.80, 0.15, 0, 0]]
        ),
        ctf_medial_ctx360=np.array([[0.0] * 6, [0.0, 0.0, 0.0, 0.0, 0.28, 0.0]]),
    )
    bc_meta = dict(
        label_names=[
            "L_AVI_ROI-lh",
            "R_AVI_ROI-rh",
            "L_FOP4_ROI-lh",
            "R_FOP4_ROI-rh",
            "L_8BM_ROI-lh",
            "R_8BM_ROI-rh",
        ],
        insula_parcel_idx=np.int32([0, 1]),
        opercular_lid_parcel_idx=np.int32([2, 3]),
        medial_all_parcel_idx=np.int32([4, 5]),
        inj_kind=["insula", "insula", "opercular", "opercular", "medial_roi", "medial_roi"],
        inj_name=[
            "L_AVI_ROI-lh",
            "R_AVI_ROI-rh",
            "op_near_L_AVI_ROI-lh",
            "op_near_R_AVI_ROI-rh",
            "L_8BM_ROI-lh",
            "R_8BM_ROI-rh",
        ],
        inj_parcel_idx=np.int32([0, 1, 2, 3, 4, 5]),
        target_parcel_idx=np.int32([0, 1, 0, 1, 4, 5]),
        inj_moment_nam=np.full(6, 20.0),
        d_ins_op_mm=np.array([15.0, 14.0]),
        d_hemi_mm=np.array([11.0]),
    )
    inj_meta = dict(
        unit_names=[r[0] for r in inj_rows],
        member_names=[r[1] for r in inj_rows],
        moments_nam=np.array([r[2] for r in inj_rows], dtype=np.float64),
    )
    subs = [f"H{s_i + 1:02d}" for s_i in range(32)]
    for s_i, sub in enumerate(subs):
        zi = float(z[s_i])
        it = np.ones((6, 2, 6))
        it[0, :, 0] = 2.0 if s_i < 24 else 1.0
        it[2, :, 0] = 4.0
        it[1, :, 1] = 4.0
        lcb = {20.0: 5.0 + zi, 40.0: 9.0 + zi}
        bench_injs = [
            {
                "structure": name,
                "locus": loc,
                "method": method,
                "moment_nam": mom,
                "inj_db_mean": (
                    999.0
                    if loc == "lateral"
                    else (
                        lcb.get(mom, 1.0 + zi)
                        if name == "Left-Cerebellum-Cortex"
                        else (3.0 + zi if name == "Left-Caudate" else 1.0 + zi)
                    )
                ),
            }
            for name, loc, mom, method in bench_cells
        ]
        bench_text = json.dumps(
            {
                "n_null_blocks": 5,
                "null": {"sloreta": null_bench, "lcmv": null_bench},
                "injections": bench_injs,
            }
        )
        bc_m = {**bc_static, "inj_ctx_targ_power": it}
        bc_tree = {"meta": bc_meta, "sloreta": bc_m, "lcmv": bc_m}
        for st in STREAMS:
            null_m = {}
            inj_m = {}
            for method in SOURCE_METHODS:
                ns = np.full((5, n_u), zi)
                if method == "sloreta" and st == "dss":
                    ns[0, u_idx["Brain-Stem"]] = 2.0 + zi
                    ns[0, u_idx["Left-Cerebellum-Cortex"]] = -2.0 + zi
                if method == "lcmv" and st == "dss":
                    ns[:, :6] = 2.0 + zi
                null_m[method] = {"obs_db_mean": ns + 2.0, "leak_db_mean": leak_n}
                is_arr = np.full((len(inj_rows), n_u), 2.0 + zi)
                if method == "lcmv" and st == "ica":
                    is_arr[inj_pos[rcb_key], u_idx["Right-Cerebellum-Cortex"]] = -2.0 + zi
                for key, mu in overrides:
                    is_arr[inj_pos[key], u_idx[key[0]]] = mu + zi
                inj_m[method] = {"obs_db_mean": is_arr + 2.0, "leak_db_mean": leak_i}
            _write_h5(
                root / "closed_loop" / f"sub-{sub}_proc-{st}_band-beta_closed_loop.h5",
                {"null": null_m, "injections": {**inj_meta, **inj_m}},
                attrs={"snr_rec": 2.0},
            )
            (bench_json_dir / f"sub-{sub}_proc-{st}_band-beta_osc.json").write_text(
                bench_text, encoding="utf-8"
            )
            _write_h5(
                root / "buried_cortex" / f"sub-{sub}_proc-{st}_band-beta_buried_cortex.h5",
                bc_tree,
                attrs={"snr_rec": 2.0},
            )

    dslt.aggregate_leakage_test(
        root,
        benchmark_dir=root,
        closed_loop_bands=("beta",),
        buried_cortex_bands=("beta",),
        subjects=subs,
        n_boot=200,
        n_perm=2000,
    )
    return root, subs, root / "report"


def test_aggregate_leakage_test_n32(leakage_test_n32_report):
    root, subs, rep = leakage_test_n32_report
    nc = _read_tsv(rep, "closed_loop_null_calibration.tsv", "method")
    assert nc[("sloreta",)]["null_calibration_verdict"] == "PASS"
    assert nc[("lcmv",)]["null_calibration_verdict"] == "FAIL_UNCALIBRATED"
    assert int(nc[("sloreta",)]["n_reject"]) == 2
    assert int(nc[("lcmv",)]["n_reject"]) == 30
    assert nc[("sloreta",)]["overall_fpr_pass"].lower() == "false"
    assert (
        float(nc[("sloreta",)]["overall_fpr"]),
        float(nc[("sloreta",)]["overall_fpr_threshold"]),
    ) == pytest.approx((32 / 380, 26 / 380), abs=1e-6)
    ns_tbl = _read_tsv(rep, "closed_loop_null_surplus.tsv", "method", "stream", "unit")
    assert float(ns_tbl[("sloreta", "dss", "Brain-Stem")]["surplus_med_db"]) == pytest.approx(
        0.4, abs=1e-5
    )
    pc = _read_tsv(rep, "closed_loop_cerebellum_positive_control.tsv", "method")
    assert pc[("sloreta",)]["positive_control_verdict"] == "PASS"
    assert pc[("lcmv",)]["positive_control_verdict"] == "FAIL_POSITIVE_CONTROL"
    sens = _read_tsv(
        rep,
        "closed_loop_sensitivity.tsv",
        "method",
        "stream",
        "unit",
        "member",
        "moment_nam",
    )
    for row in (*ns_tbl.values(), *sens.values()):
        assert (
            float(row["surplus_ci95_lo_db"])
            <= float(row["surplus_med_db"])
            <= float(row["surplus_ci95_hi_db"])
        )
    pos_cb = sens[
        ("sloreta", "dss", "Left-Cerebellum-Cortex", "Left-Cerebellum-Cortex", 20.0)
    ]
    assert float(pos_cb["detection_rate_one_sided"]) == 1.0
    assert float(pos_cb["detection_rate_two_sided"]) == 1.0
    assert float(pos_cb["detection_rate_bonferroni"]) == 1.0
    assert pos_cb["sensitivity_flag"] == "ADEQUATE"
    assert (
        float(pos_cb["open_loop_surplus_med_db"]),
        float(pos_cb["attenuation_ratio"]),
    ) == pytest.approx((4.0, 0.5), abs=1e-5)
    assert float(pos_cb["open_loop_detection_rate"]) == 1.0
    assert pos_cb["open_loop_q80_nam"] == "20.0"
    neg_cb = sens[
        ("lcmv", "ica", "Right-Cerebellum-Cortex", "Right-Cerebellum-Cortex", 20.0)
    ]
    assert float(neg_cb["detection_rate_one_sided"]) == 0.0
    assert float(neg_cb["detection_rate_two_sided"]) == 1.0
    mid_r = sens[("sloreta", "dss", "Right-Striatum-Pallidum", "Right-Putamen", 20.0)]
    assert 0.45 < float(mid_r["detection_rate_one_sided"]) < 0.95
    assert (
        float(mid_r["detection_rate_bonferroni"])
        < float(mid_r["detection_rate_one_sided"]) - 0.20
    )
    w3 = sens[("sloreta", "dss", "Left-Striatum-Pallidum", "worst_of_three", 40.0)]
    caud_20 = sens[("sloreta", "dss", "Left-Striatum-Pallidum", "Left-Caudate", 20.0)]
    caud_40 = sens[("sloreta", "dss", "Left-Striatum-Pallidum", "Left-Caudate", 40.0)]
    bs_40 = sens[("sloreta", "dss", "Brain-Stem", "Brain-Stem", 40.0)]
    assert caud_20["sensitivity_flag"] == "UNDERPOWERED"
    assert caud_40["q80_nam"] == "40.0"
    assert float(caud_40["attenuation_ratio"]) > 0.0
    assert (w3["q80_nam"], w3["worst_member"], w3["attenuation_ratio"]) == (
        ">40", "Left-Putamen", "NaN",
    )
    assert bs_40["sensitivity_flag"] == "not computed"
    h01_p = root / "closed_loop" / "sub-H01_proc-dss_band-beta_closed_loop.h5"
    for ds_key in ("null/sloreta/obs_db_mean", "injections/sloreta/obs_db_mean"):
        with h5py.File(h01_p, "r+") as handle:
            saved = float(handle[ds_key][0, 0])
            handle[ds_key][0, 0] = np.nan
        try:
            with pytest.raises(ValueError):
                dslt.aggregate_leakage_test(
                    root,
                    benchmark_dir=root,
                    closed_loop_bands=("beta",),
                    buried_cortex_bands=("beta",),
                    subjects=subs,
                    n_boot=20,
                    n_perm=100,
                )
        finally:
            with h5py.File(h01_p, "r+") as handle:
                handle[ds_key][0, 0] = saved


def test_aggregate_buried_cortex_n32(leakage_test_n32_report):
    _, _, rep = leakage_test_n32_report
    bc_s = _read_tsv(
        rep, "buried_cortex_summary.tsv", "method", "stream", "kind", "target_parcel"
    )
    l_ctf = float(bc_s[("sloreta", "dss", "insula", "L_AVI_ROI-lh")]["opercular_ctf_frac_med"])
    r_ctf = float(bc_s[("sloreta", "dss", "insula", "R_AVI_ROI-rh")]["opercular_ctf_frac_med"])
    assert (l_ctf, r_ctf) == pytest.approx((0.25, 0.15), abs=1e-12)
    bc_i = _read_tsv(
        rep, "buried_cortex_insula_verdict.tsv", "method", "stream", "target_parcel"
    )
    assert bc_i[("sloreta", "dss", "L_AVI_ROI-lh")]["buried_cortex_verdict"] == (
        "REQUIRES_LEAVE_ROI_OUT"
    )
    assert bc_i[("sloreta", "dss", "R_AVI_ROI-rh")]["buried_cortex_verdict"] == "SEPARABLE"
    bc_m = _read_tsv(
        rep,
        "buried_cortex_medial_spillover.tsv",
        "method",
        "stream",
        "inj_parcel",
        "measured_parcel",
    )
    assert bc_m[("sloreta", "dss", "L_8BM_ROI-lh", "R_8BM_ROI-rh")]["relation"] == (
        "contralateral_homologue"
    )


def test_aggregate_leakage_test_disjoint_bands(leakage_test_n32_report, tmp_path):
    root, subs, _ = leakage_test_n32_report
    cl_dir = tmp_path / "cl_only"
    cl_dir.mkdir()
    (cl_dir / "closed_loop").symlink_to(root / "closed_loop")
    cl_res = dslt.aggregate_leakage_test(
        cl_dir,
        benchmark_dir=root,
        closed_loop_bands=("beta",),
        subjects=subs,
        n_boot=20,
        n_perm=100,
    )
    assert len(cl_res.outputs) == 4
    bc_dir = tmp_path / "bc_only"
    bc_dir.mkdir()
    (bc_dir / "buried_cortex").symlink_to(root / "buried_cortex")
    bc_res = dslt.aggregate_leakage_test(
        bc_dir, buried_cortex_bands=("beta",), subjects=subs, n_boot=20, n_perm=100,
    )
    assert len(bc_res.outputs) == 3
    with pytest.raises(ValueError, match="At least one band|Provide at least one band"):
        dslt.aggregate_leakage_test(tmp_path, subjects=subs)
