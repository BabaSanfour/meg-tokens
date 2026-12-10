"""Contract, mutation, and reproduction tests for deep-source benchmark workflows."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import mne
import numpy as np
import pytest
from mne.io.constants import FIFF

from meg_tokens.analysis import deep_sources_simulation as dss
from meg_tokens.core import ProjectConfig
from meg_tokens.core.constants import (
    DEEP_BONFERRONI_ALPHA,
    DEEP_LENIENT_RULE,
    DEEP_STRICT_RULE,
    VOLUME_LABELS,
)
from meg_tokens.io import DerivativeLayout
from meg_tokens.meg.sources import (
    DEPTH,
    LOOSE,
    cleaned_noise,
    volume_structure_map,
)
from meg_tokens.workflows import deep_sources_benchmark as dsb
from meg_tokens.workflows import deep_sources_leakage_test as dslt

CONFIG = Path(__file__).resolve().parents[1] / "tokens.toml"
STORED_BENCHMARK_TSVS: tuple[str, ...] = (
    "table1_cortex_only_null.tsv",
    "table2_injected_detection.tsv",
    "table4_gamma_map_evoked.tsv",
    "table5_omitted_and_nearest_controls.tsv",
    "table6_strict_verdict.tsv",
    "table6b_lenient_verdict.tsv",
    "table8_structure_centroid_distances.tsv",
)


def _h5_data_datasets(handle: h5py.File) -> dict[str, h5py.Dataset]:
    """Collect all data datasets in an HDF5 file, excluding dimension scales."""
    found: dict[str, h5py.Dataset] = {}

    def _visit(name: str, obj: object) -> None:
        if not isinstance(obj, h5py.Dataset):
            return
        if obj.attrs.get("CLASS") == b"DIMENSION_SCALE":
            return
        leaf = name.rsplit("/", 1)[-1]
        if any(leaf.endswith(f"_d{axis}") for axis in range(4)):
            return
        found[name] = obj

    handle.visititems(_visit)
    return found


def test_constants_and_decision_rule():
    assert dslt.binomial_fpr_upper_bound(190, 0.05) == pytest.approx(15 / 190, abs=1e-12)
    assert DEEP_BONFERRONI_ALPHA == pytest.approx(0.05 / 26, abs=1e-12)
    np.testing.assert_allclose(
        dss.power_to_db(np.array([10.0, 0.0]), np.array([1.0, 1.0])),
        [10.0, -3000.0],
        atol=1e-12,
    )
    assert dsb.passes_criterion2(0.10, 16, DEEP_STRICT_RULE) is True
    assert dsb.passes_criterion2(0.25, 16, DEEP_STRICT_RULE) is False
    assert dsb.passes_criterion2(0.25, 16, DEEP_LENIENT_RULE) is True
    assert dsb.passes_criterion2(0.05, 15, DEEP_LENIENT_RULE) is False
    hdr = dict(
        structure="Right-Cerebellum-Cortex", method="sloreta", band="beta", n_subjects=32
    )
    b1 = {**hdr, "leakage_gain_med": 0.05, "n_valid_gain": 32}
    b2 = {
        **hdr,
        "locus": "centroid",
        "moment_nam": 20.0,
        "inj_sensor_power_ratio_med": 2.0,
        "cohort_auc_db": 0.90,
        "single_win_auc_db_med": 0.85,
        "single_win_auc_db_q25": 0.75,
        "dle_excess_mm_med": 8.0,
        "peak_in_target_n": 24,
        "peak_in_target_frac": 0.75,
        "max_incoming_fpr": 0.05,
        "max_other_deep_fpr": 0.95,
    }

    def _ev(dss_ov=None, ica_ov=None, **kw):
        t1 = [
            {**b1, "stream": s, **{k: v for k, v in (o or {}).items() if k in b1}}
            for s, o in (("dss", dss_ov), ("ica", ica_ov))
        ]
        t2 = [
            {**b2, "stream": s, **{k: v for k, v in (o or {}).items() if k in b2}}
            for s, o in (("dss", dss_ov), ("ica", ica_ov))
        ]
        return dsb.evaluate_decision_rule(t1, t2, **kw)[0]

    v_ok = _ev()
    assert (v_ok["verdict"], v_ok["failing_criteria"]) == ("PASSES_C1_C4", "none")
    assert _ev(ica_ov={"leakage_gain_med": 0.25})["failing_criteria"] == "C2"
    assert _ev(dss_ov={"single_win_auc_db_med": 0.69})["failing_criteria"] == "C1"
    assert (
        _ev(dss_ov={"n_valid_gain": 15, "max_incoming_fpr": np.nan})["failing_criteria"]
        == "C2;C4"
    )
    ov = dict(
        cohort_auc_db=0.70 - 5e-16,
        single_win_auc_db_med=0.60,
        single_win_auc_db_q25=0.55,
        leakage_gain_med=0.50 + 5e-16,
        dle_excess_mm_med=20.0,
        peak_in_target_n=11,
        peak_in_target_frac=11.0 / 32.0,
        max_incoming_fpr=0.25,
    )
    lkw = dict(rule=DEEP_LENIENT_RULE, pass_label="LENIENT_PASS", fail_label="LENIENT_FAIL")
    assert _ev(ov, ov, **lkw)["verdict"] == "LENIENT_PASS"
    assert _ev({**ov, "max_incoming_fpr": 0.25 + 1e-6}, ov, **lkw)["verdict"] == "LENIENT_FAIL"


def test_benchmark_task_grid_launcher_counts(tmp_path):
    for idx in range(1, 33):
        sub_dir = tmp_path / f"sub-H{idx:02d}"
        sub_dir.mkdir()
        (sub_dir / f"sub-H{idx:02d}_meg.fif").touch()
    empty_dir = tmp_path / "sub-emptyroom"
    empty_dir.mkdir()
    (empty_dir / "sub-emptyroom_meg.fif").touch()

    inj_default = dsb.benchmark_task_grid("benchmark-injection", bids_root=tmp_path)
    assert len(inj_default) == 32 * 2 * 2
    assert inj_default[:2] == [("H01", "dss", "beta"), ("H01", "dss", "alpha")]
    assert (
        len(dsb.benchmark_task_grid("benchmark-injection", bids_root=tmp_path, bands=("all",)))
        == 32 * 2 * 5
    )
    assert len(dsb.benchmark_task_grid("benchmark-gamma-map", bids_root=tmp_path)) == 32 * 2
    assert len(dsb.benchmark_task_grid("benchmark-controls", bids_root=tmp_path)) == 4 * 2 * 5
    assert (
        len(dsb.benchmark_task_grid("benchmark-controls", bids_root=tmp_path, scope="all"))
        == 32 * 2 * 5
    )
    assert len(dsb.benchmark_task_grid("leakage-test", bids_root=tmp_path)) == 32 * 2
    assert len(dsb.benchmark_task_grid("buried-cortex", bids_root=tmp_path)) == 32 * 2
    for stage in ("benchmark-gamma-map", "leakage-test", "buried-cortex"):
        with pytest.raises(ValueError, match="--bands"):
            dsb.benchmark_task_grid(stage, bids_root=tmp_path, bands=("beta",))


def test_verified_benchmark_dir_guard(tmp_path):
    bench_dir = tmp_path / "benchmark"
    bench_dir.mkdir()
    out_dir = tmp_path / "out"
    assert dss.default_benchmark_dir(tmp_path) == (
        tmp_path / "derivatives" / "deep-validation" / "checkpoint4"
    )
    with pytest.raises(FileNotFoundError, match="VERIFIED_"):
        dss.require_verified_benchmark_dir(bench_dir)
    with pytest.raises(FileNotFoundError, match="VERIFIED_"):
        dsb.aggregate_benchmark(bench_dir, out_dir, subjects=("H01",))
    (bench_dir / "VERIFIED_test").write_text("verified for unit test\n", encoding="utf-8")
    assert dss.require_verified_benchmark_dir(bench_dir) == bench_dir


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
        raw_info["comps"] = [
            {
                "ctfkind": 3,
                "kind": 3,
                "save_calibrated": False,
                "rowcals": np.ones(len(mags)),
                "colcals": np.ones(1),
                "data": {
                    "data": comp.copy(),
                    "nrow": len(mags),
                    "ncol": 1,
                    "row_names": mags,
                    "col_names": ["REF0"],
                },
            }
        ]
    lay = DerivativeLayout(tmp_path, task="tokens")
    for path in (
        lay.source_models(subject="H01")["bem"],
        lay.trans(subject="H01", run="1", condition="Fast"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    vol = mne.setup_volume_source_space(
        None,
        pos=20.0,
        sphere=(0.0, 0.0, 0.0, 0.03),
        add_interpolator=False,
        verbose=False,
    )
    rr = np.asarray(s.fwd["source_rr"], dtype=np.float64)
    n_ctx = len(s.labels)
    n_tot = s.n_cortex + s.n_vol
    hipp_v = np.asarray(s.structures["Left-Hippocampus"], dtype=int)
    hipp_rr = rr[s.n_cortex + hipp_v]
    hipp_k = int(np.argmin(np.linalg.norm(hipp_rr - hipp_rr.mean(axis=0), axis=1)))
    v_hipp = int(hipp_v[hipp_k])
    v_near = int(np.argmin(np.linalg.norm(rr[: s.n_cortex] - hipp_rr[hipp_k], axis=1)))
    fwd_u = mne.make_forward_solution(
        s.info, s.trans, vol, s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False
    )
    o_rr = fwd_u["source_rr"]
    pos_omit = o_rr[int(np.argmin(np.linalg.norm(o_rr - o_rr.mean(axis=0), axis=1)))]
    v_d1 = s.n_cortex + int(s.structures[VOLUME_LABELS[1]][0])
    y_r = np.tile(np.arange(20, dtype=np.float64), (len(mags), 1))
    nm = dict(
        targ_power=np.ones((2, n_ctx + 17)),
        db=np.zeros((2, n_ctx + 17)),
        full_targ_power=np.zeros(n_tot),
        tau_pow=np.ones(n_ctx + 17),
        block0_db_mean=np.full(n_ctx + 17, 0.25),
    )
    null_res = dict(
        n_sim=20,
        onsets=np.array([0, 10]),
        base_len=5,
        targ_len=5,
        er_rolled=False,
        targ_idx=np.array([0, 10])[:, None] + 5 + np.arange(5, dtype=int)[None, :],
        y_null_0=y_r,
        y_null_0_band=y_r,
        lcmv_filters_0=None,
        null_pooled={"sloreta": nm, "lcmv": nm},
    )
    calls = []
    fwds = []

    def _burst(info, fwd_m, v_idx, mom, *a, ori_unit=None):
        calls.append((int(v_idx), float(mom), ori_unit))
        fwds.append(fwd_m)
        return SimpleNamespace(tag=len(calls) - 1)

    def _inj(assets, y_n, raw_sig, *a, **kw):
        rm = {
            m: dict(
                targ_power=np.full((2, n_ctx + 17), 0.5),
                db=np.zeros((2, n_ctx + 17)),
                full_targ_power=np.zeros(n_tot),
            )
            for m in ("sloreta", "lcmv")
        }
        sl = rm["sloreta"]
        if raw_sig.tag == 0:
            sl["full_targ_power"][[0, v_d1]] = [10.0, 5.0]
        elif raw_sig.tag in (2, 3):
            target_idx = v_near if raw_sig.tag == 2 else s.n_cortex + v_hipp
            sl["full_targ_power"][target_idx] = 9.0
        return rm, 2.0 * y_r

    assets = replace(s.assets, layout=lay, raw_info=raw_info)
    for obj, attr, fn in (
        (dsb, "load_run1_assets", lambda *a, **kw: assets),
        (mne, "read_bem_solution", lambda *a, **kw: s.sphere),
        (mne, "read_trans", lambda *a, **kw: s.trans),
        (mne, "setup_volume_source_space", lambda *a, **kw: vol),
        (dsb, "run_null_blocks", lambda *a, **kw: null_res),
        (dsb, "simulate_burst_raw", _burst),
        (dsb, "inject_and_reconstruct", _inj),
    ):
        monkeypatch.setattr(obj, attr, fn)
    proj = SimpleNamespace(bids_root=tmp_path, subjects_dir=tmp_path, task="tokens")
    out = dsb.run_controls_subject_band(
        proj, subject="H01", stream="dss", band="beta", out_dir=tmp_path
    )
    payload = json.loads(out.outputs[0].read_text(encoding="utf-8"))
    ref_info = mne.pick_info(raw_info, [len(mags)], copy=True, verbose=False)
    ref_info["chs"][0]["kind"] = FIFF.FIFFV_MEG_CH
    g_ref = mne.make_forward_solution(
        ref_info, s.trans, vol, s.sphere, meg=True, eeg=False, mindist=5.0, verbose=False
    )["sol"]["data"]
    g_u = fwd_u["sol"]["data"]
    g_exp = s.M @ (g_u - comp @ g_ref)
    np.testing.assert_allclose(fwds[0]["sol"]["data"], g_exp, rtol=1e-12, atol=0.0)
    assert np.linalg.norm(fwds[0]["sol"]["data"] - s.M @ g_u) / np.linalg.norm(g_exp) > 0.05
    o_sl = next(r for r in payload["omitted_controls"] if r["method"] == "sloreta")
    assert (o_sl["global_peak_structure"], o_sl["peak_deep_structure"]) == (
        "cortex",
        VOLUME_LABELS[1],
    )
    assert o_sl["dle_excess_mm"] == pytest.approx(1000.0 * np.linalg.norm(rr[0] - pos_omit))
    assert calls[2][0] == v_near
    assert calls[2][2] is None
    assert calls[3][0] == v_hipp
    nc = {
        r["control_type"]: r
        for r in payload["nearest_cortex_controls"]
        if r["method"] == "sloreta" and r["target_structure"] == "Left-Hippocampus"
    }
    assert nc["nearest_cortex"]["peak_in_target"] is False
    assert nc["nearest_cortex_true_deep"]["peak_in_target"] is True


def test_gamma_map_iterations_and_empty_log(synth_deep_mixed, monkeypatch):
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
        tmin=float(times[0]),
        tstep=1.0 / s.sfreq,
    )
    ev = mne.simulation.simulate_evoked(s.fwd_clean, stc_in, s.info, cov=None, verbose=False)
    gm_kw = dict(
        alpha=0.5,
        loose=LOOSE,
        depth=DEPTH,
        xyz_same_gamma=True,
        tol=1e-6,
        pca=True,
        rank={"mag": s.rank},
        verbose="INFO",
    )
    with mne.utils.catch_logging("INFO") as one_log:
        mne.inverse_sparse.gamma_map(ev, s.fwd_clean, cov_s, maxit=1, **gm_kw)
    assert "Iteration: 0" in one_log.getvalue()
    with mne.utils.catch_logging("INFO") as ref_log:
        ref = mne.inverse_sparse.gamma_map(ev, s.fwd_clean, cov_s, maxit=10000, **gm_kw)
    iter_lines = [ln for ln in ref_log.getvalue().splitlines() if "Iteration:" in ln]
    last_k = int(iter_lines[-1].split("Iteration:")[1].split()[0].rstrip("."))
    vol_to_struct = volume_structure_map(s.n_vol, s.structures, names=VOLUME_LABELS)
    gm_args = (ev, s.fwd_clean, cov_s, s.rank, 0.5, vol_to_struct, rr, s.n_cortex)
    res = dss.run_gamma_map_evoked(*gm_args, target_struct_idx=t_idx, pos_head=cb_rr[cb_k])
    assert res["converged"] is True
    assert res["n_iterations"] == last_k + 1
    assert res["convergence_error"] <= 1e-6
    assert res["total_energy"] == pytest.approx(float(np.sum(ref.data**2)), rel=1e-12)
    assert (res["dle_all_mm"], res["dle_vol_mm"]) == pytest.approx((0.0, 0.0), abs=1e-12)
    monkeypatch.setattr(dss, "GAMMA_MAP_MAXIT", 1)
    nc = dss.run_gamma_map_evoked(*gm_args)
    assert nc["converged"] is False
    assert nc["n_iterations"] == 1
    monkeypatch.setattr(mne.inverse_sparse, "gamma_map", lambda *a, **kw: ref)
    with pytest.raises(ValueError):
        dss.run_gamma_map_evoked(*gm_args)


def test_reaggregate_stored_benchmark_exact(tmp_path):
    """Re-aggregating stored per-subject JSONs reproduces every stored table exactly."""
    env_dir = os.environ.get("MEG_TOKENS_BENCHMARK_DIR")
    if env_dir:
        bench_dir = Path(env_dir)
    elif CONFIG.is_file():
        project = ProjectConfig.from_toml(CONFIG)
        bench_dir = dss.default_benchmark_dir(project.bids_root)
    else:
        pytest.skip(
            "Set MEG_TOKENS_BENCHMARK_DIR or provide tokens.toml to run the "
            "stored-benchmark reproduction test."
        )

    if not bench_dir.is_dir() or not (bench_dir / "report").is_dir():
        pytest.skip(f"Stored benchmark directory unavailable: {bench_dir}")
    if not any(path.is_file() for path in bench_dir.glob("VERIFIED_*")):
        pytest.skip(f"Stored benchmark directory lacks a VERIFIED_* marker: {bench_dir}")

    osc_files = sorted((bench_dir / "osc").glob("sub-*_proc-*_band-*_osc.json"))
    if not osc_files:
        pytest.skip(f"No stored per-subject JSONs under {bench_dir / 'osc'}")
    subjects = tuple(
        sorted({path.name.split("_", 1)[0].removeprefix("sub-") for path in osc_files})
    )

    dsb.aggregate_benchmark(bench_dir, tmp_path, subjects=subjects)

    ref_report = bench_dir / "report"
    new_report = tmp_path / "report"
    for name in STORED_BENCHMARK_TSVS:
        ref_bytes = (ref_report / name).read_bytes()
        new_bytes = (new_report / name).read_bytes()
        assert new_bytes == ref_bytes, f"Re-aggregated {name} differs from stored table"

    ref_h5 = ref_report / "table3_spillover_matrices.h5"
    new_h5 = new_report / "table3_spillover_matrices.h5"
    with h5py.File(ref_h5, "r") as ref_handle, h5py.File(new_h5, "r") as new_handle:
        ref_ds = _h5_data_datasets(ref_handle)
        new_ds = _h5_data_datasets(new_handle)
        assert set(new_ds) == set(ref_ds)
        for key in sorted(ref_ds):
            lhs = new_ds[key]
            rhs = ref_ds[key]
            assert lhs.shape == rhs.shape, f"Shape mismatch for {key}"
            if lhs.dtype.kind in ("S", "O", "U"):
                assert list(lhs.asstr()[:]) == list(rhs.asstr()[:]), f"Mismatch for {key}"
            else:
                assert np.array_equal(lhs[:], rhs[:], equal_nan=True), f"Mismatch for {key}"
