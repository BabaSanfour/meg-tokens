"""Exact-number public-contract tests for ``meg_tokens.workflows.deep_validation`` and ``meg_tokens.io.atomic``."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pytest
from scipy import signal

from meg_tokens.io import DerivativeLayout
from meg_tokens.io.atomic import (
    atomic_save_figure,
    atomic_write_hdf5,
    atomic_write_json,
    atomic_write_tsv,
)
from meg_tokens.meg.band_power import BANDS, half_length
from meg_tokens.meg.sources import (
    VOLUME_LABELS,
    empirical_band_covariance,
    resolution_matrix,
)
from meg_tokens.workflows import deep_validation as dv


def _decision_cell(
    structure: str = "Right-Cerebellum-Cortex",
    method: str = "sloreta",
    band: str = "beta",
    *,
    c1_cohort: float = 0.90,
    c1_sw_med: float = 0.80,
    c1_sw_q25: float = 0.72,
    c2_gain: float = 0.05,
    c2_n_valid: int = 32,
    c3_dle: float = 10.0,
    c3_peak_n: int = 24,
    c4_max_in: float = 0.08,
    max_other_deep: float = 0.08,
    n_subjects: int = 32,
) -> tuple[list[dict], list[dict]]:
    """Build matched DSS + ICA Table 1 and Table 2 rows for one cell."""
    t1 = [
        {
            "structure": structure, "method": method, "stream": s, "band": band,
            "n_subjects": n_subjects, "leakage_gain_med": c2_gain, "n_valid_gain": c2_n_valid,
        }
        for s in ("dss", "ica")
    ]
    t2 = [
        {
            "structure": structure, "locus": "centroid", "method": method, "stream": s,
            "band": band, "moment_nam": 20.0, "n_subjects": n_subjects,
            "cohort_auc_db": c1_cohort, "single_win_auc_pow_med": c1_sw_med,
            "single_win_auc_pow_q25": c1_sw_q25, "single_win_auc_db_med": c1_sw_med,
            "single_win_auc_db_q25": c1_sw_q25, "dle_excess_mm_med": c3_dle,
            "peak_in_target_n": c3_peak_n, "peak_in_target_frac": c3_peak_n / float(n_subjects),
            "max_incoming_fpr": c4_max_in, "max_other_deep_fpr": max_other_deep,
        }
        for s in ("dss", "ica")
    ]
    return t1, t2


def _osc_record(subject: str, stream: str, band: str, idx: int, *, include_injections: bool = True) -> dict:
    """Minimal valid oscillatory JSON record for aggregation tests."""
    n_deep = len(VOLUME_LABELS)
    null = {
        m: {
            "null_db_mean": [0.1 + 0.01 * idx] * n_deep,
            "null_b0_db_mean": [0.05 + 0.005 * idx] * n_deep,
            "ctx_driver_db": [1.0] * n_deep,
            "leakage_gain": [0.05] * n_deep,
            "used_abs_fallback": [False] * n_deep,
            "is_nan_denom": [False] * n_deep,
            "tau_pow": [1.0] * n_deep,
        }
        for m in ("sloreta", "lcmv")
    }
    injections = []
    if include_injections:
        for m in ("sloreta", "lcmv"):
            for s_idx, name in enumerate(VOLUME_LABELS):
                fpr = [0.04] * n_deep
                fpr[s_idx] = 0.80
                injections.append(
                    {
                        "structure": name, "locus": "centroid", "method": m, "moment_nam": 20.0,
                        "inj_sensor_power_ratio": 0.2, "inj_sensor_snr_db": -7.0,
                        "inj_db_mean": 1.5 + 0.01 * idx, "inj_pow_mean": 2.0,
                        "single_win_auc_pow": 0.85, "single_win_auc_db": 0.82,
                        "dle_excess_mm": 10.0, "dle_raw_mm": 14.0,
                        "peak_in_target": True, "peak_in_other_deep": False, "peak_in_cortex": False,
                        "deep_fpr": fpr, "max_other_deep_fpr": 0.04,
                        "worst_other_deep": VOLUME_LABELS[(s_idx + 1) % n_deep],
                        "max_cortex_fpr": 0.06, "worst_cortex_roi": "L_AVI_ROI-lh",
                    }
                )
    centroids = np.column_stack([np.arange(n_deep) * 0.01, np.zeros(n_deep), np.zeros(n_deep)])
    return {
        "git_commit": "abc1234", "mne_version": mne.__version__, "subject": subject,
        "stream": stream, "band": band, "seed": 20261206, "rank": 20, "sfreq": 200.0,
        "n_sim": 6000, "n_null_blocks": 5, "n_trials_per_block": 50, "n_null_trials": 250,
        "snr_rec": 2.0, "centroids_head_m": centroids.tolist(), "null": null,
        "injections": injections, "elapsed_s": 10.0 + idx,
    }


def test_atomic_writers_roundtrip_and_rollback_on_error(tmp_path):
    """Atomic JSON, TSV, HDF5, and figure writers round-trip exact values and roll back on failure."""
    jp = atomic_write_json(tmp_path / "a.json", {"arr": np.array([1.0, 2.0]), "p": Path("x/y")})
    assert json.loads(jp.read_text(encoding="utf-8")) == {"arr": [1.0, 2.0], "p": "x/y"}

    tp = atomic_write_tsv(
        tmp_path / "t.tsv",
        [{"b": True, "i": 7, "f": 1.25, "nan": float("nan"), "none": None}],
    )
    assert tp.read_text(encoding="utf-8") == "b\ti\tf\tnan\tnone\nTrue\t7\t1.25\tNaN\tn/a\n"

    hp = atomic_write_hdf5(tmp_path / "h.h5", lambda f: f.create_dataset("x", data=np.array([3.0, 4.0])))
    with h5py.File(hp, "r") as handle:
        np.testing.assert_array_equal(handle["x"][:], [3.0, 4.0])

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    fp = atomic_save_figure(fig, tmp_path / "f.png", dpi=50)
    plt.close(fig)
    assert fp.stat().st_size > 0

    # Rollback preserves prior contents and cleans up temporary file.
    def _fail(_handle):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        atomic_write_hdf5(hp, _fail)
    with h5py.File(hp, "r") as handle:
        np.testing.assert_array_equal(handle["x"][:], [3.0, 4.0])
    assert not list(tmp_path.glob("*.tmp*"))


def test_slice_cortical_forward_preserves_cleaned_gain(synth_deep_mixed):
    """slice_cortical_forward keeps exact M @ G_ctx in both sol['data'] and _orig_sol across fixed conversions."""
    fwd_ctx = dv.slice_cortical_forward(synth_deep_mixed.fwd_clean)
    n_cols = 3 * synth_deep_mixed.n_cortex
    expected = synth_deep_mixed.M @ synth_deep_mixed.fwd["sol"]["data"][:, :n_cols]

    assert fwd_ctx["nsource"] == synth_deep_mixed.n_cortex
    assert len(fwd_ctx["src"]) == 2
    np.testing.assert_allclose(fwd_ctx["sol"]["data"], expected, rtol=1e-13, atol=1e-18)
    np.testing.assert_array_equal(fwd_ctx["sol"]["data"], fwd_ctx["_orig_sol"])

    for use_cps in (False, True):
        fixed_direct = mne.convert_forward_solution(
            fwd_ctx, surf_ori=True, force_fixed=True, use_cps=use_cps, copy=True, verbose=False
        )
        raw_ctx = dv.slice_cortical_forward(synth_deep_mixed.fwd)
        fixed_ref = mne.convert_forward_solution(
            raw_ctx, surf_ori=True, force_fixed=True, use_cps=use_cps, copy=True, verbose=False
        )
        np.testing.assert_allclose(
            fixed_direct["sol"]["data"], synth_deep_mixed.M @ fixed_ref["sol"]["data"], rtol=1e-4, atol=1e-16
        )


def test_cortical_task_weights_trial_weighted_and_excludes_deep(tmp_path):
    """cortical_task_weights computes exact trial-weighted sqrt(mean) on go/enter and ignores deep rows 360:377."""
    layout = DerivativeLayout(tmp_path / "BIDS", task="tokens")
    times = np.linspace(-0.6, 0.2, 17)
    for lock, p0, p1 in (("go", 4.0, 16.0), ("enter", 9.0, 25.0)):
        path = layout.band_power_means(subject="H01", stream="dss", lock=lock)
        path.parent.mkdir(parents=True, exist_ok=True)
        cond_pow = np.full((3, 1, 377, times.size), np.nan, dtype=np.float64)
        cond_pow[0, 0, :360, :] = p0
        cond_pow[1, 0, :360, :] = p1
        cond_pow[2, 0, :360, :] = 1e6  # zero trials -> must be ignored
        cond_pow[:, 0, 360:, :] = 1e12  # deep rows -> must be ignored
        with h5py.File(path, "w") as handle:
            handle.create_dataset("bands", data=np.array(["beta"], dtype="S"))
            handle.create_dataset("times", data=times)
            handle.create_dataset("condition_n", data=np.array([1, 3, 0], dtype=np.int64))
            handle.create_dataset("condition_power", data=cond_pow)

    w_base, w_targ = dv.cortical_task_weights(layout, "H01", "dss", "beta")
    assert w_base.shape == (360,) and w_targ.shape == (360,)
    # (1*4 + 3*16)/4 = 13 -> sqrt(13); (1*9 + 3*25)/4 = 21 -> sqrt(21)
    np.testing.assert_allclose(w_base, np.sqrt(13.0), rtol=1e-12)
    np.testing.assert_allclose(w_targ, np.sqrt(21.0), rtol=1e-12)


def test_recorded_band_snr_exact_excess_and_floor(synth_deep_mixed):
    """recorded_band_snr equals exact alpha**2 for orthogonal signal + noise and floors at 0.1."""
    n_ch, sfreq = len(synth_deep_mixed.info.ch_names), synth_deep_mixed.sfreq
    t = np.arange(int(round(12.0 * sfreq)), dtype=np.float64) / sfreq
    noise = np.tile(np.sin(2.0 * np.pi * 18.0 * t), (n_ch, 1)) * 1e-13
    sig = np.tile(np.sin(2.0 * np.pi * 24.0 * t), (n_ch, 1)) * 1e-13  # orthogonal inside beta (13-30 Hz)
    er_raw = mne.io.RawArray(noise, synth_deep_mixed.info.copy(), verbose=False)
    real_raw = mne.io.RawArray(noise + 2.0 * sig, synth_deep_mixed.info.copy(), verbose=False)

    assert dv.recorded_band_snr(real_raw, er_raw, "beta") == pytest.approx(4.0, rel=1e-2)
    assert dv.recorded_band_snr(er_raw, er_raw, "beta") == pytest.approx(0.1, abs=1e-12)
    zero_raw = mne.io.RawArray(np.zeros_like(noise), synth_deep_mixed.info.copy(), verbose=False)
    with pytest.raises(ValueError, match="positive"):
        dv.recorded_band_snr(real_raw, zero_raw, "beta")


def test_make_trial_grid_exact_geometry_and_short_error():
    """make_trial_grid places exact non-overlapping 1 s trials inside FIR margins and rejects short spans."""
    hl = half_length(200.0, "beta")
    onsets, base_len, targ_len = dv.make_trial_grid(200.0, 12800, hl, 50)
    margin = hl + 40
    assert (base_len, targ_len, len(onsets)) == (100, 100, 50)
    assert onsets[0] == margin
    assert np.all(np.diff(onsets) == (12800 - 2 * margin) // 50)
    assert onsets[-1] + base_len + targ_len <= 12800 - margin
    with pytest.raises(ValueError, match="cannot fit"):
        dv.make_trial_grid(200.0, 2 * margin + 100, hl, 50)


def test_simulate_cortical_null_raw_matches_target_snr(synth_deep_mixed):
    """simulate_cortical_null_raw rescales cortical sensor field so trace(cov_ctx)/trace(cov_er) == snr_rec."""
    n_sim = 2400
    onsets, base_len, targ_len = dv.make_trial_grid(
        synth_deep_mixed.sfreq, n_sim, half_length(synth_deep_mixed.sfreq, "beta"), 5
    )
    er_seg = synth_deep_mixed.er_clean[:, :n_sim]
    w = np.full(len(synth_deep_mixed.labels), 1e-10)
    raw_null, scale = dv.simulate_cortical_null_raw(
        synth_deep_mixed.info, synth_deep_mixed.fwd_ctx_mag, synth_deep_mixed.labels,
        w, 1.5 * w, er_seg, 10.0, "beta", onsets, base_len, targ_len, np.random.default_rng(1),
    )
    assert scale > 0.0
    ctx_only = mne.io.RawArray(raw_null.get_data() - er_seg, synth_deep_mixed.info.copy(), verbose=False)
    er_raw = mne.io.RawArray(er_seg.copy(), synth_deep_mixed.info.copy(), verbose=False)
    cov_ctx, _ = empirical_band_covariance(ctx_only, "beta", n_jobs=1)
    cov_er, _ = empirical_band_covariance(er_raw, "beta", n_jobs=1)
    assert float(np.trace(cov_ctx.data) / np.trace(cov_er.data)) == pytest.approx(10.0, rel=1e-10)


@pytest.mark.parametrize("mode", ["mixed_vol", "vol_only", "cortex"])
def test_simulate_burst_raw_exact_mg_projection_and_carrier(synth_deep_mixed, mode):
    """Unified simulate_burst_raw projects exact M @ G_v @ wave with zero baseline and BANDS midpoint carrier."""
    n_times, onsets, base_len, targ_len = 800, np.array([100, 400]), 50, 100
    band, moment_nam = "beta", 20.0
    assert dv.DEEP_VAL_CARRIERS_HZ[band] == pytest.approx(0.5 * sum(BANDS[band]), abs=1e-12)
    rng_a, rng_b = np.random.default_rng(42), np.random.default_rng(42)

    if mode == "mixed_vol":
        ori = np.array([0.6, 0.8, 0.0])
        raw = dv.simulate_burst_raw(
            synth_deep_mixed.info, synth_deep_mixed.fwd_clean, 3, moment_nam, band,
            n_times, onsets, base_len, targ_len, rng_a, ori_unit=ori,
        )
        col0 = 3 * (synth_deep_mixed.n_cortex + 3)
        leadfield = synth_deep_mixed.fwd_clean["sol"]["data"][:, col0 : col0 + 3] @ ori
    elif mode == "vol_only":
        ori = np.array([0.0, 0.6, 0.8])
        vol_fwd = mne.make_forward_solution(
            synth_deep_mixed.info, trans=synth_deep_mixed.trans, src=synth_deep_mixed.src[2:],
            bem=synth_deep_mixed.sphere, meg=True, eeg=False, verbose=False,
        )
        vol_clean = mne.Forward(vol_fwd)
        vol_clean["sol"]["data"] = synth_deep_mixed.M @ vol_fwd["sol"]["data"]
        vol_clean["_orig_sol"] = vol_clean["sol"]["data"].copy()
        raw = dv.simulate_burst_raw(
            synth_deep_mixed.info, vol_clean, 2, moment_nam, band,
            n_times, onsets, base_len, targ_len, rng_a, ori_unit=ori,
        )
        leadfield = vol_clean["sol"]["data"][:, 6:9] @ ori
    else:
        raw = dv.simulate_burst_raw(
            synth_deep_mixed.info, synth_deep_mixed.fwd_ctx_mag, 5, moment_nam, band,
            n_times, onsets, base_len, targ_len, rng_a,
        )
        fwd_fix = mne.convert_forward_solution(
            synth_deep_mixed.fwd_ctx_mag, surf_ori=True, force_fixed=True, copy=True, verbose=False
        )
        leadfield = fwd_fix["sol"]["data"][:, 5]

    sfreq = synth_deep_mixed.sfreq
    win = signal.windows.tukey(targ_len, alpha=min(1.0, 2.0 * int(round(0.1 * sfreq)) / targ_len))
    t_win = np.arange(targ_len, dtype=np.float64) / sfreq
    wave = np.zeros(n_times, dtype=np.float64)
    for o in onsets:
        phi = float(rng_b.uniform(0.0, 2.0 * np.pi))
        wave[o + base_len : o + base_len + targ_len] = (moment_nam * 1e-9) * win * np.sin(
            2.0 * np.pi * dv.DEEP_VAL_CARRIERS_HZ[band] * t_win + phi
        )
    expected = np.outer(leadfield, wave)
    data = raw.get_data()
    np.testing.assert_allclose(data, expected, rtol=1e-12, atol=1e-22)
    assert np.all(data[:, :150] == 0.0)


def test_full_brain_target_power_matches_direct_time_average():
    """Covariance quadratic form matches direct time-averaged |W @ Z|^2 for scalar and vector-volume weights."""
    rng = np.random.default_rng(13)
    n_ch, n_ctx, n_vol, n_t = 12, 10, 5, 200
    sig = rng.standard_normal((n_ch, n_t)) + 1j * rng.standard_normal((n_ch, n_t))

    w_scalar = rng.standard_normal((n_ctx + n_vol, n_ch))
    direct_scalar = np.mean(np.abs(w_scalar @ sig) ** 2, axis=1)
    np.testing.assert_allclose(dv.full_brain_target_power(w_scalar, sig, n_vol=0), direct_scalar, rtol=1e-12)

    w_vec = rng.standard_normal((n_ctx + 3 * n_vol, n_ch))
    p_all = np.mean(np.abs(w_vec @ sig) ** 2, axis=1)
    direct_vec = np.concatenate([p_all[:n_ctx], p_all[n_ctx:].reshape(n_vol, 3).sum(axis=1)])
    np.testing.assert_allclose(dv.full_brain_target_power(w_vec, sig, n_vol=n_vol), direct_vec, rtol=1e-12)


def test_cortical_ctf_weights_via_get_cross_talk_exact(synth_deep_mixed):
    """cortical_ctf_weights matches analytical 0.36/0.64 fractions and real sLORETA resolution_matrix."""
    src, labels = synth_deep_mixed.fwd["src"], synth_deep_mixed.labels
    n_tot = synth_deep_mixed.n_cortex + synth_deep_mixed.n_vol
    p0_v = int(synth_deep_mixed.avg_mat.getrow(0).indices[0])
    p1_v = int(synth_deep_mixed.avg_mat.getrow(1).indices[0])
    deep_v = synth_deep_mixed.n_cortex + int(synth_deep_mixed.structures[VOLUME_LABELS[0]][0])

    # Analytical vector-row resolution matrix: energy 3^2=9 in parcel 0 and 4^2=16 in parcel 1 -> 0.36 / 0.64.
    res = np.zeros((3 * n_tot, 3 * n_tot), dtype=np.float64)
    res[3 * deep_v + 0, 3 * p0_v + 2] = 3.0
    res[3 * deep_v + 1, 3 * p1_v + 2] = 4.0
    w_deep, energy = dv.cortical_ctf_weights(
        res, src, labels, synth_deep_mixed.structures, avg_mat=synth_deep_mixed.avg_mat, return_row_energy=True
    )
    assert energy[0] == pytest.approx(25.0, abs=1e-12)
    assert w_deep[0, 0] == pytest.approx(0.36, abs=1e-12)
    assert w_deep[0, 1] == pytest.approx(0.64, abs=1e-12)

    # Real sLORETA resolution matrix has non-negative unit-sum rows across all 17 deep structures.
    res_sl = resolution_matrix(synth_deep_mixed.info, synth_deep_mixed.inv, synth_deep_mixed.fwd, synth_deep_mixed.M)
    w_sl = dv.cortical_ctf_weights(res_sl, synth_deep_mixed.inv["src"], labels, synth_deep_mixed.structures, avg_mat=synth_deep_mixed.avg_mat)
    assert w_sl.shape == (len(VOLUME_LABELS), len(labels))
    assert np.all(w_sl >= 0.0)
    np.testing.assert_allclose(w_sl.sum(axis=1), 1.0, atol=1e-12)


def test_compute_leakage_gain_signed_fallback_and_nan():
    """compute_leakage_gain handles normal signed denom, 0.05 dB abs fallback, and near-zero NaN denom."""
    deep = np.array([0.08, 0.06, 0.04])
    ctx = np.array([1.0, -1.0, 0.01])
    w = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    out = dv.compute_leakage_gain(deep, ctx, w)

    assert out["leakage_gain"][0] == pytest.approx(0.08, abs=1e-12)
    assert out["leakage_gain"][1] == pytest.approx(0.06, abs=1e-12)
    assert np.isnan(out["leakage_gain"][2])
    np.testing.assert_array_equal(out["used_abs_fallback"], [False, True, False])
    np.testing.assert_array_equal(out["is_nan_denom"], [False, False, True])


def test_score_injection_exact_snr_auc_fpr_and_dle():
    """score_injection returns exact sensor SNR, ROC-AUC with ties, strict > FPR, and distinct excess/raw DLE."""
    n_trials, n_ctx, n_deep = 20, 2, 2
    all_rr = np.array(
        [[0.0, 0.0, 0.0], [0.012, 0.0, 0.0], [0.0, 0.0, 0.0], [0.003, 0.004, 0.0]], dtype=np.float64
    )  # ctx: 0,1; deep: 2 (origin), 3 (5 mm from origin); raw peak at ctx 1 (12 mm)
    null_pow = np.ones((n_trials, n_ctx + n_deep))
    inj_pow = np.ones((n_trials, n_ctx + n_deep))
    inj_pow[:7, n_ctx + 0] = 11.0  # 7 values > 10.0 -> FPR = 0.35
    inj_pow[7, n_ctx + 0] = 10.0   # equality must NOT count
    tau = np.full(n_ctx + n_deep, 10.0)
    # ROC-AUC with ties: null=[0]*20, inj=[1]*10 + [0]*10 -> 0.5*1 + 0.5*0.5 = 0.75
    null_db = np.zeros((n_trials, n_ctx + n_deep))
    inj_db = np.zeros((n_trials, n_ctx + n_deep))
    inj_db[:10, n_ctx + 0] = 1.0

    y_null = np.tile([1.0, -1.0], (2, 5))  # var = 1.0
    sc = dv.score_injection(
        {"targ_power": null_pow, "db": null_db, "full_targ_power": np.array([0.0, 50.0, 0.0, 0.0])},
        {"targ_power": inj_pow, "db": inj_db, "full_targ_power": np.array([0.0, 51.0, 1.0, 9.0])},
        2.0 * y_null, y_null, n_ctx + 0, all_rr[2], all_rr, n_ctx, np.array([2]), np.arange(10), tau, n_ctx_labels=n_ctx,
    )
    assert sc["inj_sensor_power_ratio"] == pytest.approx(4.0, abs=1e-12)
    assert sc["inj_sensor_snr_db"] == pytest.approx(10.0 * np.log10(4.0), abs=1e-12)
    assert sc["single_win_auc_db"] == pytest.approx(0.75, abs=1e-12)
    assert sc["deep_fpr"][0] == pytest.approx(0.35, abs=1e-12)
    assert sc["dle_excess_mm"] == pytest.approx(5.0, abs=1e-12)
    assert sc["dle_raw_mm"] == pytest.approx(12.0, abs=1e-12)
    assert sc["peak_in_target"] is False and sc["peak_in_other_deep"] is True and sc["peak_in_cortex"] is False


def test_build_omitted_structure_forward_fails_on_mindist_without_retry(synth_deep_mixed):
    """build_omitted_structure_forward fails when all vertices violate MINDIST_MM (no silent mindist=0 retry)."""
    # Sphere origin is (0, 0, -0.005) with radius 0.095 m -> top inner-skull is at z=0.090 m.
    # Place active volume vertices at z=0.088 m (2 mm from skull < MINDIST_MM=5 mm) so all are excluded.
    out_vol = mne.setup_volume_source_space(
        subject=None, pos=2.0, sphere=(0.0, 0.0, 0.088, 0.004), mindist=0.0, add_interpolator=False, verbose=False
    )
    out_vol[0]["type"] = "vol"
    assert out_vol[0]["nuse"] > 0
    with pytest.raises((ValueError, RuntimeError)):
        dv.build_omitted_structure_forward(
            synth_deep_mixed.info, out_vol, synth_deep_mixed.sphere, synth_deep_mixed.trans,
            synth_deep_mixed.M, omitted_name="Outside-Test",
        )


def test_evaluate_decision_rule_frozen_c1_to_c4_and_c5_not_run():
    """Frozen rule evaluates C1-C4 across both streams, tolerates outgoing spillover, and marks C5 not run."""
    t1, t2 = _decision_cell(max_other_deep=0.95)  # high outgoing spillover must still pass C4
    row = dv.evaluate_decision_rule(t1, t2)[0]
    assert row["verdict"] == "INTERPRETABLE"
    assert row["failing_criteria"] == "none"
    assert row["c5_coreg"] == "not run"

    # Single-stream failure (ICA only) fails C2; n_valid=15 fails C2; NaN incoming fails C4.
    t1_fail, t2_fail = _decision_cell(c2_n_valid=15, c4_max_in=float("nan"))
    row_fail = dv.evaluate_decision_rule(t1_fail, t2_fail)[0]
    assert row_fail["verdict"] == "LEAKAGE_CONTROL_ONLY"
    assert row_fail["failing_criteria"] == "C2;C4"
    assert row_fail["c5_coreg"] == "not run"


def test_evaluate_decision_rule_uses_db_shift_not_raw_power():
    """C1 evaluates single_win_auc_db (not single_win_auc_pow)."""
    t1, t2 = _decision_cell(c1_sw_med=0.60, c1_sw_q25=0.55)
    for r in t2:
        r["single_win_auc_pow_med"] = 0.99
        r["single_win_auc_pow_q25"] = 0.99
    assert dv.evaluate_decision_rule(t1, t2)[0]["failing_criteria"] == "C1"


def test_evaluate_decision_rule_exploratory_thresholds_and_tolerance():
    """Exploratory rule applies its relaxed thresholds and 1e-9 boundary tolerance with C5 not run."""
    t1, t2 = _decision_cell(
        c1_cohort=0.70 - 5e-16, c1_sw_med=0.60, c1_sw_q25=0.55,
        c2_gain=0.50 + 5e-16, c3_dle=20.0, c3_peak_n=11, c4_max_in=(0.24 + 0.26) / 2.0,
    )
    row = dv.evaluate_decision_rule(
        t1, t2, rule=dv.EXPLORATORY_RULE, pass_label="EXPLORATORY_PASS", fail_label="EXPLORATORY_FAIL"
    )[0]
    assert row["verdict"] == "EXPLORATORY_PASS"
    assert row["failing_criteria"] == "none"
    assert row["c5_coreg"] == "not run"

    t1_bad, t2_bad = _decision_cell(c4_max_in=0.25 + 1e-6)
    bad = dv.evaluate_decision_rule(
        t1_bad, t2_bad, rule=dv.EXPLORATORY_RULE, pass_label="EXPLORATORY_PASS", fail_label="EXPLORATORY_FAIL"
    )[0]
    assert bad["verdict"] == "EXPLORATORY_FAIL" and bad["failing_criteria"] == "C4"


def test_compute_centroid_distances_exact_136_pairs():
    """compute_centroid_distances yields 136 pairs with exact median, min, max, and IQR in mm."""
    n_s = len(VOLUME_LABELS)
    sub_c = {
        f"H{i + 1:02d}": np.column_stack([np.arange(n_s) * (0.010 + 0.001 * i), np.zeros(n_s), np.zeros(n_s)])
        for i in range(4)
    }
    rows = dv.compute_centroid_distances(sub_c)
    assert len(rows) == 136
    # Adjacent structures have distances [10, 11, 12, 13] mm -> med=11.5, min=10, max=13, iqr=1.5
    adj = [r for r in rows if r["structure_a"] == VOLUME_LABELS[0] and r["structure_b"] == VOLUME_LABELS[1]][0]
    assert adj["centroid_dist_mm_med"] == pytest.approx(11.5, abs=1e-10)
    assert adj["centroid_dist_mm_min"] == pytest.approx(10.0, abs=1e-10)
    assert adj["centroid_dist_mm_max"] == pytest.approx(13.0, abs=1e-10)
    assert adj["centroid_dist_mm_iqr"] == pytest.approx(1.5, abs=1e-10)


def test_aggregate_and_decide_writes_tsv_only_real_table7_and_no_a4(tmp_path):
    """aggregate_and_decide writes TSVs (zero JSON twins, no manifest/passing files) and real Table 7 without A4."""
    osc_dir = tmp_path / "in" / "osc"
    osc_dir.mkdir(parents=True)
    for idx, sub in enumerate(dv.ALL_SUBJECTS):
        for stream in ("dss", "ica"):
            for band in dv.DEEP_VAL_BANDS:
                atomic_write_json(
                    osc_dir / f"sub-{sub}_proc-{stream}_band-{band}_osc.json",
                    _osc_record(sub, stream, band, idx, include_injections=(band == "beta")),
                )

    # Without slurm_jobs.json: Table 7 omits A4 and drops unmeasured Slurm columns (never writes 'local' or 0 RSS).
    out_no_sacct = tmp_path / "out_no_sacct"
    dv.aggregate_and_decide(tmp_path / "in", out_no_sacct, require_full_cohort=True)
    rep = out_no_sacct / "report"
    assert not list(rep.glob("*.json"))
    t7_plain = pd.read_csv(rep / "table7_provenance_and_jobs.tsv", sep="\t")
    assert list(t7_plain["array_name"]) == ["A1_cp4-osc"]
    assert "job_id" not in t7_plain.columns and "maxrss_max_gib" not in t7_plain.columns
    t6 = pd.read_csv(rep / "table6_decision_verdict.tsv", sep="\t")
    assert set(t6["c5_coreg"]) == {"not run"}
    assert not any("C5" in str(x) for x in t6["failing_criteria"])

    # With slurm_jobs.json: Table 7 records real sacct accounting for A1-A3 and omits A4.
    atomic_write_json(
        tmp_path / "in" / "slurm_jobs.json",
        {
            "A1_cp4-osc": {
                "job_id": "8847737,8940042", "n_tasks": 320, "completed_ok": 320, "failed": 0,
                "maxrss_max_gib": 9.825, "core_hours": 437.008, "account": "rrg-kjerbi_cpu",
            }
        },
    )
    out_sacct = tmp_path / "out_sacct"
    dv.aggregate_and_decide(tmp_path / "in", out_sacct, require_full_cohort=True)
    t7 = pd.read_csv(out_sacct / "report" / "table7_provenance_and_jobs.tsv", sep="\t")
    assert list(t7["array_name"]) == ["A1_cp4-osc"]
    assert t7.loc[0, "job_id"] == "8847737,8940042"
    assert t7.loc[0, "maxrss_max_gib"] == pytest.approx(9.825, abs=1e-6)
    assert t7.loc[0, "core_hours"] == pytest.approx(437.008, abs=1e-6)


def test_aggregate_requires_full_32_subject_cohort(tmp_path):
    """aggregate_and_decide raises ValueError naming missing band and subject when cohort is incomplete."""
    osc_dir = tmp_path / "osc"
    osc_dir.mkdir()
    for idx, sub in enumerate(dv.ALL_SUBJECTS):
        for stream in ("dss", "ica"):
            for band in dv.DEEP_VAL_BANDS:
                if (sub, stream, band) == ("H19", "dss", "gamma"):
                    continue
                atomic_write_json(
                    osc_dir / f"sub-{sub}_proc-{stream}_band-{band}_osc.json",
                    _osc_record(sub, stream, band, idx, include_injections=False),
                )
    with pytest.raises(ValueError, match="gamma.*H19"):
        dv.aggregate_and_decide(tmp_path, tmp_path / "out", require_full_cohort=True)


def test_figures_draw_missing_values_as_nan_and_use_rule_labels():
    """Public build_validation_figures draws missing bars as NaN (never 0), reads rule labels, and notes A4 not run."""
    t1_row = {
        "structure": "Right-Cerebellum-Cortex", "method": "sloreta", "stream": "dss", "band": "beta",
        "n_subjects": 32, "null_db_med": 0.2, "n_valid_gain": 10, "n_fallback_abs_denom": 0,
    }
    t2_row = {
        "structure": "Right-Cerebellum-Cortex", "locus": "centroid", "method": "sloreta", "stream": "dss",
        "band": "beta", "moment_nam": 20.0, "inj_sensor_power_ratio_med": 0.2, "cohort_auc_db": 0.9,
        "single_win_auc_db_med": 0.8, "single_win_auc_db_q25": 0.7, "dle_excess_mm_med": 12.0,
        "peak_in_target_n": 20,
    }
    t4_row = {
        "structure": "Right-Cerebellum-Cortex", "hand": "right", "stream": "dss", "alpha": 0.5,
        "moment_nam": 20.0, "null_active_frac": 0.1, "converged_frac": 0.9,
        "cohort_auc_energy": 0.8, "dle_all_mm_med": float("nan"), "active_in_target_frac": 0.5,
    }
    t5_row = {
        "control_type": "omitted_structure", "injected_locus": "Right-VentralDC", "method": "sloreta",
        "stream": "dss", "band": "beta", "target_structure": "Right-Cerebellum-Cortex", "fpr_at_p95": 0.12,
    }
    figs = dv.build_validation_figures([], [t1_row], [t2_row], {}, [t4_row], [t5_row])
    try:
        # Fig 3 DLE panel: only 1 of 17 structures present -> the 16 missing bars must be NaN (never 0.0).
        ax_dle = figs["fig3_beta_localisation_and_spillover"].axes[0]
        widths = [p.get_width() for p in ax_dle.patches[:17]]
        assert widths[0] == pytest.approx(12.0)
        assert all(np.isnan(w) for w in widths[1:])
        leg_texts = [t.get_text() for t in ax_dle.get_legend().get_texts()]
        assert f"Frozen C3 ({dv.FROZEN_RULE['c3_dle_mm_med']:g} mm)" in leg_texts

        # Fig 4 Panel C: non-finite DLE drawn as NaN, missing structures drawn as NaN.
        ax_4c = figs["fig4_gamma_map_evoked"].axes[2]
        assert all(np.isnan(p.get_width()) for p in ax_4c.patches)

        # Fig 5 Panel C: A4 not run note present, missing omitted bars drawn as NaN.
        ax_5a, _, ax_5c = figs["fig5_beta_literature_controls"].axes[:3]
        assert np.isnan(ax_5a.patches[1].get_width())
        assert any("A4 not run" in t.get_text() for t in ax_5c.texts)
    finally:
        for fig in figs.values():
            plt.close(fig)
