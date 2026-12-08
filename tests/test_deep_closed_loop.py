"""Exact-number public-contract tests for ``meg_tokens.workflows.deep_closed_loop``."""

from __future__ import annotations

import inspect
import json

import h5py
import mne
import numpy as np
import pytest

from meg_tokens.meg.band_power import half_length
from meg_tokens.meg.sources import VOLUME_LABELS
from meg_tokens.workflows import deep_closed_loop as dcl
from meg_tokens.workflows import deep_validation as dv


def test_estimate_cortical_weights_exact_sqrt_mean_and_clipping():
    """estimate_cortical_weights computes sqrt(max(mean_finite, 0)) per parcel."""
    base = np.array([[4.0, -1.0, 9.0, np.nan], [16.0, -3.0, np.nan, np.nan]], dtype=np.float64)
    targ = np.array([[1.0, 0.0, 25.0, 4.0], [9.0, 0.0, 75.0, 12.0]], dtype=np.float64)
    w_base, w_targ = dcl.estimate_cortical_weights(base, targ)
    np.testing.assert_allclose(w_base, [np.sqrt(10.0), 0.0, 3.0, 0.0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(w_targ, [np.sqrt(5.0), 0.0, np.sqrt(50.0), np.sqrt(8.0)], rtol=1e-12, atol=1e-12)


def test_extract_deep_unit_metrics_linear_sum_merged_striatum_pallidum():
    """Merged Left/Right-Striatum-Pallidum sums linear powers before 10*log10 and excludes Accumbens."""
    n_ctx = 3
    base = np.ones((2, n_ctx + len(VOLUME_LABELS)), dtype=np.float64)
    targ = np.ones((2, n_ctx + len(VOLUME_LABELS)), dtype=np.float64)
    cols = [n_ctx + VOLUME_LABELS.index(m) for m in ("Left-Pallidum", "Left-Caudate", "Left-Putamen")]
    base[0, cols], targ[0, cols] = [1.0, 2.0, 7.0], [10.0, 20.0, 70.0]
    base[1, cols], targ[1, cols] = [1.0, 1.0, 8.0], [1.0, 1.0, 98.0]  # linear-sum dB = +10.0 != mean(dB) = 3.627
    targ[:, n_ctx + VOLUME_LABELS.index("Left-Accumbens-area")] = 1e6

    unit_base, unit_targ, unit_db = dcl.extract_deep_unit_metrics(base, targ, n_ctx)
    l_idx = dcl.DEEP_UNITS.index("Left-Striatum-Pallidum")
    r_idx = dcl.DEEP_UNITS.index("Right-Striatum-Pallidum")
    assert unit_base.shape == (2, 19)
    np.testing.assert_allclose(unit_base[:, l_idx], [10.0, 10.0], rtol=1e-12)
    np.testing.assert_allclose(unit_targ[:, l_idx], [100.0, 100.0], rtol=1e-12)
    np.testing.assert_allclose(unit_db[:, l_idx], [10.0, 10.0], rtol=1e-12)
    np.testing.assert_allclose(unit_db[:, r_idx], [0.0, 0.0], atol=1e-12)


def test_deep_unit_structures_and_merged_centroid_selection(synth_deep_mixed):
    """deep_unit_structures forms the exact Pallidum+Caudate+Putamen union for centroid selection."""
    unit_structs = dcl.deep_unit_structures(synth_deep_mixed.structures)
    expected = np.unique(
        np.concatenate([synth_deep_mixed.structures[m] for m in ("Left-Pallidum", "Left-Caudate", "Left-Putamen")])
    )
    np.testing.assert_array_equal(unit_structs["Left-Striatum-Pallidum"], expected)
    vert_in_vol, pos_m = dv.select_deep_dipole(synth_deep_mixed.fwd, unit_structs, "Left-Striatum-Pallidum")
    assert vert_in_vol in expected and pos_m.shape == (3,) and np.all(np.isfinite(pos_m))


def test_er_segment_and_closed_loop_shifts_nonwrap_and_cyclic():
    """Shift helpers give 30 distinct non-wrapping starts for long ER and decorrelated cyclic shifts for short ER."""
    er = np.arange(20, dtype=np.float64)[None, :]
    np.testing.assert_array_equal(dcl.er_segment_at_shift(er, 5, 3)[0], [3, 4, 5, 6, 7])
    np.testing.assert_array_equal(dcl.er_segment_at_shift(er, 5, 18)[0], [18, 19, 0, 1, 2])
    cf = dcl.er_segment_at_shift(er, 5, 18, crossfade_samples=2)[0]
    assert cf.shape == (5,) and np.isfinite(cf).all()

    n_sim = 38_400
    long_all = []
    for b in range(5):
        obs_s, leak_s = dcl.closed_loop_null_shifts(180_000, b, 5, 5, n_sim=n_sim)
        assert obs_s + n_sim <= 180_000 and all(s + n_sim <= 180_000 for s in leak_s)
        long_all.extend([obs_s, *leak_s])
    assert len(set(long_all)) == 30

    short_all = []
    for b in range(5):
        obs_s, leak_s = dcl.closed_loop_null_shifts(40_800, b, 5, 5, n_sim=n_sim)
        assert all(min((s - obs_s) % 40_800, (obs_s - s) % 40_800) >= 6_800 for s in leak_s)
        short_all.extend([obs_s, *leak_s])
    assert len(set(short_all)) == 30


def test_run_closed_loop_recording_unpatched_isolation_and_exact_surplus(synth_deep_mixed):
    """Unpatched run_closed_loop_recording takes no ground truth and computes exact surplus_db & leak_db_sd."""
    params = set(inspect.signature(dcl.run_closed_loop_recording).parameters)
    assert "w_base_true" not in params and "w_targ_true" not in params

    assets = synth_deep_mixed.assets
    n_sim = 2400
    onsets, base_len, targ_len = dv.make_trial_grid(
        synth_deep_mixed.sfreq, n_sim, half_length(synth_deep_mixed.sfreq, "beta"), 4
    )
    raw_obs = mne.io.RawArray(assets.er_clean[:, :n_sim].copy(), assets.sim_info.copy(), verbose=False)
    rec_ref = dv.reconstruct_oscillatory(raw_obs, assets, "beta", onsets, base_len, targ_len)
    expected_wb, expected_wt = dcl.estimate_cortical_weights(
        rec_ref["sloreta"]["base_power"][:, : len(assets.labels)],
        rec_ref["sloreta"]["targ_power"][:, : len(assets.labels)],
    )

    res = dcl.run_closed_loop_recording(
        raw_obs, assets, band="beta", onsets=onsets, base_len=base_len, targ_len=targ_len,
        leak_er_shifts=[300, 600], leak_rngs=[np.random.default_rng(1), np.random.default_rng(2)],
    )
    np.testing.assert_allclose(res["w_base_hat"], expected_wb, rtol=1e-12)
    np.testing.assert_allclose(res["w_targ_hat"], expected_wt, rtol=1e-12)
    for m in ("sloreta", "lcmv"):
        out_m = res["methods"][m]
        np.testing.assert_allclose(out_m["surplus_db"], out_m["obs_db_mean"] - out_m["leak_db_mean"].mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(out_m["leak_db_sd"], out_m["leak_db_mean"].std(axis=0, ddof=1), atol=1e-12)


def test_closed_loop_runner_blind_unpatched(synth_deep_mixed, tmp_path, capsys):
    """Unpatched run_closed_loop_subject_band writes finite HDF5, allowlisted JSON, and silent stdout."""
    n_ctx = len(synth_deep_mixed.labels)
    res = dcl.run_closed_loop_subject_band(
        project=None, subject="H01", stream="dss", band="beta", out_dir=tmp_path,
        tier="canary", r_leak=2, seed=20261207, assets=synth_deep_mixed.assets,
        cortical_weights=(np.full(n_ctx, 1e-10), np.full(n_ctx, 1.5e-10)),
    )
    captured = capsys.readouterr()
    for token in ("surplus_db", "fpr_at_p95", "dle_excess_mm", "single_win_auc"):
        assert token not in captured.out and token not in captured.err

    meta = json.loads(res.outputs[0].read_text(encoding="utf-8"))
    assert set(meta) <= dcl.BLIND_CLOSED_LOOP_JSON_KEYS
    assert meta["n_recons"] == 6 and meta["n_nan"] == 0 and meta["n_inf"] == 0


def test_resolve_v5_parcels_exact_counts_and_missing_error(synth_deep_mixed):
    """resolve_v5_parcels resolves all 42 Glasser V5 labels and raises KeyError when any label is missing."""
    assert dcl.hcp_label_name("lh", "AVI") == "L_AVI_ROI-lh"
    assert dcl.hcp_label_name("rh", "p24pr") == "R_p24pr_ROI-rh"
    v5 = dcl.resolve_v5_parcels(synth_deep_mixed.labels)
    assert (len(v5["insula_idx"]), len(v5["opercular_lid_idx"]), len(v5["medial_all_idx"])) == (6, 20, 16)
    with pytest.raises(KeyError):
        dcl.resolve_v5_parcels(synth_deep_mixed.labels[:-1])


def test_select_centroid_and_nearest_opercular_exact_distance():
    """select_cortex_parcel_centroid and select_nearest_opercular_vertex return exact Euclidean distances."""
    all_rr = np.array(
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [-0.01, 0.0, 0.0], [0.0, 0.005, 0.0], [0.0, 0.012, 0.0], [0.0, 0.025, 0.0]]
    )
    v_c, pos_c = dcl.select_cortex_parcel_centroid(all_rr, np.array([0, 1, 2]))
    assert v_c == 0 and np.allclose(pos_c, [0.0, 0.0, 0.0])
    v_op, p_op, pos_op, dist_mm = dcl.select_nearest_opercular_vertex(
        all_rr, pos_c, [2, 3], [np.array([0, 1, 2]), np.array([3]), np.array([4]), np.array([5])]
    )
    assert (v_op, p_op) == (4, 2)
    assert dist_mm == pytest.approx(12.0, abs=1e-12)
    np.testing.assert_allclose(pos_op, [0.0, 0.012, 0.0], atol=1e-12)


def test_v5_cortical_ctf_reuses_get_cross_talk_exact_vector_and_scalar(synth_deep_mixed):
    """Shared cortical_ctf_weights yields exact 0.36/0.64 fractions for both sLORETA and LCMV cortical targets."""
    src, labels = synth_deep_mixed.fwd["src"], synth_deep_mixed.labels
    n_tot = synth_deep_mixed.n_cortex + synth_deep_mixed.n_vol
    p0_verts = synth_deep_mixed.avg_mat.getrow(0).indices
    p1_verts = synth_deep_mixed.avg_mat.getrow(1).indices
    v0, v1 = int(p0_verts[0]), int(p1_verts[0])

    res_sl = np.zeros((3 * n_tot, 3 * n_tot), dtype=np.float64)
    res_sl[3 * v0 + 2, 3 * v0 + 2] = 3.0
    res_sl[3 * v0 + 2, 3 * v1 + 2] = 4.0
    ctf_sl, e_sl = dv.cortical_ctf_weights(
        res_sl, src, labels, [p0_verts], avg_mat=synth_deep_mixed.avg_mat, return_row_energy=True
    )
    assert (e_sl[0], ctf_sl[0, 0], ctf_sl[0, 1]) == pytest.approx((25.0, 0.36, 0.64), abs=1e-12)

    res_lc = np.zeros((n_tot, 3 * n_tot), dtype=np.float64)
    res_lc[v0, 3 * v0 + 2] = 3.0
    res_lc[v0, 3 * v1 + 2] = 4.0
    ctf_lc, e_lc = dv.cortical_ctf_weights(
        res_lc, src, labels, [p0_verts], avg_mat=synth_deep_mixed.avg_mat, return_row_energy=True
    )
    assert (e_lc[0], ctf_lc[0, 0], ctf_lc[0, 1]) == pytest.approx((25.0, 0.36, 0.64), abs=1e-12)


def test_v5_pools_null_threshold_over_five_blocks(synth_deep_mixed, tmp_path):
    """V5 pools tau_pow_ctx over n_null_blocks=5 blocks (250-trial pool)."""
    n_ctx = len(synth_deep_mixed.labels)
    res = dcl.run_v5_buried_cortex_controls(
        project=None, subject="H01", stream="dss", band="beta", out_dir=tmp_path,
        canary=True, n_null_blocks=5, seed=20261206, assets=synth_deep_mixed.assets,
        cortical_weights=(np.full(n_ctx, 1e-10), np.full(n_ctx, 1.5e-10)),
    )
    meta = json.loads(res.outputs[0].read_text(encoding="utf-8"))
    assert meta["n_null_blocks"] == 5 and meta["n_recons"] == 6
    assert set(meta) <= dcl.BLIND_V5_JSON_KEYS
    with h5py.File(res.outputs[1], "r") as handle:
        for m in ("sloreta", "lcmv"):
            tp = handle[m]["null_ctx_targ_power"][:]
            assert tp.shape == (5 * meta["n_trials"], n_ctx)
            np.testing.assert_allclose(handle[m]["tau_pow_ctx"][:], np.percentile(tp, 95.0, axis=0), atol=1e-12)


def test_v5_schedule_includes_10_20_40_insula_and_custom_moment_override(synth_deep_mixed, tmp_path):
    """Full V5 schedule runs 10/20/40 nAm insula + 20 nAm opercular/medial (40 inj); custom moment_nam overrides."""
    v5 = dcl.resolve_v5_parcels(synth_deep_mixed.labels)
    zeros_6 = np.zeros(6, dtype=np.int32)
    pos_6 = np.zeros((6, 3), dtype=np.float64)
    zeros_16 = np.zeros(16, dtype=np.int32)
    pos_16 = np.zeros((16, 3), dtype=np.float64)

    sched_full, ins_moms = dcl.build_v5_schedule(
        v5, zeros_6, pos_6, zeros_6, zeros_6, pos_6, zeros_16, pos_16, canary=False, moment_nam=20.0
    )
    assert ins_moms == (10.0, 20.0, 40.0)
    assert len(sched_full) == 40  # 18 insula + 6 opercular + 8 medial ROI + 8 medial neighbour
    assert sorted({row[6] for row in sched_full if row[0] == "insula"}) == [10.0, 20.0, 40.0]

    # Custom moment_nam writes a non-colliding filename and records moment_nam in blind JSON.
    n_ctx = len(synth_deep_mixed.labels)
    res_q = dcl.run_v5_buried_cortex_controls(
        project=None, subject="H01", stream="dss", band="beta", out_dir=tmp_path,
        moment_nam=10.0, canary=True, seed=20261206, assets=synth_deep_mixed.assets,
        cortical_weights=(np.full(n_ctx, 1e-10), np.full(n_ctx, 1.5e-10)),
    )
    assert "_q10nam" in res_q.outputs[0].name
    assert json.loads(res_q.outputs[0].read_text(encoding="utf-8"))["moment_nam"] == pytest.approx(10.0)


def test_resolve_deep_validation_seed_preserves_explicit_20261206():
    """Explicit --seed 20261206 is never overwritten for closed-loop or v5-controls."""
    assert dcl.resolve_deep_validation_seed("closed-loop", None) == dcl.DEFAULT_CLOSED_LOOP_SEED
    assert dcl.resolve_deep_validation_seed("v5-controls", None) == dcl.DEFAULT_CLOSED_LOOP_SEED
    assert dcl.resolve_deep_validation_seed("osc", None) == dv.DEFAULT_SEED
    assert dcl.resolve_deep_validation_seed("closed-loop", 20261206) == 20261206
    assert dcl.resolve_deep_validation_seed("v5-controls", 20261206) == 20261206


def test_check_blind_outputs_passes_valid_and_flags_missing_partial_nan_extra_key(tmp_path):
    """check_blind_outputs validates complete blind suites and flags missing, .partial, NaN, and non-blind JSON keys."""
    cl_dir, v5_dir = tmp_path / "closed_loop", tmp_path / "v5_controls"
    cl_dir.mkdir()
    v5_dir.mkdir()
    cl_stem = "sub-H01_proc-dss_band-beta_tier-tier1d_closedloop"
    v5_stem = "sub-H01_proc-dss_band-beta_v5controls"
    (cl_dir / f"{cl_stem}.json").write_text(json.dumps({"subject": "H01", "snr_rec": 1.5, "wall_s": 10.0}), encoding="utf-8")
    (v5_dir / f"{v5_stem}.json").write_text(json.dumps({"subject": "H01", "snr_rec": 1.5, "wall_s": 12.0}), encoding="utf-8")
    for p in (cl_dir / f"{cl_stem}.h5", v5_dir / f"{v5_stem}.h5"):
        with h5py.File(p, "w") as h:
            h.create_dataset("arr", data=np.array([0.1, 0.2]))

    assert dcl.check_blind_outputs(tmp_path, band="beta", tier="tier1d", subjects=("H01",), streams=("dss",))["ok"] is True

    # Missing tasks
    miss = dcl.check_blind_outputs(tmp_path, band="beta", tier="tier1d", subjects=dv.ALL_SUBJECTS, streams=("dss", "ica"))
    assert miss["ok"] is False and len(miss["closed_loop"]["missing"]) == 63

    # Partial file
    part = cl_dir / "stray.h5.partial"
    part.write_text("x", encoding="utf-8")
    assert dcl.check_blind_outputs(tmp_path, band="beta", tier="tier1d", subjects=("H01",), streams=("dss",))["n_partial_or_tmp"] == 1
    part.unlink()

    # Non-blind extra key
    (cl_dir / f"{cl_stem}.json").write_text(json.dumps({"subject": "H01", "surplus_db": 0.4}), encoding="utf-8")
    bad_key = dcl.check_blind_outputs(tmp_path, band="beta", tier="tier1d", subjects=("H01",), streams=("dss",))
    assert bad_key["ok"] is False and bad_key["closed_loop"]["bad_json_keys"][0]["extra_keys"] == ["surplus_db"]
    (cl_dir / f"{cl_stem}.json").write_text(json.dumps({"subject": "H01", "snr_rec": 1.5}), encoding="utf-8")

    # HDF5 NaN
    with h5py.File(cl_dir / f"{cl_stem}.h5", "w") as h:
        h.create_dataset("arr", data=np.array([0.1, np.nan]))
    nan_rep = dcl.check_blind_outputs(tmp_path, band="beta", tier="tier1d", subjects=("H01",), streams=("dss",))
    assert nan_rep["ok"] is False and nan_rep["closed_loop"]["n_nan"] == 1
