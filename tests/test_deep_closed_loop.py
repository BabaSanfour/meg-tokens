"""Exact-number unit tests for closed-loop V1-V4 validation and V5 controls."""

from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import mne
import numpy as np
import pytest
from mne.io.constants import FIFF

from meg_tokens.cli.main import build_parser
from meg_tokens.meg.band_power import averaging_matrix
from meg_tokens.meg.sources import (
    DEPTH,
    LOOSE,
    VOLUME_LABELS,
    cleaned_forward,
    cleaned_noise,
    inverse_matrix,
)
from meg_tokens.workflows import deep_closed_loop as dcl
from meg_tokens.workflows.deep_validation import (
    ALL_SUBJECTS,
    select_deep_dipole,
    slice_cortical_forward,
)


def _oblique_cleaning_map(n_channels: int, n_removed: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    patterns = rng.standard_normal((n_channels, n_removed))
    filters = np.linalg.pinv(patterns) + 0.3 * rng.standard_normal((n_removed, n_channels))
    filters = np.linalg.solve(filters @ patterns, filters)
    return np.eye(n_channels) - patterns @ filters


def _v5_label_set(n_lh: int, n_rh: int) -> list[mne.Label]:
    """Build all 42 HCP-MMP1 V5 labels (6 insula, 20 opercular, 16 medial) on synthetic hemispheres."""
    codes = (
        dcl.V5_INSULA_CODES
        + dcl.V5_OPERCULAR_LID_CODES
        + dcl.V5_MEDIAL_ROI_CODES
        + dcl.V5_MEDIAL_NEIGHBOUR_CODES
    )
    assert len(codes) == 21
    lh_splits = np.array_split(np.arange(n_lh, dtype=int), len(codes))
    rh_splits = np.array_split(np.arange(n_rh, dtype=int), len(codes))
    labels: list[mne.Label] = []
    for code, verts in zip(codes, lh_splits):
        labels.append(mne.Label(verts, hemi="lh", name=dcl.hcp_label_name("lh", code), subject="synth"))
    for code, verts in zip(codes, rh_splits):
        labels.append(mne.Label(verts, hemi="rh", name=dcl.hcp_label_name("rh", code), subject="synth"))
    return labels


@pytest.fixture(scope="module")
def synth_v5() -> SimpleNamespace:
    """Self-contained synthetic mixed source space with all 42 V5 HCP-MMP1 labels and 17 volume labels."""
    n_mag = 24
    n_removed = 4
    rank = n_mag - n_removed
    sfreq = 200.0

    golden = (1.0 + np.sqrt(5.0)) / 2.0
    idx = np.arange(n_mag)
    theta = np.arccos(1.0 - 0.85 * (idx + 0.5) / n_mag)
    phi = 2.0 * np.pi * idx / golden
    pos = np.column_stack(
        [
            0.11 * np.sin(theta) * np.cos(phi),
            0.11 * np.sin(theta) * np.sin(phi),
            0.11 * np.cos(theta),
        ]
    )

    info = mne.create_info([f"MAG{i:02d}" for i in range(n_mag)], sfreq=sfreq, ch_types="mag")
    with info._unlock():
        info["dev_head_t"] = mne.transforms.Transform("meg", "head", np.eye(4))
        for i, ch in enumerate(info["chs"]):
            ch["coil_type"] = FIFF.FIFFV_COIL_POINT_MAGNETOMETER
            ch["coord_frame"] = FIFF.FIFFV_COORD_DEVICE
            ez = pos[i] / np.linalg.norm(pos[i])
            ref = np.array([1.0, 0.0, 0.0]) if abs(ez[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            ex = np.cross(ref, ez)
            ex /= np.linalg.norm(ex)
            ey = np.cross(ez, ex)
            loc = np.zeros(12)
            loc[:3] = pos[i]
            loc[3:6] = ex
            loc[6:9] = ey
            loc[9:12] = ez
            ch["loc"] = loc

    ico = mne.surface._get_ico_surface(1)

    def _make_hemi(offset_x: float, hemi_id: int) -> dict:
        rr = ico["rr"].astype(np.float64) * 0.035
        rr[:, 0] += offset_x
        rr[:, 2] += 0.02
        n_vert = len(rr)
        return {
            "id": hemi_id,
            "type": "surf",
            "np": n_vert,
            "ntri": len(ico["tris"]),
            "coord_frame": FIFF.FIFFV_COORD_MRI,
            "rr": rr,
            "nn": ico["nn"].astype(np.float64).copy(),
            "tris": ico["tris"].astype(np.int32).copy(),
            "nuse": n_vert,
            "inuse": np.ones(n_vert, dtype=np.int32),
            "vertno": np.arange(n_vert, dtype=np.int32),
            "nuse_tri": len(ico["tris"]),
            "use_tris": ico["tris"].astype(np.int32).copy(),
            "nearest": None,
            "nearest_dist": None,
            "pinfo": None,
            "patch_inds": None,
            "dist": None,
            "dist_limit": None,
            "subject_his_id": "synth",
        }

    lh = _make_hemi(-0.04, FIFF.FIFFV_MNE_SURF_LEFT_HEMI)
    rh = _make_hemi(+0.04, FIFF.FIFFV_MNE_SURF_RIGHT_HEMI)
    vol_src = mne.setup_volume_source_space(
        subject=None,
        pos=20.0,
        sphere=(0.0, 0.0, 0.0, 0.045),
        add_interpolator=False,
        verbose=False,
    )
    vol_src[0]["type"] = "vol"
    vol_src[0]["subject_his_id"] = "synth"
    vol_src[0]["coord_frame"] = FIFF.FIFFV_COORD_MRI

    src = mne.SourceSpaces([lh, rh, vol_src[0]])
    sphere = mne.make_sphere_model(r0=(0.0, 0.0, -0.005), head_radius=0.095, verbose=False)
    trans = mne.transforms.Transform("head", "mri", np.eye(4))
    fwd = mne.make_forward_solution(
        info, trans=trans, src=src, bem=sphere, meg=True, eeg=False, verbose=False
    )

    M = _oblique_cleaning_map(n_mag, n_removed, seed=7)
    fwd_clean = cleaned_forward(info, fwd, M)
    fwd_ctx_mag = slice_cortical_forward(fwd_clean)

    rng = np.random.default_rng(19)
    noise_basis = rng.standard_normal((n_mag, n_mag))
    cov_mat = 1e-26 * (np.eye(n_mag) + 0.05 * (noise_basis @ noise_basis.T) / n_mag)
    cov_broad = mne.Covariance(cov_mat, list(info.ch_names), [], [], 1000)
    cov_clean = cleaned_noise(info, cov_broad, M)
    inv = mne.minimum_norm.make_inverse_operator(
        info, fwd_clean, cov_clean, loose=LOOSE, depth=DEPTH, rank={"mag": rank}, verbose=False
    )
    inv_names, k_inv, n_cortex, n_vol = inverse_matrix(info, inv)

    n_lh = int(fwd["src"][0]["nuse"])
    n_rh = int(fwd["src"][1]["nuse"])
    labels = _v5_label_set(n_lh, n_rh)
    splits = np.array_split(np.arange(n_vol, dtype=int), len(VOLUME_LABELS))
    structures = {name: arr for name, arr in zip(VOLUME_LABELS, splits)}
    avg_mat, _ = averaging_matrix(fwd["src"], labels, structures)

    # 30 seconds of clean synthetic empty-room data (in cleaned sensor subspace).
    n_er = int(round(30.0 * sfreq))
    er_clean = M @ (1e-13 * rng.standard_normal((n_mag, n_er)))

    return SimpleNamespace(
        info=info,
        fwd=fwd,
        fwd_clean=fwd_clean,
        fwd_ctx_mag=fwd_ctx_mag,
        inv=inv,
        inv_names=inv_names,
        k_inv=k_inv,
        n_cortex=n_cortex,
        n_vol=n_vol,
        M=M,
        rank=rank,
        cov_broad=cov_broad,
        labels=labels,
        structures=structures,
        avg_mat=avg_mat,
        er_clean=er_clean,
        sfreq=sfreq,
    )


# ---------------------------------------------------------------------------
# Closed-loop V1-V4 exact-number contracts
# ---------------------------------------------------------------------------


def test_estimate_cortical_weights_exact_sqrt_mean_and_clipping():
    """estimate_cortical_weights computes sqrt(max(mean_finite, 0)) per parcel."""
    base = np.array(
        [
            [4.0, -1.0, 9.0, np.nan],
            [16.0, -3.0, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    targ = np.array(
        [
            [1.0, 0.0, 25.0, 4.0],
            [9.0, 0.0, 75.0, 12.0],
        ],
        dtype=np.float64,
    )
    w_base, w_targ = dcl.estimate_cortical_weights(base, targ)
    np.testing.assert_allclose(w_base, [np.sqrt(10.0), 0.0, 3.0, 0.0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(w_targ, [np.sqrt(5.0), 0.0, np.sqrt(50.0), np.sqrt(8.0)], rtol=1e-12, atol=1e-12)


def test_extract_deep_unit_metrics_linear_sum_merged_striatum_pallidum():
    """Merged Left/Right-Striatum-Pallidum sums linear powers before 10*log10 and excludes Accumbens."""
    n_ctx = 3
    n_trials = 2
    base = np.ones((n_trials, n_ctx + len(VOLUME_LABELS)), dtype=np.float64)
    targ = np.ones((n_trials, n_ctx + len(VOLUME_LABELS)), dtype=np.float64)

    # Set Left Pallidum (1), Caudate (2), Putamen (3) with distinct powers; Accumbens (6) must be ignored.
    # Trial 0: base sum = 1 + 2 + 7 = 10, targ sum = 10 + 20 + 70 = 100 -> exact +10.0 dB.
    # Note: individual dBs are all 10 dB here; use heterogeneous ratios on trial 1 to prove
    # linear sum != average of dB:
    # base = [1, 1, 8] (sum 10), targ = [1, 1, 98] (sum 100) -> linear-sum dB = +10.0 dB
    # whereas mean(dB) = (0 + 0 + 10*log10(98/8))/3 = 3.627 dB.
    idx_lp = n_ctx + VOLUME_LABELS.index("Left-Pallidum")
    idx_lc = n_ctx + VOLUME_LABELS.index("Left-Caudate")
    idx_lpu = n_ctx + VOLUME_LABELS.index("Left-Putamen")
    idx_lacc = n_ctx + VOLUME_LABELS.index("Left-Accumbens-area")

    base[0, [idx_lp, idx_lc, idx_lpu]] = [1.0, 2.0, 7.0]
    targ[0, [idx_lp, idx_lc, idx_lpu]] = [10.0, 20.0, 70.0]
    base[1, [idx_lp, idx_lc, idx_lpu]] = [1.0, 1.0, 8.0]
    targ[1, [idx_lp, idx_lc, idx_lpu]] = [1.0, 1.0, 98.0]
    targ[:, idx_lacc] = 1e6  # huge Accumbens must NOT enter Left-Striatum-Pallidum

    unit_base, unit_targ, unit_db = dcl.extract_deep_unit_metrics(base, targ, n_ctx)
    assert len(dcl.DEEP_UNITS) == 19
    assert unit_base.shape == (2, 19)
    l_merged = dcl.DEEP_UNITS.index("Left-Striatum-Pallidum")
    r_merged = dcl.DEEP_UNITS.index("Right-Striatum-Pallidum")
    assert l_merged == 17 and r_merged == 18

    np.testing.assert_allclose(unit_base[:, l_merged], [10.0, 10.0], rtol=1e-12)
    np.testing.assert_allclose(unit_targ[:, l_merged], [100.0, 100.0], rtol=1e-12)
    np.testing.assert_allclose(unit_db[:, l_merged], [10.0, 10.0], rtol=1e-12)
    # Right-Striatum-Pallidum untouched -> base=3, targ=3 -> 0.0 dB.
    np.testing.assert_allclose(unit_base[:, r_merged], [3.0, 3.0], rtol=1e-12)
    np.testing.assert_allclose(unit_db[:, r_merged], [0.0, 0.0], atol=1e-12)


def test_deep_unit_structures_and_merged_centroid_selection(synth_v5):
    """deep_unit_structures forms the exact union of Pallidum+Caudate+Putamen for centroid selection."""
    unit_structs = dcl.deep_unit_structures(synth_v5.structures)
    expected_l = np.unique(
        np.concatenate(
            [
                synth_v5.structures["Left-Pallidum"],
                synth_v5.structures["Left-Caudate"],
                synth_v5.structures["Left-Putamen"],
            ]
        )
    )
    np.testing.assert_array_equal(unit_structs["Left-Striatum-Pallidum"], expected_l)
    vert_in_vol, pos_m = select_deep_dipole(
        synth_v5.fwd, unit_structs, "Left-Striatum-Pallidum", locus="centroid"
    )
    assert vert_in_vol in expected_l
    assert pos_m.shape == (3,) and np.all(np.isfinite(pos_m))


def test_er_segment_and_closed_loop_shifts_nonwrap_and_cyclic():
    """Shift helpers produce 30 distinct non-wrapping starts when slack suffices and decorrelated cyclic shifts otherwise."""
    # Exact slice + wrap + constant-power crossfade behavior.
    er = np.arange(20, dtype=np.float64)[None, :]
    np.testing.assert_array_equal(dcl.er_segment_at_shift(er, 5, 3)[0], [3, 4, 5, 6, 7])
    np.testing.assert_array_equal(dcl.er_segment_at_shift(er, 5, 18)[0], [18, 19, 0, 1, 2])
    cf_seg = dcl.er_segment_at_shift(er, 5, 18, crossfade_samples=2)[0]
    assert cf_seg.shape == (5,)
    assert np.isfinite(cf_seg).all()

    # Non-wrapping regime (300 s ER vs 64 s sim at 600 Hz): 0 wraps and 30 strictly distinct offsets.
    n_er_long, n_sim = 180_000, 38_400
    all_long: list[int] = []
    for b in range(5):
        obs_s, leak_s = dcl.closed_loop_null_shifts(n_er_long, b, 5, 5, n_sim=n_sim)
        assert obs_s + n_sim <= n_er_long
        assert all(s + n_sim <= n_er_long for s in leak_s)
        assert min(abs(s - obs_s) for s in leak_s) >= 20_000
        all_long.extend([obs_s, *leak_s])
    assert len(set(all_long)) == 30

    # Short cyclic regime (68 s ER vs 64 s sim at 600 Hz): 30 strictly distinct offsets with >= 6800-sample spacing.
    n_er_short = 40_800
    all_short: list[int] = []
    for b in range(5):
        obs_s, leak_s = dcl.closed_loop_null_shifts(n_er_short, b, 5, 5, n_sim=n_sim)
        for s in leak_s:
            circ = min((s - obs_s) % n_er_short, (obs_s - s) % n_er_short)
            assert circ >= 6_800
        all_short.extend([obs_s, *leak_s])
    assert len(set(all_short)) == 30

    # Injection shifts stay non-wrapping in long ER and separated from shift 0.
    inj_shifts = dcl.closed_loop_injection_leak_shifts(
        n_er_long, 5, np.random.default_rng(11), n_sim=n_sim
    )
    assert len(inj_shifts) == 5
    assert all(0 < s and s + n_sim <= n_er_long for s in inj_shifts)


def test_run_closed_loop_recording_structural_isolation_and_exact_surplus(synth_v5):
    """run_closed_loop_recording takes no ground-truth weights and computes exact surplus_db & leak_db_sd."""
    sig_params = set(inspect.signature(dcl.run_closed_loop_recording).parameters)
    assert "w_base_true" not in sig_params
    assert "w_targ_true" not in sig_params

    n_ctx = len(synth_v5.labels)
    n_trials = 4
    n_reg = n_ctx + len(VOLUME_LABELS)

    # Deterministic mock reconstructions: obs has 2.0 dB in unit 0; R=3 leak realisations have 0.5, 1.0, 1.5 dB.
    obs_base = np.ones((n_trials, n_reg), dtype=np.float64)
    obs_base[:, :n_ctx] = 4.0  # -> w_base_hat must equal 2.0 everywhere
    obs_targ = np.ones((n_trials, n_reg), dtype=np.float64)
    obs_targ[:, :n_ctx] = 9.0  # -> w_targ_hat must equal 3.0 everywhere
    obs_targ[:, n_ctx + 0] = 10.0 ** (2.0 / 10.0)  # +2.0 dB in unit 0

    leak_dbs_unit0 = [0.5, 1.0, 1.5]
    call_idx = {"n": 0}
    captured_weights: list[tuple[np.ndarray, np.ndarray]] = []

    def _fake_reconstruct(*args, **kwargs):
        k = call_idx["n"]
        call_idx["n"] += 1
        if k == 0:
            bp, tp = obs_base, obs_targ
        else:
            bp = np.ones((n_trials, n_reg), dtype=np.float64)
            tp = np.ones((n_trials, n_reg), dtype=np.float64)
            tp[:, n_ctx + 0] = 10.0 ** (leak_dbs_unit0[k - 1] / 10.0)
        db = 10.0 * np.log10(tp / bp)
        return {
            "sloreta": {"base_power": bp, "targ_power": tp, "db": db},
            "lcmv": {"base_power": bp, "targ_power": tp, "db": db, "imag_ratio": 1e-12},
        }

    def _fake_sim(sim_info, fwd_ctx_mag, labels, wb, wt, er_seg, *args, **kwargs):
        captured_weights.append((wb.copy(), wt.copy()))
        raw = mne.io.RawArray(np.zeros_like(er_seg), sim_info.copy(), verbose=False)
        return raw, 1.25

    n_sim = 400
    raw_obs = mne.io.RawArray(
        np.zeros((len(synth_v5.info.ch_names), n_sim)), synth_v5.info.copy(), verbose=False
    )
    with (
        patch.object(dcl, "reconstruct_oscillatory", side_effect=_fake_reconstruct),
        patch.object(dcl, "simulate_cortical_null_raw", side_effect=_fake_sim),
    ):
        res = dcl.run_closed_loop_recording(
            raw_obs,
            band="beta",
            sim_info=synth_v5.info,
            fwd=synth_v5.fwd,
            fwd_ctx_mag=synth_v5.fwd_ctx_mag,
            labels=synth_v5.labels,
            inv_names=synth_v5.inv_names,
            k_inv=synth_v5.k_inv,
            n_vol=synth_v5.n_vol,
            band_noise_cov=synth_v5.cov_broad,
            operator=synth_v5.M,
            rank=synth_v5.rank,
            avg_mat=synth_v5.avg_mat,
            er_clean=synth_v5.er_clean,
            snr_rec=2.0,
            onsets=np.array([0, 100, 200, 300]),
            base_len=40,
            targ_len=40,
            leak_er_shifts=[100, 200, 300],
            leak_rngs=[np.random.default_rng(i) for i in range(3)],
        )

    assert len(captured_weights) == 3
    for wb, wt in captured_weights:
        np.testing.assert_allclose(wb, 2.0, rtol=1e-12)
        np.testing.assert_allclose(wt, 3.0, rtol=1e-12)

    for m in ("sloreta", "lcmv"):
        # obs_db_mean = 2.0, mean(leak) = 1.0 -> surplus = 1.0; sd([0.5, 1.0, 1.5], ddof=1) = 0.5.
        assert res["methods"][m]["surplus_db"][0] == pytest.approx(1.0, abs=1e-12)
        assert res["methods"][m]["leak_db_sd"][0] == pytest.approx(0.5, abs=1e-12)


# ---------------------------------------------------------------------------
# V5 buried & medial cortex controls exact-number contracts
# ---------------------------------------------------------------------------


def test_resolve_v5_parcels_exact_counts_and_missing_error(synth_v5):
    """resolve_v5_parcels resolves all 42 Glasser V5 labels and raises KeyError if any is missing."""
    assert dcl.hcp_label_name("lh", "AVI") == "L_AVI_ROI-lh"
    assert dcl.hcp_label_name("rh", "p24pr") == "R_p24pr_ROI-rh"
    v5 = dcl.resolve_v5_parcels(synth_v5.labels)
    assert len(v5["insula_idx"]) == 6
    assert len(v5["opercular_lid_idx"]) == 20
    assert len(v5["medial_roi_idx"]) == 8
    assert len(v5["medial_neighbour_idx"]) == 8
    assert len(v5["medial_all_idx"]) == 16
    with pytest.raises(KeyError):
        dcl.resolve_v5_parcels(synth_v5.labels[:-1])


def test_select_centroid_and_nearest_opercular_exact_distance():
    """select_cortex_parcel_centroid and select_nearest_opercular_vertex return exact Euclidean distances."""
    all_rr = np.array(
        [
            [0.000, 0.000, 0.000],  # v0: insula centroid
            [0.010, 0.000, 0.000],  # v1: insula edge
            [-0.010, 0.000, 0.000],  # v2: insula edge
            [0.000, 0.005, 0.000],  # v3: non-opercular closer vertex (must be ignored)
            [0.000, 0.012, 0.000],  # v4: opercular parcel 1 -> exact 12.0 mm
            [0.000, 0.025, 0.000],  # v5: opercular parcel 2 -> 25.0 mm
        ],
        dtype=np.float64,
    )
    v_c, pos_c = dcl.select_cortex_parcel_centroid(all_rr, np.array([0, 1, 2]))
    assert v_c == 0
    np.testing.assert_allclose(pos_c, [0.0, 0.0, 0.0], atol=1e-12)

    parcel_verts = [
        np.array([0, 1, 2]),
        np.array([3]),
        np.array([4]),
        np.array([5]),
    ]
    v_op, p_op, pos_op, dist_mm = dcl.select_nearest_opercular_vertex(
        all_rr, pos_c, opercular_parcel_indices=[2, 3], parcel_verts_map=parcel_verts
    )
    assert v_op == 4
    assert p_op == 2
    np.testing.assert_allclose(pos_op, [0.0, 0.012, 0.0], atol=1e-12)
    assert dist_mm == pytest.approx(12.0, abs=1e-12)


def test_cortical_parcel_ctf_matrix_exact_vector_and_scalar(synth_v5):
    """cortical_parcel_ctf_matrix yields exact 0.36 / 0.64 fractions for both sLORETA and LCMV shapes."""
    src = synth_v5.fwd["src"]
    labels = synth_v5.labels
    n_total = synth_v5.n_cortex + synth_v5.n_vol
    p0_verts = dcl._label_global_vertices(src, labels[0])
    p1_verts = dcl._label_global_vertices(src, labels[1])
    v0 = int(p0_verts[0])
    v1 = int(p1_verts[0])

    # Vector-row sLORETA (3*n_total, 3*n_total): energy on normal col of v0 is 3^2=9, v1 is 4^2=16 -> 9/25=0.36, 16/25=0.64.
    res_sl = np.zeros((3 * n_total, 3 * n_total), dtype=np.float64)
    res_sl[3 * v0 + 2, 3 * v0 + 2] = 3.0
    res_sl[3 * v0 + 2, 3 * v1 + 2] = 4.0
    ctf_sl, energy_sl = dcl.cortical_parcel_ctf_matrix(res_sl, src, labels, [0])
    assert energy_sl[0] == pytest.approx(25.0, abs=1e-12)
    assert ctf_sl[0, 0] == pytest.approx(0.36, abs=1e-12)
    assert ctf_sl[0, 1] == pytest.approx(0.64, abs=1e-12)
    assert ctf_sl[0].sum() == pytest.approx(1.0, abs=1e-12)

    # Scalar-row LCMV (n_total, 3*n_total): identical 0.36 / 0.64 without subset re-normalisation.
    res_lc = np.zeros((n_total, 3 * n_total), dtype=np.float64)
    res_lc[v0, 3 * v0 + 2] = 3.0
    res_lc[v0, 3 * v1 + 2] = 4.0
    ctf_lc, energy_lc = dcl.cortical_parcel_ctf_matrix(res_lc, src, labels, [0])
    assert energy_lc[0] == pytest.approx(25.0, abs=1e-12)
    assert ctf_lc[0, 0] == pytest.approx(0.36, abs=1e-12)
    assert ctf_lc[0, 1] == pytest.approx(0.64, abs=1e-12)


def test_score_cortical_injection_exact_fpr_dle_and_peak_flags():
    """score_cortical_injection enforces strict > for fpr_at_p95, exact DLE, and deep peak_parcel_idx == -1."""
    n_trials = 20
    n_ctx_labels = 4
    n_cortex = 4
    all_rr = np.array(
        [
            [0.000, 0.000, 0.000],  # ctx 0
            [0.003, 0.004, 0.000],  # ctx 1 (5.0 mm from ctx 0)
            [0.020, 0.000, 0.000],  # ctx 2
            [0.030, 0.000, 0.000],  # ctx 3
            [0.000, 0.000, 0.010],  # deep vertex 4 (10.0 mm from ctx 0)
        ],
        dtype=np.float64,
    )
    vert_to_parcel = np.array([0, 1, 2, 3], dtype=np.int32)
    tau = np.array([10.0, 10.0, 10.0, 10.0])

    # Parcel 0 has 7 values strictly > 10.0 and 1 value == 10.0 -> exact FPR = 7/20 = 0.35.
    inj_pow = np.ones((n_trials, n_ctx_labels), dtype=np.float64)
    inj_pow[:7, 0] = 11.0
    inj_pow[7, 0] = 10.0
    null_pow = np.ones((n_trials, n_ctx_labels), dtype=np.float64)

    y_null = np.ones((2, 10), dtype=np.float64)
    y_null[:, ::2] = -1.0  # var = 1.0
    y_inj = 2.0 * y_null  # var = 4.0 -> ratio = 4.0, snr_db = 10*log10(4)

    # Case A: peak in cortical vertex 1 (parcel 1, target parcel 0, injected parcel 1).
    scored = dcl.score_cortical_injection(
        null_rec={"targ_power": null_pow, "db": np.zeros_like(null_pow), "full_targ_power": np.zeros(5)},
        inj_rec={"targ_power": inj_pow, "db": np.ones_like(inj_pow), "full_targ_power": np.array([1.0, 9.0, 0.0, 0.0, 0.0])},
        y_inj_band=y_inj,
        y_null_band=y_null,
        inj_parcel_idx=1,
        target_parcel_idx=0,
        inj_pos_head_m=all_rr[0],
        all_rr=all_rr,
        n_cortex=n_cortex,
        n_ctx_labels=n_ctx_labels,
        vert_to_parcel=vert_to_parcel,
        targ_flat=np.arange(10),
        tau_pow_ctx=tau,
    )
    assert scored["fpr_at_p95"][0] == pytest.approx(0.35, abs=1e-12)
    assert scored["inj_sensor_power_ratio"] == pytest.approx(4.0, abs=1e-12)
    assert scored["inj_sensor_snr_db"] == pytest.approx(10.0 * np.log10(4.0), abs=1e-12)
    assert scored["dle_excess_mm"] == pytest.approx(5.0, abs=1e-12)
    assert scored["peak_in_cortex"] is True
    assert scored["peak_parcel_idx"] == 1
    assert scored["peak_in_target_parcel"] is False
    assert scored["peak_in_injected_parcel"] is True

    # Case B: peak in deep vertex 4 -> peak_in_cortex False, peak_parcel_idx == -1, dle == 10.0 mm.
    scored_deep = dcl.score_cortical_injection(
        null_rec={"targ_power": null_pow, "db": np.zeros_like(null_pow), "full_targ_power": np.zeros(5)},
        inj_rec={"targ_power": inj_pow, "db": np.ones_like(inj_pow), "full_targ_power": np.array([1.0, 2.0, 0.0, 0.0, 99.0])},
        y_inj_band=np.zeros_like(y_inj),  # zero-signal must stay finite (no NaN)
        y_null_band=y_null,
        inj_parcel_idx=0,
        target_parcel_idx=0,
        inj_pos_head_m=all_rr[0],
        all_rr=all_rr,
        n_cortex=n_cortex,
        n_ctx_labels=n_ctx_labels,
        vert_to_parcel=vert_to_parcel,
        targ_flat=np.arange(10),
        tau_pow_ctx=tau,
    )
    assert scored_deep["peak_in_cortex"] is False
    assert scored_deep["peak_parcel_idx"] == -1
    assert scored_deep["dle_excess_mm"] == pytest.approx(10.0, abs=1e-12)
    assert np.isfinite(scored_deep["inj_sensor_snr_db"])


# ---------------------------------------------------------------------------
# End-to-end blind execution + check_blind_outputs + CLI & Slurm launchers
# ---------------------------------------------------------------------------


def _make_fake_assets(synth_v5: SimpleNamespace) -> dict:
    return {
        "layout": None,
        "fwd": synth_v5.fwd,
        "fwd_clean": synth_v5.fwd_clean,
        "fwd_ctx_mag": synth_v5.fwd_ctx_mag,
        "inv": synth_v5.inv,
        "inv_names": synth_v5.inv_names,
        "k_inv": synth_v5.k_inv,
        "n_cortex": synth_v5.n_cortex,
        "n_vol": synth_v5.n_vol,
        "sim_info": synth_v5.info,
        "labels": synth_v5.labels,
        "structures": synth_v5.structures,
        "avg_mat": synth_v5.avg_mat,
        "er_clean": synth_v5.er_clean,
        "band_noise_cov": synth_v5.cov_broad,
        "operator": synth_v5.M,
        "rank": synth_v5.rank,
        "snr_rec": 1.8,
        "raw_real": None,
        "er_clean_raw": None,
    }


def test_end_to_end_canary_closed_loop_and_v5_strictly_blind(synth_v5, tmp_path, capsys):
    """End-to-end canary closed-loop + V5 runs write finite HDF5 and strictly blind JSON sidecars."""
    n_ctx = len(synth_v5.labels)
    w_base = np.full(n_ctx, 1e-10, dtype=np.float64)
    w_targ = np.full(n_ctx, 1.5e-10, dtype=np.float64)

    with (
        patch.object(dcl, "_load_assets_with_optional_cp4_snr", side_effect=lambda *a, **k: (_make_fake_assets(synth_v5), "osc_json")),
        patch.object(dcl, "cortical_task_weights", return_value=(w_base, w_targ)),
    ):
        res_cl = dcl.run_closed_loop_subject_band(
            project=SimpleNamespace(),
            subject="H01",
            stream="dss",
            band="beta",
            out_dir=tmp_path,
            tier="canary",
            r_leak=2,
            seed=20261207,
        )
        res_v5 = dcl.run_v5_buried_cortex_controls(
            project=SimpleNamespace(),
            subject="H01",
            stream="dss",
            band="beta",
            out_dir=tmp_path,
            canary=True,
            seed=20261207,
        )

    captured = capsys.readouterr()
    for forbidden in ("surplus_db", "fpr_at_p95", "dle_excess_mm", "single_win_auc"):
        assert forbidden not in captured.out
        assert forbidden not in captured.err

    cl_json = json.loads(res_cl.outputs[0].read_text(encoding="utf-8"))
    v5_json = json.loads(res_v5.outputs[0].read_text(encoding="utf-8"))
    assert set(cl_json) <= dcl.BLIND_CLOSED_LOOP_JSON_KEYS
    assert set(v5_json) <= dcl.BLIND_V5_JSON_KEYS
    assert cl_json["n_recons"] == 6  # (1 null + 1 inj) * (1 + 2)
    assert v5_json["n_recons"] == 2  # 1 null + 1 canary insula injection
    assert cl_json["n_nan"] == 0 and cl_json["n_inf"] == 0
    assert v5_json["n_nan"] == 0 and v5_json["n_inf"] == 0

    report = dcl.check_blind_outputs(
        tmp_path,
        band="beta",
        tier="canary",
        subjects=("H01",),
        streams=("dss",),
        canary=True,
    )
    assert report["ok"] is True
    assert report["closed_loop"]["n_found"] == 1
    assert report["v5_controls"]["n_found"] == 1
    assert report["n_partial_or_tmp"] == 0


def test_check_blind_outputs_flags_missing_partial_and_nan(tmp_path):
    """check_blind_outputs catches missing tasks, .partial/.tmp artifacts, and NaN in HDF5."""
    cl_dir = tmp_path / "closed_loop"
    v5_dir = tmp_path / "v5_controls"
    cl_dir.mkdir(parents=True)
    v5_dir.mkdir(parents=True)

    # Create valid minimal blind files for H01/dss only.
    for sub in ("H01",):
        for stream in ("dss",):
            cl_stem = f"sub-{sub}_proc-{stream}_band-beta_tier-tier1d_closedloop"
            (cl_dir / f"{cl_stem}.json").write_text(
                json.dumps({"subject": sub, "stream": stream, "band": "beta", "tier": "tier1d", "snr_rec": 1.5, "wall_s": 10.0}),
                encoding="utf-8",
            )
            with h5py.File(cl_dir / f"{cl_stem}.h5", "w") as h:
                h.create_dataset("surplus_db", data=np.array([0.1, 0.2], dtype=np.float64))

            v5_stem = f"sub-{sub}_proc-{stream}_band-beta_v5controls"
            (v5_dir / f"{v5_stem}.json").write_text(
                json.dumps({"subject": sub, "stream": stream, "band": "beta", "mode": "v5_buried_cortex", "snr_rec": 1.5, "wall_s": 12.0}),
                encoding="utf-8",
            )
            with h5py.File(v5_dir / f"{v5_stem}.h5", "w") as h:
                h.create_dataset("fpr_at_p95", data=np.array([0.05, 0.04], dtype=np.float64))

    # 1. Passing 1-task subset.
    ok_rep = dcl.check_blind_outputs(tmp_path, band="beta", tier="tier1d", subjects=("H01",), streams=("dss",))
    assert ok_rep["ok"] is True

    # 2. Missing tasks across full 64-task cohort.
    miss_rep = dcl.check_blind_outputs(tmp_path, band="beta", tier="tier1d", subjects=ALL_SUBJECTS, streams=("dss", "ica"))
    assert miss_rep["ok"] is False
    assert miss_rep["closed_loop"]["n_found"] == 1
    assert len(miss_rep["closed_loop"]["missing"]) == 63

    # 3. Partial file triggers failure.
    partial = cl_dir / "stray.h5.partial"
    partial.write_text("x", encoding="utf-8")
    part_rep = dcl.check_blind_outputs(tmp_path, band="beta", tier="tier1d", subjects=("H01",), streams=("dss",))
    assert part_rep["ok"] is False
    assert part_rep["n_partial_or_tmp"] == 1
    partial.unlink()

    # 4. NaN inside HDF5 triggers failure.
    with h5py.File(cl_dir / "sub-H01_proc-dss_band-beta_tier-tier1d_closedloop.h5", "w") as h:
        h.create_dataset("surplus_db", data=np.array([0.1, np.nan], dtype=np.float64))
    nan_rep = dcl.check_blind_outputs(tmp_path, band="beta", tier="tier1d", subjects=("H01",), streams=("dss",))
    assert nan_rep["ok"] is False
    assert nan_rep["closed_loop"]["n_nan"] == 1


def test_cli_parser_and_slurm_launchers_contracts():
    """CLI parses closed-loop/v5-controls/check-blind and Slurm scripts enforce account, commit guard, and scratch isolation."""
    parser = build_parser()
    a1 = parser.parse_args(
        [
            "--config", "tokens.toml", "meg", "deep-validation", "closed-loop",
            "--subject", "H01", "--stream", "dss", "--band", "beta",
            "--tier", "tier1d", "--r-leak", "5", "--cp4-dir", "/cp4", "--out-dir", "/out",
        ]
    )
    assert a1.mode == "closed-loop" and a1.tier == "tier1d" and a1.r_leak == 5 and a1.cp4_dir == "/cp4"

    a2 = parser.parse_args(
        [
            "--config", "tokens.toml", "meg", "deep-validation", "v5-controls",
            "--subject", "H01", "--stream", "ica", "--band", "beta", "--canary", "--out-dir", "/out",
        ]
    )
    assert a2.mode == "v5-controls" and a2.canary is True

    a3 = parser.parse_args(
        [
            "--config", "tokens.toml", "meg", "deep-validation", "check-blind",
            "--band", "beta", "--tier", "tier1d", "--out-dir", "/out",
        ]
    )
    assert a3.mode == "check-blind" and a3.band == "beta"

    repo_root = Path(__file__).resolve().parents[1]
    script_dir = repo_root / "scripts" / "deep_validation"
    for name in ("00_canary.sh", "01_closed_loop.sh", "02_v5_controls.sh"):
        script = script_dir / name
        assert script.is_file()
        text = script.read_text(encoding="utf-8")
        assert "#SBATCH --account=rrg-kjerbi_cpu" in text
        assert 'OUT_DIR="${OUT_DIR:-/scratch/hamza97/meg-deep-validation}"' in text
        assert "EXPECTED_COMMIT" in text
        assert "meg-checkpoint4" in text  # read-only --cp4-dir only
        assert "OUT_DIR=\"${OUT_DIR:-/scratch/hamza97/meg-checkpoint4" not in text
        # Verify bash syntax passes cleanly.
        chk = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, chk.stderr
        # Verify missing EXPECTED_COMMIT fails fast with non-zero exit.
        res = subprocess.run(
            ["bash", str(script)],
            env={"PATH": "/usr/bin:/bin", "REPO": str(repo_root)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0
        assert "EXPECTED_COMMIT" in res.stderr
