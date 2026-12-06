"""Unit tests for Checkpoint 4 deep-source validation (``meg_tokens.workflows.deep_validation``).

Uses a self-contained, module-scoped synthetic mixed source space (small
icosahedral cortical hemispheres + spherical volume grid covering all 17
``VOLUME_LABELS``, 24 magnetometers with anatomical fiducials, free-orientation
Cartesian forward, rank-deficient oblique cleaning map ``M``, and broadband
noise covariance) so the suite runs in a few seconds with no external files.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd
import pytest
from mne.io.constants import FIFF

from meg_tokens.cli.main import build_parser
from meg_tokens.meg.band_power import half_length
from meg_tokens.meg.sources import (
    DEPTH,
    LOOSE,
    VOLUME_LABELS,
    cleaned_forward,
    cleaned_noise,
    empirical_band_covariance,
)


def _oblique_cleaning_map(n_channels: int, n_removed: int, seed: int = 7) -> np.ndarray:
    """Rank-(n_channels - n_removed) oblique projection matrix mimicking DSS/ICA."""
    rng = np.random.default_rng(seed)
    patterns = rng.standard_normal((n_channels, n_removed))
    filters = np.linalg.pinv(patterns) + 0.3 * rng.standard_normal((n_removed, n_channels))
    filters = np.linalg.solve(filters @ patterns, filters)
    return np.eye(n_channels) - patterns @ filters


def _shaped_colored_noise(
    rng: np.random.Generator, n_channels: int, n_times: int, sfreq: float, exponent: float = -1.0,
) -> np.ndarray:
    """1/f-like colored sensor noise band-limited to 1-90 Hz."""
    freqs = np.fft.rfftfreq(n_times, 1.0 / sfreq)
    gain = np.zeros_like(freqs)
    mask = (freqs >= 1.0) & (freqs <= min(90.0, 0.45 * sfreq))
    gain[mask] = freqs[mask] ** (exponent / 2.0)
    noise = np.fft.irfft(
        np.fft.rfft(rng.standard_normal((n_channels, n_times)), axis=1) * gain,
        n=n_times,
        axis=1,
    )
    return noise / noise.std(axis=1, keepdims=True)


def _extract_field(obj, *names: str):
    """Read the first matching key (dict) or attribute (object/dataclass)."""
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    raise KeyError(f"None of {names!r} found on {type(obj).__name__}: {obj!r}")


def _to_records(table) -> list[dict]:
    """Normalize a list[dict] or pandas.DataFrame into a list of row dicts."""
    if isinstance(table, pd.DataFrame):
        return table.to_dict(orient="records")
    return list(table)


@pytest.fixture(scope="module")
def synth_mixed() -> SimpleNamespace:
    """Fast synthetic mixed source space, free-orientation forward, cleaning map, and labels."""
    n_mag = 24
    n_removed = 4
    rank = n_mag - n_removed
    sfreq = 200.0

    # 24 point magnetometers distributed on an upper hemisphere of radius 0.11 m.
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    idx = np.arange(n_mag)
    theta = np.arccos(1.0 - 0.85 * (idx + 0.5) / n_mag)
    phi = 2.0 * np.pi * idx / golden
    pos = np.column_stack([
        0.11 * np.sin(theta) * np.cos(phi),
        0.11 * np.sin(theta) * np.sin(phi),
        0.11 * np.cos(theta),
    ])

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

    # Anatomical fiducials in head frame (nasion, LPA, RPA) for Meyer co-registration tests.
    fid_lpa = np.array([-0.075, 0.0, 0.0])
    fid_nasion = np.array([0.0, 0.095, 0.0])
    fid_rpa = np.array([0.075, 0.0, 0.0])
    montage = mne.channels.make_dig_montage(
        nasion=fid_nasion, lpa=fid_lpa, rpa=fid_rpa, coord_frame="head",
    )
    info.set_montage(montage, verbose=False)

    # Small icosahedral left and right cortical hemispheres (42 vertices each -> 84 cortical sources).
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

    # Genuine volume source space (27 vertices inside a 4.5 cm sphere -> covers all 17 VOLUME_LABELS).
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
    sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=0.095, verbose=False)
    trans = mne.transforms.Transform("head", "mri", np.eye(4))
    fwd = mne.make_forward_solution(
        info, trans=trans, src=src, bem=sphere, meg=True, eeg=False, verbose=False,
    )

    M = _oblique_cleaning_map(n_mag, n_removed, seed=7)
    fwd_clean = cleaned_forward(info, fwd, M)

    rng = np.random.default_rng(19)
    noise_basis = rng.standard_normal((n_mag, n_mag))
    cov_mat = 1e-26 * (np.eye(n_mag) + 0.05 * (noise_basis @ noise_basis.T) / n_mag)
    cov_broad = mne.Covariance(cov_mat, list(info.ch_names), [], [], 1000)

    n_lh = int(fwd["src"][0]["nuse"])
    n_rh = int(fwd["src"][1]["nuse"])
    n_ctx = n_lh + n_rh
    n_vol = int(fwd["src"][2]["nuse"])
    assert n_vol >= len(VOLUME_LABELS)

    # Six disjoint cortical labels (3 lh, 3 rh) tiling all 84 cortical vertices.
    labels = [
        mne.Label(np.arange(0, 14), hemi="lh", name="L0-lh", subject="synth"),
        mne.Label(np.arange(14, 28), hemi="lh", name="L1-lh", subject="synth"),
        mne.Label(np.arange(28, 42), hemi="lh", name="L2-lh", subject="synth"),
        mne.Label(np.arange(0, 14), hemi="rh", name="R0-rh", subject="synth"),
        mne.Label(np.arange(14, 28), hemi="rh", name="R1-rh", subject="synth"),
        mne.Label(np.arange(28, 42), hemi="rh", name="R2-rh", subject="synth"),
    ]

    # Partition the 27 volume vertices across all 17 canonical VOLUME_LABELS (non-empty, disjoint).
    splits = np.array_split(np.arange(n_vol, dtype=int), len(VOLUME_LABELS))
    structures = {name: arr for name, arr in zip(VOLUME_LABELS, splits)}

    return SimpleNamespace(
        info=info,
        trans=trans,
        src=src,
        fwd=fwd,
        fwd_clean=fwd_clean,
        M=M,
        rank=rank,
        cov_broad=cov_broad,
        labels=labels,
        structures=structures,
        n_mag=n_mag,
        n_lh=n_lh,
        n_rh=n_rh,
        n_ctx=n_ctx,
        n_vol=n_vol,
        sfreq=sfreq,
        fiducials_head=np.vstack([fid_lpa, fid_nasion, fid_rpa]),
    )


def test_slice_cortical_forward_preserves_cleaned_gain(synth_mixed):
    """slice_cortical_forward keeps M G_ctx in sol['data'] and _orig_sol and survives fixed conversion."""
    from meg_tokens.workflows.deep_validation import slice_cortical_forward

    fwd_ctx = slice_cortical_forward(synth_mixed.fwd_clean, synth_mixed.info.ch_names)

    assert len(fwd_ctx["src"]) == 2
    assert fwd_ctx["nsource"] == synth_mixed.n_ctx
    assert list(fwd_ctx["sol"]["row_names"]) == list(synth_mixed.info.ch_names)
    assert not fwd_ctx["surf_ori"]
    assert fwd_ctx["source_ori"] == FIFF.FIFFV_MNE_FREE_ORI
    assert np.array_equal(fwd_ctx["sol"]["data"], fwd_ctx["_orig_sol"])

    expected_mg_ctx = synth_mixed.M @ synth_mixed.fwd["sol"]["data"][:, : 3 * synth_mixed.n_ctx]
    np.testing.assert_allclose(fwd_ctx["sol"]["data"], expected_mg_ctx, rtol=1e-13, atol=1e-15)

    # Fixed-orientation conversion (use_cps=False) must match direct projection of M G_ctx onto normals.
    fwd_ctx_fixed = mne.convert_forward_solution(
        fwd_ctx, surf_ori=True, force_fixed=True, use_cps=False, copy=True, verbose=False,
    )
    normals = np.vstack([
        fwd_ctx["src"][0]["nn"][fwd_ctx["src"][0]["vertno"]],
        fwd_ctx["src"][1]["nn"][fwd_ctx["src"][1]["vertno"]],
    ])
    direct_proj = np.einsum(
        "ijk,jk->ij",
        expected_mg_ctx.reshape(synth_mixed.n_mag, synth_mixed.n_ctx, 3),
        normals,
    )
    rel_err = np.abs(fwd_ctx_fixed["sol"]["data"] - direct_proj).max() / np.abs(direct_proj).max()
    assert rel_err <= 1e-6

    # Conversion with default use_cps=True must also preserve left multiplication by M.
    fwd_unclean_ctx = slice_cortical_forward(synth_mixed.fwd, synth_mixed.info.ch_names)
    fwd_unclean_fixed = mne.convert_forward_solution(
        fwd_unclean_ctx, surf_ori=True, force_fixed=True, use_cps=True, copy=True, verbose=False,
    )
    fwd_clean_fixed = mne.convert_forward_solution(
        fwd_ctx, surf_ori=True, force_fixed=True, use_cps=True, copy=True, verbose=False,
    )
    expected_cps = synth_mixed.M @ fwd_unclean_fixed["sol"]["data"]
    rel_err_cps = np.abs(fwd_clean_fixed["sol"]["data"] - expected_cps).max() / np.abs(expected_cps).max()
    assert rel_err_cps <= 1e-6


def test_get_stc_apply_forward_raw_matches_simulate_raw(synth_mixed):
    """S5 equivalence: SourceSimulator.get_stc() + apply_forward_raw matches simulate_raw to <= 1e-12."""
    from meg_tokens.workflows.deep_validation import slice_cortical_forward

    fwd_ctx_mag = slice_cortical_forward(synth_mixed.fwd_clean, synth_mixed.info.ch_names)
    sfreq = synth_mixed.sfreq
    n_samp = int(round(1.0 * sfreq))
    events = np.array([[0, 0, 1]], dtype=int)

    sim_a = mne.simulation.SourceSimulator(
        fwd_ctx_mag["src"], tstep=1.0 / sfreq, duration=n_samp / sfreq, first_samp=0,
    )
    sim_b = mne.simulation.SourceSimulator(
        fwd_ctx_mag["src"], tstep=1.0 / sfreq, duration=n_samp / sfreq, first_samp=0,
    )

    rng = np.random.default_rng(101)
    for label in synth_mixed.labels:
        wf = 1e-8 * rng.standard_normal(n_samp)
        sim_a.add_data(label, wf, events)
        sim_b.add_data(label, wf, events)

    # Route A (public S5 route, zero private _chk_duration attribute).
    stc = sim_a.get_stc()
    raw_a = mne.apply_forward_raw(fwd_ctx_mag, stc, synth_mixed.info, verbose=False)

    # Route B (reference simulate_raw).
    raw_b = mne.simulation.simulate_raw(synth_mixed.info, sim_b, forward=fwd_ctx_mag, verbose=False)

    y_a = raw_a.get_data()
    y_b = raw_b.get_data()
    assert y_a.shape == y_b.shape == (synth_mixed.n_mag, n_samp)
    max_rel_diff = float(np.abs(y_a - y_b).max() / np.abs(y_b).max())
    assert max_rel_diff <= 1e-12


def test_deep_injection_matches_direct_mg_product(synth_mixed):
    """simulate_deep_injection_raw matches direct M @ G_v @ (ori_unit * sig) to <= 1e-13."""
    from meg_tokens.workflows.deep_validation import simulate_deep_injection_raw

    vert_in_vol = 5
    ori_unit = np.array([1.0, -2.0, 0.5], dtype=np.float64)
    ori_unit /= np.linalg.norm(ori_unit)
    moment_nam = 20.0
    band = "beta"
    n_times = 600
    onsets = np.array([50, 300], dtype=int)
    base_len = 100
    targ_len = 100

    raw_deep, scalar_wave = simulate_deep_injection_raw(
        synth_mixed.info,
        synth_mixed.fwd_clean,
        vert_in_vol,
        ori_unit,
        moment_nam,
        band,
        n_times,
        onsets,
        base_len,
        targ_len,
        np.random.default_rng(7),
    )
    y = raw_deep.get_data()
    assert y.shape == (synth_mixed.n_mag, n_times)
    assert scalar_wave.shape == (n_times,)

    # Exact direct M @ G_v @ (ori_unit * sig) comparison to <= 1e-13 relative error.
    col0 = 3 * (synth_mixed.n_ctx + vert_in_vol)
    g_v = synth_mixed.fwd["sol"]["data"][:, col0 : col0 + 3]
    expected = synth_mixed.M @ g_v @ np.outer(ori_unit, scalar_wave)
    rel_err = float(np.abs(y - expected).max() / np.abs(expected).max())
    assert rel_err <= 1e-13

    # Baseline sub-windows must carry zero deep signal; target plateau peak must match 20 nAm.
    for onset in onsets:
        assert np.abs(y[:, onset : onset + base_len]).max() == 0.0
    peak_amp = float(np.abs(scalar_wave).max())
    assert 0.90 * 20e-9 <= peak_amp <= 20e-9 * (1.0 + 1e-12)

    # Also verify MixedVectorSourceEstimate + apply_forward_raw directly against M @ G_v @ (ori_unit * sig).
    t = np.arange(n_times) / synth_mixed.sfreq
    sig = 20e-9 * np.sin(2.0 * np.pi * 20.0 * t)
    vertno = int(synth_mixed.fwd_clean["src"][2]["vertno"][vert_in_vol])
    stc_deep = mne.MixedVectorSourceEstimate(
        np.outer(ori_unit, sig)[np.newaxis, :, :],
        [np.array([], dtype=int), np.array([], dtype=int), np.array([vertno], dtype=int)],
        tmin=0.0,
        tstep=1.0 / synth_mixed.sfreq,
        subject="synth",
    )
    raw_direct = mne.apply_forward_raw(synth_mixed.fwd_clean, stc_deep, synth_mixed.info, verbose=False)
    expected_direct = synth_mixed.M @ g_v @ np.outer(ori_unit, sig)
    rel_err_direct = float(
        np.abs(raw_direct.get_data() - expected_direct).max() / np.abs(expected_direct).max()
    )
    assert rel_err_direct <= 1e-13


def test_snr_scaling_reproduces_target_snr(synth_mixed):
    """simulate_cortical_null_raw scales cortical field to hit snr_rec exactly (<= 1e-10)."""
    from meg_tokens.workflows.deep_validation import (
        simulate_cortical_null_raw,
        slice_cortical_forward,
    )

    band = "beta"
    snr_rec = 10.0
    n_times = 1200  # 6.0 s at 200 Hz; half_length(200, "beta") == 165 -> 870 valid interior samples.
    half = half_length(synth_mixed.sfreq, band)
    assert n_times - 2 * half > 600

    base_len = 100
    targ_len = 100
    onsets = np.array([200, 450, 700], dtype=int)
    w_base = 1e-9 * np.linspace(1.0, 2.0, len(synth_mixed.labels))
    w_targ = 1e-9 * np.linspace(1.2, 2.5, len(synth_mixed.labels))

    rng_noise = np.random.default_rng(31)
    er_seg = synth_mixed.M @ (1e-13 * _shaped_colored_noise(rng_noise, synth_mixed.n_mag, n_times, synth_mixed.sfreq))

    fwd_ctx_mag = slice_cortical_forward(synth_mixed.fwd_clean, synth_mixed.info.ch_names)
    res = simulate_cortical_null_raw(
        synth_mixed.info,
        fwd_ctx_mag,
        synth_mixed.labels,
        w_base,
        w_targ,
        er_seg,
        snr_rec,
        band,
        onsets,
        base_len,
        targ_len,
        np.random.default_rng(42),
    )
    raw_null = res[0] if isinstance(res, tuple) else res
    y_ctx_scaled = raw_null.get_data() - er_seg

    raw_ctx = mne.io.RawArray(y_ctx_scaled, synth_mixed.info.copy(), verbose=False)
    raw_er = mne.io.RawArray(er_seg, synth_mixed.info.copy(), verbose=False)
    cov_ctx, _ = empirical_band_covariance(raw_ctx, band)
    cov_er, _ = empirical_band_covariance(raw_er, band)

    achieved_snr = float(np.trace(cov_ctx.data) / np.trace(cov_er.data))
    assert abs(achieved_snr - snr_rec) / snr_rec <= 1e-10


def test_leakage_gain_and_fallback_and_nan(synth_mixed):
    """S7 + D8: leakage gain, 0.05 dB unsigned fallback, NaN denom, and sLORETA/LCMV CTF weights."""
    from meg_tokens.workflows.deep_validation import (
        compute_leakage_gain,
        cortical_ctf_weights,
    )

    # 1. Exact hand-verified compute_leakage_gain cases:
    #    - struct 0: normal (|d_signed| = 1.0 >= 0.05) -> g = |-0.08| / |1.0| = 0.08
    #    - struct 1: sign-cancellation fallback (|d_signed| = 0.0 < 0.05, d_abs = 1.0 >= 0.05) -> g = 0.06
    #    - struct 2: near-zero total cortical shift (|d_signed| = 0.0, d_abs = 0.01 < 0.05) -> g = NaN
    ctx_null_db = np.array([1.0, 1.0, 1.0, -1.0, 0.01, -0.01], dtype=np.float64)
    deep_null_db = np.array([-0.08, 0.06, 0.02], dtype=np.float64)
    ctf_weights = np.array(
        [
            [0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.5],
        ],
        dtype=np.float64,
    )

    out = compute_leakage_gain(deep_null_db, ctx_null_db, ctf_weights, floor_db=0.05)
    gain = np.asarray(_extract_field(out, "leakage_gain", "gain"), dtype=np.float64)
    used_fallback = np.asarray(_extract_field(out, "used_abs_fallback"), dtype=bool)
    is_nan_denom = np.asarray(_extract_field(out, "is_nan_denom"), dtype=bool)

    assert np.isclose(gain[0], 0.08, atol=1e-12)
    assert not used_fallback[0] and not is_nan_denom[0]

    assert np.isclose(gain[1], 0.06, atol=1e-12)
    assert used_fallback[1] and not is_nan_denom[1]

    assert np.isnan(gain[2])
    assert not used_fallback[2] and is_nan_denom[2]

    # 2. cortical_ctf_weights on synthetic sLORETA (3*(n_ctx+n_vol)) and LCMV (n_ctx+n_vol) matrices.
    n_ctx = synth_mixed.n_ctx
    n_vol = synth_mixed.n_vol
    n_tot = n_ctx + n_vol
    n_labels = len(synth_mixed.labels)
    n_structs = len(synth_mixed.structures)

    # First source index in each cortical label (0..n_lh-1 for lh, n_lh..n_ctx-1 for rh).
    label_v0 = []
    for label in synth_mixed.labels:
        hemi_idx = 0 if label.hemi == "lh" else 1
        offset = 0 if hemi_idx == 0 else synth_mixed.n_lh
        v_in_hemi = int(np.flatnonzero(np.isin(synth_mixed.fwd["src"][hemi_idx]["vertno"], label.vertices))[0])
        label_v0.append(offset + v_in_hemi)

    # Synthetic sLORETA resolution matrix: shape (3 * n_tot, 3 * n_tot), cortical normal cols at 2::3.
    res_sloreta = np.zeros((3 * n_tot, 3 * n_tot), dtype=np.float64)
    expected_sloreta = np.zeros((n_structs, n_labels), dtype=np.float64)
    for s_idx, where in enumerate(synth_mixed.structures.values()):
        u = int(where[0])
        c_a = s_idx % n_labels
        c_b = (s_idx + 1) % n_labels
        # Place values 3.0 on x-row for label c_a (energy 9) and 4.0 on y-row for label c_b (energy 16).
        res_sloreta[3 * (n_ctx + u) + 0, 3 * label_v0[c_a] + 2] = 3.0
        res_sloreta[3 * (n_ctx + u) + 1, 3 * label_v0[c_b] + 2] = 4.0
        expected_sloreta[s_idx, c_a] = 9.0 / 25.0
        expected_sloreta[s_idx, c_b] = 16.0 / 25.0

    w_sloreta = cortical_ctf_weights(
        res_sloreta, synth_mixed.fwd["src"], synth_mixed.labels, synth_mixed.structures,
    )
    assert w_sloreta.shape == (n_structs, n_labels)
    assert np.all(w_sloreta >= 0.0)
    np.testing.assert_allclose(w_sloreta.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(w_sloreta, expected_sloreta, atol=1e-12)

    # Synthetic LCMV resolution matrix: shape (n_tot, 3 * n_tot), cortical normal cols at 2::3.
    res_lcmv = np.zeros((n_tot, 3 * n_tot), dtype=np.float64)
    expected_lcmv = np.zeros((n_structs, n_labels), dtype=np.float64)
    for s_idx, where in enumerate(synth_mixed.structures.values()):
        u = int(where[0])
        c_a = s_idx % n_labels
        c_b = (s_idx + 2) % n_labels
        # Place values 1.0 (energy 1) and 2.0 (energy 4) -> exact weights 0.2 and 0.8.
        res_lcmv[n_ctx + u, 3 * label_v0[c_a] + 2] = 1.0
        res_lcmv[n_ctx + u, 3 * label_v0[c_b] + 2] = 2.0
        expected_lcmv[s_idx, c_a] = 1.0 / 5.0
        expected_lcmv[s_idx, c_b] = 4.0 / 5.0

    w_lcmv = cortical_ctf_weights(
        res_lcmv, synth_mixed.fwd["src"], synth_mixed.labels, synth_mixed.structures,
    )
    assert w_lcmv.shape == (n_structs, n_labels)
    assert np.all(w_lcmv >= 0.0)
    np.testing.assert_allclose(w_lcmv.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(w_lcmv, expected_lcmv, atol=1e-12)


def test_perturb_fiducials_trans_meyer_method(synth_mixed):
    """Meyer et al. (2017) random 3-fiducial displacement produces valid rigid transforms (~4.8 mm disp)."""
    from meg_tokens.workflows.deep_validation import perturb_fiducials_trans

    rng = np.random.default_rng(2026)
    p_head = synth_mixed.fiducials_head
    p_mri = mne.transforms.apply_trans(synth_mixed.trans, p_head)

    rigid_disps_mm: list[float] = []
    reported_disps_mm: list[float] = []
    for _ in range(200):
        res = perturb_fiducials_trans(synth_mixed.info, synth_mixed.trans, sd_mm=3.0, rng=rng)
        if isinstance(res, tuple):
            trans_pert, meta = res[0], res[1]
        else:
            trans_pert, meta = res, None

        assert isinstance(trans_pert, mne.transforms.Transform)
        mat = np.asarray(trans_pert["trans"], dtype=np.float64)
        assert mat.shape == (4, 4)
        rot = mat[:3, :3]
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(rot), 1.0, atol=1e-12)
        np.testing.assert_allclose(mat[3], [0.0, 0.0, 0.0, 1.0], atol=1e-12)

        mapped = mne.transforms.apply_trans(trans_pert, p_head)
        rigid_disps_mm.extend((np.linalg.norm(mapped - p_mri, axis=1) * 1000.0).tolist())

        if isinstance(meta, dict):
            for key in ("mean_disp_mm", "fiducial_mean_disp_mm"):
                if key in meta:
                    reported_disps_mm.append(float(meta[key]))
                    break

    mean_rigid = float(np.mean(rigid_disps_mm))
    assert 3.5 <= mean_rigid <= 6.0
    if reported_disps_mm:
        mean_reported = float(np.mean(reported_disps_mm))
        assert 3.5 <= mean_reported <= 6.0


def test_gamma_map_cov_scaling_and_mne_defaults(synth_mixed):
    """S1: GAMMA_MAP_DEFAULTS match MNE 1.13.2 exact signature defaults and cov/n_seg scaling works."""
    from meg_tokens.workflows import deep_validation as dv

    sig = inspect.signature(mne.inverse_sparse.gamma_map)
    assert dv.GAMMA_MAP_DEFAULTS == {
        "maxit": 10000,
        "tol": 1e-6,
        "update_mode": 1,
    }
    for key, val in dv.GAMMA_MAP_DEFAULTS.items():
        assert sig.parameters[key].default == val
    # MNE 1.13.2 gamma_map has no default for alpha.
    assert sig.parameters["alpha"].default is inspect.Parameter.empty

    # Verify cleaned_noise / n_seg + cleaned_forward + rank={'mag': rank} runs cleanly at MNE defaults.
    n_seg = 50
    n_times = 40
    t = np.arange(n_times) / synth_mixed.sfreq
    pulse = 60e-9 * np.exp(-0.5 * ((t - 0.1) / 0.02) ** 2)
    col0 = 3 * (synth_mixed.n_ctx + 2)
    g_v_clean = synth_mixed.fwd_clean["sol"]["data"][:, col0 : col0 + 3]
    ori = np.array([1.0, 0.0, 0.0])

    rng = np.random.default_rng(55)
    ev_data = g_v_clean @ np.outer(ori, pulse) + synth_mixed.M @ (
        (1e-14 / np.sqrt(n_seg)) * rng.standard_normal((synth_mixed.n_mag, n_times))
    )
    evoked = mne.EvokedArray(ev_data, synth_mixed.info.copy(), tmin=0.0, nave=n_seg, verbose=False)

    cov_unscaled = cleaned_noise(synth_mixed.info, synth_mixed.cov_broad, synth_mixed.M)
    cov_scaled = cov_unscaled.copy()
    cov_scaled["data"] = cov_scaled["data"] / float(n_seg)

    stc_scaled = mne.inverse_sparse.gamma_map(
        evoked,
        synth_mixed.fwd_clean,
        cov_scaled,
        alpha=0.5,
        loose=LOOSE,
        depth=DEPTH,
        rank={"mag": synth_mixed.rank},
        pca=True,
        xyz_same_gamma=True,
        pick_ori=None,
        **dv.GAMMA_MAP_DEFAULTS,
        verbose=False,
    )
    assert isinstance(stc_scaled, mne.MixedSourceEstimate)
    assert stc_scaled.data.size > 0
    assert np.all(np.isfinite(stc_scaled.data))

    # Verify MNE's gamma_map ignores evoked.nave (so explicit cov_clean / n_seg is mandatory).
    evoked_nave1 = mne.EvokedArray(ev_data, synth_mixed.info.copy(), tmin=0.0, nave=1, verbose=False)
    stc_nave1 = mne.inverse_sparse.gamma_map(
        evoked_nave1,
        synth_mixed.fwd_clean,
        cov_scaled,
        alpha=0.5,
        loose=LOOSE,
        depth=DEPTH,
        rank={"mag": synth_mixed.rank},
        pca=True,
        xyz_same_gamma=True,
        pick_ori=None,
        **dv.GAMMA_MAP_DEFAULTS,
        verbose=False,
    )
    np.testing.assert_array_equal(stc_scaled.data, stc_nave1.data)

    # Unscaled noise_cov (50x larger variance) either prunes all dipoles or yields distinct energy.
    try:
        stc_unscaled = mne.inverse_sparse.gamma_map(
            evoked,
            synth_mixed.fwd_clean,
            cov_unscaled,
            alpha=0.5,
            loose=LOOSE,
            depth=DEPTH,
            rank={"mag": synth_mixed.rank},
            pca=True,
            xyz_same_gamma=True,
            pick_ori=None,
            **dv.GAMMA_MAP_DEFAULTS,
            verbose=False,
        )
    except Exception as exc:
        assert "No active dipoles found" in str(exc)
    else:
        e_scaled = float(np.sum(stc_scaled.data ** 2))
        e_unscaled = float(np.sum(stc_unscaled.data ** 2))
        assert not np.isclose(e_scaled, e_unscaled, rtol=1e-2)

    # Guard against forbidden identifiers in deep_validation.py.
    source_text = Path(inspect.getfile(dv)).read_text(encoding="utf-8")
    assert "pass_gmap_rule" not in source_text
    assert "_chk_duration" not in source_text


def test_frozen_decision_rule_and_d8_and_centroid_distances():
    """Frozen §3 decision rule (C1-C5, D8 n_valid_gain >= 16, incoming-only C4) + table8 centroids."""
    from meg_tokens.workflows.deep_validation import (
        compute_centroid_distances,
        evaluate_decision_rule,
    )

    def _make_cell(
        structure: str,
        *,
        method: str = "sloreta",
        band: str = "beta",
        dss_overrides: dict | None = None,
        ica_overrides: dict | None = None,
    ) -> tuple[list[dict], list[dict], list[dict]]:
        defaults = {
            "leakage_gain_med": 0.04,
            "n_valid_gain": 32,
            "cohort_auc_db": 0.90,
            "single_win_auc_pow_med": 0.78,
            "single_win_auc_pow_q25": 0.72,
            "dle_excess_mm_med": 8.0,
            "peak_in_target_n": 24,
            "max_incoming_fpr": 0.08,
            "max_other_deep_fpr": 0.08,
            "coreg_auc": 0.82,
            "coreg_peak_in_n": 18,
            "include_coreg": True,
        }
        t1_rows, t2_rows, t5_rows = [], [], []
        for stream, ov in (("dss", dss_overrides or {}), ("ica", ica_overrides or {})):
            cfg = {**defaults, **ov}
            t1_rows.append({
                "structure": structure,
                "method": method,
                "stream": stream,
                "band": band,
                "n_subjects": 32,
                "n_null_blocks": 5,
                "n_null_trials_per_sub": 250,
                "snr_rec_med": 10.0,
                "null_db_med": 0.02,
                "null_db_iqr": 0.01,
                "ctx_driver_db_med": 0.50,
                "leakage_gain_med": cfg["leakage_gain_med"],
                "leakage_gain_iqr": 0.02,
                "n_valid_gain": cfg["n_valid_gain"],
                "n_fallback_abs_denom": 0,
                "n_nan_denom": 32 - cfg["n_valid_gain"],
                "pass_criterion2": bool(
                    cfg["leakage_gain_med"] <= 0.10 and cfg["n_valid_gain"] >= 16
                ),
            })
            t2_rows.append({
                "structure": structure,
                "locus": "centroid",
                "method": method,
                "stream": stream,
                "band": band,
                "moment_nam": 20.0,
                "inj_sensor_power_ratio_med": 0.15,
                "inj_sensor_power_ratio_iqr": 0.04,
                "inj_sensor_snr_db_med": -8.2,
                "cohort_auc_db": cfg["cohort_auc_db"],
                "single_win_auc_pow_med": cfg["single_win_auc_pow_med"],
                "single_win_auc_pow_q25": cfg["single_win_auc_pow_q25"],
                "single_win_auc_db_med": cfg["single_win_auc_pow_med"],
                "dle_excess_mm_med": cfg["dle_excess_mm_med"],
                "dle_raw_mm_med": cfg["dle_excess_mm_med"] + 2.0,
                "peak_in_target_frac": cfg["peak_in_target_n"] / 32.0,
                "peak_in_target_n": cfg["peak_in_target_n"],
                "peak_in_cortex_frac": 0.05,
                "max_incoming_fpr": cfg["max_incoming_fpr"],
                "worst_incoming_source": "Brain-Stem",
                "max_other_deep_fpr": cfg["max_other_deep_fpr"],
                "worst_other_deep": "Brain-Stem",
                "max_cortex_fpr": 0.06,
                "worst_cortex_roi": "L_V1_ROI-lh",
            })
            if cfg["include_coreg"]:
                t5_rows.append({
                    "control_type": "coreg_fiducial",
                    "injected_locus": structure,
                    "method": method,
                    "stream": stream,
                    "band": band,
                    "moment_nam": 20.0,
                    "fiducial_sd_mm": 3.0,
                    "mean_disp_mm": 4.8,
                    "target_structure": structure,
                    "cohort_auc_or_attr_frac": cfg["coreg_auc"],
                    "fpr_at_p95": 0.05,
                    "dle_mm_med": 10.0,
                    "peak_in_target_frac": cfg["coreg_peak_in_n"] / 32.0,
                    "peak_in_target_n": cfg["coreg_peak_in_n"],
                })
        return t1_rows, t2_rows, t5_rows

    cases = [
        # All criteria pass in both streams.
        ("PASS_ALL", {}, {}),
        # C1 failures (cohort AUC < 0.80, sw median < 0.70, sw Q25 < 0.65).
        ("FAIL_C1_COHORT", {"cohort_auc_db": 0.79}, {"cohort_auc_db": 0.79}),
        ("FAIL_C1_SW_MED", {"single_win_auc_pow_med": 0.69}, {"single_win_auc_pow_med": 0.69}),
        ("FAIL_C1_SW_Q25", {"single_win_auc_pow_q25": 0.64}, {"single_win_auc_pow_q25": 0.64}),
        # C2 failure via leakage gain > 0.10.
        ("FAIL_C2_GAIN", {"leakage_gain_med": 0.11}, {"leakage_gain_med": 0.11}),
        # D8 failure: gain <= 0.10 but n_valid_gain = 15 < 16.
        ("FAIL_C2_D8_N15", {"leakage_gain_med": 0.04, "n_valid_gain": 15}, {"leakage_gain_med": 0.04, "n_valid_gain": 15}),
        # D8 boundary pass: gain <= 0.10 and n_valid_gain = 16.
        ("PASS_C2_D8_N16", {"leakage_gain_med": 0.04, "n_valid_gain": 16}, {"leakage_gain_med": 0.04, "n_valid_gain": 16}),
        # C3 failures (DLE > 15 mm, peak_in_target_n < 16).
        ("FAIL_C3_DLE", {"dle_excess_mm_med": 15.5}, {"dle_excess_mm_med": 15.5}),
        ("FAIL_C3_PEAK", {"peak_in_target_n": 15}, {"peak_in_target_n": 15}),
        # C4 incoming failure vs high outgoing spillover passing.
        ("FAIL_C4_INCOMING", {"max_incoming_fpr": 0.16}, {"max_incoming_fpr": 0.16}),
        ("PASS_C4_HIGH_OUTGOING", {"max_incoming_fpr": 0.08, "max_other_deep_fpr": 0.80}, {"max_incoming_fpr": 0.08, "max_other_deep_fpr": 0.80}),
        # C5 failures: passes in dss only (fails in ica -> no coreg in ica), coreg AUC < 0.75, coreg peak < 13.
        ("FAIL_C5_STREAM_ONLY_DSS", {}, {"cohort_auc_db": 0.72, "include_coreg": False}),
        ("FAIL_C5_COREG_AUC", {"coreg_auc": 0.74}, {"coreg_auc": 0.80}),
        ("FAIL_C5_COREG_PEAK", {"coreg_peak_in_n": 18}, {"coreg_peak_in_n": 12}),
    ]

    t1_all, t2_all, t5_all = [], [], []
    for name, dss_ov, ica_ov in cases:
        r1, r2, r5 = _make_cell(name, dss_overrides=dss_ov, ica_overrides=ica_ov)
        t1_all.extend(r1)
        t2_all.extend(r2)
        t5_all.extend(r5)

    verdicts = {row["structure"]: row for row in _to_records(evaluate_decision_rule(t1_all, t2_all, t5_all))}

    assert verdicts["PASS_ALL"]["verdict"] == "INTERPRETABLE"
    assert verdicts["PASS_ALL"]["failing_criteria"] in ("", "none")

    for name in ("FAIL_C1_COHORT", "FAIL_C1_SW_MED", "FAIL_C1_SW_Q25"):
        assert verdicts[name]["verdict"] == "LEAKAGE_CONTROL_ONLY"
        assert "C1" in verdicts[name]["failing_criteria"]

    assert verdicts["FAIL_C2_GAIN"]["verdict"] == "LEAKAGE_CONTROL_ONLY"
    assert "C2" in verdicts["FAIL_C2_GAIN"]["failing_criteria"]

    # D8 rule: n_valid_gain = 15 fails C2 even when leakage_gain_med = 0.04; n_valid_gain = 16 passes.
    assert verdicts["FAIL_C2_D8_N15"]["verdict"] == "LEAKAGE_CONTROL_ONLY"
    assert "C2" in verdicts["FAIL_C2_D8_N15"]["failing_criteria"]
    assert verdicts["PASS_C2_D8_N16"]["verdict"] == "INTERPRETABLE"
    assert verdicts["PASS_C2_D8_N16"]["failing_criteria"] in ("", "none")

    for name in ("FAIL_C3_DLE", "FAIL_C3_PEAK"):
        assert verdicts[name]["verdict"] == "LEAKAGE_CONTROL_ONLY"
        assert "C3" in verdicts[name]["failing_criteria"]

    assert verdicts["FAIL_C4_INCOMING"]["verdict"] == "LEAKAGE_CONTROL_ONLY"
    assert "C4" in verdicts["FAIL_C4_INCOMING"]["failing_criteria"]
    assert verdicts["PASS_C4_HIGH_OUTGOING"]["verdict"] == "INTERPRETABLE"
    assert verdicts["PASS_C4_HIGH_OUTGOING"]["failing_criteria"] in ("", "none")

    for name in ("FAIL_C5_STREAM_ONLY_DSS", "FAIL_C5_COREG_AUC", "FAIL_C5_COREG_PEAK"):
        assert verdicts[name]["verdict"] == "LEAKAGE_CONTROL_ONLY"
        assert "C5" in verdicts[name]["failing_criteria"]

    # table8: compute_centroid_distances across 32 subjects x 17 structures in meters.
    n_sub = 32
    n_struct = len(VOLUME_LABELS)
    subject_centroids: dict[str, np.ndarray] = {}
    for s in range(n_sub):
        scale = 1.0 + 0.01 * s
        coords = np.zeros((n_struct, 3), dtype=np.float64)
        for i in range(n_struct):
            coords[i, 0] = i * 0.010 * scale  # meters -> (j - i) * 10 * scale mm
        subject_centroids[f"H{s + 1:02d}"] = coords

    dist_rows = _to_records(compute_centroid_distances(subject_centroids))

    assert len(dist_rows) == n_struct * (n_struct - 1) // 2 == 136
    by_pair = {(r["structure_a"], r["structure_b"]): r for r in dist_rows}
    scales = 1.0 + 0.01 * np.arange(n_sub, dtype=np.float64)
    for i in range(n_struct):
        for j in range(i + 1, n_struct):
            row = by_pair[(VOLUME_LABELS[i], VOLUME_LABELS[j])]
            d_mm = (j - i) * 10.0 * scales
            assert row["n_subjects"] == n_sub
            assert np.isclose(row["centroid_dist_mm_med"], np.median(d_mm), atol=1e-10)
            assert np.isclose(row["centroid_dist_mm_min"], np.min(d_mm), atol=1e-10)
            assert np.isclose(row["centroid_dist_mm_max"], np.max(d_mm), atol=1e-10)
            expected_iqr = float(np.percentile(d_mm, 75) - np.percentile(d_mm, 25))
            assert np.isclose(row["centroid_dist_mm_iqr"], expected_iqr, atol=1e-10)


def test_cli_deep_validation_parser():
    """S6: meg-tokens --config dummy.toml meg deep-validation <mode> parses all 5 modes."""
    parser = build_parser()

    args_osc = parser.parse_args([
        "--config", "dummy.toml", "meg", "deep-validation", "osc",
        "--subject", "H01", "--stream", "dss", "--band", "beta",
        "--out-dir", "/tmp/cp4", "--n-null-blocks", "5", "--seed", "123",
    ])
    assert args_osc.domain == "meg"
    assert args_osc.meg_command == "deep-validation"
    assert args_osc.mode == "osc"
    assert args_osc.subject == "H01"
    assert args_osc.stream == "dss"
    assert args_osc.band == "beta"
    assert args_osc.out_dir == "/tmp/cp4"
    assert args_osc.n_null_blocks == 5
    assert args_osc.seed == 123

    args_gmap = parser.parse_args([
        "--config", "dummy.toml", "meg", "deep-validation", "gmap",
        "--subject", "H02", "--stream", "ica", "--out-dir", "/tmp/cp4",
    ])
    assert args_gmap.mode == "gmap"
    assert args_gmap.subject == "H02"
    assert args_gmap.stream == "ica"

    args_ctrl = parser.parse_args([
        "--config", "dummy.toml", "meg", "deep-validation", "ctrl",
        "--subject", "H04", "--stream", "dss", "--band", "alpha", "--out-dir", "/tmp/cp4",
    ])
    assert args_ctrl.mode == "ctrl"
    assert args_ctrl.subject == "H04"
    assert args_ctrl.band == "alpha"

    args_coreg = parser.parse_args([
        "--config", "dummy.toml", "meg", "deep-validation", "coreg",
        "--subject", "H01", "--stream", "dss", "--band", "beta",
        "--out-dir", "/tmp/cp4",
        "--structures", "Right-Cerebellum-Cortex", "Left-Cerebellum-Cortex",
    ])
    assert args_coreg.mode == "coreg"
    assert args_coreg.structures == ["Right-Cerebellum-Cortex", "Left-Cerebellum-Cortex"]

    args_agg = parser.parse_args([
        "--config", "dummy.toml", "meg", "deep-validation", "aggregate",
        "--in-dir", "/tmp/cp4", "--out-dir", "/tmp/cp4/report",
        "--project-copy-dir", "/tmp/proj",
    ])
    assert args_agg.mode == "aggregate"
    assert args_agg.in_dir == "/tmp/cp4"
    assert args_agg.out_dir == "/tmp/cp4/report"
    assert args_agg.project_copy_dir == "/tmp/proj"

    with pytest.raises(SystemExit):
        parser.parse_args([
            "--config", "dummy.toml", "meg", "deep-validation", "unknown-mode",
            "--out-dir", "/tmp/cp4",
        ])


def test_no_forbidden_methods_or_private_mne_attrs():
    """Active code in deep_validation.py must exclude _chk_duration, lcmv-normal, dSPM, pass_gmap_rule."""
    from meg_tokens.workflows import deep_validation as dv

    # S6: no standalone main() entry point in the workflow module.
    assert not hasattr(dv, "main")

    source_path = Path(inspect.getfile(dv))
    tree = ast.parse(source_path.read_text(encoding="utf-8"))

    # Collect docstring Expr nodes so explanatory docstrings do not trigger false positives.
    docstring_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                docstring_nodes.add(id(node.body[0].value))

    forbidden = ("_chk_duration", "lcmv-normal", "dSPM", "pass_gmap_rule")
    hits: list[str] = []
    for node in ast.walk(tree):
        candidates: list[str] = []
        if isinstance(node, ast.Name):
            candidates.append(node.id)
        elif isinstance(node, ast.Attribute):
            candidates.append(node.attr)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            candidates.append(node.name)
        elif isinstance(node, ast.arg):
            candidates.append(node.arg)
        elif isinstance(node, ast.keyword) and node.arg is not None:
            candidates.append(node.arg)
        elif isinstance(node, ast.alias):
            candidates.append(node.name)
            if node.asname:
                candidates.append(node.asname)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstring_nodes:
            candidates.append(node.value)

        for text in candidates:
            for token in forbidden:
                if token in text:
                    hits.append(f"{token} in {text!r} (line {getattr(node, 'lineno', '?')})")

    assert not hits, f"Forbidden tokens found in active code of {source_path.name}: {hits}"
