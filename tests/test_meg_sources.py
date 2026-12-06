import mne
import numpy as np
import pytest

from meg_tokens.meg.preprocessing import HEAD_COILS
from meg_tokens.meg.sources import (
    band_noise_covariances,
    beamformer,
    beamformer_matrix,
    cleaned_forward,
    cleaned_noise,
    cleaning_operator,
    deep_structures,
    empirical_band_covariance,
    inverse,
    leakage_from_resolution,
    rebuild_metadata,
    require_rebuilt_operator,
    resolution_matrix,
    valid_sample_mask,
)


def _oblique_cleaning_map(n_channels: int, n_removed: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    patterns = rng.standard_normal((n_channels, n_removed))
    filters = np.linalg.pinv(patterns) + 0.4 * rng.standard_normal((n_removed, n_channels))
    filters = np.linalg.solve(filters @ patterns, filters)
    return np.eye(n_channels) - patterns @ filters


def test_the_cleaning_operator_is_recovered_from_the_stream_output():
    rng = np.random.default_rng(0)
    n_channels, n_removed, n_times = 30, 4, 12_000
    trunk = 1e-12 * rng.standard_normal((n_channels, n_times))
    cleaning = _oblique_cleaning_map(n_channels, n_removed, seed=0)
    coils = 1e-3 * np.cumsum(rng.standard_normal((9, n_times)), axis=1)
    trunk_with_movement = trunk + (1e-9 * rng.standard_normal((n_channels, 9))) @ coils
    cleaned = cleaning @ trunk_with_movement
    cleaned -= np.linalg.lstsq(coils.T, cleaned.T, rcond=None)[0].T @ coils
    names = [f"M{i:02d}" for i in range(n_channels)]
    info = mne.create_info(names + [f"{name}-2104" for name in HEAD_COILS], 600.0, ["mag"] * n_channels + ["misc"] * 9)

    def as_raw(mags):
        return mne.io.RawArray(np.vstack([mags, coils]).astype(np.float32).astype(float), info, verbose=False)

    operator, record = cleaning_operator(as_raw(cleaned), as_raw(trunk_with_movement - cleaned), rank=n_channels - n_removed)
    assert np.abs(operator - cleaning).max() < 1e-3 * np.abs(cleaning).max()
    assert record["operator_residual"] < 1e-6 and record["operator_rank_gap"] > 1e3


def test_a_flat_magnetometer_gets_a_zero_column_and_leaves_the_others_in_place():
    rng = np.random.default_rng(1)
    n_channels, n_times, flat = 12, 6000, 4
    trunk = 1e-12 * rng.standard_normal((n_channels, n_times))
    trunk[flat] = 0.0
    patterns = rng.standard_normal((n_channels, 2))
    cleaning = np.eye(n_channels) - patterns @ np.linalg.pinv(patterns)
    coils = 1e-3 * np.cumsum(rng.standard_normal((9, n_times)), axis=1)
    names = [f"M{i:02d}" for i in range(n_channels)]
    info = mne.create_info(names + [f"{name}-2104" for name in HEAD_COILS], 600.0, ["mag"] * n_channels + ["misc"] * 9)

    def as_raw(mags):
        return mne.io.RawArray(np.vstack([mags, coils]), info, verbose=False)

    cleaned = cleaning @ trunk

    operator, _ = cleaning_operator(as_raw(cleaned), as_raw(trunk - cleaned), rank=n_channels - 2)
    assert operator.shape == (n_channels, n_channels) and (operator[:, flat] == 0).all()
    others = np.arange(n_channels) != flat
    np.testing.assert_allclose(operator[:, others], cleaning[:, others], atol=1e-6)


def test_a_deep_source_belongs_to_the_structure_the_aseg_puts_it_in(mixed_forward):
    surf = mixed_forward.surf_fwd["src"]
    src_mri = mne.SourceSpaces([surf[0].copy(), surf[1].copy(), mixed_forward.vol_mri[0].copy()])

    found_mri = deep_structures(src_mri, mixed_forward.subjects_dir)
    assert found_mri["Brain-Stem"].size > 0 and found_mri["Left-Cerebellum-Cortex"].size > 0
    assert found_mri["Right-Cerebellum-Cortex"].size == 0
    assigned = np.concatenate([found_mri["Brain-Stem"], found_mri["Left-Cerebellum-Cortex"]])
    assert np.array_equal(np.sort(assigned), np.arange(mixed_forward.vol_mri[0]["nuse"]))

    found_head = deep_structures(mixed_forward.fwd["src"], mixed_forward.subjects_dir)
    for name, idx in found_mri.items():
        np.testing.assert_array_equal(found_head[name], idx)


def test_cleaned_forward_preserves_MG_through_mne_inverse_lcmv_and_resolution(mixed_forward):
    info, fwd, cov = mixed_forward.info, mixed_forward.fwd, mixed_forward.cov
    n_ch, rank = len(info.ch_names), len(info.ch_names) - 6
    cov = mne.Covariance(cov.data.copy() + 1e-26 * np.eye(n_ch), list(info.ch_names), [], [], cov["nfree"])
    M = _oblique_cleaning_map(n_ch, 6)

    with pytest.raises(ValueError, match="free-orientation Cartesian"):
        cleaned_forward(info, mne.convert_forward_solution(fwd, surf_ori=True, copy=True, verbose=False), M)
    fwd_mismatch = fwd.copy()
    fwd_mismatch["sol"]["data"] = fwd["sol"]["data"] * 2.0
    with pytest.raises(ValueError, match="_orig_sol"):
        cleaned_forward(info, fwd_mismatch, M)

    fwd_clean = cleaned_forward(info, fwd, M)
    fwd_clean_surf = mne.convert_forward_solution(fwd_clean, surf_ori=True, copy=True, verbose=False)
    G_surf = mne.convert_forward_solution(fwd, surf_ori=True, copy=True, verbose=False)["sol"]["data"]
    expected_MG_surf = M @ G_surf
    np.testing.assert_allclose(fwd_clean_surf["sol"]["data"], expected_MG_surf, rtol=1e-12, atol=1e-14)

    noise = cleaned_noise(info, cov, M)
    inv_clean = inverse(info, fwd, cov, M, rank)
    inv_presurf = mne.minimum_norm.make_inverse_operator(
        info, fwd_clean_surf, noise, loose={"surface": 0.2, "volume": 1.0}, depth=0.8, rank={"mag": rank}, verbose=False,
    )
    inv_uncleaned = mne.minimum_norm.make_inverse_operator(
        info, fwd, noise, loose={"surface": 0.2, "volume": 1.0}, depth=0.8, rank={"mag": rank}, verbose=False,
    )
    ev_id = mne.EvokedArray(np.eye(n_ch), info, verbose=False)

    def vec(op):
        return mne.minimum_norm.apply_inverse(ev_id, op, 1.0, "sLORETA", pick_ori="vector", verbose=False).data

    K_clean, K_presurf, K_uncleaned = vec(inv_clean), vec(inv_presurf), vec(inv_uncleaned)
    np.testing.assert_allclose(K_clean, K_presurf, rtol=1e-11, atol=1e-12 * np.abs(K_clean).max())
    assert np.linalg.norm(K_clean - K_uncleaned) / np.linalg.norm(K_clean) > 0.05

    rng = np.random.default_rng(11)
    sim = M @ (M @ (G_surf @ rng.standard_normal((G_surf.shape[1], 400))) + 0.2 * rng.standard_normal((n_ch, 400)))
    data_cov = mne.Covariance(sim @ sim.T / sim.shape[1], list(info.ch_names), [], [], sim.shape[1])
    bf_clean = beamformer(info, fwd, cov, data_cov, M, rank)
    bf_uncleaned = mne.beamformer.make_lcmv(
        info, fwd, data_cov, reg=0.05, noise_cov=noise, pick_ori="max-power",
        reduce_rank=True, weight_norm="unit-noise-gain-invariant", rank={"mag": rank}, verbose=False,
    )
    assert np.linalg.norm(bf_clean["weights"] - bf_uncleaned["weights"]) / np.linalg.norm(bf_clean["weights"]) > 0.05

    res_inv = resolution_matrix(info, inv_clean, fwd, M)
    n_cortex = inv_clean["src"][0]["nuse"] + inv_clean["src"][1]["nuse"]
    assert np.all(res_inv[:, 0 : 3 * n_cortex : 3] == 0.0) and np.all(res_inv[0 : 3 * n_cortex : 3, :] == 0.0)
    K_normal = mne.minimum_norm.apply_inverse(
        ev_id, inv_clean, 1.0, "sLORETA", pick_ori="vector", verbose=False,
    ).surface().project("normal", inv_clean["src"][:2])[0].data
    expected_block = K_normal @ expected_MG_surf[:, 2 : 3 * n_cortex : 3]
    np.testing.assert_allclose(
        res_inv[2 : 3 * n_cortex : 3, 2 : 3 * n_cortex : 3], expected_block,
        rtol=1e-10, atol=1e-11 * np.abs(expected_block).max(),
    )

    res_bf = resolution_matrix(info, bf_clean, fwd, M)
    W_bf = mne.beamformer.apply_lcmv(ev_id, bf_clean, verbose=False).data
    W_mat, imag_ratio = beamformer_matrix(bf_clean)
    assert imag_ratio < 1e-6
    np.testing.assert_allclose(W_mat, W_bf, rtol=1e-10, atol=1e-11 * np.abs(W_bf).max())
    np.testing.assert_allclose(
        res_bf[:, 2 : 3 * n_cortex : 3], (W_bf @ expected_MG_surf)[:, 2 : 3 * n_cortex : 3],
        rtol=1e-10, atol=1e-11 * np.abs(res_bf).max(),
    )


def test_valid_sample_mask_and_band_covariances():
    from meg_tokens.meg.band_power import band_passed, half_length

    sfreq, seconds = 600.0, 20
    t = np.arange(int(sfreq * seconds)) / sfreq
    rng = np.random.default_rng(42)
    data = np.vstack([
        5.0 * np.sin(2 * np.pi * 20.0 * t) + 0.1 * rng.standard_normal(t.size),
        5.0 * np.sin(2 * np.pi * 11.0 * t) + 0.1 * rng.standard_normal(t.size),
        0.1 * rng.standard_normal(t.size),
    ])
    raw = mne.io.RawArray(data, mne.create_info(["M1", "M2", "M3"], sfreq, ["mag"] * 3), verbose=False)
    raw.set_annotations(mne.Annotations([5.0, 10.0], [0.2, 0.5], ["BAD_jump", "BAD_muscle"]))

    mask = valid_sample_mask(raw, "beta")
    half = half_length(sfreq, "beta")
    assert not mask[:half].any() and not mask[-half:].any()
    assert not mask[3000 - half : 3120 + half + 1].any() and not mask[6000:6300].any()
    assert mask[6000 - 1] and mask[6300 + 1]

    covs, records = band_noise_covariances(raw, bands=("alpha", "beta"))
    assert covs["alpha"].data[1, 1] > 20 * covs["alpha"].data[0, 0]
    assert covs["beta"].data[0, 0] > 20 * covs["beta"].data[1, 1]
    assert records["beta"]["valid_samples"] == int(mask.sum())

    emp_cov, n_valid = empirical_band_covariance(raw, "beta")
    x = band_passed(raw, "beta").get_data()[:, mask]
    x = x - x.mean(axis=1, keepdims=True)
    assert n_valid == int(mask.sum())
    np.testing.assert_allclose(emp_cov.data, x @ x.T / n_valid, rtol=1e-13, atol=1e-15)


def test_leakage_from_resolution_handles_mixed_space_signed_lcmv_unassigned_and_empty():
    def _surf(vertno):
        return {
            "type": "surf", "id": 101, "nuse": len(vertno), "vertno": np.array(vertno),
            "inuse": np.ones(max(vertno) + 1, int), "rr": np.zeros((max(vertno) + 1, 3)),
            "nn": np.tile([0.0, 0.0, 1.0], (max(vertno) + 1, 1)), "subject_his_id": "S",
        }

    vol = {
        "type": "vol", "id": 103, "nuse": 3, "vertno": np.array([0, 1, 2]),
        "inuse": np.ones(3, int), "rr": np.zeros((3, 3)),
        "nn": np.tile([0.0, 0.0, 1.0], (3, 1)), "subject_his_id": "S",
    }
    src = mne.SourceSpaces([_surf([0, 1]), _surf([0, 1]), vol])
    structures = {"StructA": np.array([0]), "StructB": np.array([1]), "EmptyStruct": np.array([], dtype=int)}

    res_lcmv = np.zeros((7, 21))
    res_lcmv[0, 2], res_lcmv[4, 2], res_lcmv[4, 12] = 10.0, 1.0, -2.0
    res_lcmv[4, 15], res_lcmv[4, 18], res_lcmv[5, 15], res_lcmv[4, 5] = 1.0, 2.0, -5.0, 9.0

    rec = leakage_from_resolution(res_lcmv, src, structures)
    assert np.isclose(rec["StructA"]["own"], 4 / 91, atol=1e-4)
    assert np.isclose(rec["StructA"]["cortex"], 82 / 91, atol=1e-4)
    assert np.isclose(rec["StructA"]["other_deep"], 1 / 91, atol=1e-4)
    assert np.isclose(rec["StructA"]["unassigned_volume"], 4 / 91, atol=1e-4)
    assert rec["StructA"]["ghosts"] == 1 and rec["StructA"]["found"] == round(1 / 3, 4)
    assert np.isnan(rec["EmptyStruct"]["own"]) and rec["EmptyStruct"]["n_sources"] == 0

    bad_filters = {"ch_names": ["M1", "M2"], "noise_cov": {"names": ["M2", "M1"], "bads": []}}
    with pytest.raises(ValueError, match="channel order"):
        resolution_matrix(mne.create_info(["M1", "M2"], 600.0, "mag"), bad_filters, None, np.eye(2))


def test_require_rebuilt_operator_refuses_pre_rebuild_files(tmp_path):
    from meg_tokens.io import save_sidecar

    op = tmp_path / "sub-H01_task-tokens_run-1_proc-dss_desc-fast_inv.fif"
    op.write_bytes(b"stub")
    with pytest.raises(ValueError, match="missing rebuild sidecar"):
        require_rebuilt_operator(op, purpose="inverse")
    save_sidecar(op, {"bem_layers": 3})
    with pytest.raises(ValueError, match="bem_layers"):
        require_rebuilt_operator(op, purpose="inverse")
    save_sidecar(op, {"bem_layers": 1})
    with pytest.raises(ValueError, match="gain_fix"):
        require_rebuilt_operator(op, purpose="inverse")
    assert require_rebuilt_operator(op, purpose="bem", require_gain_fix=False) == op
    save_sidecar(op, rebuild_metadata())
    assert require_rebuilt_operator(op, purpose="inverse") == op
