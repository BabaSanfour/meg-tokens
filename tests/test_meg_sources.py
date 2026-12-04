import mne
import numpy as np

from meg_tokens.meg.preprocessing import HEAD_COILS
from meg_tokens.meg.sources import cleaning_operator


def test_the_cleaning_operator_is_recovered_from_the_stream_output():
    rng = np.random.default_rng(0)
    n_channels, n_removed, n_times = 30, 4, 12_000
    trunk = 1e-12 * rng.standard_normal((n_channels, n_times))
    # An oblique subtraction, as ICA and DSS make: four components removed
    # through their own patterns and filters, not an orthogonal projection.
    patterns = rng.standard_normal((n_channels, n_removed))
    filters = np.linalg.pinv(patterns) + 0.3 * rng.standard_normal((n_removed, n_channels))
    filters = np.linalg.solve(filters @ patterns, filters)
    cleaning = np.eye(n_channels) - patterns @ filters
    # Then the head-movement step takes out what the coils predict.
    coils = 1e-3 * np.cumsum(rng.standard_normal((9, n_times)), axis=1)
    movement = 1e-9 * rng.standard_normal((n_channels, 9))
    trunk_with_movement = trunk + movement @ coils
    cleaned = cleaning @ trunk_with_movement
    cleaned -= np.linalg.lstsq(coils.T, cleaned.T, rcond=None)[0].T @ coils
    names = [f"M{i:02d}" for i in range(n_channels)]
    info = mne.create_info(names + [f"{name}-2104" for name in HEAD_COILS], 600.0, ["mag"] * n_channels + ["misc"] * 9)
    as_raw = lambda mags: mne.io.RawArray(np.vstack([mags, coils]).astype(np.float32).astype(float), info, verbose=False)

    operator, record = cleaning_operator(
        as_raw(cleaned), as_raw(trunk_with_movement - cleaned), rank=n_channels - n_removed,
    )

    assert np.abs(operator - cleaning).max() < 1e-3 * np.abs(cleaning).max()
    assert record["operator_residual"] < 1e-6
    assert record["operator_rank_gap"] > 1e3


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
    as_raw = lambda mags: mne.io.RawArray(np.vstack([mags, coils]), info, verbose=False)
    cleaned = cleaning @ trunk

    operator, _ = cleaning_operator(as_raw(cleaned), as_raw(trunk - cleaned), rank=n_channels - 2)

    assert operator.shape == (n_channels, n_channels)
    assert (operator[:, flat] == 0).all()
    others = np.arange(n_channels) != flat
    np.testing.assert_allclose(operator[:, others], cleaning[:, others], atol=1e-6)


def test_one_layer_bem_uses_public_mne_api_without_surface_repair(tmp_path):
    from mne.surface import _get_ico_surface

    from meg_tokens.meg import sources

    assert sources.BEM_CONDUCTIVITY == (0.3,)
    assert not hasattr(sources, "_clear_of")
    assert not hasattr(sources, "_inside")
    assert not hasattr(sources, "_surfaces_to_bem")

    sphere = _get_ico_surface(4)
    bem_dir = tmp_path / "S" / "bem"
    bem_dir.mkdir(parents=True)
    mne.write_surface(bem_dir / "inner_skull.surf", 80.0 * sphere["rr"], sphere["tris"], overwrite=True)

    model = mne.make_bem_model("S", ico=sources.BEM_ICO, conductivity=sources.BEM_CONDUCTIVITY,
                               subjects_dir=tmp_path, verbose=False)
    bem = mne.make_bem_solution(model, verbose=False)
    assert len(bem["surfs"]) == 1
    assert bem["surfs"][0]["sigma"] == 0.3


def test_every_deep_structure_is_named_as_freesurfer_6_names_it():
    from meg_tokens.meg.sources import VOLUME_LABELS

    lut, _ = mne.read_freesurfer_lut()
    assert set(VOLUME_LABELS) <= set(lut)


def test_a_deep_source_belongs_to_the_structure_the_aseg_puts_it_in(tmp_path):
    import nibabel

    from meg_tokens.meg.sources import deep_label_averaging, deep_structures

    lut, _ = mne.read_freesurfer_lut()
    codes = np.zeros((64, 64, 64), dtype=np.int32)
    codes[10:32, 10:32, 10:32] = lut["Brain-Stem"]
    codes[32:54, 10:32, 10:32] = lut["Left-Cerebellum-Cortex"]
    # 1 mm isotropic voxels, matching FreeSurfer's aseg.mgz grid.
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    affine[:3, 3] = -32.0
    aseg = nibabel.MGHImage(codes, affine)
    aseg_path = tmp_path / "S" / "mri" / "aseg.mgz"
    aseg_path.parent.mkdir(parents=True)
    nibabel.save(aseg, aseg_path)

    vol_src = mne.setup_volume_source_space(
        "S", pos=5.0, mri=str(aseg_path),
        volume_label=["Brain-Stem", "Left-Cerebellum-Cortex"],
        subjects_dir=tmp_path, single_volume=True, add_interpolator=False, verbose=False,
    )
    assert vol_src[0]["nuse"] > 0

    found_mri = deep_structures(vol_src, tmp_path)
    assert found_mri["Brain-Stem"].size > 0
    assert found_mri["Left-Cerebellum-Cortex"].size > 0
    assert found_mri["Right-Cerebellum-Cortex"].size == 0
    # Every grid vertex built from these two labels belongs to exactly one of them.
    assigned = np.concatenate([found_mri["Brain-Stem"], found_mri["Left-Cerebellum-Cortex"]])
    assert np.array_equal(np.sort(assigned), np.arange(vol_src[0]["nuse"]))

    # Transforming the source space to head coordinates gives identical memberships (no mri_head_t needed).
    rot = np.eye(4)
    rot[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    rot[:3, 3] = [0.01, -0.02, 0.03]
    mri_head_t = mne.transforms.Transform("mri", "head", rot)
    vol_head = vol_src.copy()
    vol_head._transform_to("head", mri_head_t)
    found_head = deep_structures(vol_head, tmp_path)
    for name in found_mri:
        np.testing.assert_array_equal(found_head[name], found_mri[name])

    # Averaging matrix matches mne.extract_label_time_course directly on random data.
    rng = np.random.default_rng(3)
    data = rng.standard_normal((vol_src[0]["nuse"], 7))
    stc = mne.VolSourceEstimate(data, [vol_src[0]["vertno"]], 0.0, 1.0, "S")
    expected = mne.extract_label_time_course(
        stc, (str(aseg_path), ["Brain-Stem", "Left-Cerebellum-Cortex", "Right-Cerebellum-Cortex"]),
        vol_src, mode="mean", mri_resolution=False, allow_empty="ignore", verbose=False,
    )
    W = deep_label_averaging(
        vol_head, tmp_path, names=["Brain-Stem", "Left-Cerebellum-Cortex", "Right-Cerebellum-Cortex"],
    )
    np.testing.assert_allclose(W @ data, expected, rtol=1e-13, atol=1e-14)
    assert W[2].sum() == 0.0


def _testing_sample():
    """MNE's testing recording, its forward, noise covariance and MEG inverse; skipped when absent."""
    import pytest

    root = mne.datasets.testing.data_path(download=False)
    if not str(root) or not (root / "MEG" / "sample").is_dir():
        pytest.skip("MNE's testing data are not on this machine")
    sample = root / "MEG" / "sample"
    info = mne.io.read_info(sample / "sample_audvis_trunc_raw.fif", verbose=False)
    fwd = mne.read_forward_solution(sample / "sample_audvis_trunc-meg-eeg-oct-4-fwd.fif", verbose=False)
    cov = mne.read_cov(sample / "sample_audvis_trunc-cov.fif", verbose=False)
    inv = mne.minimum_norm.read_inverse_operator(sample / "sample_audvis_trunc-meg-eeg-oct-4-meg-inv.fif", verbose=False)
    return info, fwd, cov, inv


def test_the_kernel_is_what_apply_inverse_gives_on_one_trial():
    from meg_tokens.meg.sources import kernel

    info, _, _, inv = _testing_sample()
    rng = np.random.default_rng(0)
    for method, lambda2 in (("sLORETA", 1.0), ("dSPM", 1.0 / 9.0)):
        names, matrix = kernel(info, inv, method=method, lambda2=lambda2)
        picks = mne.pick_channels(info.ch_names, names, ordered=True)
        evoked = mne.EvokedArray(1e-12 * rng.standard_normal((len(names), 5)), mne.pick_info(info, picks), nave=1, verbose=False)
        evoked.info["bads"] = []
        expected = mne.minimum_norm.apply_inverse(evoked, inv, lambda2, method, pick_ori="vector", verbose=False).data
        np.testing.assert_allclose(np.einsum("sak,kt->sat", matrix, evoked.data), expected, rtol=1e-8, atol=1e-10 * np.abs(expected).max())


def test_the_beamformer_kernel_is_what_apply_lcmv_gives_in_the_order_asked():
    from meg_tokens.meg.sources import beamformer_kernel

    info, fwd, cov, _ = _testing_sample()
    info = mne.pick_info(info, mne.pick_types(info, meg="mag", exclude=[]))
    info["bads"] = []
    fwd = mne.pick_channels_forward(fwd, info.ch_names, verbose=False)
    filters = mne.beamformer.make_lcmv(info, fwd, cov, reg=0.05, noise_cov=cov, pick_ori="vector",
                                       weight_norm="unit-noise-gain-invariant", verbose=False)
    names = list(np.random.default_rng(1).permutation(filters["ch_names"]))
    matrix = beamformer_kernel(info, filters, names)
    evoked = mne.EvokedArray(1e-12 * np.random.default_rng(2).standard_normal((len(names), 4)), info, verbose=False)
    expected = mne.beamformer.apply_lcmv(evoked, filters).data
    data = evoked.copy().pick(names).data  # the sensors in the order the matrix reads them
    np.testing.assert_allclose(np.einsum("sak,kt->sat", matrix, data), expected, rtol=1e-8, atol=1e-10 * np.abs(expected).max())


def test_a_max_power_beamformer_kernel_carries_each_filter_along_its_orientation():
    from meg_tokens.meg.sources import beamformer_kernel

    info, fwd, cov, _ = _testing_sample()
    info = mne.pick_info(info, mne.pick_types(info, meg="mag", exclude=[]))
    info["bads"] = []
    fwd = mne.pick_channels_forward(fwd, info.ch_names, verbose=False)
    filters = mne.beamformer.make_lcmv(info, fwd, cov, reg=0.05, noise_cov=cov, pick_ori="max-power",
                                       reduce_rank=True, weight_norm="unit-noise-gain-invariant", verbose=False)
    names = list(filters["ch_names"])
    matrix = beamformer_kernel(info, filters, names)
    evoked = mne.EvokedArray(1e-12 * np.random.default_rng(3).standard_normal((len(names), 4)), info, verbose=False)
    expected = mne.beamformer.apply_lcmv(evoked, filters).data
    along = np.einsum("sak,kt,sa->st", matrix, evoked.copy().pick(names).data, filters["max_power_ori"])
    np.testing.assert_allclose(along, expected, rtol=1e-8, atol=1e-10 * np.abs(expected).max())


def test_source_root_layout_paths_and_cli_flags(tmp_path):
    from meg_tokens.cli.main import build_parser
    from meg_tokens.io import DerivativeLayout

    layout = DerivativeLayout(tmp_path)
    assert layout.band_noise_cov(subject="H01", band="beta").name == "sub-H01_task-tokens_desc-noise-beta_cov.fif"
    assert layout.emptyroom_raw(subject="H01").name == "sub-H01_task-tokens_desc-emptyroom_raw.fif"

    parser = build_parser()
    args = parser.parse_args([
        "--config", "c.toml", "meg", "source-models", "--subjects", "H01", "--output-root", "/tmp/out",
    ])
    assert args.output_root == "/tmp/out"
    args = parser.parse_args([
        "--config", "c.toml", "meg", "band-power", "--subjects", "H01", "--run", "1", "--condition", "Fast",
        "--stream", "dss", "--band", "beta", "--source-root", "/tmp/src", "--output-root", "/tmp/out",
    ])
    assert args.source_root == "/tmp/src" and args.output_root == "/tmp/out"
    args = parser.parse_args([
        "--config", "c.toml", "meg", "erp", "--subjects", "H01", "--source-root", "/tmp/src", "--output-root", "/tmp/out",
    ])
    assert args.source_root == "/tmp/src" and args.output_root == "/tmp/out"
    args = parser.parse_args([
        "--config", "c.toml", "analyze", "trajectories", "--fit", "pooled", "--measure", "log10",
        "--means-root", "/tmp/m", "--output-root", "/tmp/out",
    ])
    assert args.means_root == "/tmp/m" and args.output_root == "/tmp/out"


def _oblique_cleaning_map(n_channels: int, n_removed: int, seed: int = 7) -> np.ndarray:
    """Rank-deficient oblique map M (M^2 != M) mimicking DSS/ICA cleaning."""
    rng = np.random.default_rng(seed)
    patterns = rng.standard_normal((n_channels, n_removed))
    filters = np.linalg.pinv(patterns) + 0.4 * rng.standard_normal((n_removed, n_channels))
    filters = np.linalg.solve(filters @ patterns, filters)
    return np.eye(n_channels) - patterns @ filters


def test_cleaned_forward_validates_inputs_and_preserves_MG_through_mne():
    import pytest

    from meg_tokens.meg.sources import cleaned_forward, cleaned_noise, kernel

    info, fwd, cov, _ = _testing_sample()
    info = mne.pick_info(info, mne.pick_types(info, meg="mag", exclude=[]))
    info["bads"] = []
    with info._unlock():
        info["projs"] = []
    fwd = mne.pick_channels_forward(fwd, info.ch_names, ordered=True, verbose=False)
    # Build a clean empirical-scale covariance on the picked magnetometers.
    cov_mag = mne.pick_channels_cov(cov, include=info.ch_names, exclude=[], ordered=True)
    cov_mag = mne.Covariance(cov_mag.data.copy(), list(info.ch_names), [], [], cov_mag["nfree"])

    n_ch = len(info.ch_names)
    rank = n_ch - 6
    M = _oblique_cleaning_map(n_ch, 6)

    # Validation guards
    fwd_surf_bad = mne.convert_forward_solution(fwd, surf_ori=True, copy=True, verbose=False)
    with pytest.raises(ValueError, match="free-orientation Cartesian"):
        cleaned_forward(info, fwd_surf_bad, M)

    fwd_grad_bad = fwd.copy()
    fwd_grad_bad["sol_grad"] = {"data": np.zeros((n_ch, 1))}
    with pytest.raises(ValueError, match="sol_grad"):
        cleaned_forward(info, fwd_grad_bad, M)

    fwd_mismatch = fwd.copy()
    fwd_mismatch["sol"]["data"] = fwd["sol"]["data"] * 2.0
    with pytest.raises(ValueError, match="_orig_sol"):
        cleaned_forward(info, fwd_mismatch, M)

    # 1. Surface conversion preserves M @ G_surf
    fwd_clean = cleaned_forward(info, fwd, M)
    np.testing.assert_array_equal(fwd_clean["sol"]["data"], fwd_clean["_orig_sol"])
    fwd_clean_surf = mne.convert_forward_solution(fwd_clean, surf_ori=True, copy=True, verbose=False)
    G_surf = mne.convert_forward_solution(fwd, surf_ori=True, copy=True, verbose=False)["sol"]["data"]
    expected_MG_surf = M @ G_surf
    np.testing.assert_allclose(fwd_clean_surf["sol"]["data"], expected_MG_surf, rtol=1e-12, atol=1e-14)

    # 2. make_inverse_operator with loose=0.2 actually uses M @ G_surf (not uncleaned G)
    noise = cleaned_noise(info, cov_mag, M)
    inv_clean = mne.minimum_norm.make_inverse_operator(
        info, fwd_clean, noise, loose=0.2, depth=0.8, rank={"mag": rank}, verbose=False,
    )
    inv_from_presurf = mne.minimum_norm.make_inverse_operator(
        info, fwd_clean_surf, noise, loose=0.2, depth=0.8, rank={"mag": rank}, verbose=False,
    )
    inv_uncleaned = mne.minimum_norm.make_inverse_operator(
        info, fwd, noise, loose=0.2, depth=0.8, rank={"mag": rank}, verbose=False,
    )
    _, K_clean = kernel(info, inv_clean)
    _, K_presurf = kernel(info, inv_from_presurf)
    _, K_uncleaned = kernel(info, inv_uncleaned)
    np.testing.assert_allclose(K_clean, K_presurf, rtol=1e-11, atol=1e-12 * np.abs(K_clean).max())
    assert np.linalg.norm(K_clean - K_uncleaned) / np.linalg.norm(K_clean) > 0.05

    # 3. make_lcmv and make_dics use M @ G
    rng = np.random.default_rng(11)
    sim = M @ (G_surf @ rng.standard_normal((G_surf.shape[1], 400))) + 0.2 * rng.standard_normal((n_ch, 400))
    sim = M @ sim
    data_cov = mne.Covariance(sim @ sim.T / sim.shape[1], list(info.ch_names), [], [], sim.shape[1])
    bf_clean = mne.beamformer.make_lcmv(
        info, fwd_clean, data_cov, reg=0.05, noise_cov=noise,
        pick_ori="max-power", reduce_rank=True, weight_norm="unit-noise-gain-invariant",
        rank={"mag": rank}, verbose=False,
    )
    bf_uncleaned = mne.beamformer.make_lcmv(
        info, fwd, data_cov, reg=0.05, noise_cov=noise,
        pick_ori="max-power", reduce_rank=True, weight_norm="unit-noise-gain-invariant",
        rank={"mag": rank}, verbose=False,
    )
    assert np.linalg.norm(bf_clean["weights"] - bf_uncleaned["weights"]) / np.linalg.norm(bf_clean["weights"]) > 0.05
    # Converting fwd_clean to surf_ori=True before LCMV must also keep M @ G (equal weights up to orientation sign).
    bf_clean_surf = mne.beamformer.make_lcmv(
        info, fwd_clean_surf, data_cov, reg=0.05, noise_cov=noise,
        pick_ori="max-power", reduce_rank=True, weight_norm="unit-noise-gain-invariant",
        rank={"mag": rank}, verbose=False,
    )
    np.testing.assert_allclose(np.abs(bf_clean["weights"]), np.abs(bf_clean_surf["weights"]),
                               rtol=1e-5, atol=1e-6 * np.abs(bf_clean["weights"]).max())

    # DICS with cleaned noise_csd uses M @ G
    triu = np.triu_indices(n_ch)
    csd = mne.time_frequency.CrossSpectralDensity(
        data_cov.data[triu][:, np.newaxis], list(info.ch_names), frequencies=[20.0], n_fft=100,
    )
    noise_csd = mne.time_frequency.CrossSpectralDensity(
        noise.data[triu][:, np.newaxis], list(info.ch_names), frequencies=[20.0], n_fft=100,
    )
    dics_clean = mne.beamformer.make_dics(
        info, fwd_clean, csd, reg=0.05, noise_csd=noise_csd, depth=None,
        pick_ori="max-power", reduce_rank=True, weight_norm="unit-noise-gain-invariant",
        real_filter=True, rank={"mag": rank}, verbose=False,
    )
    dics_uncleaned = mne.beamformer.make_dics(
        info, fwd, csd, reg=0.05, noise_csd=noise_csd, depth=None,
        pick_ori="max-power", reduce_rank=True, weight_norm="unit-noise-gain-invariant",
        real_filter=True, rank={"mag": rank}, verbose=False,
    )
    assert np.linalg.norm(dics_clean["weights"] - dics_uncleaned["weights"]) / np.linalg.norm(dics_clean["weights"]) > 0.05

    # 4. Resolution matrices use M @ G_surf
    res_inv = mne.minimum_norm.make_inverse_resolution_matrix(
        fwd_clean, inv_clean, method="sLORETA", lambda2=1.0, verbose=False,
    )
    np.testing.assert_allclose(
        res_inv, K_clean.reshape(-1, n_ch) @ expected_MG_surf,
        rtol=1e-10, atol=1e-11 * np.abs(res_inv).max(),
    )
    res_bf = mne.beamformer.make_lcmv_resolution_matrix(bf_clean, fwd_clean_surf, info)
    W_bf = mne.beamformer.apply_lcmv(
        mne.EvokedArray(np.eye(n_ch), info, verbose=False), bf_clean, verbose=False,
    ).data
    np.testing.assert_allclose(res_bf, W_bf @ expected_MG_surf, rtol=1e-10, atol=1e-11 * np.abs(res_bf).max())


def test_valid_sample_mask_and_band_noise_covariances_and_whitened_spectrum():
    from meg_tokens.meg.band_power import half_length
    from meg_tokens.meg.sources import band_noise_covariances, valid_sample_mask, whitened_spectrum_metrics

    sfreq, seconds = 600.0, 20
    t = np.arange(int(sfreq * seconds)) / sfreq
    info = mne.create_info(["M1", "M2", "M3"], sfreq, ["mag", "mag", "mag"])
    # Channel M1 has strong beta (20 Hz) noise; M2 has strong alpha (11 Hz) noise; M3 has weak noise.
    rng = np.random.default_rng(42)
    data = np.vstack([
        5.0 * np.sin(2 * np.pi * 20.0 * t) + 0.1 * rng.standard_normal(t.size),
        5.0 * np.sin(2 * np.pi * 11.0 * t) + 0.1 * rng.standard_normal(t.size),
        0.1 * rng.standard_normal(t.size),
    ])
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_annotations(mne.Annotations([5.0, 10.0], [0.2, 0.5], ["BAD_jump", "BAD_muscle"]))

    mask = valid_sample_mask(raw, "beta")
    half = half_length(sfreq, "beta")
    assert not mask[:half].any() and not mask[-half:].any()
    assert not mask[3000 - half: 3120 + half + 1].any()  # BAD_jump + spillover
    assert not mask[6000: 6300].any()                    # BAD_muscle span
    assert mask[6000 - 1] and mask[6300 + 1]             # BAD_muscle has no extra FIR spillover mask

    from meg_tokens.meg.sources import BAND_COVARIANCE_METHOD, COVARIANCE_METHOD

    assert COVARIANCE_METHOD == "diagonal_fixed"
    assert BAND_COVARIANCE_METHOD == "shrunk"
    covs, records = band_noise_covariances(raw, bands=("alpha", "beta"))
    assert set(covs) == {"alpha", "beta"}
    assert records["alpha"]["method"] == "shrunk"
    assert records["beta"]["method"] == "shrunk"
    # In alpha, M2 dominates M1; in beta, M1 dominates M2.
    assert covs["alpha"].data[1, 1] > 20 * covs["alpha"].data[0, 0]
    assert covs["beta"].data[0, 0] > 20 * covs["beta"].data[1, 1]
    assert records["beta"]["valid_samples"] == int(mask.sum())

    # Shared empirical_band_covariance matches direct centered sample covariance on valid samples.
    from meg_tokens.meg.band_power import band_passed
    from meg_tokens.meg.sources import empirical_band_covariance

    emp_cov, n_valid = empirical_band_covariance(raw, "beta")
    assert n_valid == int(mask.sum())
    x = band_passed(raw, "beta", n_jobs=1).get_data()[:, mask]
    x = x - x.mean(axis=1, keepdims=True)
    np.testing.assert_allclose(emp_cov.data, x @ x.T / n_valid, rtol=1e-13, atol=1e-15)

    # Whitened spectrum metrics match MNE's _reg_pinv loading factor.
    from mne.utils.numerics import _reg_pinv

    white = np.diag([1.0, 2.0, 0.5])
    cm = np.array([[4.0, 0.5, 0.0], [0.5, 1.0, 0.1], [0.0, 0.1, 0.2]])
    data_cov = mne.Covariance(cm, ["M1", "M2", "M3"], [], [], 100)
    fake_filters = {"ch_names": ["M1", "M2", "M3"], "whitener": white}
    metrics = whitened_spectrum_metrics(data_cov, fake_filters, rank=2, reg=0.05)
    _, mne_loading, _ = _reg_pinv(white @ cm @ white.T, reg=0.05, rank=2)
    assert np.isclose(metrics["loading_factor"], mne_loading, rtol=1e-13)
    assert metrics["rank"] == 2 and metrics["n_channels"] == 3


def test_dics_with_cleaned_emptyroom_csd_zeros_no_channels():
    from meg_tokens.meg.sources import cleaned_emptyroom_csd, cleaned_forward

    info, fwd, _, _ = _testing_sample()
    info = mne.pick_info(info, mne.pick_types(info, meg="mag", exclude=[]))
    info["bads"] = []
    with info._unlock():
        info["projs"] = []
    fwd = mne.pick_channels_forward(fwd, info.ch_names, ordered=True, verbose=False)
    n_ch = len(info.ch_names)
    rank = n_ch - 6
    M = _oblique_cleaning_map(n_ch, 6, seed=19)

    rng = np.random.default_rng(23)
    n_times = int(round(12.0 * info["sfreq"]))
    er_raw = mne.io.RawArray(1e-13 * rng.standard_normal((n_ch, n_times)), info.copy(), verbose=False)
    task_raw = mne.io.RawArray(M @ (1e-12 * rng.standard_normal((n_ch, n_times))), info.copy(), verbose=False)

    noise_csd = cleaned_emptyroom_csd(er_raw, info, M, "beta", duration=1.0)
    segments = mne.make_fixed_length_epochs(task_raw, duration=1.0, preload=True, verbose=False)
    data_csd = mne.time_frequency.csd_multitaper(segments, fmin=16.0, fmax=24.0, verbose=False).mean()

    filters = mne.beamformer.make_dics(
        info, cleaned_forward(info, fwd, M), data_csd, reg=0.05, noise_csd=noise_csd,
        pick_ori="max-power", reduce_rank=True, weight_norm="unit-noise-gain-invariant",
        depth=None, real_filter=True, rank={"mag": rank}, verbose=False,
    )
    whitener_col_energy = np.sum(np.abs(filters["whitener"]) ** 2, axis=0)
    assert np.count_nonzero(whitener_col_energy == 0) == 0


def test_inverse_resolution_matrix_projects_cortical_rows_to_normal_and_matches_kernel():
    from meg_tokens.meg.sources import cleaned_forward, cleaned_noise, inverse_resolution_matrix

    info, fwd, cov, _ = _testing_sample()
    info = mne.pick_info(info, mne.pick_types(info, meg="mag", exclude=[]))
    info["bads"] = []
    with info._unlock():
        info["projs"] = []
    fwd = mne.pick_channels_forward(fwd, info.ch_names, ordered=True, verbose=False)
    cov_mag = mne.pick_channels_cov(cov, include=info.ch_names, exclude=[], ordered=True)
    cov_mag = mne.Covariance(cov_mag.data.copy(), list(info.ch_names), [], [], cov_mag["nfree"])

    n_ch = len(info.ch_names)
    rank = n_ch - 6
    M = _oblique_cleaning_map(n_ch, 6, seed=31)
    fwd_clean = cleaned_forward(info, fwd, M)
    noise = cleaned_noise(info, cov_mag, M)
    inv = mne.minimum_norm.make_inverse_operator(
        info, fwd_clean, noise, loose=0.2, depth=0.8, rank={"mag": rank}, verbose=False,
    )

    resmat = inverse_resolution_matrix(info, inv, fwd, M, method="sLORETA", lambda2=1.0)
    n_cortex = inv["src"][0]["nuse"] + inv["src"][1]["nuse"]

    # Tangential columns and tangential cortical rows must be exactly zero.
    assert np.all(resmat[:, 0 : 3 * n_cortex : 3] == 0.0)
    assert np.all(resmat[:, 1 : 3 * n_cortex : 3] == 0.0)
    assert np.all(resmat[0 : 3 * n_cortex : 3, :] == 0.0)
    assert np.all(resmat[1 : 3 * n_cortex : 3, :] == 0.0)

    # Normal-projected cortical rows must equal Decision 8's normal kernel K_cortex @ (M G_surf_normal).
    ev_id = mne.EvokedArray(np.eye(n_ch), info, verbose=False)
    stc_id = mne.minimum_norm.apply_inverse(ev_id, inv, 1.0, "sLORETA", pick_ori="vector", verbose=False)
    K_normal = stc_id.project("normal", inv["src"])[0].data
    G_surf = mne.convert_forward_solution(fwd_clean, surf_ori=True, copy=True, verbose=False)["sol"]["data"]
    expected_normal_block = K_normal @ G_surf[:, 2 : 3 * n_cortex : 3]
    actual_normal_block = resmat[2 : 3 * n_cortex : 3, 2 : 3 * n_cortex : 3]
    np.testing.assert_allclose(
        actual_normal_block, expected_normal_block,
        rtol=1e-10, atol=1e-11 * np.abs(expected_normal_block).max(),
    )


def test_leakage_from_resolution_handles_mixed_space_signed_lcmv_unassigned_and_empty():
    import pytest

    from meg_tokens.meg.sources import lcmv_resolution_matrix, leakage_from_resolution

    # Minimal synthetic mixed source space: 2 lh + 2 rh cortical vertices, 3 volume vertices
    # (structure A = vol[0], structure B = vol[1], unassigned = vol[2], empty structure C = []).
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
    n_cortex, n_sources = 4, 7
    structures = {
        "StructA": np.array([0]),
        "StructB": np.array([1]),
        "EmptyStruct": np.array([], dtype=int),
    }

    # Scalar LCMV-like resolution matrix (7 x 21), cortical tangential columns zeroed, negative sign on StructA!
    res_lcmv = np.zeros((n_sources, 3 * n_sources))
    # Cortical normal columns (2, 5, 8, 11)
    res_lcmv[0, 2] = 10.0     # cortex 0 self
    res_lcmv[4, 2] = 1.0      # cortex 0 -> StructA (energy 1)
    res_lcmv[4, 12] = -2.0    # StructA x-axis -> StructA with negative sign (energy 4, peak at StructA)
    res_lcmv[4, 15] = 1.0     # StructB x-axis -> StructA (energy 1)
    res_lcmv[4, 18] = 2.0     # unassigned vol[2] x-axis -> StructA (energy 4)
    res_lcmv[5, 15] = -5.0    # StructB self (negative sign -> abs peak at StructB)
    res_lcmv[4, 5] = 9.0      # cortex 1 peaks in StructA -> 1 cortical ghost in StructA

    rec = leakage_from_resolution(res_lcmv, src, structures, ghost_chunk=2)
    # Total energy into StructA = 1 (cortex) + 81 (cortex 1) + 4 (own) + 1 (other_deep) + 4 (unassigned) = 91
    assert np.isclose(rec["StructA"]["own"], 4 / 91, atol=1e-4)
    assert np.isclose(rec["StructA"]["cortex"], 82 / 91, atol=1e-4)
    assert np.isclose(rec["StructA"]["other_deep"], 1 / 91, atol=1e-4)
    assert np.isclose(rec["StructA"]["unassigned_volume"], 4 / 91, atol=1e-4)
    assert np.isclose(
        rec["StructA"]["own"] + rec["StructA"]["cortex"] + rec["StructA"]["other_deep"]
        + rec["StructA"]["unassigned_volume"],
        1.0, atol=5e-4,
    )
    assert rec["StructA"]["ghosts"] == 1
    assert rec["StructA"]["found"] == round(1 / 3, 4)  # only x-axis non-zero peaks at StructA (y,z all zero -> argmax 0)
    assert np.isnan(rec["EmptyStruct"]["own"])
    assert np.isnan(rec["EmptyStruct"]["found"])
    assert rec["EmptyStruct"]["n_sources"] == 0

    # Channel-order guard in lcmv_resolution_matrix fires on mismatched noise_cov order.
    bad_filters = {"ch_names": ["M1", "M2"], "noise_cov": {"names": ["M2", "M1"], "bads": []}}
    with pytest.raises(ValueError, match="channel order"):
        lcmv_resolution_matrix(mne.create_info(["M1", "M2"], 600.0, "mag"), bad_filters, None, np.eye(2))


def test_require_rebuilt_operator_refuses_pre_rebuild_files(tmp_path):
    import pytest
    from meg_tokens.io import save_sidecar
    from meg_tokens.meg.sources import rebuild_metadata, require_rebuilt_operator

    op = tmp_path / "sub-H01_task-tokens_run-1_proc-dss_desc-fast_inv.fif"
    op.write_bytes(b"stub")

    # Missing sidecar -> refused
    with pytest.raises(ValueError, match="missing rebuild sidecar"):
        require_rebuilt_operator(op, purpose="inverse")

    # Pre-rebuild sidecar (3-layer BEM, no gain_fix) -> refused
    save_sidecar(op, {"stream": "dss", "bem_layers": 3})
    with pytest.raises(ValueError, match="bem_layers"):
        require_rebuilt_operator(op, purpose="inverse")

    # 1-layer BEM without gain_fix -> refused when require_gain_fix=True, accepted when False
    save_sidecar(op, {"bem_layers": 1})
    with pytest.raises(ValueError, match="gain_fix"):
        require_rebuilt_operator(op, purpose="inverse")
    assert require_rebuilt_operator(op, purpose="bem", require_gain_fix=False) == op

    # Full rebuilt sidecar -> accepted
    meta = rebuild_metadata()
    assert meta["gain_fix"] is True and meta["bem_layers"] == 1
    save_sidecar(op, meta)
    assert require_rebuilt_operator(op, purpose="inverse") == op


def test_cortical_normal_beamformer_matches_fixed_orientation_and_uses_cleaned_gain():
    from meg_tokens.meg.sources import (
        cleaned_forward, cleaned_noise, cortical_forward, cortical_normal_beamformer,
    )

    info, fwd, cov, _ = _testing_sample()
    info = mne.pick_info(info, mne.pick_types(info, meg="mag", exclude=[]))
    info["bads"] = []
    with info._unlock():
        info["projs"] = []
    fwd = mne.pick_channels_forward(fwd, info.ch_names, ordered=True, verbose=False)
    n_ch = len(info.ch_names)
    rank = n_ch - 6
    M = _oblique_cleaning_map(n_ch, 6, seed=31)
    rng = np.random.default_rng(32)
    z = rng.standard_normal((n_ch, 500))
    data_cov = mne.Covariance((M @ z) @ (M @ z).T / 500, info.ch_names, [], [], 500)

    bf_norm = cortical_normal_beamformer(info, fwd, cov, data_cov, M, rank, reg=0.05)
    # Compare against explicit force_fixed=True on cleaned cortical forward (pick_ori=None, reduce_rank=False)
    fwd_fixed = mne.convert_forward_solution(
        cleaned_forward(info, cortical_forward(fwd), M),
        surf_ori=True, force_fixed=True, copy=True, verbose=False,
    )
    bf_fixed = mne.beamformer.make_lcmv(
        info, fwd_fixed, data_cov, reg=0.05, noise_cov=cleaned_noise(info, cov, M),
        pick_ori=None, reduce_rank=False, weight_norm="unit-noise-gain-invariant",
        rank={"mag": rank}, verbose=False,
    )
    rel_diff = np.linalg.norm(bf_norm["weights"] - bf_fixed["weights"]) / np.linalg.norm(bf_fixed["weights"])
    assert rel_diff < 1e-6
    np.testing.assert_allclose(bf_norm["weights"], bf_fixed["weights"], rtol=1e-5, atol=1e-6)
    assert bf_norm["weights"].shape[0] == fwd["src"][0]["nuse"] + fwd["src"][1]["nuse"]


