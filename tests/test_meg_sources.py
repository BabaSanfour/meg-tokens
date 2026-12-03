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

    from meg_tokens.meg.sources import deep_structures

    lut, _ = mne.read_freesurfer_lut()
    codes = np.zeros((32, 32, 32), dtype=np.int32)
    codes[:16] = lut["Brain-Stem"]
    codes[16:, :16] = lut["Left-Cerebellum-Cortex"]
    aseg = nibabel.MGHImage(codes, np.eye(4))
    (tmp_path / "S" / "mri").mkdir(parents=True)
    nibabel.save(aseg, tmp_path / "S" / "mri" / "aseg.mgz")
    to_surface_ras = aseg.header.get_vox2ras_tkr()
    voxels = np.array([[4, 4, 4], [20, 4, 4], [20, 20, 4], [8, 30, 30]])
    volume = {
        "subject_his_id": "S",
        "coord_frame": mne.io.constants.FIFF.FIFFV_COORD_MRI,
        "rr": mne.transforms.apply_trans(to_surface_ras, voxels) / 1000,
        "vertno": np.array([0, 1, 3]),
    }

    found = deep_structures([volume], tmp_path)

    assert found["Brain-Stem"].tolist() == [0, 2]
    assert found["Left-Cerebellum-Cortex"].tolist() == [1]
    assert found["Right-Cerebellum-Cortex"].size == 0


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
