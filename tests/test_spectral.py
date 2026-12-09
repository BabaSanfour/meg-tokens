import json

import h5py
import mne
import numpy as np
import pytest

from meg_tokens.analysis.bands import band_at, bands_above, line_sweep, peak_shares, resampled_bands
from meg_tokens.core import BandChoiceConfig, ProjectConfig
from meg_tokens.io import DerivativeLayout


def test_bands_are_the_runs_above_the_line_and_a_band_is_matched_by_its_centre():
    edges = np.arange(1.0, 11.0)
    values = np.array([0, 3, 3, 0, 1, 4, 4, 4, 0.0])
    found = bands_above(values, edges, 2.0)
    assert found == [(2.0, 4.0), (6.0, 9.0)]
    assert band_at(found, (6.5, 8.5)) == (6.0, 9.0)
    assert band_at(found, (4.0, 5.0)) is None


def test_each_subject_weighs_the_same_and_the_sweep_marks_bins_above_each_line():
    edges = np.array([0.0, 1.0, 2.0])
    shares = peak_shares(np.array([0.5, 0.5, 0.5, 1.5, 1.5]), np.array([0, 0, 0, 0, 1]), 2, edges)
    np.testing.assert_allclose(shares, [[75.0, 25.0], [0.0, 100.0]])  # subject 0's four peaks count as much as one
    np.testing.assert_array_equal(line_sweep(np.array([1.5, 3.0]), np.array([0.5, 1.0, 2.0])),
                                  [[True, True], [False, True], [False, False]])


def test_resampling_subjects_gives_each_band_its_edges_or_none():
    edges = np.arange(0.0, 5.0)
    shares = np.array([[10.0, 0.0, 10.0, 0.0], [10.0, 0.0, 0.0, 10.0]])
    means, found = resampled_bands(shares, edges, {"low": (0.0, 1.0), "high": (2.0, 3.0)}, np.array([[0, 0], [1, 1]]))
    np.testing.assert_allclose(means, shares)
    np.testing.assert_allclose(found["low"], [[0.0, 1.0], [0.0, 1.0]])
    np.testing.assert_allclose(found["high"], [[2.0, 3.0], [np.nan, np.nan]])


def _write_epochs(layout, subject, condition, alignment, times, n_epochs, *, seed=0, sidecar_n=None):
    info = mne.create_info(["MLC11", "MLC12", "MRC11"], 600.0, "mag")
    data = np.random.default_rng(seed).normal(size=(max(n_epochs, 1), 3, times.size)) * 1e-13 + 1e-12 * np.sin(2 * np.pi * 10 * times)
    epochs = mne.EpochsArray(data, info, tmin=times[0], verbose=False)
    if n_epochs == 0:
        epochs.drop([0], reason="EMPTY")
    path = layout.epochs(subject=subject, run="1", condition=condition, alignment=alignment, stream="dss")
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs.save(path, verbose=False)
    path.with_suffix(".json").write_text(json.dumps({"n_epochs": n_epochs if sidecar_n is None else sidecar_n}))
    return path


def test_sensor_spectra_average_every_kept_epoch_of_the_subjects_runs(tmp_path):
    from meg_tokens.workflows.spectral import sensor_spectra

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    times = np.arange(-900, 1201) / 600.0  # the press lock's -1.5 to +2.0 s
    for condition, n in (("Fast", 3), ("Slow", 5)):
        _write_epochs(layout, "H01", condition, "enter", times, n)
    result = sensor_spectra(project, "H01", stream="dss")
    with h5py.File(result.outputs[0], "r") as handle:
        freqs, psd = handle["freqs"][:], handle["psd"][:]
        assert int(handle["n_epochs"][()]) == 8
        assert [c.decode() for c in handle["channels"]] == ["MLC11", "MLC12", "MRC11"]
    assert freqs[1] - freqs[0] == 0.5 and freqs[0] == 1.0 and freqs[-1] == 90.0
    assert freqs[np.argmax(psd[0])] == 10.0
    assert result.outputs[0].name == "sub-H01_task-tokens_proc-dss_desc-enter_psd.h5"


def test_sensor_spectra_caps_n_fft_to_short_go_lock_epochs(tmp_path):
    from meg_tokens.workflows.spectral import SPECTRAL_FMAX, SPECTRAL_FMIN, SPECTRAL_N_FFT, sensor_spectra

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    times = np.arange(-300, 601) / 600.0  # go lock: 901 < SPECTRAL_N_FFT (1200)
    assert times.size < SPECTRAL_N_FFT
    path = _write_epochs(layout, "H01", "Fast", "go", times, 4, seed=1)
    expected = mne.read_epochs(path, preload=True, verbose=False).compute_psd(
        method="welch", fmin=SPECTRAL_FMIN, fmax=SPECTRAL_FMAX, n_fft=times.size, n_overlap=0, picks="mag", verbose=False)
    result = sensor_spectra(project, "H01", stream="dss", lock="go")
    assert result.outputs[0].name == "sub-H01_task-tokens_proc-dss_desc-go_psd.h5"
    with h5py.File(result.outputs[0], "r") as handle:
        freqs, psd, n_ep = handle["freqs"][:], handle["psd"][:], int(handle["n_epochs"][()])
    assert n_ep == 4 and np.isclose(freqs[1] - freqs[0], 600.0 / times.size, rtol=1e-12)
    np.testing.assert_allclose(freqs, expected.freqs, rtol=1e-12)
    np.testing.assert_allclose(psd, expected.get_data().mean(axis=0), rtol=1e-12)


def test_sensor_spectra_skips_empty_epoch_file(tmp_path):
    from meg_tokens.workflows.spectral import SPECTRAL_FMAX, SPECTRAL_FMIN, SPECTRAL_N_FFT, SPECTRAL_N_OVERLAP, sensor_spectra

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    times = np.arange(-900, 1201) / 600.0
    _write_epochs(layout, "H01", "Fast", "enter", times, 0, sidecar_n=1)
    slow_path = _write_epochs(layout, "H01", "Slow", "enter", times, 4, seed=2)
    expected = mne.read_epochs(slow_path, preload=True, verbose=False).compute_psd(
        method="welch", fmin=SPECTRAL_FMIN, fmax=SPECTRAL_FMAX, n_fft=SPECTRAL_N_FFT, n_overlap=SPECTRAL_N_OVERLAP, picks="mag", verbose=False)
    result = sensor_spectra(project, "H01", stream="dss", lock="enter")
    with h5py.File(result.outputs[0], "r") as handle:
        assert int(handle["n_epochs"][()]) == 4
        np.testing.assert_allclose(handle["psd"][:], expected.get_data().mean(axis=0), rtol=1e-12)
    sidecar = json.loads(result.outputs[0].with_suffix(".json").read_text())
    assert sidecar["n_runs"] == 1 and sidecar["n_epochs"] == 4 and sidecar["inputs"] == [str(slow_path)]
    _write_epochs(layout, "H02", "Fast", "enter", times, 0, sidecar_n=1)
    with pytest.raises(FileNotFoundError, match="no kept enter epochs"):
        sensor_spectra(project, "H02", stream="dss", lock="enter")


def test_band_choice_finds_the_cohorts_bands_and_draws_them(tmp_path):
    from meg_tokens.reports.bands import plot_band_choice, render_band_choice
    from meg_tokens.workflows.spectral import band_choice

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    freqs = np.arange(1.0, 90.01, 0.5)
    rng = np.random.default_rng(0)
    subjects = ["H01", "H02", "H03", "H04"]
    for subject in subjects:
        logged = np.array([1 - np.log10(freqs) + 0.5 * np.exp(-(freqs - 10 - rng.normal()) ** 2 / 3)
                           + 0.25 * np.exp(-(freqs - 6) ** 2 / 1) + 0.2 * np.exp(-(freqs - 20) ** 2 / 10)
                           + 0.02 * rng.normal(size=freqs.size) for _ in range(12)])
        path = layout.sensor_spectra(subject=subject, stream="dss", lock="enter")
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle["psd"], handle["freqs"] = 10 ** logged, freqs

    settings = BandChoiceConfig()
    result = band_choice(project, stream="dss", settings=settings, subjects=subjects, n_resamples=50, min_r2=0.85)

    model, bands = result.outputs
    assert model.name == "sub-group_task-tokens_proc-dss_desc-enter_specparam.json" and model.is_file()
    with h5py.File(bands, "r") as handle:
        names = [n.decode() for n in handle["band_names"]]
        chosen = dict(zip(names, handle["bands"][:]))
        intervals = dict(zip(names, handle["bands_interval"][:]))
        alpha_resampled = handle["bands_resampled"][names.index("alpha")]
        assert names == ["theta", "alpha", "beta"]
        assert handle["periodic"].shape == (4, handle["freqs"].shape[0])
        assert handle["shares"].shape == (4, 34) and handle["bands_resampled"].shape == (3, 50, 2)
        assert handle["bands_interval"].shape == (3, 2, 2)
        assert handle["r2"].shape == (48,)
    assert chosen["alpha"][0] <= 10 < chosen["alpha"][1] and chosen["theta"][0] <= 6 < chosen["theta"][1]
    np.testing.assert_allclose(intervals["alpha"], np.nanpercentile(alpha_resampled, [2.5, 97.5], axis=0).T)
    sidecar = json.loads(bands.with_suffix(".json").read_text())
    assert sidecar["n_spectra"] == 48 and sidecar["bands"]["alpha"]["reference"] == [9.0, 13.0]
    assert sidecar["bands"]["alpha"]["lower_edge_95"] == intervals["alpha"][0].round(1).tolist()
    assert sidecar["bands"]["alpha"]["upper_edge_95"] == intervals["alpha"][1].round(1).tolist()

    figure = plot_band_choice(bands, min_r2=0.85)
    r2_ax = next(ax for ax in figure.axes if ax.get_xlabel() == "R$^2$ of the fit")
    ref_lines = [line.get_xdata()[0] for line in r2_ax.lines if line.get_linestyle() == ":"]
    assert ref_lines == [0.85]

    drawn = render_band_choice(project, streams=["dss"], settings=settings, min_r2=0.85)
    assert sorted(p.name for p in drawn.outputs) == [
        "sub-group_task-tokens_proc-dss_desc-enter_bands.pdf",
        "sub-group_task-tokens_proc-dss_desc-enter_bands.png",
        "sub-group_task-tokens_proc-dss_desc-enter_specparam.pdf",
    ]
    assert all(p.is_file() and p.parent.name == "fig" for p in drawn.outputs)
