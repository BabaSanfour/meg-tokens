import json

import h5py
import mne
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from meg_tokens.analysis.bands import band_at, bands_above, line_sweep, peak_shares, resampled_bands
from meg_tokens.core import BandChoiceConfig, ProjectConfig, constants as C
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
    # subject 0's four peaks count as much as subject 1's single peak
    assert_allclose(shares, [[75.0, 25.0], [0.0, 100.0]])
    sw = line_sweep(np.array([1.5, 3.0]), np.array([0.5, 1.0, 2.0]))
    assert_array_equal(sw, [[True, True], [False, True], [False, False]])


def test_peak_shares_handles_zero_peak_subjects_and_out_of_range_peaks():
    edges = np.array([0.0, 1.0, 2.0])
    centres = np.array([0.5, 0.5, 1.5, 2.5, 2.0])
    owners = np.array([0, 0, 0, 0, 1])
    # Subject 0: 4 peaks (one > 2.0) -> 2/4 and 1/4; subject 1: right edge 2.0; subject 2: none.
    assert_allclose(
        peak_shares(centres, owners, 3, edges),
        [[50.0, 25.0], [0.0, 100.0], [0.0, 0.0]],
    )
    assert_allclose(
        peak_shares(np.array([]), np.array([], dtype=int), 2, edges),
        [[0.0, 0.0], [0.0, 0.0]],
    )


def test_resampling_subjects_gives_each_band_its_edges_or_none():
    edges = np.arange(0.0, 5.0)
    shares = np.array([[10.0, 0.0, 10.0, 0.0], [10.0, 0.0, 0.0, 10.0]])
    refs = {"low": (0.0, 1.0), "high": (2.0, 3.0)}
    means, found = resampled_bands(shares, edges, refs, np.array([[0, 0], [1, 1]]))
    assert_allclose(means, shares)
    assert_allclose(found["low"], [[0.0, 1.0], [0.0, 1.0]])
    assert_allclose(found["high"], [[2.0, 3.0], [np.nan, np.nan]])


def _write_epochs(layout, subject, condition, lock, times, n_epochs, *, seed=0, sidecar_n=None):
    info = mne.create_info(["MLC11", "MLC12", "MRC11"], 600.0, "mag")
    noise = np.random.default_rng(seed).normal(size=(max(n_epochs, 1), 3, times.size)) * 1e-13
    data = noise + 1e-12 * np.sin(2 * np.pi * 10 * times)
    epochs = mne.EpochsArray(data, info, tmin=times[0], verbose=False)
    if n_epochs == 0:
        epochs.drop([0], reason="EMPTY")
    path = layout.epochs(
        subject=subject, run="1", condition=condition, alignment=lock, stream=C.DEFAULT_STREAM
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs.save(path, verbose=False)
    n_sc = n_epochs if sidecar_n is None else sidecar_n
    path.with_suffix(".json").write_text(json.dumps({"n_epochs": n_sc}))
    return path


def _welch_psd(path, *, n_fft, n_overlap):
    return mne.read_epochs(path, preload=True, verbose=False).compute_psd(
        method="welch",
        fmin=C.SPECTRAL_FMIN_HZ,
        fmax=C.SPECTRAL_FMAX_HZ,
        n_fft=n_fft,
        n_overlap=n_overlap,
        picks="mag",
        verbose=False,
    )


def test_sensor_spectra_average_every_kept_epoch_of_the_subjects_runs(tmp_path):
    from meg_tokens.workflows.spectral import sensor_spectra

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    times = np.arange(-900, 1201) / 600.0  # the press lock's -1.5 to +2.0 s
    for condition, n in (("Fast", 3), ("Slow", 5)):
        _write_epochs(layout, "H01", condition, C.DEFAULT_FIT_LOCK, times, n)
    result = sensor_spectra(project, "H01", stream=C.DEFAULT_STREAM)
    with h5py.File(result.outputs[0], "r") as handle:
        freqs = handle["freqs"][:]
        assert int(handle["n_epochs"][()]) == 8
        assert [c.decode() for c in handle["channels"]] == ["MLC11", "MLC12", "MRC11"]
        assert freqs[np.argmax(handle["psd"][0])] == 10.0
    assert freqs[1] - freqs[0] == 0.5 and freqs[0] == C.SPECTRAL_FMIN_HZ
    assert freqs[-1] == C.SPECTRAL_FMAX_HZ
    assert result.outputs[0].name == "sub-H01_task-tokens_proc-dss_desc-enter_psd.h5"


def test_sensor_spectra_caps_n_fft_and_skips_empty_epoch_files(tmp_path):
    from meg_tokens.workflows.spectral import sensor_spectra

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    go_times = np.arange(-300, 601) / 600.0  # go lock: 901 < SPECTRAL_N_FFT (1200)
    assert go_times.size < C.SPECTRAL_N_FFT
    go_path = _write_epochs(layout, "H01", "Fast", C.BASELINE_LOCK, go_times, 4, seed=1)
    go_exp = _welch_psd(go_path, n_fft=go_times.size, n_overlap=0)
    go_res = sensor_spectra(project, "H01", stream=C.DEFAULT_STREAM, lock=C.BASELINE_LOCK)
    assert go_res.outputs[0].name == "sub-H01_task-tokens_proc-dss_desc-go_psd.h5"
    with h5py.File(go_res.outputs[0], "r") as handle:
        assert int(handle["n_epochs"][()]) == 4
        assert np.isclose(np.diff(handle["freqs"][:2])[0], 600.0 / go_times.size, rtol=1e-12)
        assert_allclose(handle["freqs"][:], go_exp.freqs, rtol=1e-12)
        assert_allclose(handle["psd"][:], go_exp.get_data().mean(axis=0), rtol=1e-12)

    enter_times = np.arange(-900, 1201) / 600.0
    _write_epochs(layout, "H01", "Fast", C.DEFAULT_FIT_LOCK, enter_times, 0, sidecar_n=1)
    slow_path = _write_epochs(layout, "H01", "Slow", C.DEFAULT_FIT_LOCK, enter_times, 4, seed=2)
    slow_exp = _welch_psd(slow_path, n_fft=C.SPECTRAL_N_FFT, n_overlap=C.SPECTRAL_N_OVERLAP)
    res = sensor_spectra(project, "H01", stream=C.DEFAULT_STREAM, lock=C.DEFAULT_FIT_LOCK)
    with h5py.File(res.outputs[0], "r") as handle:
        assert int(handle["n_epochs"][()]) == 4
        assert_allclose(handle["psd"][:], slow_exp.get_data().mean(axis=0), rtol=1e-12)
    sidecar = json.loads(res.outputs[0].with_suffix(".json").read_text())
    assert sidecar["n_runs"] == 1 and sidecar["n_epochs"] == 4
    assert sidecar["inputs"] == [str(slow_path)]
    _write_epochs(layout, "H02", "Fast", C.DEFAULT_FIT_LOCK, enter_times, 0, sidecar_n=1)
    with pytest.raises(FileNotFoundError, match="no kept enter epochs"):
        sensor_spectra(project, "H02", stream=C.DEFAULT_STREAM, lock=C.DEFAULT_FIT_LOCK)


def test_band_choice_finds_the_cohorts_bands_and_draws_them(tmp_path):
    from meg_tokens.reports.bands import plot_band_choice, render_band_choice
    from meg_tokens.workflows.spectral import band_choice

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    freqs = np.arange(C.SPECTRAL_FMIN_HZ, C.SPECTRAL_FMAX_HZ + 0.01, 0.5)
    rng = np.random.default_rng(0)
    subjects = ["H01", "H02", "H03", "H04"]
    base = 1 - np.log10(freqs) + 0.25 * np.exp(-((freqs - 6) ** 2))
    base += 0.2 * np.exp(-((freqs - 20) ** 2) / 10)
    for sub in subjects:
        logged = np.array(
            [
                base
                + 0.5 * np.exp(-((freqs - 10 - rng.normal()) ** 2) / 3)
                + 0.02 * rng.normal(size=freqs.size)
                for _ in range(12)
            ]
        )
        path = layout.sensor_spectra(subject=sub, stream=C.DEFAULT_STREAM, lock=C.DEFAULT_FIT_LOCK)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle["psd"] = 10**logged
            handle["freqs"] = freqs

    kw = dict(settings=BandChoiceConfig(), min_r2=0.85)
    result = band_choice(project, stream=C.DEFAULT_STREAM, subjects=subjects, n_resamples=50, **kw)

    stem = "sub-group_task-tokens_proc-dss_desc-enter"
    model, bands = result.outputs
    assert model.is_file() and model.name == f"{stem}_specparam.json"
    with h5py.File(bands, "r") as handle:
        names = [n.decode() for n in handle["band_names"]]
        chosen = dict(zip(names, handle["bands"][:]))
        intervals = dict(zip(names, handle["bands_interval"][:]))
        alpha_resampled = handle["bands_resampled"][names.index("alpha")]
        assert names == ["theta", "alpha", "beta"]
        assert handle["periodic"].shape == (4, handle["freqs"].shape[0])
        assert handle["shares"].shape == (4, 34) and handle["bands_resampled"].shape == (3, 50, 2)
        assert handle["bands_interval"].shape == (3, 2, 2) and handle["r2"].shape == (48,)
    assert chosen["alpha"][0] <= 10 < chosen["alpha"][1]
    assert chosen["theta"][0] <= 6 < chosen["theta"][1]
    assert_allclose(intervals["alpha"], np.nanpercentile(alpha_resampled, [2.5, 97.5], axis=0).T)
    sidecar = json.loads(bands.with_suffix(".json").read_text())
    alpha_meta = sidecar["bands"]["alpha"]
    assert sidecar["n_spectra"] == 48 and alpha_meta["reference"] == list(C.BANDS["alpha"])
    edges_95 = [alpha_meta["lower_edge_95"], alpha_meta["upper_edge_95"]]
    assert edges_95 == intervals["alpha"].round(1).tolist()

    figure = plot_band_choice(bands, min_r2=0.85)
    r2_ax = next(ax for ax in figure.axes if ax.get_xlabel() == "R$^2$ of the fit")
    ref_lines = [line.get_xdata()[0] for line in r2_ax.lines if line.get_linestyle() == ":"]
    assert ref_lines == [0.85]

    drawn = render_band_choice(project, streams=[C.DEFAULT_STREAM], **kw)
    assert sorted(p.name for p in drawn.outputs) == [
        f"{stem}_bands.pdf",
        f"{stem}_bands.png",
        f"{stem}_specparam.pdf",
    ]
    assert all(p.is_file() and p.parent.name == "fig" for p in drawn.outputs)
