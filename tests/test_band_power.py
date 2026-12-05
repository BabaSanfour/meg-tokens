import mne
import numpy as np

from meg_tokens.meg import band_power as bp
from meg_tokens.meg.epoching import WINDOWS


def test_the_bands_meet_at_their_6_db_edges_without_overlapping():
    # A zero-phase FIR is down 6 dB half a transition outside the band.
    edges = [
        (low - bp.TRANSITIONS[band][0] / 2, high + bp.TRANSITIONS[band][1] / 2)
        for band, (low, high) in bp.BANDS.items()
    ]
    for (_, upper), (lower, _) in zip(edges, edges[1:]):
        assert upper <= lower or (upper, lower) == (61.0, 59.0)  # gamma and high gamma share 60 Hz


def test_a_band_keeps_its_own_frequency_and_rejects_its_neighbours():
    sfreq, seconds = 600.0, 20
    t = np.arange(int(sfreq * seconds)) / sfreq
    info = mne.create_info(["M1", "M2", "R1"], sfreq, ["mag", "mag", "ref_meg"])
    data = np.vstack([np.sin(2 * np.pi * 11 * t), np.sin(2 * np.pi * 6.5 * t) + np.sin(2 * np.pi * 20 * t), t])
    signal = bp.analytic(mne.io.RawArray(data, info, verbose=False), "alpha")

    assert signal.ch_names == ["M1", "M2"]
    z = signal.get_data()
    middle = slice(len(t) // 4, 3 * len(t) // 4)
    assert np.iscomplexobj(z)
    assert np.allclose(np.abs(z[0, middle]), 1, atol=0.02)
    assert np.abs(z[1, middle]).max() < 0.02


def test_the_window_is_the_epochs_grid():
    for lock, (tmin, tmax) in WINDOWS.items():
        offsets = bp.window(600.0, lock)
        assert offsets[0] / 600 == tmin and offsets[-1] / 600 == tmax


def test_samples_near_a_flux_jump_or_the_ends_are_invalid():
    info = mne.create_info(["M1"], 600.0, ["mag"])
    raw = mne.io.RawArray(np.zeros((1, 6000)), info, verbose=False)
    raw.set_annotations(mne.Annotations([5.0], [0.1], ["BAD_jump"], orig_time=raw.annotations.orig_time))
    raw.annotations.append(2.0, 0.5, "BAD_muscle")
    invalid = bp.invalid_samples(raw, half=60)
    assert invalid[:60].all() and invalid[-60:].all() and not invalid[60]
    assert invalid[3000 - 60:3060 + 61].all() and not invalid[3000 - 61] and not invalid[3060 + 61]
    assert not invalid[1200:1500].any()  # muscle is left to the epoch rejection


def test_a_part_needs_its_morph_map_built_beforehand(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError, match="band-power-prepare"):
        bp.morph_map("H01", tmp_path)
    (tmp_path / "morph-maps").mkdir()
    (tmp_path / "morph-maps" / "fsaverage-H01-morph.fif").touch()
    assert bp.morph_map("H01", tmp_path).name == "fsaverage-H01-morph.fif"


def test_means_per_condition_and_quintile_as_power_log10_and_db(tmp_path):
    import h5py
    import pandas as pd

    from meg_tokens.core import ProjectConfig
    from meg_tokens.io import DerivativeLayout
    from meg_tokens.workflows.band_power import band_power_means

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    n = 20
    go = pd.DataFrame({
        "condition": ["Fast"] * 10 + ["Slow"] * 10,
        "run": [1] * 20,
        "nTrialIndex": list(range(1, 11)) * 2,
        "trial_class_name": ["easy", "ambiguous"] * 10,
        "choice_side": [1.0] * 20,
        "dt_ms": list(range(10)) + list(range(100, 110)),
    })
    times = np.array([-0.4, -0.2, 0.0, 0.2])
    level = np.arange(1, n + 1, dtype=np.float32)
    shape = np.array([5.0, 1.0, 1.0, 10.0], np.float32)  # 1 over the baseline, -0.2 to 0 s
    power = level[:, None, None, None] * shape * np.ones((n, 2, 3, 4), np.float32)
    power[1, 0, 0, 3] = np.nan
    decision = go.assign(nTrialIndex=[99] + go["nTrialIndex"].tolist()[1:])  # trial 0 has no go epoch

    for lock, table in (("go", go), ("decision", decision)):
        path = layout.band_power(subject="H01", stream="dss", lock=lock, space=bp.PARCELLATION)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle["power"] = power
            handle["times"] = times
            for key in ("bands", "band_edges_hz", "sources", "n_sources"):
                handle[key] = np.arange(3)
        table.to_csv(layout.band_power_trials(subject="H01", stream="dss", lock=lock), sep="\t", index=False)

    band_power_means(project, "H01", stream="dss", locks=["go", "decision"])

    def read(lock):
        with h5py.File(layout.band_power_means(subject="H01", stream="dss", lock=lock), "r") as handle:
            return {key: handle[key][:] for key in handle}

    means = read("go")
    names = [c.decode() for c in means["conditions"]]
    easy, ambiguous, empty = (names.index(f"fast-{c}") for c in ("easy-right", "ambiguous-right", "easy-left"))
    assert means["condition_n"][easy] == 5 and means["condition_n"][empty] == 0
    assert means["condition_power"][easy, 0, 0, 0] == np.mean([1, 3, 5, 7, 9]) * 5
    assert means["condition_power"][ambiguous, 0, 0, 3] == np.mean([4, 6, 8, 10]) * 10  # trial 1's NaN ignored
    assert np.isclose(means["condition_log10"][easy, 0, 0, 1], np.mean(np.log10([1, 3, 5, 7, 9])))
    assert np.allclose(means["condition_db"][easy, 0, 0], 10 * np.log10(shape))
    assert np.isnan(means["condition_power"][empty]).all()
    assert np.allclose(means["log10_center"], np.nanmean(np.log10(power), axis=(0, 3)))
    assert means["quantile_power"][0, 1, 0, 0] == 1.5 * 5 and means["quantile_power"][9, 1, 0, 0] == 19.5 * 5
    assert means["quantile_dt_ms"][0] == 0.5 and means["quantile_dt_ms"][9] == 108.5

    means = read("decision")
    assert means["condition_n"][easy] == 5 and means["condition_n_db"][easy] == 4
    assert means["condition_power"][easy, 0, 0, 0] == np.mean([1, 3, 5, 7, 9]) * 5
    assert np.allclose(means["condition_db"][easy, 0, 0], 10 * np.log10(shape))
    assert means["quantile_n_db"][0] == 1


def test_fsaverage_means_equal_the_region_means_of_the_same_trials(tmp_path, monkeypatch):
    import h5py
    import pandas as pd

    import meg_tokens.meg.band_power as domain
    from meg_tokens.core import ProjectConfig
    from meg_tokens.io import DerivativeLayout
    from meg_tokens.workflows.band_power import band_power_means, band_power_means_fsaverage

    monkeypatch.setattr(domain, "fsaverage_vertices", lambda subjects_dir: [np.array([0, 1]), np.array([0])])
    project = ProjectConfig(data_root=tmp_path, subjects_dir=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    fsaverage_root = tmp_path / "fsaverage"
    rng = np.random.default_rng(0)
    times = {"go": np.array([-0.4, -0.2, 0.0, 0.2]), "decision": np.linspace(-1.5, 2.0, 6)}
    go = pd.DataFrame({
        "condition": ["Fast"] * 10 + ["Slow"] * 10,
        "run": [1] * 20,
        "nTrialIndex": list(range(1, 11)) * 2,
        "trial_class_name": ["easy", "ambiguous"] * 10,
        "choice_side": [1.0] * 20,
        "dt_ms": rng.permutation(np.arange(20.0)),
    })
    tables = {"go": go, "decision": go.drop(index=3).reset_index(drop=True)}  # one trial lost at decision
    for lock, table in tables.items():
        power = rng.lognormal(size=(len(table), 1, 3, times[lock].size)).astype(np.float32)
        power[0, 0, 1, 2] = np.nan
        path = layout.band_power(subject="H01", stream="dss", lock=lock, space=bp.PARCELLATION)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle["power"] = power
            handle["times"] = times[lock]
            handle["bands"] = np.array([b"alpha"])
            for key in ("band_edges_hz", "sources", "n_sources"):
                handle[key] = np.arange(3)
        table.to_csv(layout.band_power_trials(subject="H01", stream="dss", lock=lock), sep="\t", index=False)
        for condition in ("Fast", "Slow"):
            rows = np.flatnonzero(table["condition"] == condition)
            part = DerivativeLayout(fsaverage_root, task=project.task).band_power_part(
                subject="H01", run="1", condition=condition, stream="dss", band="alpha", space="fsaverage")
            part.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(part, "a") as handle:
                handle[f"{lock}/power"] = power[rows, 0]
                handle[f"{lock}/times"] = times[lock]

    band_power_means(project, "H01", stream="dss", locks=["go", "decision"])
    band_power_means_fsaverage(project, "H01", stream="dss", band="alpha", locks=["go", "decision"],
                               fsaverage_root=fsaverage_root)

    for lock in ("go", "decision"):
        with h5py.File(layout.band_power_means(subject="H01", stream="dss", lock=lock), "r") as regions, \
                h5py.File(DerivativeLayout(fsaverage_root, task=project.task).band_power_means_space(
                    subject="H01", stream="dss", lock=lock, band="alpha", space="fsaverage"), "r") as vertices:
            for key in ("condition_power", "condition_log10", "condition_db",
                        "quantile_power", "quantile_log10", "quantile_db"):
                np.testing.assert_allclose(vertices[key][:], regions[key][:, 0], rtol=1e-5, equal_nan=True)
            for key in ("condition_n", "condition_n_db", "quantile_n", "quantile_n_db", "quantile_dt_ms"):
                np.testing.assert_array_equal(vertices[key][:], regions[key][:])
            np.testing.assert_allclose(vertices["log10_center"][:], regions["log10_center"][0], rtol=1e-6)
            assert vertices["vertices_lh"].size == 2


def test_task_events_place_every_go_token_press_and_feedback():
    import pandas as pd

    from meg_tokens.meg.epoching import TASK_EVENTS, task_events

    trials = pd.DataFrame({
        "tGO": [1000.0, 1000.0], "tTime": [[1200.0, 1400.0, 1500.0, 1520.0, 1700.0], [1200.0, 1400.0]],
        "nTokenDir": [[1, 2, 1, 2, 1], [2, 2]], "tEnterTarget": [1500.0, 0.0], "tTrialEnd": [1700.0, 0.0],
    })
    events, present, covariates, trial = task_events(np.array([10.0, 20.0]), trials, "Fast", sfreq=100.0, first_samp=50)
    by_name = {name: events[events[:, 2] == code, 0].tolist() for name, code in TASK_EVENTS.items()}
    assert by_name["go"] == [1050, 2050]
    assert by_name["token right before press"] == [1070]  # trial start 9 s: +1.2 s
    assert by_name["token left before press"] == [1090, 2070, 2090]  # trial 2 has no press: all before it
    # the token at the press's time gives way to the press, the one at the feedback's to the feedback
    assert by_name["press"] == [1100] and by_name["feedback"] == [1120]
    assert by_name["token after press fast"] == [1102]
    assert "token after press slow" not in present
    place = {name: dict(zip(events[:, 0].tolist(), values.tolist())) for name, values in covariates.items()}
    assert {k: v for k, v in place["place of token right before press"].items() if v} == {1070: 1.0}
    assert {k: v for k, v in place["place of token left before press"].items() if v} == {1090: 2.0, 2070: 1.0, 2090: 2.0}
    assert trial.tolist() == [0] * 6 + [1] * 3


def _events_at(onsets, covariates=None):
    """``task_events``' interface for regression tests: onsets in seconds per event type (codes 1, 2, ...)."""
    names = {code: name for code, name in enumerate(onsets, start=1)}
    times = np.concatenate(list(onsets.values()))
    codes = np.concatenate([np.full(len(v), code) for code, v in zip(names, onsets.values())])
    values = {name: np.asarray(v, float) for name, v in (covariates or {}).items()}
    order = np.argsort(times)

    def at(sfreq, first_samp):
        samples = first_samp + np.round(times[order] * sfreq).astype(int)
        keep = np.r_[True, np.diff(samples) > 0]  # one event per sample, as task_events keeps
        events = np.column_stack([samples[keep], np.zeros(keep.sum(), int), codes[order][keep]])
        return events, {name: code for code, name in names.items()}, {k: v[order][keep] for k, v in values.items()}, order[keep]

    return at


def _smooth_raw(data, sfreq=600.0):
    import mne

    return mne.io.RawArray(data, mne.create_info([f"MLC1{i}" for i in range(len(data))], sfreq, "mag"), verbose=False)


def _response(t, kind):
    """Band-limited responses on -0.1 to +0.3 s."""
    shape = np.sin(2 * np.pi * 5 * t) if kind == "a" else -np.exp(-((t - 0.1) / 0.04) ** 2)
    return shape * np.hanning(t.size) * 1e-12


def test_event_responses_are_estimated_and_taken_out():
    from meg_tokens.meg.band_power import RESPONSE_SFREQ, remove_event_responses

    rng = np.random.default_rng(0)
    sfreq, n = 600.0, 600 * 120
    lags = np.arange(-60, 181)  # -0.1 to +0.3 s
    onsets = {"a": np.arange(60, 114, 0.37), "b": np.arange(61.05, 114, 0.53)}  # on the 10 ms grid
    onsets["b"] = onsets["b"][~np.isin(np.round(onsets["b"] * 100), np.round(onsets["a"] * 100))]  # never together
    clean = rng.normal(size=(2, n)) * 1e-13
    data = clean.copy()
    for kind, times in onsets.items():
        for onset in np.round(times * sfreq).astype(int):
            data[:, onset + lags] += _response(lags / sfreq, kind)

    cleaned, fits = remove_event_responses(_smooth_raw(data), _events_at(onsets), window=(-0.1, 0.3))
    assert fits[0]["a"].info["sfreq"] == RESPONSE_SFREQ
    np.testing.assert_allclose(fits[0]["a"].data[0], _response(np.arange(-10, 31) / RESPONSE_SFREQ, "a"), atol=5e-14)
    assert np.std(cleaned.get_data() - clean) < 0.1 * np.std(clean)


def test_a_response_scaled_by_a_covariate_is_taken_out():
    from meg_tokens.meg.band_power import remove_event_responses

    rng = np.random.default_rng(1)
    sfreq, n = 600.0, 600 * 120
    lags = np.arange(-60, 181)
    times = np.arange(60, 114, 0.37)
    place = rng.integers(1, 10, times.size).astype(float)
    clean = rng.normal(size=(1, n)) * 1e-13
    data = clean.copy()
    for onset, value in zip(np.round(times * sfreq).astype(int), place):
        data[0, onset + lags] += _response(lags / sfreq, "a") + 0.2 * value * _response(lags / sfreq, "b")

    cleaned, fits = remove_event_responses(_smooth_raw(data), _events_at({"a": times}, {"place of a": place}),
                                           window=(-0.1, 0.3))
    np.testing.assert_allclose(fits[0]["place of a"].data[0], 0.2 * _response(np.arange(-10, 31) / 100.0, "b"), atol=5e-14)
    assert np.std(cleaned.get_data() - clean) < 0.1 * np.std(clean)


def test_fitted_on_its_own_events_the_regression_takes_out_noise_and_on_other_folds_it_adds_some():
    import mne

    from meg_tokens.meg.band_power import remove_event_responses

    rng = np.random.default_rng(2)
    noise = mne.filter.filter_data(rng.normal(size=(1, 600 * 60)), 600.0, None, 30.0, verbose=False) * 1e-13
    times = np.arange(1, 58, 0.2)  # no response at all; the fit's band holds all the noise

    in_sample, _ = remove_event_responses(_smooth_raw(noise), _events_at({"a": times}), window=(-0.5, 0.5))
    crossed, fits = remove_event_responses(_smooth_raw(noise), _events_at({"a": times}), n_folds=10, window=(-0.5, 0.5))
    assert len(fits) == 10
    assert np.var(in_sample.get_data()) < 0.99 * np.var(noise) < np.var(noise) < np.var(crossed.get_data())  # 101 lags


def test_the_induced_copy_has_its_own_files_beside_the_first(tmp_path):
    import h5py
    import pandas as pd

    from meg_tokens.core import ProjectConfig
    from meg_tokens.io import DerivativeLayout
    from meg_tokens.workflows.band_power import band_power_means

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    trials = pd.DataFrame({
        "condition": ["Fast"] * 4 + ["Slow"] * 4, "run": [1] * 8, "nTrialIndex": list(range(1, 5)) * 2,
        "trial_class_name": ["easy"] * 8, "choice_side": [1.0] * 8, "dt_ms": np.arange(8.0),
    })
    for variant, level in ((None, 1.0), ("induced", 2.0)):
        path = layout.band_power(subject="H01", stream="dss", lock="go", space=bp.PARCELLATION, variant=variant)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle["power"] = np.full((8, 1, 2, 3), level, np.float32)
            handle["times"] = np.array([-0.2, 0.0, 0.2])
            for key in ("bands", "band_edges_hz", "sources", "n_sources"):
                handle[key] = np.arange(2)
    trials.to_csv(layout.band_power_trials(subject="H01", stream="dss", lock="go"), sep="\t", index=False)

    band_power_means(project, "H01", stream="dss", locks=["go"], induced=True)

    induced = layout.band_power_means(subject="H01", stream="dss", lock="go", variant="induced")
    assert induced.name.endswith("desc-go-induced_powermeans.h5")
    assert not layout.band_power_means(subject="H01", stream="dss", lock="go").exists()
    with h5py.File(induced, "r") as handle:
        assert np.allclose(handle["condition_power"][:][handle["condition_n"][:] > 0], 2.0)


def test_validated_epoch_samples_rejects_out_of_range_indices():
    import pytest

    events = np.array([[100, 0, 1], [150, 0, 1]])
    offsets = np.arange(-10, 11)
    samples = bp.validated_epoch_samples(events, first_samp=80, offsets=offsets, n_times=100)
    assert samples.shape == (2, 21) and samples[0, 0] == 10 and samples[1, -1] == 80

    with pytest.raises(ValueError, match="outside recording span"):
        bp.validated_epoch_samples(events, first_samp=95, offsets=offsets, n_times=100)
    with pytest.raises(ValueError, match="outside recording span"):
        bp.validated_epoch_samples(events, first_samp=80, offsets=offsets, n_times=80)


def _sample_mag_fwd():
    import pytest

    root = mne.datasets.testing.data_path(download=False)
    if not str(root) or not (root / "MEG" / "sample").is_dir():
        pytest.skip("MNE's testing data are not on this machine")
    sample = root / "MEG" / "sample"
    info = mne.io.read_info(sample / "sample_audvis_trunc_raw.fif", verbose=False)
    info = mne.pick_info(info, mne.pick_types(info, meg="mag", exclude=[]))
    info["bads"] = []
    with info._unlock():
        info["projs"] = []
    fwd = mne.pick_channels_forward(
        mne.read_forward_solution(sample / "sample_audvis_trunc-meg-eeg-oct-4-fwd.fif", verbose=False),
        info.ch_names, ordered=True, verbose=False,
    )
    return sample, info, fwd


def test_band_power_matches_mne_apply_inverse_epochs_on_a_mixed_space(tmp_path):
    """Compare the cached matrix path with MNE's per-trial apply_inverse_epochs estimate on a mixed space."""
    import nibabel
    from scipy import sparse

    from meg_tokens.meg.sources import LAMBDA2, METHOD, VOLUME_LABELS, deep_structures, inverse_matrix

    sample, info, fwd = _sample_mag_fwd()
    cov = mne.pick_channels_cov(
        mne.read_cov(sample / "sample_audvis_trunc-cov.fif", verbose=False),
        include=info.ch_names, exclude=[], ordered=True,
    )
    cov = mne.Covariance(cov.data.copy() + 1e-26 * np.eye(len(info.ch_names)), list(info.ch_names), [], [], cov["nfree"])

    lut, _ = mne.read_freesurfer_lut()
    codes = np.zeros((40, 40, 40), dtype=np.int32)
    codes[10:20, 10:20, 10:20], codes[20:30, 10:20, 10:20] = lut["Brain-Stem"], lut["Left-Cerebellum-Cortex"]
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    affine[:3, 3] = -20.0
    aseg_path = tmp_path / "sample" / "mri" / "aseg.mgz"
    aseg_path.parent.mkdir(parents=True)
    nibabel.save(nibabel.MGHImage(codes, affine), aseg_path)
    vol_head = mne.setup_volume_source_space(
        "sample", pos=5.0, mri=str(aseg_path), volume_label=["Brain-Stem", "Left-Cerebellum-Cortex"],
        subjects_dir=tmp_path, single_volume=True, add_interpolator=False, verbose=False,
    )
    vol_head._transform_to("head", fwd["mri_head_t"])

    rng = np.random.default_rng(17)
    n_vol, n_ch = int(vol_head[0]["nuse"]), len(info.ch_names)
    fwd_mixed = fwd.copy()
    fwd_mixed["src"] = mne.SourceSpaces([fwd["src"][0].copy(), fwd["src"][1].copy(), vol_head[0].copy()])
    fwd_mixed["nsource"] = fwd["nsource"] + n_vol
    fwd_mixed["source_rr"] = np.vstack([fwd["source_rr"], vol_head[0]["rr"][vol_head[0]["vertno"]]])
    fwd_mixed["source_nn"] = np.vstack([fwd["source_nn"], np.tile(np.eye(3), (n_vol, 1))])
    full_gain = np.hstack([fwd["sol"]["data"].astype(np.float64), float(np.std(fwd["sol"]["data"])) * rng.standard_normal((n_ch, 3 * n_vol))])
    fwd_mixed["sol"] = {**fwd["sol"], "data": full_gain, "ncol": full_gain.shape[1]}
    fwd_mixed["_orig_sol"] = full_gain.copy()

    inv = mne.minimum_norm.make_inverse_operator(info, fwd_mixed, cov, loose={"surface": 0.2, "volume": 1.0}, depth=0.8, verbose=False)
    prepared = mne.minimum_norm.prepare_inverse_operator(inv, 1, LAMBDA2, METHOD, verbose=False)

    src = inv["src"]
    lh_v, rh_v = src[0]["vertno"], src[1]["vertno"]
    n_cortex = int(lh_v.size + rh_v.size)
    labels = [
        mne.Label(lh_v[:10], hemi="lh", name="L1-lh", subject="sample"),
        mne.Label(rh_v[:12], hemi="rh", name="R1-rh", subject="sample"),
        mne.Label(np.array([999999]), hemi="lh", name="Empty-lh", subject="sample"),
    ]
    structures = deep_structures(src, tmp_path)
    avg, counts = bp.averaging_matrix(src, labels, structures)
    morph_mat = sparse.random(40, n_cortex, density=0.1, random_state=5, format="csr")

    n_times = 120
    z_raw = (rng.standard_normal((n_ch, n_times)) + 1j * rng.standard_normal((n_ch, n_times))) * 1e-12
    raw_c = mne.io.RawArray(z_raw, info.copy(), verbose=False)
    events = np.array([[20, 0, 1], [50, 0, 1], [80, 0, 1]])
    epochs = mne.Epochs(raw_c, events, {"x": 1}, tmin=-0.02, tmax=0.04, baseline=None, preload=True, verbose=False)
    offsets = np.arange(int(round(-0.02 * info["sfreq"])), int(round(0.04 * info["sfreq"])) + 1)
    samples = bp.validated_epoch_samples(events, raw_c.first_samp, offsets, n_times)

    # Per-trial MNE reference: apply_inverse_epochs -> normal projection, 3-axis deep sum, label means, morph.
    stcs = mne.minimum_norm.apply_inverse_epochs(
        epochs, prepared, LAMBDA2, METHOD, pick_ori="vector", prepared=True, verbose=False,
    )
    cortex_p = [
        mne.SourceEstimate(np.abs(s.surface().project("normal", src[:2])[0].data) ** 2,
                           s.surface().vertices, s.tmin, s.tstep, s.subject)
        for s in stcs
    ]
    deep_p = [
        mne.VolSourceEstimate((np.abs(s.volume().data) ** 2).sum(axis=1),
                              s.volume().vertices, s.tmin, s.tstep, s.subject)
        for s in stcs
    ]
    ref_reg_list = mne.extract_label_time_course(cortex_p, labels, src[:2], mode="mean", allow_empty=True, verbose=False)
    ref_deep_list = mne.extract_label_time_course(
        deep_p, (str(aseg_path), list(VOLUME_LABELS)), src[2:], mode="mean", mri_resolution=False,
        allow_empty="ignore", verbose=False,
    )
    empty = np.r_[[len(lbl.restrict(src[:2]).vertices) == 0 for lbl in labels],
                  [structures[name].size == 0 for name in VOLUME_LABELS]]
    ref_regions = np.stack([np.concatenate([r, d]) for r, d in zip(ref_reg_list, ref_deep_list)])
    ref_regions[:, empty, :] = np.nan
    ref_fs = np.stack([morph_mat @ c.data for c in cortex_p])

    names, K, nc, nv = inverse_matrix(info, inv)
    assert nc == n_cortex and nv == n_vol
    z_ordered = raw_c.get_data(picks=names)

    for dtype, reg_tol, fs_tol in ((np.float64, 1e-12, 1e-12), (np.float32, 1e-5, 1e-4)):
        reg_full = bp.matrix_power(K, z_ordered, avg, n_vol=nv, chunk=35, dtype=dtype)
        reg_full[counts == 0] = np.nan
        reg_epochs = reg_full[:, samples].transpose(1, 0, 2)
        np.testing.assert_array_equal(np.isnan(reg_epochs), np.isnan(ref_regions))
        ok = np.isfinite(ref_regions)
        assert np.max(np.abs(reg_epochs[ok] - ref_regions[ok]) / np.abs(ref_regions[ok])) <= reg_tol

        fs_epochs = bp.matrix_power(
            K[:nc], z_ordered[:, samples.ravel()], morph_mat, chunk=35, dtype=dtype,
        ).reshape(morph_mat.shape[0], len(events), offsets.size).transpose(1, 0, 2)
        assert np.max(np.abs(fs_epochs - ref_fs) / np.abs(ref_fs)) <= fs_tol


def test_beamformer_power_run_part_writes_consistent_shapes_for_both_orientations(tmp_path, monkeypatch):
    import h5py
    from meg_tokens.core import ProjectConfig, RunSpec
    from meg_tokens.io import DerivativeLayout, save_sidecar
    from meg_tokens.meg.preprocessing import stream_paths
    from meg_tokens.meg.sources import VOLUME_LABELS, rebuild_metadata
    from meg_tokens.workflows import beamformer_power as bfp

    _, info, fwd_surf = _sample_mag_fwd()
    with info._unlock():
        info["sfreq"] = 600.0

    n_vol, n_ch = 3, len(info.ch_names)
    vol_rr = np.array([[0.01, 0.01, 0.01], [-0.01, 0.01, 0.01], [0.0, -0.02, 0.0]])
    vol_space = mne.setup_volume_source_space(
        pos={"rr": vol_rr, "nn": np.tile([0.0, 0.0, 1.0], (n_vol, 1))}, verbose=False,
    )[0]
    vol_space["coord_frame"], vol_space["subject_his_id"] = fwd_surf["src"][0]["coord_frame"], "sample"
    rng = np.random.default_rng(7)
    fwd = fwd_surf.copy()
    fwd["src"] = mne.SourceSpaces([fwd_surf["src"][0].copy(), fwd_surf["src"][1].copy(), vol_space])
    fwd["nsource"] = fwd_surf["nsource"] + n_vol
    fwd["source_rr"] = np.vstack([fwd_surf["source_rr"], vol_rr])
    fwd["source_nn"] = np.vstack([fwd_surf["source_nn"], np.tile(np.eye(3), (n_vol, 1))])
    fwd["sol"] = {**fwd_surf["sol"], "data": np.hstack([fwd_surf["sol"]["data"], rng.standard_normal((n_ch, 3 * n_vol)) * 1e-12])}
    fwd["sol"]["ncol"] = fwd["sol"]["data"].shape[1]
    fwd["_orig_sol"] = fwd["sol"]["data"].copy()

    out_root = tmp_path / "REBUILD"
    (tmp_path / "IRM").mkdir()
    project = ProjectConfig(data_root=tmp_path, subjects_dir=tmp_path / "IRM", task="tokens")
    layout, out_layout = DerivativeLayout(project.bids_root, task="tokens"), DerivativeLayout(out_root, task="tokens")
    run, entities = RunSpec(subject="H01", run="1", condition="Fast"), dict(subject="H01", run="1", condition="Fast")

    n_times = 2400
    cleaned_data = rng.standard_normal((n_ch, n_times)) * 1e-12
    raw = mne.io.RawArray(cleaned_data, info.copy(), verbose=False)
    raw.add_channels([mne.io.RawArray(np.zeros((1, n_times)), mne.create_info(["HLC0011"], 600.0, ["misc"]), verbose=False)], force_update_info=True)
    spaths = stream_paths(layout, "H01", "Fast", "1", "dss")
    spaths["cleaned"].parent.mkdir(parents=True, exist_ok=True)
    raw.save(spaths["cleaned"], overwrite=True, verbose=False)
    mne.io.RawArray(np.zeros((n_ch, n_times)), info.copy(), verbose=False).save(spaths["artifact"], overwrite=True, verbose=False)
    spaths["sidecar"].write_text(f'{{"rank": {n_ch}}}', encoding="utf-8")

    epochs = mne.Epochs(raw, np.array([[600, 0, 1], [1200, 0, 1]]), {"go": 1}, tmin=-0.5, tmax=1.0, baseline=None, preload=True, verbose=False)
    ep_path = layout.epochs(**entities, alignment="go", stream="dss")
    ep_path.parent.mkdir(parents=True, exist_ok=True)
    epochs.save(ep_path, overwrite=True, verbose=False)

    meta = rebuild_metadata()
    fwd_out = out_layout.forward(**entities)
    fwd_out.parent.mkdir(parents=True, exist_ok=True)
    mne.write_forward_solution(fwd_out, fwd, overwrite=True, verbose=False)
    save_sidecar(fwd_out, meta)
    cov_out = out_layout.band_noise_cov(subject="H01", band="beta")
    mne.Covariance(np.eye(n_ch) * 1e-24, info.ch_names, [], [], 500).save(cov_out, overwrite=True, verbose=False)
    save_sidecar(cov_out, meta)
    data_cov = mne.Covariance(cleaned_data @ cleaned_data.T / n_times, info.ch_names, [], [], n_times)

    two_labels = [mne.Label(fwd["src"][0]["vertno"][:8], hemi="lh", name="L_4_ROI-lh", subject="sample"),
                  mne.Label(fwd["src"][1]["vertno"][:8], hemi="rh", name="R_4_ROI-rh", subject="sample")]
    monkeypatch.setattr(bfp, "morph_map", lambda *a, **k: None)
    monkeypatch.setattr(bfp, "hcp_labels", lambda *a, **k: two_labels)
    monkeypatch.setattr(bfp, "deep_structures", lambda *a, **k: {n: (np.array([0, 1]) if i == 0 else np.array([], dtype=int)) for i, n in enumerate(VOLUME_LABELS)})

    for pick_ori, expected_n in (("max-power", 2 + len(VOLUME_LABELS)), ("normal", 2)):
        written = bfp.run_part(project, run, stream="dss", band="beta", shared=data_cov, locks=("go",),
                               source_root=out_root, output_root=out_root, reg=0.05, pick_ori=pick_ori)
        assert written is not None and written.is_file()
        with h5py.File(written, "r") as handle:
            assert len(handle["sources"]) == len(handle["n_sources"]) == handle["go/power"].shape[1] == expected_n
