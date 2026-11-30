import mne
import numpy as np
import pandas as pd
import pytest

from meg_tokens.meg.checks import (
    LOCKED_WINDOW, artifact_locked, clean_spectra, line_noise, motor_lateralisation, random_times, rim_index, token_windows,
    visual_share, window_spectra,
)


def _raw(data: np.ndarray, sfreq: float, names=None) -> mne.io.RawArray:
    names = names or [f"MLC{i:02d}" for i in range(data.shape[0])]
    return mne.io.RawArray(data, mne.create_info(names, sfreq, "mag"), verbose=False)


def test_zapline_leaves_the_line_near_the_floor_where_a_notch_cuts_a_hole():
    pytest.importorskip("mne_denoise")
    sfreq, rng = 1200.0, np.random.default_rng(0)
    times = np.arange(int(60 * sfreq)) / sfreq
    line = np.sin(2 * np.pi * 60 * times) + 0.5 * np.sin(2 * np.pi * 120 * times)
    data = 1e-13 * rng.normal(size=(12, times.size)) + 1e-14 * rng.normal(size=(12, 1)) * line
    freqs, spectra = line_noise(_raw(data, sfreq))
    at, floor = np.argmin(np.abs(freqs - 60)), (np.abs(freqs - 60) > 1) & (np.abs(freqs - 60) < 4)
    level = {k: 10 * np.log10(np.median(v[:, at]) / np.median(v[:, floor])) for k, v in spectra.items()}
    assert level["raw"] > 10  # the line stands well above the floor, as in the recordings
    assert abs(level["zapline"]) < 3  # ZapLine takes it to the floor
    assert level["notch"] < -10  # the notch takes the floor with it


def test_clean_spectra_leave_out_what_the_marks_cover():
    sfreq, rng = 600.0, np.random.default_rng(1)
    clean = 1e-13 * rng.normal(size=(3, int(40 * sfreq)))
    burst = clean.copy()
    burst[:, int(10 * sfreq):int(14 * sfreq)] += 1e-10 * rng.normal(size=(3, int(4 * sfreq)))
    marked = _raw(burst, sfreq)
    marked.set_annotations(mne.Annotations(10.0, 4.0, "BAD_muscle"))
    freqs, spectra = clean_spectra({"clean": _raw(clean, sfreq), "marked": marked})
    np.testing.assert_allclose(np.median(spectra["marked"]), np.median(spectra["clean"]), rtol=0.2)


def test_a_sensor_marked_bad_keeps_its_row_in_every_measure():
    sfreq, rng = 600.0, np.random.default_rng(7)
    data = 1e-13 * rng.normal(size=(4, int(30 * sfreq)))
    marked, unmarked = _raw(data, sfreq), _raw(data, sfreq)
    marked.info["bads"] = ["MLC01"]
    events = {"beat": np.arange(int(2 * sfreq), int(25 * sfreq), int(sfreq))}
    for measure in (lambda raw: clean_spectra({"v": raw})[1]["v"],
                    lambda raw: artifact_locked({"v": raw}, events)[1]["beat/v"],
                    lambda raw: window_spectra(raw, np.array([2.0, 5.0]))[1]):
        np.testing.assert_array_equal(measure(marked), measure(unmarked))
    assert clean_spectra({"v": marked})[1]["v"].shape[0] == 4


def test_random_times_are_distinct_and_leave_room_for_the_window():
    times = random_times(6000, 600.0, 500, seed=3)
    assert len(np.unique(times)) == 500 and np.all(np.diff(times) > 0)
    assert times.min() >= 300 and times.max() <= 6000 - 480


def test_an_average_locked_to_an_artifact_stands_above_one_locked_to_random_times():
    sfreq, rng = 600.0, np.random.default_rng(2)
    data = 1e-13 * rng.normal(size=(4, int(120 * sfreq)))
    events = np.arange(int(2 * sfreq), data.shape[1] - int(2 * sfreq), int(1.0 * sfreq))
    for sample in events:
        data[:, sample:sample + 30] += 2e-12 * np.hanning(30)
    raw = _raw(data, sfreq)
    times, courses, kept = artifact_locked({"trunk": raw}, {"beat": events, "random": random_times(raw.n_times, sfreq, events.size, 0)})
    assert kept == {"beat/trunk": events.size, "random/trunk": events.size}
    peak = np.argmin(np.abs(times - 0.025))
    assert courses["beat/trunk"][peak] > 10 * courses["random/trunk"][peak]


def test_token_windows_take_the_second_before_the_first_token_and_before_a_press_amid_tokens():
    metadata = pd.DataFrame({"nTrialIndex": [1, 2], "go_onset_s": [10.0, 20.0], "tGO": [500.0, 500.0],
                             "tEnterTarget": [2214.0 + 500, 900.0]})
    tokens = {1: 714.0 + 200 * np.arange(15), 2: 714.0 + 200 * np.arange(15)}
    windows = token_windows(metadata, tokens)
    # trial start is the go cue minus tGO; the first token 714 ms into the trial
    np.testing.assert_allclose(windows["no_tokens"], [10.0 - 0.5 + 0.714 - 1.0, 20.0 - 0.5 + 0.714 - 1.0])
    # only the first trial pressed a full second after its first token, amid 200 ms tokens
    np.testing.assert_allclose(windows["tokens"], [10.0 - 0.5 + 2.714 - 1.0])


def test_rim_sensors_are_found_by_their_name_whatever_the_suffix():
    assert rim_index(["MLC11-4408", "MLO41-4408", "MZO02-4408", "MRO53-4408"]).tolist() == [1, 2, 3]


def _two_sensor_estimate() -> np.ndarray:
    """Four sources: 0-1 read sensor 0, 2-3 sensor 1, along the first axis."""
    estimate = np.zeros((4, 3, 2))
    estimate[[0, 1], 0, 0] = 1.0
    estimate[[2, 3], 0, 1] = 1.0
    return estimate


def test_the_visual_share_counts_the_strongest_sources_inside_occipital_cortex():
    info = mne.create_info(["MLO11", "MRF11"], 600.0, "mag")
    times = np.arange(-120, 300) / 600.0
    data = np.zeros((2, times.size))
    data[0, (times > 0.08) & (times < 0.2)] = 1e-12  # the occipital sensor responds
    go = mne.EvokedArray(data, info, tmin=times[0], verbose=False)
    estimate = _two_sensor_estimate()
    assert visual_share(estimate, go, np.array([True, True, False, False])) == 1.0
    assert visual_share(estimate, go, np.array([False, False, True, True])) == 0.0


def test_motor_lateralisation_is_positive_when_the_hemisphere_opposite_the_hand_desynchronises():
    sfreq, rng = 600.0, np.random.default_rng(4)
    info = mne.create_info(["MLC11", "MRC11"], sfreq, "mag")
    times = np.arange(-900, 1201) / sfreq
    trials, sides = [], []
    for side in (1, 2):  # 1: right hand, left hemisphere contralateral
        for _ in range(10):
            beta = np.sin(2 * np.pi * 20 * times + rng.uniform(0, 2 * np.pi))
            left, right = (0.3, 1.0) if side == 1 else (1.0, 0.3)
            noise = 1e-14 * rng.normal(size=(2, times.size))
            trials.append(1e-12 * np.vstack([left * beta, right * beta]) + noise)
            sides.append(side)
    epochs = mne.EpochsArray(np.array(trials), info, tmin=times[0], verbose=False,
                             metadata=pd.DataFrame({"choice_side": sides}))
    motor = {"lh": np.array([True, True, False, False]), "rh": np.array([False, False, True, True])}
    beta, _ = motor_lateralisation(_two_sensor_estimate(), epochs, motor)
    assert beta > 0.5


def _marked(data: np.ndarray, sfreq: float, onset: float) -> mne.io.RawArray:
    raw = _raw(data, sfreq)
    raw.set_annotations(mne.Annotations(onset, 4.0, "BAD_muscle"))
    return raw


def test_locked_counts_are_kept_per_version_and_match_once_the_versions_share_their_marks():
    sfreq, rng = 600.0, np.random.default_rng(5)
    data = 1e-13 * rng.normal(size=(3, int(60 * sfreq)))
    events = np.arange(int(2 * sfreq), int(55 * sfreq), int(1.5 * sfreq))
    first, second = _marked(data, sfreq, 10.0), _marked(data, sfreq, 30.0)
    first.set_annotations(first.annotations + mne.Annotations(40.0, 4.0, "BAD_muscle"))
    _, _, kept = artifact_locked({"dss": first, "ica": second}, {"beat": events})
    assert kept["beat/dss"] < kept["beat/ica"]  # each version's own marks drop its own windows

    marks = first.annotations + second.annotations
    versions = {"dss": first.set_annotations(marks), "ica": second.set_annotations(marks)}
    _, courses, kept = artifact_locked(versions, {"beat": events})
    assert kept["beat/dss"] == kept["beat/ica"]
    np.testing.assert_array_equal(courses["beat/dss"], courses["beat/ica"])
    _, spectra = clean_spectra(versions)
    np.testing.assert_array_equal(spectra["dss"], spectra["ica"])


def test_locked_times_are_the_window_even_when_no_epoch_survives():
    sfreq = 600.0
    raw = _marked(np.zeros((2, int(20 * sfreq))), sfreq, 0.0)
    raw.set_annotations(mne.Annotations(0.0, 20.0, "BAD_muscle"))
    times, courses, kept = artifact_locked({"trunk": raw}, {"ecg": np.array([], int), "random": np.array([6000])})
    assert times[0] == LOCKED_WINDOW[0] and np.isclose(times[-1], LOCKED_WINDOW[1])
    assert courses == {} and kept == {"ecg/trunk": 0, "random/trunk": 0}


def test_cleaning_checks_compare_every_version_over_the_union_of_the_streams_marks(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    from types import SimpleNamespace

    from meg_tokens.core import ProjectConfig
    from meg_tokens.workflows import checks as workflow

    sfreq, rng = 600.0, np.random.default_rng(6)
    data = 1e-13 * rng.normal(size=(3, int(60 * sfreq)))
    data[:, int(30 * sfreq):int(34 * sfreq)] *= 1e3  # a burst only the ICA stream marked
    files = {}
    for stream, onset in (("dss", 10.0), ("ica", 30.0)):
        for kind, values in (("cleaned", data), ("artifact", np.zeros_like(data))):
            raw = _marked(values, sfreq, onset)
            files.setdefault(stream, {})[kind] = tmp_path / f"{stream}_{kind}_raw.fif"
            raw.save(files[stream][kind], verbose=False)
    beats = np.arange(int(2 * sfreq), int(55 * sfreq), int(1.0 * sfreq))
    monkeypatch.setattr(workflow, "raw_meg_sessions", lambda *a, **k: [(SimpleNamespace(condition="Fast", run=1), None)])
    monkeypatch.setattr(workflow, "raw_meg_path", lambda *a, **k: tmp_path / "staged.ds")
    monkeypatch.setattr(workflow, "read_staged_raw", lambda path: (_raw(data.copy(), sfreq), 3))
    monkeypatch.setattr(workflow, "line_noise", lambda raw: (np.arange(2.0), {k: np.ones((3, 2)) for k in ("raw", "zapline", "notch")}))
    monkeypatch.setattr(workflow, "stream_paths", lambda layout, subject, condition, run, stream: files[stream])
    monkeypatch.setattr(workflow, "artifact_events", lambda raw: {"ecg": beats})

    result = workflow.cleaning_checks(ProjectConfig(data_root=tmp_path), "H01")

    path, = result.outputs
    assert not path.with_name(path.name + ".partial").exists()
    with h5py.File(path, "r") as handle:
        group = handle["Fast1"]
        for version in ("trunk", "dss", "ica"):
            np.testing.assert_allclose(group[f"spectrum_{version}"][:], group["spectrum_raw"][:], rtol=1e-5)
            assert group.attrs[f"kept_ecg_{version}"] == group.attrs["kept_ecg_trunk"] < beats.size
        assert group.attrs["kept_random_dss"] == group.attrs["kept_random_ica"]


def cohort_checks(tmp_path, *, old_schema=False):
    """Two subjects' check files, neither of the nine with tonic muscle: five R peaks each (fewer than a curve
    needs) and no crossfit windows for H05. Returns the project and its layout."""
    h5py = pytest.importorskip("h5py")
    from meg_tokens.core import ProjectConfig
    from meg_tokens.io import DerivativeLayout, save_table
    from meg_tokens.meg.checks import INVERSE_VARIANTS
    from meg_tokens.workflows.checks import FLICKER_VERSIONS, LOCKED_KINDS

    project = ProjectConfig(data_root=tmp_path)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    line_freqs, freqs, times = np.arange(50.0, 130.0, 0.1), np.arange(1.0, 150.0, 0.5), np.linspace(-0.5, 0.8, 27)
    flicker_freqs = np.arange(1.0, 45.0, 0.5)
    for subject in ("H05", "H06"):
        path = layout.checks(subject=subject, check="cleaning")
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            group = handle.create_group("Fast1")
            for name, values in {"line_freqs": line_freqs, "freqs": freqs, "locked_times": times, "rim": np.array([0]),
                                 **{f"line_{v}": np.ones((3, line_freqs.size)) for v in ("raw", "zapline", "notch")},
                                 **{f"spectrum_{v}": np.ones((3, freqs.size)) for v in ("raw", "trunk", "dss", "ica")},
                                 **{f"locked/{k}/{v}": np.ones(times.size) for k in LOCKED_KINDS for v in ("trunk", "dss", "ica")},
                                 }.items():
                group[name] = values
            if old_schema:
                group.attrs.update({f"kept_{k}": 20 for k in LOCKED_KINDS})
            else:
                group.attrs.update({f"kept_{k}_{v}": 5 if k == "ecg" else 20 for k in LOCKED_KINDS
                                    for v in ("trunk", "dss", "ica")})
        for stream in ("dss", "ica"):
            with h5py.File(layout.checks(subject=subject, check="flicker", stream=stream), "w") as handle:
                handle["freqs"] = flicker_freqs
                for version in FLICKER_VERSIONS:
                    if subject == "H05" and version == "crossfit":
                        continue  # no window survived
                    handle[f"{version}/tokens"] = np.full((3, flicker_freqs.size), 2.0)
                    handle[f"{version}/no_tokens"] = np.ones((3, flicker_freqs.size))
            rows = [{"subject": subject, "condition": "Fast", "run": "1", "stream": stream, "variant": variant,
                     "psf_peak_err_mm": 1.0, "psf_sd_ext_mm": 1.0, "ctf_peak_err_mm": 1.0, "ctf_sd_ext_mm": 1.0,
                     "visual_share": 0.1, "occipital_chance": 0.08, "motor_beta_li": 0.05, "motor_field_li": 0.3,
                     "own:Left-Caudate": 0.2, "cortex:Left-Caudate": 0.5} for variant in INVERSE_VARIANTS]
            save_table(layout.checks(subject=subject, check="inverses", stream=stream, extension=".tsv"), pd.DataFrame(rows))
    return project, layout


def _strict_json(path):
    import json

    def refuse(constant):
        raise ValueError(f"{path.name} holds {constant}, which JSON does not allow")

    return json.loads(path.read_text(), parse_constant=refuse)


def test_the_cohort_summary_survives_a_kind_no_subject_has_and_a_missing_flicker_version(tmp_path):
    project, layout = cohort_checks(tmp_path)  # skips without h5py
    from meg_tokens.io.contract import sidecar_path
    from meg_tokens.workflows.checks import checks_group

    checks_group(project, subjects=["H05", "H06"])

    sidecars = {check: _strict_json(sidecar_path(layout.checks(subject="group", check=check, extension=extension)))
                for check, extension in (("cleaning", ".h5"), ("flicker", ".h5"), ("inverses", ".tsv"))}
    numbers = sidecars["cleaning"]["numbers"]
    assert numbers["artifact_peak_db"]["ecg"] is None
    assert numbers["artifact_peak_db"]["blink"]["dss"] == 0.0
    assert numbers["stream_change_db"]["median_dss_alpha"] == {"the_23": 0.0, "the_nine": None}
    flicker = sidecars["flicker"]["excess_over_neighbours"]
    assert flicker["crossfit_dss_5hz"]["n"] == 1 and flicker["crossfit_dss_5hz"]["t"] is None
    assert flicker["original_dss_5hz"]["n"] == 2


def test_the_cohort_summary_refuses_cleaning_checks_kept_per_kind_only(tmp_path):
    project, _ = cohort_checks(tmp_path, old_schema=True)  # skips without h5py
    from meg_tokens.workflows.checks import checks_group

    with pytest.raises(ValueError, match="rerun `meg checks --check cleaning`"):
        checks_group(project, subjects=["H05", "H06"])


def test_an_identity_resolution_matrix_has_no_peak_error_or_spread():
    from meg_tokens.meg.checks import resolution

    root = mne.datasets.testing.data_path(download=False)
    path = root / "MEG" / "sample" / "sample_audvis_trunc-meg-eeg-oct-4-meg-inv.fif" if str(root) else None
    if path is None or not path.is_file():
        pytest.skip("MNE's testing data are not on this machine")
    src = mne.minimum_norm.read_inverse_operator(path, verbose=False)["src"]
    n = src[0]["nuse"] + src[1]["nuse"]
    estimate = np.zeros((n, 3, n))
    estimate[:, 1, :] = np.eye(n)  # any one axis: the measure takes the magnitude
    scores = resolution(estimate, np.eye(n), src)
    assert scores == {"psf_peak_err_mm": 0.0, "psf_sd_ext_mm": 0.0, "ctf_peak_err_mm": 0.0, "ctf_sd_ext_mm": 0.0}


def test_a_label_mask_orders_the_left_hemisphere_first():
    from meg_tokens.meg.checks import label_mask

    src = [{"nuse": 3, "vertno": np.array([1, 5, 9])}, {"nuse": 2, "vertno": np.array([2, 4])}]
    labels = {"precentral-lh": mne.Label(np.array([5, 9, 30]), hemi="lh"),
              "precentral-rh": mne.Label(np.array([2]), hemi="rh")}
    assert label_mask(src, labels, ("precentral",)).tolist() == [False, True, True, True, False]
    assert label_mask(src, labels, ("precentral",), hemis=("rh",)).tolist() == [False, False, False, True, False]


def test_window_spectra_sum_the_windows_the_marks_leave():
    from meg_tokens.meg.checks import FLICKER_RANGE, window_spectra

    sfreq = 600.0
    times = np.arange(int(30 * sfreq)) / sfreq
    raw = _marked(1e-12 * np.tile(np.sin(2 * np.pi * 10 * times), (2, 1)), sfreq, 20.0)
    freqs, total, n = window_spectra(raw, np.array([2.0, 5.0, 20.5]))  # the last inside the mark
    assert n == 2 and total.shape == (2, freqs.size)
    assert FLICKER_RANGE[0] <= freqs[0] and freqs[-1] <= FLICKER_RANGE[1]
    assert abs(freqs[total.mean(axis=0).argmax()] - 10.0) <= 1.0
    empty = window_spectra(raw, np.array([]))
    assert empty[0].size == 0 and empty[2] == 0


def test_token_times_are_read_per_logged_trial():
    from meg_tokens.meg.checks import parse_token_times

    behavior = pd.DataFrame({"nTrialIndex": [3, 4, 5], "tTime": ["[714, 914.5]", np.nan, "[]"]})
    parsed = parse_token_times(behavior)
    assert list(parsed) == [3, 5]
    np.testing.assert_array_equal(parsed[3], [714.0, 914.5])
    assert parsed[5].size == 0


def test_the_check_files_are_where_the_data_contract_puts_them(tmp_path):
    from meg_tokens.io import DerivativeLayout

    layout = DerivativeLayout(tmp_path, task="tokens")
    found = [layout.checks(subject="H01", check="cleaning"),
             layout.checks(subject="H01", check="flicker", stream="dss"),
             layout.checks(subject="H01", check="inverses", stream="dss", extension=".tsv"),
             layout.checks(subject="group", check="flicker"),
             layout.checks(subject="group", check="inverses", extension=".tsv"),
             layout.checks_figure(view="linenoise", extension=".pdf")]
    assert [str(path.relative_to(tmp_path)) for path in found] == [
        "derivatives/sub-H01/meg/sub-H01_task-tokens_desc-cleaning_checks.h5",
        "derivatives/sub-H01/meg/sub-H01_task-tokens_proc-dss_desc-flicker_checks.h5",
        "derivatives/sub-H01/meg/sub-H01_task-tokens_proc-dss_desc-inverses_checks.tsv",
        "derivatives/sub-group/meg/sub-group_task-tokens_desc-flicker_checks.h5",
        "derivatives/sub-group/meg/sub-group_task-tokens_desc-inverses_checks.tsv",
        "derivatives/sub-group/fig/sub-group_task-tokens_desc-checks-linenoise_meg.pdf",
    ]


def test_line_noise_qa_reports_a_removed_peak_as_attenuation_and_leaves_other_frequencies():
    pytest.importorskip("mne_denoise")
    from meg_tokens.meg.checks import line_noise_qa

    freqs = np.arange(50.0, 130.0, 0.1)
    raw = np.ones((3, freqs.size))
    for line in (60.0, 120.0):
        raw[:, np.abs(freqs - line) < 0.15] = 100.0
    clean = np.ones_like(raw)
    record = line_noise_qa(freqs, {"raw": raw, "zapline": clean, "notch": clean})
    assert record["qa_zapline_peak_attenuation_db_60"] > 19 and record["qa_zapline_distortion_db"] < 1e-9
