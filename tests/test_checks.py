import json
from types import SimpleNamespace

import mne
import numpy as np
import pytest

from meg_tokens.meg.checks import (
    LOCKED_WINDOW,
    artifact_locked,
    clean_spectra,
    line_noise,
    random_times,
    rim_index,
    tonic_muscle_mask,
)


def _raw(data: np.ndarray, sfreq: float, names=None) -> mne.io.RawArray:
    names = names or [f"MLC{i:02d}" for i in range(data.shape[0])]
    return mne.io.RawArray(data, mne.create_info(names, sfreq, "mag"), verbose=False)


def _marked(data: np.ndarray, sfreq: float, onset: float) -> mne.io.RawArray:
    raw = _raw(data, sfreq)
    raw.set_annotations(mne.Annotations(onset, 4.0, "BAD_muscle"))
    return raw


def _strict_json(path):
    def refuse(constant):
        raise ValueError(f"{path.name} holds {constant}, which JSON does not allow")

    return json.loads(path.read_text(), parse_constant=refuse)


def test_zapline_leaves_the_line_near_the_floor_where_a_notch_cuts_a_hole():
    pytest.importorskip("mne_denoise")
    sfreq, rng = 1200.0, np.random.default_rng(0)
    times = np.arange(int(60 * sfreq)) / sfreq
    line = np.sin(2 * np.pi * 60 * times) + 0.5 * np.sin(2 * np.pi * 120 * times)
    data = 1e-13 * rng.normal(size=(12, times.size)) + 1e-14 * rng.normal(size=(12, 1)) * line
    freqs, spectra = line_noise(_raw(data, sfreq))
    at, floor = np.argmin(np.abs(freqs - 60)), (np.abs(freqs - 60) > 1) & (np.abs(freqs - 60) < 4)
    level = {
        k: 10 * np.log10(np.median(v[:, at]) / np.median(v[:, floor])) for k, v in spectra.items()
    }
    assert level["raw"] > 10  # the line stands well above the floor, as in the recordings
    assert abs(level["zapline"]) < 3  # ZapLine takes it to the floor
    assert level["notch"] < -10  # the notch takes the floor with it


def test_clean_spectra_leave_out_what_the_marks_cover():
    sfreq, rng = 600.0, np.random.default_rng(1)
    clean = 1e-13 * rng.normal(size=(3, int(40 * sfreq)))
    burst = clean.copy()
    burst[:, int(10 * sfreq) : int(14 * sfreq)] += 1e-10 * rng.normal(size=(3, int(4 * sfreq)))
    marked = _raw(burst, sfreq)
    marked.set_annotations(mne.Annotations(10.0, 4.0, "BAD_muscle"))
    freqs, spectra = clean_spectra({"clean": _raw(clean, sfreq), "marked": marked})
    np.testing.assert_allclose(np.median(spectra["marked"]), np.median(spectra["clean"]), rtol=0.2)


def test_random_times_are_distinct_and_leave_room_for_the_window():
    times = random_times(6000, 600.0, 500, seed=3)
    assert len(np.unique(times)) == 500 and np.all(np.diff(times) > 0)
    assert times.min() >= 300 and times.max() <= 6000 - 480


def test_an_average_locked_to_an_artifact_stands_above_one_locked_to_random_times():
    sfreq, rng = 600.0, np.random.default_rng(2)
    data = 1e-13 * rng.normal(size=(4, int(120 * sfreq)))
    events = np.arange(int(2 * sfreq), data.shape[1] - int(2 * sfreq), int(1.0 * sfreq))
    for sample in events:
        data[:, sample : sample + 30] += 2e-12 * np.hanning(30)
    raw = _raw(data, sfreq)
    times, courses, kept = artifact_locked(
        {"trunk": raw},
        {"beat": events, "random": random_times(raw.n_times, sfreq, events.size, 0)},
    )
    assert kept == {"beat/trunk": events.size, "random/trunk": events.size}
    peak = np.argmin(np.abs(times - 0.025))
    assert courses["beat/trunk"][peak] > 10 * courses["random/trunk"][peak]


def test_rim_sensors_are_found_by_their_name_whatever_the_suffix():
    assert rim_index(["MLC11-4408", "MLO41-4408", "MZO02-4408", "MRO53-4408"]).tolist() == [1, 2, 3]


def test_tonic_muscle_mask_separates_subjects_above_5_db_in_40_to_100_hz():
    freqs = np.arange(1.0, 150.0, 1.0)
    median = np.zeros((3, freqs.size))
    rim = np.zeros((3, freqs.size))
    in_band = (freqs >= 40.0) & (freqs <= 100.0)
    rim[0, in_band] = 0.56  # +5.6 dB in 40-100 Hz -> tonic muscle
    rim[1, in_band] = 0.50  # exactly +5.0 dB -> not strictly above threshold
    rim[2, ~in_band] = 2.0  # +20 dB outside 40-100 Hz -> ignored
    assert tonic_muscle_mask(freqs, rim, median).tolist() == [True, False, False]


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
    times, courses, kept = artifact_locked(
        {"trunk": raw}, {"ecg": np.array([], int), "random": np.array([6000])}
    )
    assert times[0] == LOCKED_WINDOW[0] and np.isclose(times[-1], LOCKED_WINDOW[1])
    assert courses == {} and kept == {"ecg/trunk": 0, "random/trunk": 0}


def test_cleaning_checks_compare_every_version_over_the_union_of_the_streams_marks(
    tmp_path, monkeypatch
):
    h5py = pytest.importorskip("h5py")
    from meg_tokens.core import ProjectConfig
    from meg_tokens.workflows import checks as workflow

    sfreq, rng = 600.0, np.random.default_rng(6)
    data = 1e-13 * rng.normal(size=(3, int(60 * sfreq)))
    data[:, int(30 * sfreq) : int(34 * sfreq)] *= 1e3  # a burst only the ICA stream marked
    files = {}
    for stream, onset in (("dss", 10.0), ("ica", 30.0)):
        for kind, values in (("cleaned", data), ("artifact", np.zeros_like(data))):
            raw = _marked(values, sfreq, onset)
            files.setdefault(stream, {})[kind] = tmp_path / f"{stream}_{kind}_raw.fif"
            raw.save(files[stream][kind], verbose=False)
    beats = np.arange(int(2 * sfreq), int(55 * sfreq), int(1.0 * sfreq))
    monkeypatch.setattr(
        workflow,
        "raw_meg_sessions",
        lambda *a, **k: [(SimpleNamespace(condition="Fast", run=1), None)],
    )
    monkeypatch.setattr(
        workflow, "raw_meg_path", lambda *a, **k: SimpleNamespace(fpath=tmp_path / "staged.ds")
    )
    monkeypatch.setattr(workflow, "read_staged_raw", lambda path: (_raw(data.copy(), sfreq), 3))
    monkeypatch.setattr(
        workflow,
        "line_noise",
        lambda raw: (np.arange(2.0), {k: np.ones((3, 2)) for k in ("raw", "zapline", "notch")}),
    )
    monkeypatch.setattr(workflow, "line_noise_qa", lambda freqs, spectra: {})
    monkeypatch.setattr(
        workflow, "stream_paths", lambda layout, subject, condition, run, stream: files[stream]
    )
    monkeypatch.setattr(workflow, "artifact_events", lambda raw: {"ecg": beats})

    result = workflow.cleaning_checks(ProjectConfig(data_root=tmp_path), "H01")

    (path,) = result.outputs
    assert not path.with_name(path.name + ".partial").exists()
    with h5py.File(path, "r") as handle:
        group = handle["Fast1"]
        for version in ("trunk", "dss", "ica"):
            np.testing.assert_allclose(
                group[f"spectrum_{version}"][:], group["spectrum_raw"][:], rtol=1e-5
            )
            assert group.attrs[f"kept_ecg_{version}"] == group.attrs["kept_ecg_trunk"] < beats.size
        assert group.attrs["kept_random_dss"] == group.attrs["kept_random_ica"]


def test_the_cohort_summary_survives_a_kind_no_subject_has(cohort_checks):
    project, layout = cohort_checks
    from meg_tokens.io.contract import sidecar_path
    from meg_tokens.workflows.checks import checks_group

    checks_group(project, subjects=["H05", "H06"])

    sidecar = _strict_json(
        sidecar_path(layout.checks(subject="group", check="cleaning", extension=".h5"))
    )
    numbers = sidecar["numbers"]
    assert sidecar["tonic_muscle_subjects"] == []
    assert "line" not in numbers
    assert numbers["artifact_peak_db"]["ecg"] is None
    assert numbers["artifact_peak_db"]["blink"]["dss"] == 0.0
    assert numbers["stream_change_db"]["median_dss_alpha"] == {"the_23": 0.0, "the_nine": None}


def test_line_noise_qa_reports_a_removed_peak_as_attenuation_and_leaves_other_frequencies():
    pytest.importorskip("mne_denoise")
    from meg_tokens.meg.checks import line_noise_qa

    freqs = np.arange(50.0, 130.0, 0.1)
    raw = np.ones((3, freqs.size))
    for line in (60.0, 120.0):
        raw[:, np.abs(freqs - line) < 0.15] = 100.0
    clean = np.ones_like(raw)
    record = line_noise_qa(freqs, {"raw": raw, "zapline": clean, "notch": clean})
    assert (
        record["qa_zapline_peak_attenuation_db_60"] > 19
        and record["qa_zapline_distortion_db"] < 1e-9
    )


def test_checks_group_summarizes_line_qa_across_subjects_and_skips_missing_subjects(cohort_checks):
    h5py = pytest.importorskip("h5py")
    from meg_tokens.io.contract import sidecar_path
    from meg_tokens.workflows.checks import checks_group

    project, layout = cohort_checks
    # Add a second run to H05 and populate qa_* attrs on H05 (two runs, mean 20.0) and H06 (one run, 26.0),
    # plus a third subject H07 without any qa_* attrs to verify it is excluded from the median and n_subjects.
    h05_path = layout.checks(subject="H05", check="cleaning")
    with h5py.File(h05_path, "a") as handle:
        handle.copy("Fast1", "Slow1")
        handle["Fast1"].attrs["qa_zapline_peak_attenuation_db_60"] = 18.0
        handle["Slow1"].attrs["qa_zapline_peak_attenuation_db_60"] = 22.0
        handle["Fast1"].attrs["qa_zapline_distortion_db"] = 0.01
        handle["Slow1"].attrs["qa_zapline_distortion_db"] = 0.03
    h06_path = layout.checks(subject="H06", check="cleaning")
    with h5py.File(h06_path, "a") as handle:
        handle["Fast1"].attrs["qa_zapline_peak_attenuation_db_60"] = 26.0
        handle["Fast1"].attrs["qa_zapline_distortion_db"] = 0.05
    h07_path = layout.checks(subject="H07", check="cleaning")
    h07_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(h06_path, "r") as src, h5py.File(h07_path, "w") as dst:
        src.copy("Fast1", dst)
        for key in list(dst["Fast1"].attrs):
            if key.startswith("qa_"):
                del dst["Fast1"].attrs[key]

    checks_group(project, subjects=["H05", "H06", "H07"])

    sidecar = _strict_json(
        sidecar_path(layout.checks(subject="group", check="cleaning", extension=".h5"))
    )
    line_qa = sidecar["numbers"]["line_qa"]
    assert line_qa["qa_zapline_peak_attenuation_db_60"] == {"median": 23.0, "n_subjects": 2}
    assert line_qa["qa_zapline_distortion_db"] == {"median": 0.035, "n_subjects": 2}
