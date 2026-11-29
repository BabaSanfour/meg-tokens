import mne
import numpy as np
import pandas as pd

from meg_tokens.meg.checks import (
    artifact_locked, clean_spectra, line_noise, motor_lateralisation, random_times, rim_index, token_windows,
    visual_share,
)


def _raw(data: np.ndarray, sfreq: float, names=None) -> mne.io.RawArray:
    names = names or [f"MLC{i:02d}" for i in range(data.shape[0])]
    return mne.io.RawArray(data, mne.create_info(names, sfreq, "mag"), verbose=False)


def test_zapline_leaves_the_line_near_the_floor_where_a_notch_cuts_a_hole():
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
    assert kept == {"beat": events.size, "random": events.size}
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
