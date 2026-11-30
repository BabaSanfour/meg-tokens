"""What the cleaning and the inverse do to the data, measured: the checks behind the report's MEG figures
(``docs/meg.md``, Checks).

    line noise          raw recording, ZapLine as the trunk applies it, MNE's default notch
    clean spectra       raw, trunk, each stream, outside the same marks
    artifact-locked     averages locked to R peaks, blinks and saccades against random times
    token flicker       the 1 s before the press (tokens every 200 ms) against the 1 s before the first token
    inverse variants    resolution, visual response, motor lateralisation of each way of applying the inverse

Functions take MNE objects and arrays and return arrays; where files are found and written is the
workflow's (``workflows/checks.py``).
"""

from __future__ import annotations

import json

import mne
import numpy as np
import pandas as pd

from meg_tokens.meg.preprocessing import LINE_FREQ, LINE_HARMONICS

LINE_RANGE = (50.0, 130.0)
LINE_SEGMENT_S = 10.0  # 0.1 Hz resolution, fine enough to see a notch's width
SPECTRUM_RANGE = (1.0, 150.0)
SPECTRUM_SEGMENT_S = 2.0
LOCKED_WINDOW = (-0.5, 0.8)
# The two lowest occipital rows and the two lower midline sensors, where tonic neck muscle shows.
RIM = ("MLO41", "MLO42", "MLO43", "MLO44", "MRO41", "MRO42", "MRO43", "MRO44",
       "MLO51", "MLO52", "MLO53", "MRO51", "MRO52", "MRO53", "MZO02", "MZO03")
FLICKER_WINDOW_S = 1.0
FLICKER_RANGE = (1.0, 45.0)
FLICKER_BANDWIDTH = 2.0
TOKEN_INTERVAL_MS = 200.0
# The nine with tonic neck muscle (meg.md §4, Preprocessing): rim over the median sensor above 6 dB at 40-100 Hz.
TONIC_MUSCLE_SUBJECTS = ("H01", "H02", "H03", "H04", "H16", "H18", "H21", "H24", "H29")
# Ways of applying the stored inverse: method at lambda2 (1/9 is the preprint's code), and the LCMV filters.
INVERSE_VARIANTS = ("sLORETA@1", "sLORETA@1/9", "dSPM@1", "dSPM@1/9", "eLORETA@1", "MNE@1", "LCMV")
VARIANT_LAMBDA2 = {"1": 1.0, "1/9": 1.0 / 9.0}
OCCIPITAL = ("lateraloccipital", "lingual", "cuneus", "pericalcarine")
MOTOR = ("precentral", "postcentral")
VISUAL_WINDOW = (0.08, 0.2)
VISUAL_TOP = 0.05
BETA = (16.0, 24.0)
BETA_WINDOW = (-0.5, 0.0)
FIELD_WINDOW = (-0.1, 0.1)


def _magnetometers(info: mne.Info) -> np.ndarray:
    """Every magnetometer, bad or not: the checks' rows follow ``magnetometer_names``."""
    return mne.pick_types(info, meg="mag", ref_meg=False, exclude=[])


def magnetometer_names(info: mne.Info) -> list[str]:
    return [info.ch_names[pick] for pick in _magnetometers(info)]


def rim_index(names: list[str]) -> np.ndarray:
    """Positions of the occipital-rim sensors among ``names``; CTF names carry a suffix (``MLO41-4408``)."""
    return np.array([i for i, name in enumerate(names) if name.startswith(RIM)], dtype=int)


def line_noise(raw: mne.io.BaseRaw) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Magnetometer spectra around the line and its harmonics: the recording as given, after ZapLine as the
    trunk applies it, and after MNE's default notch at the same frequencies (Welch, 0.1 Hz)."""
    from mne_denoise.zapline import ZapLine

    sfreq = raw.info["sfreq"]
    versions = {
        "raw": raw,
        "zapline": ZapLine(sfreq=sfreq, line_freq=LINE_FREQ, n_harmonics=LINE_HARMONICS).fit_transform(raw.copy()),
        "notch": raw.copy().notch_filter(LINE_FREQ * np.arange(1, LINE_HARMONICS + 1), picks=_magnetometers(raw.info),
                                         verbose=False),
    }
    spectra, freqs = {}, None
    for label, version in versions.items():
        psd, freqs = mne.time_frequency.psd_array_welch(
            version.get_data(picks=_magnetometers(version.info)), sfreq, fmin=LINE_RANGE[0], fmax=LINE_RANGE[1],
            n_fft=int(LINE_SEGMENT_S * sfreq), verbose=False)
        spectra[label] = psd
    return freqs, spectra


def line_noise_qa(freqs: np.ndarray, spectra: dict[str, np.ndarray]) -> dict[str, float]:
    """mne-denoise's standard line-noise numbers for ZapLine and the notch against the raw recording, median
    over magnetometers: attenuation of the 60 and 120 Hz peaks, the peak over its surround after cleaning,
    and the mean absolute change elsewhere in the line range (1 Hz either side of each line excluded)."""
    from mne_denoise.qa import below_noise_distortion_db, noise_surround_ratio, peak_attenuation_db

    raw = spectra["raw"]
    record = {}
    for version in ("zapline", "notch"):
        after = spectra[version]
        for harmonic in range(1, LINE_HARMONICS + 1):
            line = LINE_FREQ * harmonic
            record[f"qa_{version}_peak_attenuation_db_{line:.0f}"] = float(np.median(
                peak_attenuation_db(freqs, raw, after, line, bandwidth=0.5)))
            record[f"qa_{version}_surround_ratio_{line:.0f}"] = float(np.median(
                noise_surround_ratio(freqs, after, line, peak_bw=0.5, surround_bw=2.0)))
        record[f"qa_{version}_distortion_db"] = float(np.median(below_noise_distortion_db(
            freqs, raw, after, exclude_freq=LINE_FREQ, exclude_bw=1.0, fmin=LINE_RANGE[0], fmax=LINE_RANGE[1],
            n_harmonics=LINE_HARMONICS - 1)))
    return record


def clean_spectra(versions: dict[str, mne.io.BaseRaw]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Magnetometer spectra of each version outside its BAD marks (Welch, 2 s segments), on one frequency
    grid: the versions must share their rate."""
    spectra, freqs = {}, None
    for label, version in versions.items():
        spectrum = version.compute_psd(method="welch", picks=_magnetometers(version.info),
                                       fmin=SPECTRUM_RANGE[0], fmax=SPECTRUM_RANGE[1],
                                       n_fft=int(SPECTRUM_SEGMENT_S * version.info["sfreq"]),
                                       reject_by_annotation=True, verbose=False)
        if freqs is not None and not np.array_equal(freqs, spectrum.freqs):
            raise ValueError(f"{label}: frequencies differ from the other versions'")
        spectra[label], freqs = spectrum.get_data(exclude=()), spectrum.freqs  # a spectrum drops bads unless told
    return freqs, spectra


def random_times(n_times: int, sfreq: float, count: int, seed: int) -> np.ndarray:
    """``count`` distinct samples at which a whole locked window fits, sorted."""
    first, last = int(-LOCKED_WINDOW[0] * sfreq), n_times - int(LOCKED_WINDOW[1] * sfreq)
    return np.sort(np.random.default_rng(seed).choice(np.arange(first, last), size=count, replace=False))


def artifact_locked(
    versions: dict[str, mne.io.BaseRaw], events: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, int]]:
    """The root mean square over magnetometers of each version's average locked to each event kind (samples
    from the recording's start); windows touching a BAD mark of that version are dropped. Returns the times,
    and the courses and kept counts keyed ``"{kind}/{version}"``. The versions must share their rate; give
    them the same marks to compare them over the same windows."""
    sfreq = next(iter(versions.values())).info["sfreq"]
    times = np.arange(round(LOCKED_WINDOW[0] * sfreq), round(LOCKED_WINDOW[1] * sfreq) + 1) / sfreq
    courses, kept = {}, {}
    for kind, samples in events.items():
        samples = np.asarray(samples, dtype=int)
        for label, version in versions.items():
            kept[f"{kind}/{label}"] = 0
            if not samples.size:
                continue
            array = np.column_stack([samples + version.first_samp, np.zeros_like(samples), np.ones_like(samples)])
            epochs = mne.Epochs(version, array, tmin=LOCKED_WINDOW[0], tmax=LOCKED_WINDOW[1], baseline=None,
                                picks=_magnetometers(version.info), reject_by_annotation=True, preload=True,
                                verbose=False)
            kept[f"{kind}/{label}"] = len(epochs)
            if len(epochs):
                courses[f"{kind}/{label}"] = np.sqrt((epochs.get_data().mean(axis=0) ** 2).mean(axis=0))
    return times, courses, kept


def token_windows(metadata: pd.DataFrame, token_times: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
    """Onsets (s, from the recording's start) of 1 s windows: before the first token (no tokens, the go cue
    inside), and before the press in trials whose tokens jumped every 200 ms through that second.

    ``token_times`` holds each trial's token times (ms from the trial's start, the task log's ``tTime``),
    keyed by ``nTrialIndex``; the metadata gives the go cue's place in the recording and the press.
    """
    windows = {"no_tokens": [], "tokens": []}
    for row in metadata.itertuples():
        times = token_times.get(row.nTrialIndex)
        if times is None or times.size < 2 or not np.isfinite(row.tEnterTarget):
            continue
        start = row.go_onset_s - row.tGO / 1000
        first, press = times[0] / 1000, row.tEnterTarget / 1000
        windows["no_tokens"].append(start + first - FLICKER_WINDOW_S)
        before = times[(times / 1000 >= press - FLICKER_WINDOW_S - 0.2) & (times / 1000 <= press)]
        if press - first >= FLICKER_WINDOW_S and before.size >= 5 and np.allclose(np.diff(before), TOKEN_INTERVAL_MS, atol=5):
            windows["tokens"].append(start + press - FLICKER_WINDOW_S)
    return {key: np.array(value) for key, value in windows.items()}


def parse_token_times(behavior: pd.DataFrame) -> dict[int, np.ndarray]:
    """Each logged trial's token times, ms from its start, keyed by ``nTrialIndex``."""
    return {int(row.nTrialIndex): np.array(json.loads(row.tTime), dtype=float)
            for row in behavior.itertuples() if isinstance(row.tTime, str)}


def window_spectra(raw: mne.io.BaseRaw, onsets: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Summed magnetometer spectra of 1 s windows at ``onsets`` (multitaper, 2 Hz bandwidth), windows touching
    a BAD mark dropped: the frequencies, the sum and the count."""
    if not onsets.size:
        return np.array([]), np.zeros(0), 0
    sfreq = raw.info["sfreq"]
    events = np.column_stack([raw.first_samp + np.round(onsets * sfreq).astype(int),
                              np.zeros(onsets.size, int), np.ones(onsets.size, int)])
    epochs = mne.Epochs(raw, events, tmin=0, tmax=FLICKER_WINDOW_S - 1 / sfreq, baseline=None, picks=_magnetometers(raw.info),
                        reject_by_annotation=True, preload=True, verbose=False)
    if not len(epochs):
        return np.array([]), np.zeros(0), 0
    spectrum = epochs.compute_psd(method="multitaper", fmin=FLICKER_RANGE[0], fmax=FLICKER_RANGE[1],
                                  bandwidth=FLICKER_BANDWIDTH, verbose=False)
    return spectrum.freqs, spectrum.get_data(exclude=()).sum(axis=0), len(epochs)


def label_mask(src: mne.SourceSpaces, labels: dict[str, mne.Label], names: tuple[str, ...], hemis=("lh", "rh")) -> np.ndarray:
    """Cortical sources (left then right hemisphere, as the source space orders them) inside the named
    ``aparc`` regions of the given hemispheres."""
    mask = np.zeros(src[0]["nuse"] + src[1]["nuse"], dtype=bool)
    offsets = {"lh": 0, "rh": src[0]["nuse"]}
    for hemi in hemis:
        space = src[0 if hemi == "lh" else 1]
        for name in names:
            mask[offsets[hemi] + np.flatnonzero(np.isin(space["vertno"], labels[f"{name}-{hemi}"].vertices))] = True
    return mask


def resolution(estimate: np.ndarray, gain: np.ndarray, src: mne.SourceSpaces) -> dict[str, float]:
    """Median point-spread and cross-talk peak error and spatial deviation on the cortex, in mm.

    ``estimate`` is the cortex's rows of a variant's matrix (sources x 3 x sensors), ``gain`` the cortical
    sources' leadfield along their normals (sensors x sources); the resolution matrix is the magnitude of
    each estimate's three components, so the measure does not depend on the axes. MNE's
    ``resolution_metrics`` reports centimetres.
    """
    matrix = np.sqrt(sum((estimate[:, axis, :] @ gain) ** 2 for axis in range(3)))
    cortex = mne.SourceSpaces([src[0], src[1]])
    scores = {}
    for function in ("psf", "ctf"):
        for metric in ("peak_err", "sd_ext"):
            values = mne.minimum_norm.resolution_metrics(matrix, cortex, function=function, metric=metric, verbose=False)
            scores[f"{function}_{metric}_mm"] = float(np.median(values.data[:, 0]) * 10)
    return scores


def visual_share(estimate: np.ndarray, go: mne.Evoked, occipital: np.ndarray) -> float:
    """The share of the cortex's strongest 5 % of sources 80-200 ms after the go cue that lie in occipital
    cortex; ``go`` on the variant's sensors, baseline-corrected."""
    window = (go.times >= VISUAL_WINDOW[0]) & (go.times <= VISUAL_WINDOW[1])
    amplitude = np.sqrt(((estimate @ go.data[:, window]) ** 2).sum(axis=1)).mean(axis=1)
    return float(occipital[amplitude >= np.quantile(amplitude, 1 - VISUAL_TOP)].mean())


def motor_lateralisation(
    estimate: np.ndarray, epochs: mne.BaseEpochs, motor: dict[str, np.ndarray], side_column: str = "choice_side",
) -> tuple[float | None, float | None]:
    """Pre- and postcentral cortex, contralateral against ipsilateral to the hand (side 1 the right):
    16-24 Hz power over the 0.5 s before the press, (ipsi - contra) / (ipsi + contra), and the press-locked
    average's magnitude over -0.1 to +0.1 s, (contra - ipsi) / (contra + ipsi); each hand separately (five
    trials at least), then averaged. ``epochs`` are press-locked, on the variant's sensors."""
    beta, field = [], []
    for side, (contra, ipsi) in ((1, ("lh", "rh")), (2, ("rh", "lh"))):
        hand = epochs[epochs.metadata[side_column] == side]
        if len(hand) < 5:
            continue
        before = (hand.times >= BETA_WINDOW[0]) & (hand.times <= BETA_WINDOW[1])
        analytic = hand.copy().filter(*BETA, verbose=False).apply_hilbert(verbose=False).get_data()[:, :, before]
        power = np.zeros(estimate.shape[0])
        for trial in analytic:
            power += sum((np.abs(estimate[:, axis, :] @ trial) ** 2).mean(axis=1) for axis in range(3))
        power /= len(hand)
        beta.append((power[motor[ipsi]].mean() - power[motor[contra]].mean())
                    / (power[motor[ipsi]].mean() + power[motor[contra]].mean()))
        around = (hand.times >= FIELD_WINDOW[0]) & (hand.times <= FIELD_WINDOW[1])
        size = np.sqrt(((estimate @ hand.average().data[:, around]) ** 2).sum(axis=1)).mean(axis=1)
        field.append((size[motor[contra]].mean() - size[motor[ipsi]].mean())
                     / (size[motor[contra]].mean() + size[motor[ipsi]].mean()))
    return (float(np.mean(beta)) if beta else None), (float(np.mean(field)) if field else None)


__all__ = [
    "LINE_RANGE", "SPECTRUM_RANGE", "TONIC_MUSCLE_SUBJECTS", "LOCKED_WINDOW", "RIM", "INVERSE_VARIANTS", "VARIANT_LAMBDA2", "OCCIPITAL", "MOTOR",
    "magnetometer_names", "rim_index", "line_noise", "line_noise_qa", "clean_spectra", "random_times", "artifact_locked",
    "token_windows", "parse_token_times", "window_spectra", "label_mask", "resolution", "visual_share",
    "motor_lateralisation",
]
