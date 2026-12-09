"""What the cleaning does to the data, measured: the checks behind the report's MEG figures
(``docs/meg.md``, Checks).

    line noise          raw recording, ZapLine as the trunk applies it, MNE's default notch
    clean spectra       raw, trunk, each stream, outside the same marks
    artifact-locked     averages locked to R peaks, blinks and saccades against random times

Functions take MNE objects and arrays and return arrays; where files are found and written is the
workflow's (``workflows/checks.py``).
"""

from __future__ import annotations

import mne
import numpy as np

from meg_tokens.meg.preprocessing import LINE_FREQ, LINE_HARMONICS

LINE_RANGE = (50.0, 130.0)
LINE_SEGMENT_S = 10.0  # 0.1 Hz resolution, fine enough to see a notch's width
SPECTRUM_RANGE = (1.0, 150.0)
SPECTRUM_SEGMENT_S = 2.0
LOCKED_WINDOW = (-0.5, 0.8)
# The two lowest occipital rows and the two lower midline sensors, where tonic neck muscle shows.
RIM = (
    "MLO41",
    "MLO42",
    "MLO43",
    "MLO44",
    "MRO41",
    "MRO42",
    "MRO43",
    "MRO44",
    "MLO51",
    "MLO52",
    "MLO53",
    "MRO51",
    "MRO52",
    "MRO53",
    "MZO02",
    "MZO03",
)
# Tonic neck muscle criterion on stored trunk spectra (40-100 Hz rim minus median sensor):
# the nine sit at 5.60-14.67 dB (H01 lowest at 5.60 dB) and the next subject (H31) at 4.30 dB.
TONIC_MUSCLE_BAND = (40.0, 100.0)
TONIC_MUSCLE_THRESHOLD_DB = 5.0


def tonic_muscle_mask(freqs: np.ndarray, rim: np.ndarray, median: np.ndarray) -> np.ndarray:
    """Boolean mask of subjects whose occipital rim exceeds the median sensor at 40-100 Hz above the threshold."""
    in_band = (freqs >= TONIC_MUSCLE_BAND[0]) & (freqs <= TONIC_MUSCLE_BAND[1])
    return (10.0 * (rim - median))[..., in_band].mean(axis=-1) > TONIC_MUSCLE_THRESHOLD_DB


def rim_index(names: list[str]) -> np.ndarray:
    """Positions of the occipital-rim sensors among ``names``; CTF names carry a suffix (``MLO41-4408``)."""
    return np.asarray(mne.pick_channels_regexp(names, f"^({'|'.join(RIM)})"), dtype=int)


def line_noise(raw: mne.io.BaseRaw) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Magnetometer spectra around the line and its harmonics: the recording as given, after ZapLine as the
    trunk applies it, and after MNE's default notch at the same frequencies (Welch, 0.1 Hz)."""
    from mne_denoise.zapline import ZapLine

    sfreq = raw.info["sfreq"]
    versions = {
        "raw": raw,
        "zapline": ZapLine(
            sfreq=sfreq, line_freq=LINE_FREQ, n_harmonics=LINE_HARMONICS
        ).fit_transform(raw.copy()),
        "notch": raw.copy().notch_filter(
            LINE_FREQ * np.arange(1, LINE_HARMONICS + 1), picks="mag", verbose=False
        ),
    }
    spectra, freqs = {}, None
    for label, version in versions.items():
        spectrum = version.compute_psd(
            method="welch",
            picks="mag",
            fmin=LINE_RANGE[0],
            fmax=LINE_RANGE[1],
            n_fft=int(LINE_SEGMENT_S * sfreq),
            verbose=False,
        )
        spectra[label], freqs = spectrum.get_data(), spectrum.freqs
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
            record[f"qa_{version}_peak_attenuation_db_{line:.0f}"] = float(
                np.median(peak_attenuation_db(freqs, raw, after, line, bandwidth=0.5))
            )
            record[f"qa_{version}_surround_ratio_{line:.0f}"] = float(
                np.median(noise_surround_ratio(freqs, after, line, peak_bw=0.5, surround_bw=2.0))
            )
        record[f"qa_{version}_distortion_db"] = float(
            np.median(
                below_noise_distortion_db(
                    freqs,
                    raw,
                    after,
                    exclude_freq=LINE_FREQ,
                    exclude_bw=1.0,
                    fmin=LINE_RANGE[0],
                    fmax=LINE_RANGE[1],
                    n_harmonics=LINE_HARMONICS - 1,
                )
            )
        )
    return record


def clean_spectra(versions: dict[str, mne.io.BaseRaw]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Magnetometer spectra of each version outside its BAD marks (Welch, 2 s segments), on one frequency
    grid: the versions must share their rate."""
    spectra, freqs = {}, None
    for label, version in versions.items():
        spectrum = version.compute_psd(
            method="welch",
            picks="mag",
            fmin=SPECTRUM_RANGE[0],
            fmax=SPECTRUM_RANGE[1],
            n_fft=int(SPECTRUM_SEGMENT_S * version.info["sfreq"]),
            reject_by_annotation=True,
            verbose=False,
        )
        if freqs is not None and not np.array_equal(freqs, spectrum.freqs):
            raise ValueError(f"{label}: frequencies differ from the other versions'")
        spectra[label], freqs = spectrum.get_data(), spectrum.freqs
    return freqs, spectra


def random_times(n_times: int, sfreq: float, count: int, seed: int) -> np.ndarray:
    """``count`` distinct samples at which a whole locked window fits, sorted."""
    first, last = int(-LOCKED_WINDOW[0] * sfreq), n_times - int(LOCKED_WINDOW[1] * sfreq)
    return np.sort(
        np.random.default_rng(seed).choice(np.arange(first, last), size=count, replace=False)
    )


def artifact_locked(
    versions: dict[str, mne.io.BaseRaw],
    events: dict[str, np.ndarray],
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
            array = np.column_stack(
                [samples + version.first_samp, np.zeros_like(samples), np.ones_like(samples)]
            )
            epochs = mne.Epochs(
                version,
                array,
                tmin=LOCKED_WINDOW[0],
                tmax=LOCKED_WINDOW[1],
                baseline=None,
                picks="mag",
                reject_by_annotation=True,
                preload=True,
                verbose=False,
            )
            kept[f"{kind}/{label}"] = len(epochs)
            if len(epochs):
                courses[f"{kind}/{label}"] = np.sqrt(
                    (epochs.get_data().mean(axis=0) ** 2).mean(axis=0)
                )
    return times, courses, kept
