"""Sensor spectra per subject, and the cohort's band choice from their spectral peaks (meg.md §2, Bands)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import h5py
import mne
import numpy as np
from specparam import SpectralGroupModel
from specparam.sim.gen import gen_aperiodic

from meg_tokens.analysis.bands import (
    FOOOF_SETTINGS,
    band_at,
    bands_above,
    line_sweep,
    peak_shares,
    resampled_bands,
)
from meg_tokens.core import BandChoiceConfig, ProjectConfig, WorkflowResult
from meg_tokens.core.constants import BAND_CHOICE_MIN_R2, BANDS, DEFAULT_FIT_LOCK
from meg_tokens.io import DerivativeLayout, require_file, save_sidecar
from meg_tokens.meg.meg_bids import epoched_meg_runs, staged_subjects

SPECTRAL_FMIN = 1.0
SPECTRAL_FMAX = 90.0
SPECTRAL_N_FFT = 1200
SPECTRAL_N_OVERLAP = 600

BAND_CHOICE_FMIN = 1.0
BAND_CHOICE_FMAX = 35.0
BAND_CHOICE_BIN_HZ = 1.0
BAND_CHOICE_N_RESAMPLES = 2000

# The lines of the sweep, in multiples of the histogram's mean bin.
SWEEP_LINES = np.linspace(0.5, 2.0, 61)


def sensor_spectra(
    project: ProjectConfig,
    subject: str,
    *,
    stream: str,
    lock: str = DEFAULT_FIT_LOCK,
    output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """One subject's magnetometer spectra around one lock, trial-averaged over every Fast and Slow run.

    Welch's method (MNE's ``epochs.compute_psd``) on every kept epoch's whole
    analysis window; one HDF5 file with ``psd`` (magnetometers x frequencies),
    ``freqs``, ``channels`` and ``n_epochs``.
    """
    layout = DerivativeLayout(project.bids_root, task=project.task)
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    total, count, freqs, channels, inputs = 0.0, 0, None, None, []
    n_fft, n_overlap = SPECTRAL_N_FFT, SPECTRAL_N_OVERLAP
    for _, path in epoched_meg_runs(layout, subject, alignment=lock, stream=stream):
        epochs = mne.read_epochs(path, preload=True, verbose=False)
        if len(epochs) == 0:
            continue
        n_fft = min(SPECTRAL_N_FFT, epochs.times.size)
        n_overlap = min(SPECTRAL_N_OVERLAP, max(0, n_fft - 1))
        spectrum = epochs.compute_psd(
            method="welch",
            fmin=SPECTRAL_FMIN,
            fmax=SPECTRAL_FMAX,
            n_fft=n_fft,
            n_overlap=n_overlap,
            picks="mag",
            verbose=False,
        )
        if channels is not None and spectrum.ch_names != channels:
            raise ValueError(f"{path.name}: magnetometers differ from the subject's other runs")
        psd, freqs = spectrum.get_data(), spectrum.freqs
        total, count, channels = total + psd.sum(axis=0), count + psd.shape[0], spectrum.ch_names
        inputs.append(path)
    if not count:
        raise FileNotFoundError(f"{subject} {stream}: no kept {lock} epochs")

    path = destination.sensor_spectra(subject=subject, stream=stream, lock=lock)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("psd", data=total / count)
        handle.create_dataset("freqs", data=freqs)
        handle.create_dataset("channels", data=np.array(channels, dtype="S"))
        handle.create_dataset("n_epochs", data=count)
    save_sidecar(path, {
        "stage": "sensor_spectra", "subject": subject, "stream": stream, "lock": lock,
        "method": "welch", "fmin_hz": SPECTRAL_FMIN, "fmax_hz": SPECTRAL_FMAX, "n_fft": n_fft,
        "n_overlap": n_overlap, "resolution_hz": float(freqs[1] - freqs[0]), "n_epochs": count,
        "n_runs": len(inputs), "inputs": [str(p) for p in inputs],
    })
    return WorkflowResult(
        stage="sensor_spectra",
        outputs=(path,),
        settings={
            "subject": subject, "stream": stream, "lock": lock,
            "fmin": SPECTRAL_FMIN, "fmax": SPECTRAL_FMAX,
            "n_fft": n_fft, "n_overlap": n_overlap,
        },
    )


def band_choice(
    project: ProjectConfig,
    *,
    stream: str,
    settings: BandChoiceConfig = BandChoiceConfig(),
    subjects: Optional[Sequence[str]] = None,
    output_root: Optional[str | Path] = None,
    ensure_spectra: bool = False,
    n_resamples: int = BAND_CHOICE_N_RESAMPLES,
    min_r2: float = BAND_CHOICE_MIN_R2,
) -> WorkflowResult:
    """Cohort frequency-band selection from sensor spectral peaks via specparam.

    One specparam model of every subject's magnetometer spectra (FOOOF's
    defaults, ``settings.aperiodic``), saved as specparam's own JSON (its
    report is drawn from it), and one HDF5 file of what the figures read:
    each subject's power above the aperiodic fit (``periodic``, subjects x
    ``freqs``) and its 95 % interval over resampled subjects; each subject's
    peaks per bin (``shares``, subjects x bins between ``edges``) and its
    interval; the bands above the mean bin (``bands``, NaN where none holds a
    canonical band's centre), their edges in each resample (``bands_resampled``)
    and their 95 % intervals (``bands_interval``, bands x 2 x 2); which bins
    lie above each line of the sweep (``sweep``, ``lines`` x bins); and per
    spectrum the ``exponent``, ``r2`` and ``subject``.
    """
    layout = DerivativeLayout(project.bids_root, task=project.task)
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    selected = list(subjects or staged_subjects(project.bids_root))
    spectra, owner, inputs, freqs = [], [], [], None
    for index, subject in enumerate(selected):
        candidate = destination.sensor_spectra(subject=subject, stream=stream, lock=settings.lock)
        if not candidate.is_file():
            candidate = layout.sensor_spectra(subject=subject, stream=stream, lock=settings.lock)
        if not candidate.is_file() and ensure_spectra:
            sensor_spectra(
                project,
                subject,
                stream=stream,
                lock=settings.lock,
                output_root=output_root,
            )
            candidate = destination.sensor_spectra(subject=subject, stream=stream, lock=settings.lock)
        path = require_file(
            candidate,
            purpose=f"{subject} {stream} sensor spectra",
        )
        with h5py.File(path, "r") as handle:
            spectra.append(handle["psd"][:])
            freqs = handle["freqs"][:]
        owner.append(np.full(spectra[-1].shape[0], index))
        inputs.append(path)
    spectra, owner = np.concatenate(spectra), np.concatenate(owner)

    model = SpectralGroupModel(aperiodic_mode=settings.aperiodic, verbose=False, **FOOOF_SETTINGS)
    model.fit(freqs, spectra, [BAND_CHOICE_FMIN, BAND_CHOICE_FMAX])
    peaks = model.results.get_params("peak")  # centre frequency, power, bandwidth, spectrum
    centre, peak_owner = peaks[:, 0], owner[peaks[:, 3].astype(int)]
    aperiodic = model.get_params("aperiodic")
    r2, error = model.results.get_metrics("gof", "rsquared"), model.results.get_metrics("error", "mae")
    n = len(selected)

    periodic = model.data.power_spectra - np.array(
        [gen_aperiodic(model.data.freqs, settings.aperiodic, params) for params in aperiodic]
    )
    periodic = np.stack([periodic[owner == s].mean(axis=0) for s in range(n)])
    edges = np.arange(BAND_CHOICE_FMIN, BAND_CHOICE_FMAX + BAND_CHOICE_BIN_HZ / 2, BAND_CHOICE_BIN_HZ)
    shares = peak_shares(centre, peak_owner, n, edges)
    reference_bands = {
        name: band for name, band in BANDS.items() if band[1] <= BAND_CHOICE_FMAX
    }
    resamples = np.random.default_rng(0).integers(0, n, (n_resamples, n))
    resampled_shares, resampled = resampled_bands(shares, edges, reference_bands, resamples)
    found = bands_above(shares.mean(axis=0), edges, shares.mean())
    chosen = np.array([band_at(found, band) or (np.nan, np.nan) for band in reference_bands.values()])
    bands_resampled = np.stack([resampled[name] for name in reference_bands])
    bands_interval = np.full((len(reference_bands), 2, 2), np.nan)
    for i, draws in enumerate(bands_resampled):
        finite = draws[np.all(np.isfinite(draws), axis=1)]
        if finite.size:
            bands_interval[i] = np.percentile(finite, [2.5, 97.5], axis=0).T

    model_path = destination.band_choice(stream=stream, lock=settings.lock, aperiodic=settings.aperiodic,
                                         suffix="specparam", extension=".json")
    path = destination.band_choice(stream=stream, lock=settings.lock, aperiodic=settings.aperiodic,
                                   suffix="bands", extension=".h5")
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path.name, str(model_path.parent), save_results=True, save_settings=True)
    with h5py.File(path, "w") as handle:
        for name, data in {
            "freqs": model.data.freqs, "periodic": periodic,
            "periodic_interval": np.percentile(np.stack([periodic[p].mean(axis=0) for p in resamples]),
                                               [2.5, 97.5], axis=0),
            "edges": edges, "shares": shares, "shares_interval": np.percentile(resampled_shares, [2.5, 97.5], axis=0),
            "bands": chosen, "bands_resampled": bands_resampled, "bands_interval": bands_interval,
            "reference_bands": np.array(list(reference_bands.values())), "lines": SWEEP_LINES,
            "sweep": line_sweep(shares.mean(axis=0), SWEEP_LINES), "exponent": aperiodic[:, -1], "r2": r2,
            "error": error, "subject": owner,
        }.items():
            handle.create_dataset(name, data=data)
        handle.create_dataset("band_names", data=np.array(list(reference_bands), dtype="S"))
        handle.create_dataset("subjects", data=np.array(selected, dtype="S"))

    resolved = {
        "lock": settings.lock,
        "fmin": BAND_CHOICE_FMIN,
        "fmax": BAND_CHOICE_FMAX,
        "aperiodic": settings.aperiodic,
        "bin_hz": BAND_CHOICE_BIN_HZ,
        "n_resamples": n_resamples,
        "min_r2": min_r2,
    }
    save_sidecar(path, {
        "stage": "band_choice", "stream": stream, **resolved, "specparam": {
            **{k: (str(v) if k == "max_n_peaks" else v) for k, v in FOOOF_SETTINGS.items()},
            "aperiodic_mode": settings.aperiodic},
        "subjects": selected, "n_spectra": int(spectra.shape[0]), "n_peaks": int(centre.size),
        "peaks_per_spectrum": round(centre.size / spectra.shape[0], 2),
        "exponent_range": [round(float(aperiodic[:, -1].min()), 3), round(float(aperiodic[:, -1].max()), 3)],
        "r2_range": [round(float(r2.min()), 3), round(float(r2.max()), 3)],
        "spectra_below_min_r2": int((r2 < min_r2).sum()),
        "bands_above_mean_bin": [list(band) for band in found],
        "bands": {name: {"reference": list(band), "here": None if np.isnan(edge[0]) else edge.tolist(),
                         "lower_edge_95": None if np.isnan(ci[0, 0]) else ci[0].round(1).tolist(),
                         "upper_edge_95": None if np.isnan(ci[1, 0]) else ci[1].round(1).tolist(),
                         "resamples_without": round(float(np.isnan(resampled[name][:, 0]).mean()), 3)}
                  for (name, band), edge, ci in zip(reference_bands.items(), chosen, bands_interval)},
        "resamples_theta_alpha_one_band": round(float(np.mean(np.all(resampled["theta"] == resampled["alpha"], axis=1))), 3)
        if {"theta", "alpha"} <= set(resampled) else None,
        "model": str(model_path), "inputs": [str(p) for p in inputs],
    })
    return WorkflowResult(
        stage="band_choice",
        outputs=(model_path, path),
        settings={"stream": stream, "subjects": selected, **resolved},
    )
