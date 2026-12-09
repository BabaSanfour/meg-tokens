"""Sensor spectra per subject and cohort band choice from spectral peaks (meg.md §2)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import h5py
import mne
import numpy as np
from specparam import SpectralGroupModel
from specparam.sim.gen import gen_aperiodic

from meg_tokens.analysis.bands import (
    band_at,
    bands_above,
    line_sweep,
    peak_shares,
    resampled_bands,
)
from meg_tokens.core import BandChoiceConfig, ProjectConfig, WorkflowResult
from meg_tokens.core.constants import (
    BAND_CHOICE_BIN_HZ,
    BAND_CHOICE_CI_PERCENTILES,
    BAND_CHOICE_FMAX_HZ,
    BAND_CHOICE_FMIN_HZ,
    BAND_CHOICE_MIN_R2,
    BAND_CHOICE_N_RESAMPLES,
    BAND_CHOICE_SEED,
    BAND_CHOICE_SWEEP_RANGE,
    BAND_CHOICE_SWEEP_STEPS,
    BANDS,
    DEFAULT_FIT_LOCK,
    FOOOF_SETTINGS,
    SPECTRAL_FMAX_HZ,
    SPECTRAL_FMIN_HZ,
    SPECTRAL_N_FFT,
    SPECTRAL_N_OVERLAP,
)
from meg_tokens.io import DerivativeLayout, require_file, save_sidecar
from meg_tokens.meg.meg_bids import epoched_meg_runs, staged_subjects


def sensor_spectra(
    project: ProjectConfig,
    subject: str,
    *,
    stream: str,
    lock: str = DEFAULT_FIT_LOCK,
    output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """Trial-averaged magnetometer spectra around one lock across Fast and Slow runs.

    Welch's method (MNE's ``epochs.compute_psd``) on every kept epoch's whole
    analysis window; one HDF5 file with ``psd`` (magnetometers x frequencies),
    ``freqs``, ``channels`` and ``n_epochs``.
    """
    layout = DerivativeLayout(project.bids_root, task=project.task)
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    total: float | np.ndarray = 0.0
    count = 0
    freqs: np.ndarray | None = None
    channels: list[str] | None = None
    inputs: list[Path] = []
    n_fft = SPECTRAL_N_FFT
    n_overlap = SPECTRAL_N_OVERLAP
    for _, path in epoched_meg_runs(layout, subject, alignment=lock, stream=stream):
        epochs = mne.read_epochs(path, preload=True, verbose=False)
        if len(epochs) == 0:
            continue
        n_fft = min(SPECTRAL_N_FFT, epochs.times.size)
        n_overlap = min(SPECTRAL_N_OVERLAP, max(0, n_fft - 1))
        spectrum = epochs.compute_psd(
            method="welch",
            fmin=SPECTRAL_FMIN_HZ,
            fmax=SPECTRAL_FMAX_HZ,
            n_fft=n_fft,
            n_overlap=n_overlap,
            picks="mag",
            verbose=False,
        )
        if channels is not None and spectrum.ch_names != channels:
            raise ValueError(
                f"{path.name}: magnetometers differ from the subject's other runs"
            )
        psd = spectrum.get_data()
        freqs = spectrum.freqs
        total = total + psd.sum(axis=0)
        count = count + psd.shape[0]
        channels = spectrum.ch_names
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
    assert freqs is not None
    save_sidecar(
        path,
        {
            "stage": "sensor_spectra",
            "subject": subject,
            "stream": stream,
            "lock": lock,
            "method": "welch",
            "fmin_hz": SPECTRAL_FMIN_HZ,
            "fmax_hz": SPECTRAL_FMAX_HZ,
            "n_fft": n_fft,
            "n_overlap": n_overlap,
            "resolution_hz": float(freqs[1] - freqs[0]),
            "n_epochs": count,
            "n_runs": len(inputs),
            "inputs": [str(p) for p in inputs],
        },
    )
    return WorkflowResult(
        stage="sensor_spectra",
        outputs=(path,),
        settings={
            "subject": subject,
            "stream": stream,
            "lock": lock,
            "fmin": SPECTRAL_FMIN_HZ,
            "fmax": SPECTRAL_FMAX_HZ,
            "n_fft": n_fft,
            "n_overlap": n_overlap,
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
    spectra_list: list[np.ndarray] = []
    owner_list: list[np.ndarray] = []
    inputs: list[Path] = []
    freqs: np.ndarray | None = None
    for index, subject in enumerate(selected):
        candidate = destination.sensor_spectra(
            subject=subject, stream=stream, lock=settings.lock
        )
        if not candidate.is_file():
            candidate = layout.sensor_spectra(
                subject=subject, stream=stream, lock=settings.lock
            )
        if not candidate.is_file() and ensure_spectra:
            sensor_spectra(
                project,
                subject,
                stream=stream,
                lock=settings.lock,
                output_root=output_root,
            )
            candidate = destination.sensor_spectra(
                subject=subject, stream=stream, lock=settings.lock
            )
        path = require_file(
            candidate,
            purpose=f"{subject} {stream} sensor spectra",
        )
        with h5py.File(path, "r") as handle:
            spectra_list.append(handle["psd"][:])
            freqs = handle["freqs"][:]
        owner_list.append(np.full(spectra_list[-1].shape[0], index))
        inputs.append(path)
    spectra = np.concatenate(spectra_list)
    owner = np.concatenate(owner_list)

    model = SpectralGroupModel(
        aperiodic_mode=settings.aperiodic, verbose=False, **FOOOF_SETTINGS
    )
    model.fit(freqs, spectra, [BAND_CHOICE_FMIN_HZ, BAND_CHOICE_FMAX_HZ])
    peaks = model.results.get_params("peak")
    centre = peaks[:, 0]
    peak_owner = owner[peaks[:, 3].astype(int)]
    aperiodic = model.get_params("aperiodic")
    r2 = model.results.get_metrics("gof", "rsquared")
    error = model.results.get_metrics("error", "mae")
    n = len(selected)

    aperiodic_fit = np.array(
        [
            gen_aperiodic(model.data.freqs, settings.aperiodic, params)
            for params in aperiodic
        ]
    )
    periodic = model.data.power_spectra - aperiodic_fit
    periodic = np.stack([periodic[owner == s].mean(axis=0) for s in range(n)])
    edges = np.arange(
        BAND_CHOICE_FMIN_HZ,
        BAND_CHOICE_FMAX_HZ + BAND_CHOICE_BIN_HZ / 2,
        BAND_CHOICE_BIN_HZ,
    )
    shares = peak_shares(centre, peak_owner, n, edges)
    reference_bands = {
        name: band for name, band in BANDS.items() if band[1] <= BAND_CHOICE_FMAX_HZ
    }
    resamples = np.random.default_rng(BAND_CHOICE_SEED).integers(0, n, (n_resamples, n))
    resampled_shares, resampled = resampled_bands(shares, edges, reference_bands, resamples)
    found = bands_above(shares.mean(axis=0), edges, shares.mean())
    chosen = np.array(
        [band_at(found, band) or (np.nan, np.nan) for band in reference_bands.values()]
    )
    bands_resampled = np.stack([resampled[name] for name in reference_bands])
    bands_interval = np.full((len(reference_bands), 2, 2), np.nan)
    for i, draws in enumerate(bands_resampled):
        finite = draws[np.all(np.isfinite(draws), axis=1)]
        if finite.size:
            bands_interval[i] = np.percentile(
                finite, BAND_CHOICE_CI_PERCENTILES, axis=0
            ).T

    sweep_lines = np.linspace(*BAND_CHOICE_SWEEP_RANGE, BAND_CHOICE_SWEEP_STEPS)
    model_path = destination.band_choice(
        stream=stream,
        lock=settings.lock,
        aperiodic=settings.aperiodic,
        suffix="specparam",
        extension=".json",
    )
    path = destination.band_choice(
        stream=stream,
        lock=settings.lock,
        aperiodic=settings.aperiodic,
        suffix="bands",
        extension=".h5",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path.name, str(model_path.parent), save_results=True, save_settings=True)
    periodic_interval = np.percentile(
        periodic[resamples].mean(axis=1), BAND_CHOICE_CI_PERCENTILES, axis=0
    )
    shares_interval = np.percentile(resampled_shares, BAND_CHOICE_CI_PERCENTILES, axis=0)
    datasets = {
        "freqs": model.data.freqs,
        "periodic": periodic,
        "periodic_interval": periodic_interval,
        "edges": edges,
        "shares": shares,
        "shares_interval": shares_interval,
        "bands": chosen,
        "bands_resampled": bands_resampled,
        "bands_interval": bands_interval,
        "reference_bands": np.array(list(reference_bands.values())),
        "lines": sweep_lines,
        "sweep": line_sweep(shares.mean(axis=0), sweep_lines),
        "exponent": aperiodic[:, -1],
        "r2": r2,
        "error": error,
        "subject": owner,
    }
    with h5py.File(path, "w") as handle:
        for name, data in datasets.items():
            handle.create_dataset(name, data=data)
        handle.create_dataset("band_names", data=np.array(list(reference_bands), dtype="S"))
        handle.create_dataset("subjects", data=np.array(selected, dtype="S"))

    resolved = {
        "lock": settings.lock,
        "fmin": BAND_CHOICE_FMIN_HZ,
        "fmax": BAND_CHOICE_FMAX_HZ,
        "aperiodic": settings.aperiodic,
        "bin_hz": BAND_CHOICE_BIN_HZ,
        "n_resamples": n_resamples,
        "min_r2": min_r2,
    }
    band_summary = {
        name: {
            "reference": list(band),
            "here": None if np.isnan(edge[0]) else edge.tolist(),
            "lower_edge_95": None if np.isnan(ci[0, 0]) else ci[0].round(1).tolist(),
            "upper_edge_95": None if np.isnan(ci[1, 0]) else ci[1].round(1).tolist(),
            "resamples_without": round(float(np.isnan(resampled[name][:, 0]).mean()), 3),
        }
        for (name, band), edge, ci in zip(
            reference_bands.items(), chosen, bands_interval, strict=True
        )
    }
    theta_alpha_merged = (
        round(float(np.mean(np.all(resampled["theta"] == resampled["alpha"], axis=1))), 3)
        if {"theta", "alpha"} <= set(resampled)
        else None
    )
    specparam_meta = {
        **{k: (str(v) if k == "max_n_peaks" else v) for k, v in FOOOF_SETTINGS.items()},
        "aperiodic_mode": settings.aperiodic,
    }
    save_sidecar(
        path,
        {
            "stage": "band_choice",
            "stream": stream,
            **resolved,
            "specparam": specparam_meta,
            "subjects": selected,
            "n_spectra": int(spectra.shape[0]),
            "n_peaks": int(centre.size),
            "peaks_per_spectrum": round(centre.size / spectra.shape[0], 2),
            "exponent_range": [
                round(float(aperiodic[:, -1].min()), 3),
                round(float(aperiodic[:, -1].max()), 3),
            ],
            "r2_range": [round(float(r2.min()), 3), round(float(r2.max()), 3)],
            "spectra_below_min_r2": int((r2 < min_r2).sum()),
            "bands_above_mean_bin": [list(band) for band in found],
            "bands": band_summary,
            "resamples_theta_alpha_one_band": theta_alpha_merged,
            "model": str(model_path),
            "inputs": [str(p) for p in inputs],
        },
    )
    return WorkflowResult(
        stage="band_choice",
        outputs=(model_path, path),
        settings={"stream": stream, "subjects": selected, **resolved},
    )
