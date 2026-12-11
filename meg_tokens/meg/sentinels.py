"""Per-trial EOG and occipital-rim muscle sentinel time courses (100 Hz)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path

from coco_pipe.utils import resolve_n_jobs, run_task_batch
import h5py
import mne
import numpy as np
from scipy import signal

from meg_tokens.core import RunSpec, StateSpaceConfig, WorkflowResult, constants as const
from meg_tokens.io import DerivativeLayout, StateSpaceLayout, require_file, runtime_provenance
from meg_tokens.meg.band_power import invalid_samples, validated_epoch_samples, window
from meg_tokens.meg.checks import rim_index
from meg_tokens.meg.meg_bids import RAW_MEG_RUNS, epoched_meg_runs, resolve_subjects
from meg_tokens.meg.preprocessing import HEOG_CHANNEL, MUSCLE_BAND, VEOG_CHANNEL, stream_paths

EOG_BAND_HZ: tuple[float, float] = (1.0, 40.0)
RIM_BANDS_HZ: dict[str, tuple[float, float]] = {
    "rim_65_100": const.CLEANING_HIGH_FREQ_BAND_HZ,
    "rim_110_140": MUSCLE_BAND,
}


def _run_sentinels(raw_path: Path):
    raw = mne.io.read_raw_fif(raw_path, preload=False, verbose=False)
    eog_chs = [VEOG_CHANNEL, HEOG_CHANNEL]
    rim_chs = [raw.ch_names[i] for i in rim_index(raw.ch_names)]
    if any(ch not in raw.ch_names for ch in eog_chs) or not rim_chs:
        raise ValueError(f"{raw_path}: missing EOG ({eog_chs}) or RIM channels")
    raw.pick(eog_chs + rim_chs).load_data(verbose=False)
    sfreq = float(raw.info["sfreq"])
    eog = raw.copy().pick(eog_chs).filter(*EOG_BAND_HZ, picks="all", verbose=False)
    eog_half = mne.filter.create_filter(None, sfreq, *EOG_BAND_HZ, verbose=False).size // 2
    eog_inv = invalid_samples(raw, eog_half)
    traces = {
        "veog": (eog.get_data(picks=[VEOG_CHANNEL])[0], eog_inv),
        "heog": (eog.get_data(picks=[HEOG_CHANNEL])[0], eog_inv),
    }
    rim = raw.copy().pick(rim_chs)
    for name, (lo, hi) in RIM_BANDS_HZ.items():
        z = rim.copy().filter(lo, hi, picks="all", verbose=False)
        z = z.apply_hilbert(picks="all", verbose=False).get_data()
        half = mne.filter.create_filter(None, sfreq, l_freq=lo, h_freq=hi, verbose=False).size // 2
        traces[name] = (
            (z.real * z.real + z.imag * z.imag).mean(axis=0),
            invalid_samples(raw, half),
        )
    return sfreq, raw.first_samp, raw.n_times, traces


def extract_subject_sentinels(
    bids_root: str | Path,
    output_root: str | Path,
    subject: str,
    *,
    stream: str,
    task: str = const.DEFAULT_TASK,
    locks: Sequence[str] = const.EPOCH_LOCKS,
) -> Path:
    """Extract decimated (100 Hz) VEOG, HEOG, and RIM power sentinels for all locks."""
    q = const.LATERALIZATION_DECIMATE_FACTOR
    meg = DerivativeLayout(bids_root, task=task)
    by_lock = {
        lk: dict(epoched_meg_runs(meg, subject, alignment=lk, stream=stream)) for lk in locks
    }
    present = {r for runs in by_lock.values() for r in runs}
    runs = [r for c, n in RAW_MEG_RUNS if (r := RunSpec(subject, str(n), c)) in present]
    if not runs:
        raise FileNotFoundError(f"No epoched runs for {subject} {stream} under {bids_root}")
    chunks: dict[str, list[dict[str, np.ndarray]]] = {lk: [] for lk in locks}
    times_by_lock: dict[str, np.ndarray] = {}
    sfreq = 0.0
    for run in runs:
        raw_path = require_file(
            stream_paths(meg, subject, run.condition, run.run, stream)["cleaned"],
            purpose=f"{subject} {run.condition} {run.run} {stream} cleaned raw",
        )
        sfreq, first_samp, n_times, traces = _run_sentinels(raw_path)
        for lk in locks:
            if run not in by_lock[lk]:
                continue
            ep = mne.read_epochs(by_lock[lk][run], preload=False, verbose=False)
            offsets = window(sfreq, lk)
            samples = validated_epoch_samples(ep.events, first_samp, offsets, n_times)
            times_by_lock[lk] = (offsets / sfreq)[::q]
            row = {"trial_id": ep.metadata["trial_id"].astype(str).to_numpy()}
            for name, (sig, inv) in traces.items():
                arr = signal.decimate(sig[samples], q, zero_phase=True, axis=-1)
                arr = np.maximum(arr, 0.0) if name.startswith("rim_") else arr
                arr[inv[samples][:, ::q]] = np.nan
                row[name] = arr.astype(np.float32)
            chunks[lk].append(row)
    out = StateSpaceLayout(output_root).sentinels(subject=subject, stream=stream)
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as h:
        for lk in locks:
            if not chunks[lk]:
                raise FileNotFoundError(f"No kept epochs for {subject} {stream} lock={lk}")
            grp = h.create_group(lk)
            grp.create_dataset(
                "trial_id", data=np.array(np.concatenate([c["trial_id"] for c in chunks[lk]]), "S")
            )
            grp.create_dataset("times", data=times_by_lock[lk])
            for name in const.SENTINEL_NAMES:
                grp.create_dataset(name, data=np.concatenate([c[name] for c in chunks[lk]], axis=0))
        h.attrs.update(
            subject=subject,
            stream=stream,
            sfreq=sfreq / q,
            source_sfreq=sfreq,
            decimate_factor=q,
            eog_band_hz=list(EOG_BAND_HZ),
            **runtime_provenance(packages=("mne",), hdf5=True),
        )
    return out


def _extract_pair(item: tuple[str, str], *, bids_root: Path, output_root: Path, task: str) -> Path:
    return extract_subject_sentinels(bids_root, output_root, item[0], stream=item[1], task=task)


def extract_state_space_sentinels(
    config: StateSpaceConfig,
    *,
    streams: Sequence[str] | None = None,
    subjects: Sequence[str] | None = None,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Extract sentinel HDF5 files for every selected participant and stream."""
    selected = resolve_subjects(config.bids_root, config.subjects if subjects is None else subjects)
    target_streams = tuple(streams) if streams else (config.stream,)
    tasks = [(sub, st) for st in target_streams for sub in selected]
    worker = partial(
        _extract_pair, bids_root=config.bids_root, output_root=config.output_root, task=config.task
    )
    outputs = run_task_batch(tasks, worker, resolve_n_jobs(n_jobs))
    return WorkflowResult(
        "state_space_sentinels",
        tuple(outputs),
        {"subjects": selected, "streams": list(target_streams)},
    )


def load_sentinel_signals(
    path: str | Path, lock: str, trial_ids: Sequence[str]
) -> dict[str, np.ndarray]:
    """Load the four sentinel traces for ``lock`` on the decimated power grid.

    Verifies exact ``trial_id`` alignment; the time axis is the same
    ``window(sfreq, lock)`` grid decimated by ``LATERALIZATION_DECIMATE_FACTOR``
    as the band-power arrays.
    """
    expected = [str(t) for t in trial_ids]
    with h5py.File(path, "r") as h:
        grp = h[lock]
        stored = [str(s) for s in grp["trial_id"].asstr()[:].tolist()]
        if stored != expected:
            raise ValueError(
                f"{path} ({lock}): trial_id mismatch ({len(stored)} vs {len(expected)})"
            )
        return {name: grp[name][:] for name in const.SENTINEL_NAMES}


__all__ = [
    "EOG_BAND_HZ",
    "RIM_BANDS_HZ",
    "extract_state_space_sentinels",
    "extract_subject_sentinels",
    "load_sentinel_signals",
]
