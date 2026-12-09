"""Single-trial band power in source space, in two steps so the work spreads
over many jobs: each run, stream and band computed on its own (every lock),
then a subject's parts assembled per stream and lock."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from collections.abc import Iterator
from typing import Optional, Sequence

import h5py
import mne
import numpy as np
import pandas as pd

from meg_tokens.core import ProjectConfig, RunSpec, WorkflowResult
from meg_tokens.core.constants import (
    BANDS,
    BASELINE_LOCK,
    EPOCH_LOCKS,
    FSAVERAGE_PART_BLOCK,
    FSAVERAGE_SPACE,
    GO_BASELINE_WINDOW_S,
    PARCELLATION,
    POWER_MEANS_MEASURES,
    POWER_MEANS_TRIAL_BLOCK,
    POWER_VARIANT_INDUCED,
    TWELVE_CONDITION_QUERIES,
    TWELVE_CONDITIONS,
    WINDOWS,
)
from meg_tokens.io import (
    DerivativeLayout,
    require_file,
    runtime_provenance,
    save_sidecar,
    sidecar_path,
)
from meg_tokens.meg.band_power import (
    INVALID_NEAR,
    TRANSITIONS,
    analytic,
    averaging_matrix,
    fsaverage_morph,
    half_length,
    hcp_labels,
    invalid_samples,
    matrix_power,
    morph_map,
    remove_event_responses,
    validated_epoch_samples,
    window,
)
from meg_tokens.meg.epoching import paired_trials, task_events
from meg_tokens.meg.evoked import build_quintile_groups
from meg_tokens.meg.meg_bids import epoched_meg_runs
from meg_tokens.meg.preprocessing import stream_paths
from meg_tokens.meg.sources import (
    LAMBDA2,
    METHOD,
    VOLUME_LABELS,
    deep_structures,
    inverse_matrix,
)


def band_power_run(
    project: ProjectConfig,
    run: RunSpec,
    *,
    stream: str,
    bands: Sequence[str] = tuple(BANDS),
    locks: Sequence[str] = EPOCH_LOCKS,
    fsaverage_root: Optional[str | Path] = None,
    source_root: Optional[str | Path] = None,
    output_root: Optional[str | Path] = None,
    n_jobs: int = 1,
    induced: bool = False,
    variant: Optional[str] = None,
    raw: Optional[mne.io.BaseRaw] = None,
    operator: Optional[tuple[mne.SourceSpaces, list[str], np.ndarray, int, int]] = None,
    attrs: Optional[dict] = None,
    dtype=np.float64,
    chunk: int = 4000,
) -> WorkflowResult:
    """One run's band power across one or all bands, reading raw, inverse, labels and morph once.

    The operator is one matrix per run (:func:`sources.inverse_matrix`, or a
    precomputed ``operator=(src, names, kernel, n_cortex, n_vol)`` such as LCMV
    filters), applied to the run's continuous analytic signal
    (:func:`band_power.matrix_power`); every lock's kept epochs are then cut
    from the result. Writes one HDF5 file per band.
    """
    variant = variant or (POWER_VARIANT_INDUCED if induced else None)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    sources_layout = DerivativeLayout(source_root or project.bids_root, task=project.task)
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    subjects_dir = Path(project.subjects_dir)
    entities = dict(subject=run.subject, run=run.run, condition=run.condition, stream=stream)

    kept = {}
    for lock in locks:
        path = layout.epochs(
            subject=run.subject, run=run.run, condition=run.condition, alignment=lock, stream=stream
        )
        if path.is_file():
            epochs = mne.read_epochs(path, preload=False, verbose=False)
            if len(epochs):
                kept[lock] = epochs

    if raw is None:
        raw_path = require_file(
            stream_paths(layout, run.subject, run.condition, run.run, stream)["cleaned"],
            purpose=f"{run.subject} {run.condition} {run.run} {stream} cleaned run",
        )
        raw = mne.io.read_raw_fif(raw_path, preload=True, verbose=False)
        if variant == POWER_VARIANT_INDUCED:
            go, paired = paired_trials(project, run)
            raw, _ = remove_event_responses(raw, partial(task_events, go, paired, run.condition))

    if operator is None:
        inv_path = require_file(
            sources_layout.inverse(**entities),
            purpose=f"{run.subject} {run.condition} {run.run} {stream} inverse; run `meg source` first",
        )
        inv = mne.minimum_norm.read_inverse_operator(inv_path, verbose=False)
        src = inv["src"]
        names, kernel, n_cortex, n_vol = inverse_matrix(raw.info, inv)
        extra_attrs = {
            "method": METHOD,
            "lambda2": LAMBDA2,
            "event_responses": "taken out" if variant == POWER_VARIANT_INDUCED else "kept",
            "precision": "float64",
        }
    else:
        src, names, kernel, n_cortex, n_vol = operator
        extra_attrs = dict(attrs or {})

    anatomy = src[0]["subject_his_id"]
    morph_map(anatomy, subjects_dir)
    labels = hcp_labels(anatomy, subjects_dir)
    structures = deep_structures(src, subjects_dir)
    avg_matrix, counts = averaging_matrix(src, labels, structures)
    morph = None if fsaverage_root is None else fsaverage_morph(src, subjects_dir)
    sfreq = raw.info["sfreq"]
    source_names = np.array([label.name for label in labels] + list(VOLUME_LABELS), dtype="S")
    widths = {"regions": counts.size}
    if morph is not None:
        widths[FSAVERAGE_SPACE] = sum(len(vertices) for vertices in morph.vertices_to)

    outputs: list[Path] = []
    for band in bands:
        signal_data = analytic(raw, band, n_jobs=n_jobs).get_data(picks=names)
        invalid = invalid_samples(raw, half_length(sfreq, band))
        region_power = matrix_power(
            kernel, signal_data, avg_matrix, n_vol=n_vol, chunk=chunk, dtype=dtype
        )
        if morph is None:
            del signal_data
        region_power[counts == 0] = np.nan
        region_power[:, invalid] = np.nan

        region_out = destination.band_power_part(
            **entities, band=band, space=PARCELLATION, variant=variant
        )
        region_out.parent.mkdir(parents=True, exist_ok=True)
        fsavg_out = None
        if morph is not None:
            fsavg_out = DerivativeLayout(fsaverage_root, task=project.task).band_power_part(
                **entities,
                band=band,
                space=FSAVERAGE_SPACE,
                variant=variant,
            )
            fsavg_out.parent.mkdir(parents=True, exist_ok=True)

        record = {
            "subject": run.subject,
            "run": run.run,
            "condition": run.condition,
            "stream": stream,
            "band": band,
            "parcellation": PARCELLATION,
            "sfreq": sfreq,
            **extra_attrs,
            **runtime_provenance(packages=("mne",), hdf5=True),
        }
        handles = {"regions": h5py.File(region_out, "w")}
        if fsavg_out is not None:
            handles[FSAVERAGE_SPACE] = h5py.File(fsavg_out, "w")
        try:
            for handle in handles.values():
                handle.attrs.update(record)
            handles["regions"].create_dataset("sources", data=source_names)
            handles["regions"].create_dataset("n_sources", data=counts)

            for lock, epochs in kept.items():
                offsets = window(sfreq, lock)
                samples = validated_epoch_samples(
                    epochs.events, raw.first_samp, offsets, raw.n_times
                )
                handles["regions"].create_dataset(
                    f"{lock}/power",
                    data=region_power[:, samples].transpose(1, 0, 2).astype(np.float32, copy=False),
                    dtype="float32",
                    chunks=(1, min(widths["regions"], 512), offsets.size),
                )
                handles["regions"].create_dataset(f"{lock}/times", data=offsets / sfreq)
                if morph is not None:
                    fs_width = widths[FSAVERAGE_SPACE]
                    fs_ds = handles[FSAVERAGE_SPACE].create_dataset(
                        f"{lock}/power",
                        shape=(len(epochs), fs_width, offsets.size),
                        dtype="float32",
                        chunks=(1, min(fs_width, 512), offsets.size),
                    )
                    handles[FSAVERAGE_SPACE].create_dataset(f"{lock}/times", data=offsets / sfreq)
                    bad = invalid[samples]
                    for batch_start in range(0, len(epochs), FSAVERAGE_PART_BLOCK):
                        batch_end = min(batch_start + FSAVERAGE_PART_BLOCK, len(epochs))
                        batch_samples = samples[batch_start:batch_end]
                        morphed = (
                            matrix_power(
                                kernel[:n_cortex],
                                signal_data[:, batch_samples.ravel()],
                                morph.morph_mat,
                                chunk=chunk,
                                dtype=dtype,
                            )
                            .reshape(fs_width, batch_end - batch_start, offsets.size)
                            .transpose(1, 0, 2)
                        )
                        fs_ds[batch_start:batch_end] = np.where(
                            bad[batch_start:batch_end, None, :],
                            np.nan,
                            morphed,
                        ).astype(np.float32, copy=False)
        finally:
            for handle in handles.values():
                handle.close()

        outputs.append(region_out)
        if fsavg_out is not None:
            outputs.append(fsavg_out)
            del signal_data
        del region_power

    return WorkflowResult(
        stage="band_power_run",
        outputs=tuple(outputs),
        settings={
            "run": f"{run.subject} {run.condition} {run.run}",
            "stream": stream,
            "bands": list(bands),
            "locks": list(kept),
        },
    )


def band_power_merge(
    project: ProjectConfig,
    subject: str,
    *,
    stream: str,
    locks: Sequence[str] = EPOCH_LOCKS,
    output_root: Optional[str | Path] = None,
    induced: bool = False,
    variant: Optional[str] = None,
) -> WorkflowResult:
    """A subject's band power per lock, from its parts: every Fast and Slow run, every band.

    Writes, per lock, one HDF5 file of trials x bands x (360 regions + 17 deep
    structures) x times, its sidecar, and one table of its trials, row for row.
    With ``induced`` it assembles the second copy (``band_power_run``), and
    with ``variant`` any other named copy (``lcmv``, ``beamformer_power``);
    the trials are the same and their table is left as the first copy wrote it.
    """
    variant = variant or (POWER_VARIANT_INDUCED if induced else None)
    layout = DerivativeLayout(project.bids_root, task=project.task)
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    outputs = []
    merged_parts: set[Path] = set()
    for lock in locks:
        epochs = {
            run: mne.read_epochs(path, preload=False, verbose=False)
            for run, path in epoched_meg_runs(layout, subject, alignment=lock, stream=stream)
        }
        trials = pd.concat(
            [
                ep.metadata.assign(
                    subject=run.subject, condition=run.condition, run=run.run, epoch=ep.selection
                )
                for run, ep in epochs.items()
            ],
            ignore_index=True,
        )
        parts = {
            (run, band): require_file(
                destination.band_power_part(
                    subject=subject,
                    run=run.run,
                    condition=run.condition,
                    stream=stream,
                    band=band,
                    space=PARCELLATION,
                    variant=variant,
                ),
                purpose=f"{subject} {run.condition} {run.run} {stream} {band} band power; run `meg band-power` first",
            )
            for run in epochs
            for band in BANDS
        }
        merged_parts.update(parts.values())
        with h5py.File(next(iter(parts.values())), "r") as first:
            sources = first["sources"][:]
            counts = first["n_sources"][:]
            times = first[f"{lock}/times"][:]
            sfreq = float(first.attrs["sfreq"])
            method = str(first.attrs["method"])

        path = destination.band_power(
            subject=subject, stream=stream, lock=lock, space=PARCELLATION, variant=variant
        )
        with h5py.File(path, "w") as handle:
            power = handle.create_dataset(
                "power",
                shape=(len(trials), len(BANDS), counts.size, times.size),
                dtype="float32",
                chunks=(1, 1, counts.size, times.size),
            )
            start = 0
            for run, ep in epochs.items():
                for band_index, band in enumerate(BANDS):
                    with h5py.File(parts[run, band], "r") as part:
                        power[start : start + len(ep), band_index] = part[f"{lock}/power"][:]
                start += len(ep)
            handle.create_dataset("times", data=times)
            handle.create_dataset("bands", data=np.array(list(BANDS), dtype="S"))
            handle.create_dataset("band_edges_hz", data=np.array(list(BANDS.values())))
            handle.create_dataset("sources", data=sources)
            handle.create_dataset("n_sources", data=counts)
            handle.attrs.update(
                {
                    "subject": subject,
                    "stream": stream,
                    "lock": lock,
                    "method": method,
                    "lambda2": LAMBDA2 if method == METHOD else np.nan,
                    "parcellation": PARCELLATION,
                    "sfreq": sfreq,
                    "power": "linear |z|^2",
                    **runtime_provenance(packages=("mne",), hdf5=True),
                }
            )
        save_sidecar(
            path,
            {
                **runtime_provenance(packages=("mne",)),
                "subject": subject,
                "stream": stream,
                "lock": lock,
                "space": PARCELLATION,
                "analysis_window_s": list(WINDOWS[lock]),
                "method": method,
                "lambda2": LAMBDA2 if method == METHOD else None,
                "orientation": (
                    {"cortex": "normal", "deep": "sum of x, y, z power"}
                    if method == METHOD
                    else {"cortex": "max-power", "deep": "max-power"}
                ),
                "bands_hz": BANDS,
                "transitions_hz": TRANSITIONS,
                "invalid_near": list(INVALID_NEAR),
                "n_trials": int(len(trials)),
                "empty_sources": [
                    name.decode() for name, count in zip(sources, counts) if count == 0
                ],
            },
        )
        outputs.append(path)
        table = destination.band_power_trials(subject=subject, stream=stream, lock=lock)
        if variant is None or not table.is_file():
            trials.to_csv(table, sep="\t", index=False, na_rep="n/a")
            outputs.append(table)
    for part in merged_parts:
        part.unlink()
        sc = sidecar_path(part)
        if sc.is_file():
            sc.unlink()
    return WorkflowResult(
        stage="band_power_merge",
        outputs=tuple(outputs),
        settings={"subject": subject, "stream": stream, "locks": list(locks)},
    )


_MEANS_ATTRS = {
    "power": "linear |z|^2, mean of trials",
    "log10": "log10 of each trial's power, mean of trials",
    "db": "10 log10 of each trial's power over its mean power in the go epoch's baseline, mean of trials",
    "baseline_s": GO_BASELINE_WINDOW_S,
}


def _groups(
    trials: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Row indices for the twelve conditions and the per-speed decision-time quintiles."""
    indexed = trials.reset_index(drop=True)
    groups = {
        name: indexed.query(query).index.to_numpy(dtype=int)
        for name, query in TWELVE_CONDITION_QUERIES.items()
    }
    quantiles, quantile_dt = build_quintile_groups(indexed)
    return groups, quantiles, quantile_dt


def _trial_keys(trials: pd.DataFrame) -> pd.MultiIndex:
    """A trial's identity in every lock's table: its run and its index in the run's task log."""
    return pd.MultiIndex.from_frame(trials[["condition", "run", "nTrialIndex"]])


def band_power_means(
    project: ProjectConfig,
    subject: str,
    *,
    stream: str,
    locks: Sequence[str] = EPOCH_LOCKS,
    output_root: Optional[str | Path] = None,
    induced: bool = False,
    variant: Optional[str] = None,
) -> WorkflowResult:
    """Mean band power per condition and per decision-time quintile, per lock, three ways.

    Averages the assembled single-trial power (NaN ignored) over the trials of
    each of the twelve conditions, and over Fast and Slow trials in each fifth
    of the subject's own decision times in that condition (the quantile-matched
    bins of the time-scaling test), as linear power, as log10 power, and in dB
    against each trial's own baseline: its mean power over ``GO_BASELINE_WINDOW_S``
    in its go epoch. A trial without a kept go epoch has no baseline and is left
    out of the dB means. Writes one HDF5 file per lock: ``condition_<measure>``
    (12 x bands x sources x times) and ``quantile_<measure>`` (Fast q1-q5, Slow
    q1-q5) for each of ``POWER_MEANS_MEASURES``, their trial counts (``*_n``,
    and ``*_n_db`` for the trials with a baseline), ``log10_center`` (bands x
    sources: the mean log10 power over every trial and time of the lock, to
    centre by) and the quantiles' mean decision times.
    """
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    variant = variant or (POWER_VARIANT_INDUCED if induced else None)
    go_path = require_file(
        destination.band_power(
            subject=subject,
            stream=stream,
            lock=BASELINE_LOCK,
            space=PARCELLATION,
            variant=variant,
        ),
        purpose=(
            f"{subject} {stream} {BASELINE_LOCK} band power, the baseline of every lock; "
            "run `meg band-power-merge` first"
        ),
    )
    go_trials_path = destination.band_power_trials(
        subject=subject, stream=stream, lock=BASELINE_LOCK
    )
    go_trials = pd.read_csv(go_trials_path, sep="\t")
    with h5py.File(go_path, "r") as source:
        power = source["power"]
        times = source["times"][:]
        span = (times >= GO_BASELINE_WINDOW_S[0]) & (times <= GO_BASELINE_WINDOW_S[1])
        go_baseline = np.concatenate(
            [
                np.nanmean(power[start : start + POWER_MEANS_TRIAL_BLOCK][..., span], axis=-1)
                for start in range(0, power.shape[0], POWER_MEANS_TRIAL_BLOCK)
            ]
        )
    go_keys = _trial_keys(go_trials)
    outputs = []
    for lock in locks:
        power_path = require_file(
            destination.band_power(
                subject=subject, stream=stream, lock=lock, space=PARCELLATION, variant=variant
            ),
            purpose=f"{subject} {stream} {lock} band power; run `meg band-power-merge` first",
        )
        trials_path = destination.band_power_trials(subject=subject, stream=stream, lock=lock)
        trials = pd.read_csv(trials_path, sep="\t")
        groups, quantiles, quantile_dt = _groups(trials)
        position = go_keys.get_indexer(_trial_keys(trials))
        has_baseline = position >= 0
        baseline = np.where(has_baseline[:, None, None], go_baseline[position], np.nan)

        with h5py.File(power_path, "r") as source:
            power = source["power"]
            shape = power.shape[1:]

            def means(indices: np.ndarray) -> tuple[list[np.ndarray], int]:
                if not indices.size:
                    empty = [np.full(shape, np.nan, dtype=np.float32)] * len(POWER_MEANS_MEASURES)
                    return empty, 0
                rows = np.sort(indices)
                linear = power[rows]
                logged = np.log10(linear)
                # MNE's rescale takes the baseline from the array it rescales;
                # this one comes from another lock's epoch, so dB is written out.
                db = 10 * (logged - np.log10(baseline[rows])[..., None])
                averages = [np.nanmean(x, axis=0).astype(np.float32) for x in (linear, logged, db)]
                return averages, int(has_baseline[rows].sum())

            condition = [means(groups[name]) for name in TWELVE_CONDITIONS]
            quantile = [means(indices) for indices in quantiles.values()]
            total = np.zeros(shape[:-1])
            count = np.zeros(shape[:-1])
            for start in range(0, power.shape[0], POWER_MEANS_TRIAL_BLOCK):
                logged = np.log10(power[start : start + POWER_MEANS_TRIAL_BLOCK])
                total += np.nansum(logged, axis=(0, -1))
                count += np.isfinite(logged).sum(axis=(0, -1))
            meta_keys = ("times", "bands", "band_edges_hz", "sources", "n_sources")
            meta = {key: source[key][:] for key in meta_keys}

        path = destination.band_power_means(
            subject=subject, stream=stream, lock=lock, variant=variant
        )
        with h5py.File(path, "w") as handle:
            condition_sizes = [groups[name].size for name in TWELVE_CONDITIONS]
            quantile_sizes = [indices.size for indices in quantiles.values()]
            for prefix, results, sizes, names in (
                ("condition", condition, condition_sizes, TWELVE_CONDITIONS),
                ("quantile", quantile, quantile_sizes, list(quantiles)),
            ):
                for index, measure in enumerate(POWER_MEANS_MEASURES):
                    stacked = np.stack([r[0][index] for r in results])
                    handle.create_dataset(f"{prefix}_{measure}", data=stacked)
                handle.create_dataset(f"{prefix}_n", data=np.array(sizes))
                handle.create_dataset(f"{prefix}_n_db", data=np.array([r[1] for r in results]))
                handle.create_dataset(f"{prefix}s", data=np.array(names, dtype="S"))
            handle.create_dataset("log10_center", data=total / count)
            handle.create_dataset("quantile_dt_ms", data=np.array(list(quantile_dt.values())))
            for key, value in meta.items():
                handle.create_dataset(key, data=value)
            handle.attrs.update(
                {
                    "subject": subject,
                    "stream": stream,
                    "lock": lock,
                    **_MEANS_ATTRS,
                    **runtime_provenance(packages=("mne",), hdf5=True),
                }
            )
        outputs.append(path)
    return WorkflowResult(
        stage="band_power_means",
        outputs=tuple(outputs),
        settings={"subject": subject, "stream": stream, "locks": list(locks)},
    )


def band_power_means_fsaverage(
    project: ProjectConfig,
    subject: str,
    *,
    stream: str,
    band: str,
    fsaverage_root: str | Path,
    locks: Sequence[str] = EPOCH_LOCKS,
    output_root: Optional[str | Path] = None,
    induced: bool = False,
    variant: Optional[str] = None,
) -> WorkflowResult:
    """Mean fsaverage band power per condition and decision-time quintile, one band, every lock.

    Streams each run's ``fsaverage`` part file once per lock on the 8,196
    sources. Writes one HDF5 file per lock under ``fsaverage_root`` (or
    ``output_root``): ``condition_<measure>`` (12 x 8,196 x times) and
    ``quantile_<measure>`` (10 x ...) for each of ``POWER_MEANS_MEASURES``,
    the counts (``*_n``, ``*_n_db``), ``log10_center`` (sources),
    ``quantile_dt_ms``, ``times`` and ``vertices_lh`` / ``vertices_rh``.
    """
    from meg_tokens.meg.band_power import fsaverage_vertices

    layout = DerivativeLayout(project.bids_root, task=project.task)
    source = DerivativeLayout(fsaverage_root, task=project.task)
    destination = DerivativeLayout(output_root or fsaverage_root, task=project.task)
    vertices = fsaverage_vertices(Path(project.subjects_dir))
    variant = variant or (POWER_VARIANT_INDUCED if induced else None)
    tables = {
        lock: pd.read_csv(
            layout.band_power_trials(subject=subject, stream=stream, lock=lock), sep="\t"
        )
        for lock in dict.fromkeys((BASELINE_LOCK, *locks))
    }

    def runs(table: pd.DataFrame) -> Iterator[tuple[Path, np.ndarray]]:
        grouped = table.groupby(["condition", "run"], sort=False).indices
        for (condition, run), rows in grouped.items():
            part_path = source.band_power_part(
                subject=subject,
                run=str(run),
                condition=condition,
                stream=stream,
                band=band,
                space=FSAVERAGE_SPACE,
                variant=variant,
            )
            yield (
                require_file(
                    part_path,
                    purpose=f"{subject} {condition} {run} {stream} {band} fsaverage band power",
                ),
                np.sort(rows),
            )

    def blocks(path: Path, lock: str, rows: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        with h5py.File(path, "r") as part:
            power = part[f"{lock}/power"]
            if power.shape[0] != rows.size:
                raise ValueError(
                    f"{path.name} holds {power.shape[0]} {lock} trials, its trial table {rows.size}"
                )
            for start in range(0, rows.size, FSAVERAGE_PART_BLOCK):
                yield (
                    rows[start : start + FSAVERAGE_PART_BLOCK],
                    power[start : start + FSAVERAGE_PART_BLOCK],
                )

    go = tables[BASELINE_LOCK]
    baseline = None
    for path, rows in runs(go):
        with h5py.File(path, "r") as part:
            times = part[f"{BASELINE_LOCK}/times"][:]
            if baseline is None:
                n_sources = part[f"{BASELINE_LOCK}/power"].shape[1]
                baseline = np.full((len(go), n_sources), np.nan, dtype=np.float32)
        span = (times >= GO_BASELINE_WINDOW_S[0]) & (times <= GO_BASELINE_WINDOW_S[1])
        for block_rows, block in blocks(path, BASELINE_LOCK, rows):
            baseline[block_rows] = np.nanmean(block[..., span], axis=-1)
    go_keys = _trial_keys(go)

    outputs = []
    for lock in locks:
        trials = tables[lock]
        groups, quantiles, quantile_dt = _groups(trials)
        partitions = {"condition": list(groups.values()), "quantile": list(quantiles.values())}
        member = {}
        for prefix, members in partitions.items():
            member[prefix] = np.full(len(trials), -1)
            for index, rows in enumerate(members):
                member[prefix][rows] = index
        position = go_keys.get_indexer(_trial_keys(trials))
        own_baseline = np.where((position >= 0)[:, None], baseline[position], np.nan)
        with h5py.File(next(runs(trials))[0], "r") as part:
            times = part[f"{lock}/times"][:]
        shape = (baseline.shape[1], times.size)
        sums = {
            (p, m): np.zeros((len(members), *shape), np.float32)
            for p, members in partitions.items()
            for m in POWER_MEANS_MEASURES
        }
        counts = {
            (p, k): np.zeros((len(members), *shape), np.int16)
            for p, members in partitions.items()
            for k in ("n", "n_db")
        }
        centre_sum = np.zeros(shape[0])
        centre_n = np.zeros(shape[0])
        for path, rows in runs(trials):
            for block_rows, linear in blocks(path, lock, rows):
                logged = np.log10(linear)
                # MNE's rescale takes the baseline from the array it rescales;
                # this one comes from the go epoch, so dB is written out.
                db = 10 * (logged - np.log10(own_baseline[block_rows])[..., None])
                centre_sum += np.nansum(logged, axis=(0, 2))
                centre_n += np.isfinite(logged).sum(axis=(0, 2))
                for j, row in enumerate(block_rows):
                    for prefix in partitions:
                        g = member[prefix][row]
                        if g < 0:
                            continue
                        vals = (linear[j], logged[j], db[j])
                        for measure, values in zip(POWER_MEANS_MEASURES, vals):
                            finite = np.isfinite(values)
                            sums[prefix, measure][g] += np.where(finite, values, 0)
                            if measure != "log10":
                                bucket = "n" if measure == "power" else "n_db"
                                counts[prefix, bucket][g] += finite
        means = {}
        for prefix in partitions:
            for measure in POWER_MEANS_MEASURES:
                n = counts[prefix, "n_db" if measure == "db" else "n"]
                target = np.full(sums[prefix, measure].shape, np.nan, np.float32)
                np.divide(sums[prefix, measure], n, out=target, where=n > 0)
                means[f"{prefix}_{measure}"] = target
        out_counts = {
            f"{prefix}_n": np.array([rows.size for rows in members])
            for prefix, members in partitions.items()
        } | {
            f"{prefix}_n_db": np.array([int((position[rows] >= 0).sum()) for rows in members])
            for prefix, members in partitions.items()
        }
        path = destination.band_power_means_space(
            subject=subject,
            stream=stream,
            lock=lock,
            band=band,
            space=FSAVERAGE_SPACE,
            variant=variant,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            for key, value in {
                **means,
                **out_counts,
                "log10_center": centre_sum / centre_n,
                "vertices_lh": vertices[0],
                "vertices_rh": vertices[1],
            }.items():
                handle.create_dataset(key, data=value)
            handle.create_dataset("conditions", data=np.array(list(TWELVE_CONDITIONS), dtype="S"))
            handle.create_dataset("quantiles", data=np.array(list(quantiles), dtype="S"))
            handle.create_dataset("quantile_dt_ms", data=np.array(list(quantile_dt.values())))
            handle.create_dataset("times", data=times)
            handle.attrs.update(
                {
                    "subject": subject,
                    "stream": stream,
                    "lock": lock,
                    "band": band,
                    **_MEANS_ATTRS,
                    **runtime_provenance(packages=("mne",), hdf5=True),
                }
            )
        outputs.append(path)
    return WorkflowResult(
        stage="band_power_means_fsaverage",
        outputs=tuple(outputs),
        settings={"subject": subject, "stream": stream, "band": band, "locks": list(locks)},
    )
