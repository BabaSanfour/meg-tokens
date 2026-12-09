"""Event-related fields for one subject and stream: per lock, the twelve
conditions' averages in sensors, in the HCP-MMP1 regions and deep structures,
and on fsaverage, every Fast and Slow run combined."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import h5py
import mne
import numpy as np

from meg_tokens.core import ProjectConfig, WorkflowResult
from meg_tokens.core.constants import (
    EPOCH_LOCKS,
    FSAVERAGE_SPACE,
    PARCELLATION,
    TWELVE_CONDITION_QUERIES,
    TWELVE_CONDITIONS,
    WINDOWS,
)
from meg_tokens.io import DerivativeLayout, require_file, runtime_provenance, save_sidecar
from meg_tokens.meg.band_power import fsaverage_morph, hcp_labels, morph_map
from meg_tokens.meg.evoked import source_time_courses
from meg_tokens.meg.meg_bids import epoched_meg_runs
from meg_tokens.meg.preprocessing import HIGH_PASS, LOW_PASS
from meg_tokens.meg.sources import LAMBDA2, METHOD, VOLUME_LABELS, aseg_path


def evoked_subject(
    project: ProjectConfig,
    subject: str,
    *,
    stream: str,
    locks: Sequence[str] = EPOCH_LOCKS,
    source_root: Optional[str | Path] = None,
    output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """The twelve conditions' averages of one subject and stream, per lock.

    Writes per lock: an HDF5 file of conditions x 360 regions x times and
    conditions x 17 deep structures x 3 components x times; an HDF5 file of
    conditions x 8,196 fsaverage sources x times (signed, sLORETA at nave = 1,
    0.5-150 Hz as cleaned, no baseline); and per run an MNE ``-ave.fif`` of the
    sensor averages. Runs are combined in source space, each through its own
    inverse; in the sensors each run keeps its own head position, so its
    averages stay in its own file. A condition with no trial is NaN in source
    space and absent from the sensors.
    """
    layout = DerivativeLayout(project.bids_root, task=project.task)
    sources_layout = DerivativeLayout(source_root or project.bids_root, task=project.task)
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    outputs = []
    labels = None
    deep = None
    morph = None
    for lock in locks:
        totals = {}
        counts = dict.fromkeys(TWELVE_CONDITIONS, 0)
        times = None
        for run, path in epoched_meg_runs(layout, subject, alignment=lock, stream=stream):
            inv_path = require_file(
                sources_layout.inverse(
                    subject=run.subject, run=run.run, condition=run.condition, stream=stream
                ),
                purpose=f"{run.subject} {run.condition} {run.run} {stream} inverse; run `meg source` first",
            )
            epochs = mne.read_epochs(path, preload=True, verbose=False)
            inv = mne.minimum_norm.read_inverse_operator(inv_path, verbose=False)
            if labels is None:
                anatomy = inv["src"][0]["subject_his_id"]
                morph_map(anatomy, project.subjects_dir)
                labels = hcp_labels(anatomy, project.subjects_dir)
                deep = (str(aseg_path(anatomy, project.subjects_dir)), list(VOLUME_LABELS))
                morph = fsaverage_morph(inv["src"], project.subjects_dir)
            prepared = mne.minimum_norm.prepare_inverse_operator(
                inv, 1, LAMBDA2, METHOD, verbose=False
            )
            times = epochs.times
            averages = []
            for name, query in TWELVE_CONDITION_QUERIES.items():
                subset = epochs[query]
                n = len(subset)
                if not n:
                    continue
                average = subset.average()
                average.comment = name
                averages.append(average)
                courses = source_time_courses(average, prepared, labels, deep, morph)
                totals[name] = [
                    n * course + (totals[name][k] if name in totals else 0)
                    for k, course in enumerate(courses)
                ]
                counts[name] += n
            if averages:
                sensor_path = destination.evoked_sensors(
                    subject=run.subject,
                    run=run.run,
                    condition=run.condition,
                    stream=stream,
                    lock=lock,
                )
                sensor_path.parent.mkdir(parents=True, exist_ok=True)
                mne.write_evokeds(sensor_path, averages, overwrite=True, verbose=False)
                outputs.append(sensor_path)
        if times is None:
            continue

        n_cond = len(TWELVE_CONDITIONS)
        regions = np.full((n_cond, len(labels), times.size), np.nan, dtype=np.float32)
        structures = np.full((n_cond, len(VOLUME_LABELS), 3, times.size), np.nan, dtype=np.float32)
        fsaverage = np.full(
            (n_cond, morph.morph_mat.shape[0], times.size), np.nan, dtype=np.float32
        )
        for index, name in enumerate(TWELVE_CONDITIONS):
            if counts[name]:
                regions[index] = totals[name][0] / counts[name]
                structures[index] = totals[name][1] / counts[name]
                fsaverage[index] = totals[name][2] / counts[name]
        n_trials = np.array([counts[name] for name in TWELVE_CONDITIONS])
        attrs = {
            "subject": subject,
            "stream": stream,
            "lock": lock,
            "method": METHOD,
            "lambda2": LAMBDA2,
            "nave": 1,
            "filter": f"{HIGH_PASS:g}-{LOW_PASS:g} Hz as cleaned",
            "baseline": "none",
            **runtime_provenance(packages=("mne",), hdf5=True),
        }
        path = destination.evoked(subject=subject, stream=stream, lock=lock, space=PARCELLATION)
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            handle.create_dataset("erp", data=regions)
            handle.create_dataset("deep", data=structures)
            handle.create_dataset("n_trials", data=n_trials)
            handle.create_dataset("conditions", data=np.array(TWELVE_CONDITIONS, dtype="S"))
            label_names = np.array([label.name for label in labels], dtype="S")
            handle.create_dataset("sources", data=label_names)
            handle.create_dataset("deep_sources", data=np.array(VOLUME_LABELS, dtype="S"))
            handle.create_dataset("deep_axes", data=np.array(["x", "y", "z"], dtype="S"))
            handle.create_dataset("times", data=times)
            handle.attrs.update(
                {
                    **attrs,
                    "orientation": "cortex normal, mean_flip; deep x, y, z (head), mean",
                    "parcellation": PARCELLATION,
                }
            )
        fsaverage_path = destination.evoked(
            subject=subject, stream=stream, lock=lock, space=FSAVERAGE_SPACE
        )
        with h5py.File(fsaverage_path, "w") as handle:
            fs_chunks = (1, min(fsaverage.shape[1], 1024), times.size)
            handle.create_dataset("erp", data=fsaverage, chunks=fs_chunks)
            handle.create_dataset("n_trials", data=n_trials)
            handle.create_dataset("conditions", data=np.array(TWELVE_CONDITIONS, dtype="S"))
            handle.create_dataset("vertices_lh", data=morph.vertices_to[0])
            handle.create_dataset("vertices_rh", data=morph.vertices_to[1])
            handle.create_dataset("times", data=times)
            handle.attrs.update(
                {
                    **attrs,
                    "orientation": "cortex normal",
                    "space": f"{FSAVERAGE_SPACE} oct6",
                }
            )
        save_sidecar(
            path,
            {
                **runtime_provenance(packages=("mne",)),
                "subject": subject,
                "stream": stream,
                "lock": lock,
                "analysis_window_s": list(WINDOWS[lock]),
                "regions": "cortex normal component, mean_flip per HCP-MMP1 region",
                "deep": "mean of each of x, y, z (head coordinates) per aseg structure",
                "n_trials": {name: counts[name] for name in TWELVE_CONDITIONS},
            },
        )
        outputs.extend([path, fsaverage_path])
    return WorkflowResult(
        stage="evoked",
        outputs=tuple(outputs),
        settings={"subject": subject, "stream": stream, "locks": list(locks)},
    )
