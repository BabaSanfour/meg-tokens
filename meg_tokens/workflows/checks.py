"""The checks behind the report's MEG figures (``docs/meg.md``, Checks): per subject, then the cohort.

    meg checks --check cleaning    every staged run: line noise, clean spectra, artifact-locked averages
    analyze checks                 the cohort's summaries and the numbers the report quotes (sidecars)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import h5py
import mne
import numpy as np

from meg_tokens.core import ProjectConfig, WorkflowResult
from meg_tokens.io import DerivativeLayout, require_file, save_sidecar
from meg_tokens.meg.checks import (
    artifact_locked, clean_spectra, line_noise, line_noise_qa, random_times, rim_index, tonic_muscle_mask,
)
from meg_tokens.meg.meg_bids import raw_meg_path, raw_meg_sessions, staged_subjects
from meg_tokens.meg.preprocessing import (
    STREAMS, artifact_events, magnetometer_names, magnetometer_picks, read_staged_raw, repair_flux_jumps, stream_paths,
)

CHECKS = ("cleaning",)
LOCKED_KINDS = ("ecg", "blink", "saccade_positive", "saccade_negative", "random")


def _layouts(project: ProjectConfig, output_root) -> tuple[DerivativeLayout, DerivativeLayout]:
    return (DerivativeLayout(project.bids_root, task=project.task),
            DerivativeLayout(output_root or project.bids_root, task=project.task))


def cleaning_checks(project: ProjectConfig, subject: str, *, output_root: Optional[str | Path] = None) -> WorkflowResult:
    """Every staged run of one subject: the line-noise spectra of the raw recording (grade 3, flux jumps
    repaired), after ZapLine and after a notch; the clean spectra of the raw recording, the trunk (cleaned plus
    removed, the same from either stream) and each stream; the artifact-locked averages of the trunk and each
    stream against as many random times as R peaks. One HDF5 file, a group per run.

    Every version compared carries the same marks, the union of the two streams' (each holds the trunk's marks
    and its own second pass), so the versions differ only in their data and not in the segments they leave out.
    """
    layout, destination = _layouts(project, output_root)
    path = destination.checks(subject=subject, check="cleaning")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")  # in place only once every run is written
    inputs, runs = [], []
    with h5py.File(partial, "w") as handle:
        for index, (run, _) in enumerate(raw_meg_sessions(project.bids_root, subject, task=project.task)):
            runs.append(f"{run.condition}{run.run}")
            group = handle.create_group(f"{run.condition}{run.run}")
            source = raw_meg_path(project.bids_root, subject, run.condition, run.run, task=project.task).fpath
            streams = {stream: stream_paths(layout, subject, run.condition, run.run, stream) for stream in STREAMS}
            held = [mne.io.read_raw_fif(paths["cleaned"], verbose=False).annotations for paths in streams.values()]
            marks = sum(held[1:], held[0])
            raw, _ = read_staged_raw(source)
            repair_flux_jumps(raw)
            names = magnetometer_names(raw.info)
            line_freqs, lines = line_noise(raw)
            raw_freqs, raw_spectrum = clean_spectra({"raw": raw.set_annotations(marks, verbose=False)})
            del raw

            cleaned = {stream: mne.io.read_raw_fif(paths["cleaned"], preload=True, verbose=False).set_annotations(marks)
                       for stream, paths in streams.items()}
            trunk = cleaned["dss"].copy()
            picks = magnetometer_picks(trunk.info)
            trunk._data[picks] += mne.io.read_raw_fif(streams["dss"]["artifact"], verbose=False).get_data(picks=picks)
            rebuilt = cleaned["ica"].get_data(picks=picks) + mne.io.read_raw_fif(
                streams["ica"]["artifact"], verbose=False).get_data(picks=picks)
            mismatch = float(np.abs(rebuilt - trunk.get_data(picks=picks)).max())
            del rebuilt
            versions = {"trunk": trunk, **cleaned}
            freqs, spectra = clean_spectra(versions)
            if not np.array_equal(freqs, raw_freqs):
                raise ValueError(f"{subject} {run.condition}{run.run}: the raw and cleaned spectra differ in frequency")
            events = artifact_events(trunk)
            events["random"] = random_times(trunk.n_times, trunk.info["sfreq"], max(len(events["ecg"]), 1), seed=index)
            times, courses, kept = artifact_locked(versions, events)

            for name, data in {"line_freqs": line_freqs, **{f"line_{k}": v for k, v in lines.items()},
                               "freqs": freqs, "spectrum_raw": raw_spectrum["raw"],
                               **{f"spectrum_{k}": v for k, v in spectra.items()}, "locked_times": times,
                               **{f"locked/{k}": v for k, v in courses.items()}}.items():
                group.create_dataset(name, data=np.asarray(data, dtype=np.float32 if data.ndim > 1 else None))
            group.create_dataset("rim", data=rim_index(names))
            group.attrs.update({"condition": run.condition, "run": str(run.run), "trunk_mismatch_t": mismatch,
                                **line_noise_qa(line_freqs, lines),
                                **{f"kept_{key.replace('/', '_')}": int(n) for key, n in kept.items()},
                                **{f"events_{kind}": int(len(s)) for kind, s in events.items()}})
            inputs.extend([source, *(p for paths in streams.values() for p in (paths["cleaned"], paths["artifact"]))])
            del cleaned, trunk, versions
    partial.replace(path)
    save_sidecar(path, {"stage": "cleaning_checks", "subject": subject, "runs": runs,
                        "inputs": [str(p) for p in inputs]})
    return WorkflowResult(stage="cleaning_checks", inputs=tuple(inputs), outputs=(path,), settings={"subject": subject})


def _finite(value):
    """``value`` with every non-finite number as None: JSON has no NaN."""
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def checks_group(
    project: ProjectConfig, *, subjects: Optional[Sequence[str]] = None, output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """The cohort's cleaning checks: the group file that the figures read, with the numbers the report quotes
    in its sidecar. Recordings are averaged within subject first; medians are over subjects."""
    layout, destination = _layouts(project, output_root)
    selected = list(subjects or staged_subjects(project.bids_root))
    inputs = []

    # Cleaning: per recording, log10 power on the median magnetometer and over the rim; the line spectra; the
    # artifact-locked courses over the random level rescaled to each kind's count in that version (noise falls
    # as 1/sqrt(n)).
    collect, owners = {}, []
    qa = {}  # mne-denoise line-noise numbers per subject, from runs that store them
    for subject in selected:
        source = require_file(layout.checks(subject=subject, check="cleaning"),
                              purpose=f"{subject} cleaning checks; run `meg checks --check cleaning` first")
        inputs.append(source)
        with h5py.File(source, "r") as handle:
            for run in handle:
                group, rim = handle[run], handle[run]["rim"][:]
                entry = {f"line_{v}": np.median(np.log10(group[f"line_{v}"][:]), axis=0) for v in ("raw", "zapline", "notch")}
                for version in ("raw", "trunk", "dss", "ica"):
                    power = np.log10(group[f"spectrum_{version}"][:])
                    entry[f"{version}_median"], entry[f"{version}_rim"] = np.median(power, axis=0), power[rim].mean(axis=0)
                for kind in LOCKED_KINDS[:-1]:
                    for version in ("trunk", "dss", "ica"):
                        n, n_random = (group.attrs.get(f"kept_{k}_{version}", 0) for k in (kind, "random"))
                        key, floor = f"locked/{kind}/{version}", f"locked/random/{version}"
                        usable = n >= 10 and n_random > 0 and key in group and floor in group
                        entry[f"locked_{kind}_{version}"] = (
                            20 * np.log10(group[key][:] / (group[floor][:] * np.sqrt(n_random / n)))
                            if usable else np.full(group["locked_times"].shape, np.nan))
                for key, value in entry.items():
                    collect.setdefault(key, []).append(value)
                owners.append(subject)
                for key, value in group.attrs.items():
                    if key.startswith("qa_"):
                        qa.setdefault(key, {}).setdefault(subject, []).append(float(value))
                freqs, line_freqs, times = group["freqs"][:], group["line_freqs"][:], group["locked_times"][:]
    owners = np.array(owners)
    by_subject = {key: np.stack([np.nanmean(np.stack(values)[owners == s], axis=0) for s in selected])
                  for key, values in collect.items()}
    cleaning = destination.checks(subject="group", check="cleaning")
    cleaning.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(cleaning, "w") as handle:
        for key, value in {"freqs": freqs, "line_freqs": line_freqs, "locked_times": times, **by_subject}.items():
            handle.create_dataset(key, data=value)
        handle.create_dataset("subjects", data=np.array(selected, dtype="S"))
    nine = tonic_muscle_mask(freqs, by_subject["trunk_rim"], by_subject["trunk_median"])

    def band(values, f, lo, hi):
        return values[:, (f >= lo) & (f <= hi)].mean(axis=1)

    numbers = {"stream_change_db": {}, "artifact_peak_db": {}}
    # Median over subjects of each subject's mean over runs; absent for cohorts checked before these were stored.
    numbers["line_qa"] = {
        key: {"median": round(float(np.median([np.mean(v) for v in per.values()])), 3), "n_subjects": len(per)}
        for key, per in qa.items()
    }
    for place in ("median", "rim"):
        for stream in STREAMS:
            change = 10 * (by_subject[f"{stream}_{place}"] - by_subject[f"trunk_{place}"])
            for lo, hi, name in ((9, 13, "alpha"), (16, 24, "beta"), (65, 100, "65-100")):
                numbers["stream_change_db"][f"{place}_{stream}_{name}"] = {
                    label: round(float(np.median(band(change[members], freqs, lo, hi))), 2) if members.any() else None
                    for label, members in (("the_23", ~nine), ("the_nine", nine))}
    window = (times >= -0.1) & (times <= 0.3)
    for kind in LOCKED_KINDS[:-1]:
        curves = {v: np.nanmedian(by_subject[f"locked_{kind}_{v}"], axis=0) for v in ("trunk", "dss", "ica")}
        if np.isnan(curves["trunk"][window]).all():  # no subject with 10 events of this kind
            numbers["artifact_peak_db"][kind] = None
            continue
        peak = np.flatnonzero(window)[np.nanargmax(curves["trunk"][window])]
        numbers["artifact_peak_db"][kind] = {"time_s": round(float(times[peak]), 3),
                                             **{v: round(float(c[peak]), 1) for v, c in curves.items()},
                                             **{f"{v}_max": round(float(np.nanmax(c[window])), 1) for v, c in curves.items()}}
    tonic_subjects = [s for s, flag in zip(selected, nine) if flag]
    save_sidecar(cleaning, {"stage": "cleaning_checks_group", "subjects": selected, "n_recordings": int(owners.size),
                            "tonic_muscle_subjects": tonic_subjects, "numbers": _finite(numbers),
                            "inputs": [str(p) for p in inputs]})
    return WorkflowResult(stage="checks_group", inputs=tuple(inputs), outputs=(cleaning,),
                          settings={"subjects": selected})
