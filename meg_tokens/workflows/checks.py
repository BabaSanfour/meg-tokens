"""Cleaning checks behind the report's MEG figures (``docs/meg.md``, Checks).

meg checks --check cleaning    per-subject line noise, spectra, artifact-locked averages
analyze checks                 cohort summaries and report numbers (sidecars)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import h5py
import mne
import numpy as np

from meg_tokens.core import ProjectConfig, WorkflowResult
from meg_tokens.core.constants import STREAM_CHANGE_BANDS, STREAMS
from meg_tokens.io import DerivativeLayout, require_file, save_sidecar
from meg_tokens.meg.checks import (
    artifact_locked,
    clean_spectra,
    line_noise,
    line_noise_qa,
    random_times,
    rim_index,
    tonic_muscle_mask,
)
from meg_tokens.meg.meg_bids import raw_meg_path, raw_meg_sessions, resolve_subjects
from meg_tokens.meg.preprocessing import (
    artifact_events,
    magnetometer_names,
    magnetometer_picks,
    read_staged_raw,
    repair_flux_jumps,
    stream_paths,
)

CHECKS = ("cleaning",)
LOCKED_KINDS = ("ecg", "blink", "saccade_positive", "saccade_negative", "random")
LINE_VERSIONS = ("raw", "zapline", "notch")
MIN_LOCKED_EVENTS = 10
LOCKED_PEAK_WINDOW_S = (-0.1, 0.3)


def _layouts(
    project: ProjectConfig, output_root: Optional[str | Path]
) -> tuple[DerivativeLayout, DerivativeLayout]:
    return (
        DerivativeLayout(project.bids_root, task=project.task),
        DerivativeLayout(output_root or project.bids_root, task=project.task),
    )


def cleaning_checks(
    project: ProjectConfig, subject: str, *, output_root: Optional[str | Path] = None
) -> WorkflowResult:
    """Line-noise spectra, clean spectra, and artifact-locked averages per staged run.

    Every compared version carries the union of both streams' marks (each holds the
    trunk's marks and its post-cleaning marks), so versions differ only in their data
    and not in excluded segments. Writes one HDF5 file with one group per run.
    """
    layout, destination = _layouts(project, output_root)
    path = destination.checks(subject=subject, check="cleaning")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    inputs: list[Path] = []
    runs: list[str] = []
    first_stream, second_stream = STREAMS
    sessions = raw_meg_sessions(project.bids_root, subject, task=project.task)
    with h5py.File(partial, "w") as handle:
        for index, (run, _) in enumerate(sessions):
            run_label = f"{run.condition}{run.run}"
            runs.append(run_label)
            group = handle.create_group(run_label)
            source = raw_meg_path(
                project.bids_root, subject, run.condition, run.run, task=project.task
            ).fpath
            streams = {
                stream: stream_paths(layout, subject, run.condition, run.run, stream)
                for stream in STREAMS
            }
            held = [
                mne.io.read_raw_fif(paths["cleaned"], verbose=False).annotations
                for paths in streams.values()
            ]
            marks = sum(held[1:], held[0])
            raw, _ = read_staged_raw(source)
            repair_flux_jumps(raw)
            names = magnetometer_names(raw.info)
            line_freqs, lines = line_noise(raw)
            raw_freqs, raw_spectrum = clean_spectra(
                {"raw": raw.set_annotations(marks, verbose=False)}
            )
            del raw

            cleaned = {
                stream: mne.io.read_raw_fif(
                    paths["cleaned"], preload=True, verbose=False
                ).set_annotations(marks)
                for stream, paths in streams.items()
            }
            trunk = cleaned[first_stream].copy()
            picks = magnetometer_picks(trunk.info)
            artifacts = {
                stream: mne.io.read_raw_fif(paths["artifact"], verbose=False).get_data(picks=picks)
                for stream, paths in streams.items()
            }
            trunk._data[picks] += artifacts[first_stream]
            rebuilt = cleaned[second_stream].get_data(picks=picks) + artifacts[second_stream]
            mismatch = float(np.abs(rebuilt - trunk.get_data(picks=picks)).max())
            del artifacts, rebuilt
            versions = {"trunk": trunk, **cleaned}
            freqs, spectra = clean_spectra(versions)
            if not np.array_equal(freqs, raw_freqs):
                raise ValueError(
                    f"{subject} {run_label}: raw and cleaned spectra differ in frequency"
                )
            events = artifact_events(trunk)
            events["random"] = random_times(
                trunk.n_times, trunk.info["sfreq"], max(len(events["ecg"]), 1), seed=index
            )
            times, courses, kept = artifact_locked(versions, events)

            datasets = {
                "line_freqs": line_freqs,
                **{f"line_{k}": v for k, v in lines.items()},
                "freqs": freqs,
                "spectrum_raw": raw_spectrum["raw"],
                **{f"spectrum_{k}": v for k, v in spectra.items()},
                "locked_times": times,
                **{f"locked/{k}": v for k, v in courses.items()},
            }
            for name, data in datasets.items():
                dtype = np.float32 if data.ndim > 1 else None
                group.create_dataset(name, data=np.asarray(data, dtype=dtype))
            group.create_dataset("rim", data=rim_index(names))
            group.attrs.update(
                {
                    "condition": run.condition,
                    "run": str(run.run),
                    "trunk_mismatch_t": mismatch,
                    **line_noise_qa(line_freqs, lines),
                    **{f"kept_{k.replace('/', '_')}": int(n) for k, n in kept.items()},
                    **{f"events_{kind}": int(len(s)) for kind, s in events.items()},
                }
            )
            inputs.append(source)
            for paths in streams.values():
                inputs.extend((paths["cleaned"], paths["artifact"]))
            del cleaned, trunk, versions
    partial.replace(path)
    save_sidecar(
        path,
        {
            "stage": "cleaning_checks",
            "subject": subject,
            "runs": runs,
            "inputs": [str(p) for p in inputs],
        },
    )
    return WorkflowResult(stage="cleaning_checks", outputs=(path,), settings={"subject": subject})


def _finite(value):
    """``value`` with every non-finite number as None: JSON has no NaN."""
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def checks_group(
    project: ProjectConfig,
    *,
    subjects: Optional[Sequence[str]] = None,
    output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """Cohort cleaning summaries and report sidecar numbers.

    Recordings are averaged within subject first; cohort medians are over subjects.
    """
    layout, destination = _layouts(project, output_root)
    selected = resolve_subjects(project.bids_root, subjects)
    inputs: list[Path] = []
    spectrum_versions = ("raw", "trunk", *STREAMS)
    locked_versions = ("trunk", *STREAMS)
    per_subject: dict[str, list[np.ndarray]] = {}
    qa: dict[str, dict[str, list[float]]] = {}
    n_recordings = 0

    for subject in selected:
        source = require_file(
            layout.checks(subject=subject, check="cleaning"),
            purpose=f"{subject} cleaning checks; run `meg checks --check cleaning` first",
        )
        inputs.append(source)
        subject_runs: dict[str, list[np.ndarray]] = {}
        with h5py.File(source, "r") as handle:
            for run in handle:
                group = handle[run]
                rim = group["rim"][:]
                entry = {
                    f"line_{v}": np.median(np.log10(group[f"line_{v}"][:]), axis=0)
                    for v in LINE_VERSIONS
                }
                for version in spectrum_versions:
                    power = np.log10(group[f"spectrum_{version}"][:])
                    entry[f"{version}_median"] = np.median(power, axis=0)
                    entry[f"{version}_rim"] = power[rim].mean(axis=0)
                for kind in LOCKED_KINDS[:-1]:
                    for version in locked_versions:
                        n = group.attrs.get(f"kept_{kind}_{version}", 0)
                        n_random = group.attrs.get(f"kept_random_{version}", 0)
                        key = f"locked/{kind}/{version}"
                        floor = f"locked/random/{version}"
                        usable = (
                            n >= MIN_LOCKED_EVENTS
                            and n_random > 0
                            and key in group
                            and floor in group
                        )
                        if usable:
                            scale = np.sqrt(n_random / n)
                            curve = 20 * np.log10(group[key][:] / (group[floor][:] * scale))
                        else:
                            curve = np.full(group["locked_times"].shape, np.nan)
                        entry[f"locked_{kind}_{version}"] = curve
                for key, value in entry.items():
                    subject_runs.setdefault(key, []).append(value)
                n_recordings += 1
                for key, value in group.attrs.items():
                    if key.startswith("qa_"):
                        qa.setdefault(key, {}).setdefault(subject, []).append(float(value))
                freqs = group["freqs"][:]
                line_freqs = group["line_freqs"][:]
                times = group["locked_times"][:]
        for key, values in subject_runs.items():
            per_subject.setdefault(key, []).append(np.nanmean(np.stack(values), axis=0))

    by_subject = {key: np.stack(values) for key, values in per_subject.items()}
    cleaning = destination.checks(subject="group", check="cleaning")
    cleaning.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(cleaning, "w") as handle:
        datasets = {"freqs": freqs, "line_freqs": line_freqs, "locked_times": times, **by_subject}
        for key, value in datasets.items():
            handle.create_dataset(key, data=value)
        handle.create_dataset("subjects", data=np.array(selected, dtype="S"))
    nine = tonic_muscle_mask(freqs, by_subject["trunk_rim"], by_subject["trunk_median"])

    numbers: dict[str, dict] = {"stream_change_db": {}, "artifact_peak_db": {}}
    numbers["line_qa"] = {
        key: {
            "median": round(float(np.median([np.mean(v) for v in per.values()])), 3),
            "n_subjects": len(per),
        }
        for key, per in qa.items()
    }
    for place in ("median", "rim"):
        for stream in STREAMS:
            change = 10 * (by_subject[f"{stream}_{place}"] - by_subject[f"trunk_{place}"])
            for name, (lo, hi) in STREAM_CHANGE_BANDS:
                band_mean = change[:, (freqs >= lo) & (freqs <= hi)].mean(axis=1)
                numbers["stream_change_db"][f"{place}_{stream}_{name}"] = {
                    label: round(float(np.median(band_mean[members])), 2) if members.any() else None
                    for label, members in (("the_23", ~nine), ("the_nine", nine))
                }
    lo_t, hi_t = LOCKED_PEAK_WINDOW_S
    window = (times >= lo_t) & (times <= hi_t)
    for kind in LOCKED_KINDS[:-1]:
        curves = {
            v: np.nanmedian(by_subject[f"locked_{kind}_{v}"], axis=0) for v in locked_versions
        }
        if np.isnan(curves["trunk"][window]).all():
            numbers["artifact_peak_db"][kind] = None
            continue
        peak = np.flatnonzero(window)[np.nanargmax(curves["trunk"][window])]
        numbers["artifact_peak_db"][kind] = {
            "time_s": round(float(times[peak]), 3),
            **{v: round(float(c[peak]), 1) for v, c in curves.items()},
            **{f"{v}_max": round(float(np.nanmax(c[window])), 1) for v, c in curves.items()},
        }
    tonic_subjects = [s for s, flag in zip(selected, nine) if flag]
    save_sidecar(
        cleaning,
        {
            "stage": "cleaning_checks_group",
            "subjects": selected,
            "n_recordings": n_recordings,
            "tonic_muscle_subjects": tonic_subjects,
            "numbers": _finite(numbers),
            "inputs": [str(p) for p in inputs],
        },
    )
    return WorkflowResult(
        stage="checks_group", outputs=(cleaning,), settings={"subjects": selected}
    )
