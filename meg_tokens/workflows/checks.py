"""The checks behind the report's MEG figures (``docs/meg.md``, Checks): per subject, then the cohort.

    meg checks --check cleaning    every staged run: line noise, clean spectra, artifact-locked averages
    meg checks --check flicker     every Fast and Slow run, per stream: the token flicker, with and without
                                   the task events' responses regressed out
    analyze checks                 the cohort's summaries and the numbers the report quotes (sidecars)
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Optional, Sequence

import h5py
import mne
import numpy as np
from scipy.stats import ttest_1samp

from meg_tokens.behavior.tables import read_behavior_table
from meg_tokens.core import ProjectConfig, WorkflowResult
from meg_tokens.io import DerivativeLayout, require_file, save_sidecar
from meg_tokens.meg.band_power import remove_event_responses
from meg_tokens.meg.checks import (
    TONIC_MUSCLE_SUBJECTS, artifact_locked, clean_spectra, line_noise, line_noise_qa, parse_token_times,
    random_times, rim_index, token_windows, window_spectra,
)
from meg_tokens.meg.epoching import task_events
from meg_tokens.meg.meg_bids import epoched_meg_runs, raw_meg_path, raw_meg_sessions, staged_subjects
from meg_tokens.meg.preprocessing import (
    STREAMS, artifact_events, magnetometer_names, magnetometer_picks, read_staged_raw, repair_flux_jumps, stream_paths,
)
from meg_tokens.workflows.band_power import paired_trials

CHECKS = ("cleaning", "flicker")
FLICKER_VERSIONS = ("original", "regression", "crossfit")
# The regression fitted on the run itself, and on other trials than the ones it cleans (10 folds).
REGRESSION_FOLDS = {"regression": None, "crossfit": 10}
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
            source = raw_meg_path(project.bids_root, subject, run.condition, run.run, task=project.task)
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


def flicker_checks(
    project: ProjectConfig, subject: str, *, stream: str, output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """One subject's token flicker in one stream, over every Fast and Slow run: the summed magnetometer
    spectra of 1 s windows before the first token and before the press, from the cleaned recording as it is
    (``original``), with the task events' responses regressed out as the induced band power takes them out
    (``regression``), and fitted on other trials than the ones they clean (``crossfit``, 10 folds)."""
    layout, destination = _layouts(project, output_root)
    sums, counts, freqs, inputs = {}, {}, None, []
    for run, epochs_path in epoched_meg_runs(layout, subject, alignment="go", stream=stream):
        metadata = mne.read_epochs(epochs_path, preload=False, verbose=False).metadata
        behavior_path = layout.find_behavior(subject=subject, run=run.run, condition=run.condition)
        windows = token_windows(metadata, parse_token_times(read_behavior_table(behavior_path)))
        cleaned_path = stream_paths(layout, subject, run.condition, run.run, stream)["cleaned"]
        raw = mne.io.read_raw_fif(cleaned_path, preload=True, verbose=False)
        go, paired = paired_trials(project, run)
        for version in FLICKER_VERSIONS:
            data = raw if version == "original" else remove_event_responses(
                raw, partial(task_events, go, paired, run.condition), REGRESSION_FOLDS[version])[0]
            for key, onsets in windows.items():
                found, total, n = window_spectra(data, onsets)
                if n:
                    sums[f"{version}/{key}"] = sums.get(f"{version}/{key}", 0) + total
                    counts[f"{version}/{key}"] = counts.get(f"{version}/{key}", 0) + n
                    freqs = found
        inputs.extend([epochs_path, behavior_path, cleaned_path])
    if not sums:
        raise FileNotFoundError(f"{subject} {stream}: no window for the flicker check")
    path = destination.checks(subject=subject, check="flicker", stream=stream)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("freqs", data=freqs)
        for key, total in sums.items():
            handle.create_dataset(key, data=total / counts[key])
            handle[key].attrs["n_windows"] = counts[key]
    save_sidecar(path, {"stage": "flicker_checks", "subject": subject, "stream": stream, "n_windows": counts,
                        "inputs": [str(p) for p in inputs]})
    return WorkflowResult(stage="flicker_checks", inputs=tuple(inputs), outputs=(path,),
                          settings={"subject": subject, "stream": stream})


def _finite(value):
    """``value`` with every non-finite number as None: JSON has no NaN."""
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _share_test(values: np.ndarray) -> dict:
    """A per-subject log10 ratio: its geometric mean as a percentage, t, p and the subjects above zero, over the
    subjects that have it; no t or p from fewer than two."""
    values = values[np.isfinite(values)]
    test = ttest_1samp(values, 0.0) if values.size >= 2 else None
    return {"percent": round(float(100 * (10 ** values.mean() - 1)), 2) if values.size else None,
            "t": round(float(test.statistic), 2) if test else None, "p": float(test.pvalue) if test else None,
            "higher": int((values > 0).sum()), "n": int(values.size)}


def checks_group(
    project: ProjectConfig, *, subjects: Optional[Sequence[str]] = None, output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """The cohort's checks: one file per check that the figures read, each with the numbers the report quotes
    in its sidecar. Recordings are averaged within subject first; medians are over subjects."""
    layout, destination = _layouts(project, output_root)
    selected = list(subjects or staged_subjects(project.bids_root))
    outputs, inputs = [], []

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
                if "kept_ecg_trunk" not in group.attrs:
                    raise ValueError(f"{source} {run}: kept counts not stored per version, a file from before the "
                                     "versions shared their marks; rerun `meg checks --check cleaning`")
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
    nine = np.isin(selected, TONIC_MUSCLE_SUBJECTS)

    def band(values, f, lo, hi):
        return values[:, (f >= lo) & (f <= hi)].mean(axis=1)

    numbers = {"line": {}, "stream_change_db": {}, "artifact_peak_db": {}}
    # Median over subjects of each subject's mean over runs; absent for cohorts checked before these were stored.
    numbers["line_qa"] = {
        key: {"median": round(float(np.median([np.mean(v) for v in per.values()])), 3), "n_subjects": len(per)}
        for key, per in qa.items()
    }
    for centre in (60.0, 120.0):
        raw = 10 * by_subject["line_raw"]
        floor = (band(raw, line_freqs, centre - 4, centre - 1) + band(raw, line_freqs, centre + 1, centre + 4)) / 2
        for version in ("raw", "zapline", "notch"):
            x = 10 * by_subject[f"line_{version}"]
            shoulder = lambda v: (band(v, line_freqs, centre - 0.4, centre - 0.2) + band(v, line_freqs, centre + 0.2, centre + 0.4)) / 2
            numbers["line"][f"{centre:.0f}_{version}"] = {
                "over_floor_db": round(float(np.median(band(x, line_freqs, centre - 0.05, centre + 0.05) - floor)), 1),
                "shoulders_vs_raw_db": round(float(np.median(shoulder(x) - shoulder(raw))), 2)}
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
    save_sidecar(cleaning, {"stage": "cleaning_checks_group", "subjects": selected, "n_recordings": int(owners.size),
                            "tonic_muscle_subjects": list(TONIC_MUSCLE_SUBJECTS), "numbers": _finite(numbers), "inputs": [str(p) for p in inputs]})
    outputs.append(cleaning)

    # Flicker: per subject and version, log10 power with tokens over without, mean over magnetometers.
    flicker = destination.checks(subject="group", check="flicker")
    flicker_numbers, ratios, flicker_inputs = {}, {}, []
    for stream in STREAMS:
        for subject in selected:
            source = require_file(layout.checks(subject=subject, check="flicker", stream=stream),
                                  purpose=f"{subject} {stream} flicker checks; run `meg checks --check flicker` first")
            flicker_inputs.append(source)
            with h5py.File(source, "r") as handle:
                flicker_freqs = handle["freqs"][:]
                for version in FLICKER_VERSIONS:
                    found = all(f"{version}/{window}" in handle for window in ("tokens", "no_tokens"))
                    ratios.setdefault(f"{version}_{stream}", []).append(
                        np.log10(handle[f"{version}/tokens"][:] / handle[f"{version}/no_tokens"][:]).mean(axis=0)
                        if found else np.full(flicker_freqs.shape, np.nan))
    with h5py.File(flicker, "w") as handle:
        handle.create_dataset("freqs", data=flicker_freqs)
        for key, values in ratios.items():
            handle.create_dataset(key, data=np.stack(values))
        handle.create_dataset("subjects", data=np.array(selected, dtype="S"))
    for key, values in ratios.items():
        values = np.stack(values)
        for harmonic in (5.0, 10.0, 15.0, 20.0):
            at = np.argmin(np.abs(flicker_freqs - harmonic))
            side = [np.argmin(np.abs(flicker_freqs - (harmonic - 2))), np.argmin(np.abs(flicker_freqs - (harmonic + 2)))]
            flicker_numbers[f"{key}_{harmonic:.0f}hz"] = _share_test(values[:, at] - values[:, side].mean(axis=1))
    save_sidecar(flicker, {"stage": "flicker_checks_group", "subjects": selected, "excess_over_neighbours": _finite(flicker_numbers),
                           "inputs": [str(p) for p in flicker_inputs]})
    outputs.append(flicker)

    return WorkflowResult(stage="checks_group", inputs=tuple(inputs + flicker_inputs), outputs=tuple(outputs),
                          settings={"subjects": selected})


__all__ = ["CHECKS", "cleaning_checks", "flicker_checks", "checks_group"]
