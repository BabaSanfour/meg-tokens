"""The checks behind the report's MEG figures (``docs/meg.md``, Checks): per subject, then the cohort.

    meg checks --check cleaning    every staged run: line noise, clean spectra, artifact-locked averages
    meg checks --check flicker     every Fast and Slow run, per stream: the token flicker, with and without
                                   the task events' responses regressed out
    meg checks --check inverses    every Fast and Slow run, per stream: the inverse applied seven ways, scored
    analyze checks                 the cohort's summaries and the numbers the report quotes (sidecars)
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Optional, Sequence

import h5py
import mne
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from meg_tokens.behavior.tables import read_behavior_table
from meg_tokens.core import ProjectConfig, WorkflowResult
from meg_tokens.io import DerivativeLayout, load_table, require_file, save_sidecar, save_table
from meg_tokens.meg.band_power import remove_event_responses
from meg_tokens.meg.checks import (
    INVERSE_VARIANTS, VARIANT_LAMBDA2, MOTOR, OCCIPITAL, TONIC_MUSCLE_SUBJECTS, artifact_locked, clean_spectra, label_mask, line_noise,
    magnetometer_names, motor_lateralisation, parse_token_times, random_times, resolution, rim_index,
    token_windows, visual_share, window_spectra,
)
from meg_tokens.meg.epoching import EPOCH_CONDITIONS, task_events
from meg_tokens.meg.meg_bids import epoched_meg_runs, raw_meg_path, raw_meg_sessions, staged_subjects
from meg_tokens.meg.preprocessing import STREAMS, artifact_events, read_staged_raw, repair_flux_jumps, stream_paths
from meg_tokens.meg.sources import (
    beamformer_deep_leakage, beamformer_kernel, carried_gain, cleaning_operator, deep_leakage, deep_structures, kernel,
    require_rebuilt_operator,
)
from meg_tokens.workflows.band_power import paired_trials

CHECKS = ("cleaning", "flicker", "inverses")
# The beamformer the inverse check scores: the beta-band LCMV filters.
CHECK_BAND = "beta"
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
            picks = mne.pick_types(trunk.info, meg="mag", ref_meg=False, exclude=[])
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


def inverse_checks(
    project: ProjectConfig, subject: str, *, stream: str,
    source_root: Optional[str | Path] = None, output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """One subject's inverse operators in one stream, every Fast and Slow run with kept epochs, applied seven
    ways (``INVERSE_VARIANTS``) and scored: resolution on the cortex, the go cue's occipital share, motor
    lateralisation before and at the press, and each deep structure's own and cortical share of its estimate.
    One table, a row per run and variant; ``occipital_chance`` is the occipital share of the cortex's sources."""
    layout, destination = _layouts(project, output_root)
    sources_layout = DerivativeLayout(source_root or output_root or project.bids_root, task=project.task)
    subjects_dir = Path(project.subjects_dir)
    labels = {label.name: label for label in mne.read_labels_from_annot(subject, "aparc", subjects_dir=subjects_dir,
                                                                        verbose=False)}
    rows, inputs = [], []
    for run, _ in raw_meg_sessions(project.bids_root, subject, task=project.task):
        if run.condition not in EPOCH_CONDITIONS:
            continue
        entities = dict(subject=subject, run=run.run, condition=run.condition)
        enter_path = layout.epochs(**entities, alignment="enter", stream=stream)
        enter = mne.read_epochs(enter_path, preload=True, verbose=False) if enter_path.is_file() else None
        if enter is None or not len(enter):
            continue
        paths = stream_paths(layout, subject, run.condition, run.run, stream)
        raw = mne.io.read_raw_fif(paths["cleaned"], preload=True, verbose=False)
        artifact = mne.io.read_raw_fif(paths["artifact"], preload=True, verbose=False)
        operator, _ = cleaning_operator(raw, artifact, json.loads(paths["sidecar"].read_text())["rank"])
        info = raw.info
        del raw, artifact
        fwd = mne.read_forward_solution(
            require_rebuilt_operator(sources_layout.forward(**entities), purpose="forward"), verbose=False,
        )
        inv = mne.minimum_norm.read_inverse_operator(
            require_rebuilt_operator(sources_layout.inverse(**entities, stream=stream), purpose="inverse"), verbose=False,
        )
        # The beta-band filters: the motor lateralisation they are scored on is beta.
        filters = mne.beamformer.read_beamformer(
            require_rebuilt_operator(sources_layout.beamformer(**entities, stream=stream, band=CHECK_BAND), purpose="LCMV filters"),
        )
        names = list(inv["eigen_fields"]["col_names"])
        gain, carried = carried_gain(info, fwd, operator, names)
        structures = deep_structures(carried["src"], subjects_dir)
        src = inv["src"]
        n_cortex = src[0]["nuse"] + src[1]["nuse"]
        cortex_gain = gain[:, 3 * np.arange(n_cortex) + 2]
        occipital = label_mask(src, labels, OCCIPITAL)
        motor = {hemi: label_mask(src, labels, MOTOR, hemis=(hemi,)) for hemi in ("lh", "rh")}
        motor_rows = motor["lh"] | motor["rh"]  # the lateralisation reads these sources only
        go_path = layout.evoked_sensors(**entities, stream=stream, lock="go")
        go = None
        if go_path.is_file():
            go = mne.combine_evoked(mne.read_evokeds(go_path, verbose=False), weights="nave")
            go = go.apply_baseline((-0.2, 0.0), verbose=False).pick(names)
            inputs.append(go_path)
        enter.pick(names)
        for variant in INVERSE_VARIANTS:
            if variant == "LCMV":
                estimate = beamformer_kernel(info, filters, names)
                leakage = beamformer_deep_leakage(info, filters, fwd, operator, subjects_dir, structures=structures)
            else:
                method, lambda2 = variant.split("@")
                estimate = kernel(info, inv, method=method, lambda2=VARIANT_LAMBDA2[lambda2])[1]
                leakage = deep_leakage(info, inv, fwd, operator, subjects_dir,
                                       method=method, lambda2=VARIANT_LAMBDA2[lambda2], structures=structures)
            if estimate.shape[0] != sum(space["nuse"] for space in src):
                raise ValueError(f"{variant} estimates {estimate.shape[0]} sources, the source space holds "
                                 f"{sum(space['nuse'] for space in src)}")
            cortex = estimate[:n_cortex]
            beta, field = motor_lateralisation(cortex[motor_rows], enter,
                                               {hemi: mask[motor_rows] for hemi, mask in motor.items()})
            rows.append({
                "subject": subject, "condition": run.condition, "run": str(run.run), "stream": stream,
                "variant": variant, **resolution(cortex, cortex_gain, src),
                "visual_share": visual_share(cortex, go, occipital) if go is not None else np.nan,
                "occipital_chance": float(occipital.mean()), "motor_beta_li": beta, "motor_field_li": field,
                **{f"{share}:{structure}": values[share] for structure, values in leakage.items()
                   for share in ("own", "cortex")},
            })
        inputs.extend([enter_path, paths["cleaned"], paths["artifact"], paths["sidecar"], sources_layout.forward(**entities),
                       sources_layout.inverse(**entities, stream=stream), sources_layout.beamformer(**entities, stream=stream, band=CHECK_BAND)])
    if not rows:
        raise FileNotFoundError(f"{subject} {stream}: no Fast or Slow run with kept epochs")
    path = destination.checks(subject=subject, check="inverses", stream=stream, extension=".tsv")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_table(path, pd.DataFrame(rows))
    save_sidecar(path, {"stage": "inverse_checks", "subject": subject, "stream": stream,
                        "variants": list(INVERSE_VARIANTS), "inputs": [str(p) for p in inputs]})
    return WorkflowResult(stage="inverse_checks", inputs=tuple(inputs), outputs=(path,),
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

    # Inverses: every row, then the medians and how many subjects each variant beats sLORETA at lambda2 1 in.
    tables = []
    for stream in STREAMS:
        for subject in selected:
            source = require_file(layout.checks(subject=subject, check="inverses", stream=stream, extension=".tsv"),
                                  purpose=f"{subject} {stream} inverse checks; run `meg checks --check inverses` first")
            tables.append(load_table(source))
            inputs.append(source)
    table = pd.concat(tables, ignore_index=True)
    inverses = destination.checks(subject="group", check="inverses", extension=".tsv")
    save_table(inverses, table)
    measures = {"psf_peak_err_mm": "lower", "psf_sd_ext_mm": "lower", "ctf_peak_err_mm": "lower",
                "ctf_sd_ext_mm": "lower", "visual_share": "higher", "motor_beta_li": "higher", "motor_field_li": "higher"}
    numeric = [c for c in table.columns if c not in {"subject", "condition", "run", "stream", "variant"}]
    subject_means = table.groupby(["stream", "variant", "subject"])[numeric].mean()
    inverse_numbers = {}
    for stream in STREAMS:
        base = subject_means.loc[(stream, "sLORETA@1")]
        for variant in INVERSE_VARIANTS:
            values = subject_means.loc[(stream, variant)]
            inverse_numbers[f"{stream}/{variant}"] = {
                measure: {"median": round(float(values[measure].median()), 4),
                          **({"better_than_sloreta": int(((values[measure] < base[measure]) if better == "lower"
                                                          else (values[measure] > base[measure])).sum())}
                             if variant != "sLORETA@1" else {})}
                for measure, better in measures.items()}
            inverse_numbers[f"{stream}/{variant}"]["deep_own_percent"] = {
                column.split(":", 1)[1]: round(float(100 * values[column].median()), 2)
                for column in numeric if column.startswith("own:")}
        inverse_numbers[f"{stream}/occipital_chance"] = round(float(base["occipital_chance"].median()), 3)
    save_sidecar(inverses, {"stage": "inverse_checks_group", "subjects": selected, "n_rows": int(len(table)),
                            "numbers": _finite(inverse_numbers)})
    outputs.append(inverses)
    return WorkflowResult(stage="checks_group", inputs=tuple(inputs + flicker_inputs), outputs=tuple(outputs),
                          settings={"subjects": selected})


__all__ = ["CHECKS", "cleaning_checks", "flicker_checks", "inverse_checks", "checks_group"]
