"""MEG preprocessing and epoching workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import mne
import pandas as pd

from meg_tokens.behavior.tables import read_trial_features
from meg_tokens.core import (
    STREAMS,
    EpochingConfig,
    ProjectConfig,
    RunSpec,
    WorkflowResult,
)
from meg_tokens.core.entities import condition_key
from meg_tokens.io import DerivativeLayout, load_table, save_table
from meg_tokens.meg.epoching import (
    OUTLIER_SD,
    amplitudes,
    drop_outliers,
    epoch,
    outlier_thresholds,
    paired_trials,
    save_epochs,
    trial_metadata,
)
from meg_tokens.meg.meg_bids import (
    raw_meg_path,
    resolve_subjects,
    task_meg_sessions,
)
from meg_tokens.meg.preprocessing import (
    artifact_events,
    build_trunk,
    read_staged_raw,
    run_stream,
    save_stream,
)

AMPLITUDE_MEASURE = "log10 peak-to-peak (T), analysis window"
AMPLITUDE_ID_COLUMNS = ("condition", "run", "lock", "trial")


def preprocess_run(
    project: ProjectConfig,
    run: RunSpec,
) -> WorkflowResult:
    """Preprocess one staged CTF recording through every stream.

    Resolves its own input from the run's identity rather than being handed a
    path, so exactly one place knows where Stage 0 puts a recording.
    """
    if not run.condition:
        raise ValueError(
            f"{run.subject} run {run.run} needs a condition: every subject has an "
            "acq-fast run 1 and an acq-slow run 1, so a run number alone names two "
            "different recordings. Pass a labelled run such as 'Fast1', or the "
            "condition explicitly."
        )
    input_path = raw_meg_path(
        project.bids_root, run.subject, run.condition, run.run, task=project.task
    ).fpath
    # A CTF session is a directory, so the file-shaped existence helpers reject
    # it out of hand.
    if not input_path.is_dir():
        raise FileNotFoundError(
            f"No staged raw MEG for {run.subject} {run.condition} run {run.run} at "
            f"{input_path}. Run `meg-tokens meg apply-raw-staging` first."
        )
    # The trunk is built once and shared: computing bad segments per stream
    # would make the streams differ in two ways at once, and the comparison
    # between cleaners would not mean anything.
    raw, source_grade = read_staged_raw(input_path)
    trunk, trunk_record = build_trunk(raw, source_grade)
    events = artifact_events(trunk)

    outputs: list[Path] = []
    ranks: dict[str, int] = {}
    for stream in STREAMS:
        cleaned, artifact, stream_record = run_stream(trunk, events, stream)
        paths = save_stream(
            cleaned,
            artifact,
            stream_record,
            trunk_record,
            DerivativeLayout(project.bids_root, task=project.task),
            run.subject,
            run.condition,
            run.run,
        )
        outputs.extend(paths.values())
        ranks[stream] = trunk_record["n_meg_channels"] - stream_record["n_dimensions_removed"]
        del cleaned, artifact

    return WorkflowResult(
        stage="meg_preprocessing",
        outputs=tuple(outputs),
        settings={
            "subject": run.subject,
            "run": run.run,
            "condition": run.condition,
            "streams": list(STREAMS),
            "compensation_applied": trunk_record["compensation_applied"],
            "annotated_seconds": trunk_record["trunk_annotated_seconds"],
            "rank": ranks,
        },
    )


def _cut_epochs(project: ProjectConfig, subject: str, settings: EpochingConfig):
    """Every stream and lock of one subject's Fast and Slow runs, as the marks leave them.

    The go cues are paired with the behavioral log once per run; every stream
    and lock is cut from that one pairing, so the streams differ only in what
    the cleaners did to the data. Yields the run, stream, lock, epochs and the
    sidecar record.
    """
    layout = DerivativeLayout(project.bids_root, task=project.task)
    features = read_trial_features(layout.behavior_trial_features())
    sessions = task_meg_sessions(project.bids_root, subject, task=project.task)
    if not sessions:
        raise FileNotFoundError(f"No staged raw MEG for {subject} under {project.bids_root}")
    for run, _ in sessions:
        go, trials, alignment = paired_trials(project, run, return_alignment=True)
        this_run = features[
            (features["subject"] == run.subject)
            & (features["condition"] == run.condition)
            & (features["run"].astype(str) == str(run.run))
        ]
        metadata = trial_metadata(trials, this_run)
        for stream in settings.streams:
            raw_path = layout.preprocessed_raw(
                subject=run.subject, run=run.run, condition=run.condition, processing=stream
            )
            raw = mne.io.read_raw_fif(raw_path, preload=True, verbose=False)
            for lock in settings.locks:
                record = {
                    "subject": run.subject,
                    "condition": condition_key(run.condition),
                    "run": str(run.run),
                    "stream": stream,
                    "n_trials": len(trials),
                    **alignment,
                }
                yield run, stream, lock, epoch(raw, go, metadata, lock), record
            del raw


def epoch_amplitude_subjects(
    project: ProjectConfig,
    *,
    subjects: Sequence[str],
    settings: EpochingConfig = EpochingConfig(),
) -> WorkflowResult:
    """Each subject's per-epoch peak-to-peak on every magnetometer, one table per stream.

    The epochs are those the marks leave; the cohort's outlier thresholds are
    computed from these tables, before any epoch is dropped as an outlier.
    """
    layout = DerivativeLayout(project.bids_root, task=project.task)
    outputs: list[Path] = []
    for subject in subjects:
        tables: dict[str, list[pd.DataFrame]] = {stream: [] for stream in settings.streams}
        for run, stream, lock, epochs, _ in _cut_epochs(project, subject, settings):
            table = amplitudes(epochs)
            table.insert(0, "trial", epochs.metadata["nTrialIndex"].to_numpy())
            table.insert(0, "lock", lock)
            table.insert(0, "run", str(run.run))
            table.insert(0, "condition", condition_key(run.condition))
            tables[stream].append(table)
        for stream, parts in tables.items():
            outputs.append(
                save_table(
                    layout.epoch_amplitudes(subject=subject, stream=stream),
                    pd.concat(parts, ignore_index=True),
                    metadata={"subject": subject, "stream": stream, "measure": AMPLITUDE_MEASURE},
                )
            )
    return WorkflowResult(
        stage="meg_epoch_amplitudes",
        outputs=tuple(outputs),
        settings={
            "subjects": list(subjects),
            "locks": list(settings.locks),
            "streams": list(settings.streams),
        },
    )


def epoch_thresholds(
    project: ProjectConfig,
    *,
    subjects: Optional[Sequence[str]] = None,
    settings: EpochingConfig = EpochingConfig(),
) -> WorkflowResult:
    """The cohort's outlier threshold per stream, lock and magnetometer.

    Pools every subject's amplitude table; a subject without one raises, since
    thresholds from part of the cohort would quietly differ from the rule.
    """
    layout = DerivativeLayout(project.bids_root, task=project.task)
    selected = resolve_subjects(project.bids_root, subjects)
    outputs: list[Path] = []
    for stream in settings.streams:
        paths = [layout.epoch_amplitudes(subject=subject, stream=stream) for subject in selected]
        pooled = pd.concat([load_table(path) for path in paths], ignore_index=True)
        sensors = [column for column in pooled.columns if column not in AMPLITUDE_ID_COLUMNS]
        rows = []
        for lock in settings.locks:
            this = pooled.loc[pooled["lock"] == lock, sensors]
            if this.empty:
                raise ValueError(f"no {lock} epochs in the {stream} amplitude tables")
            rows.append({"lock": lock, **outlier_thresholds(this).to_dict()})
        outputs.append(
            save_table(
                layout.epoch_thresholds(stream=stream),
                pd.DataFrame(rows),
                metadata={
                    "stream": stream,
                    "subjects": selected,
                    "outlier_sd": OUTLIER_SD,
                    "measure": AMPLITUDE_MEASURE,
                    "n_epochs": {
                        lock: int((pooled["lock"] == lock).sum()) for lock in settings.locks
                    },
                },
            )
        )
    return WorkflowResult(
        stage="meg_epoch_thresholds",
        outputs=tuple(outputs),
        settings={
            "subjects": selected,
            "locks": list(settings.locks),
            "streams": list(settings.streams),
        },
    )


def epoch_subjects(
    project: ProjectConfig,
    *,
    subjects: Sequence[str],
    settings: EpochingConfig = EpochingConfig(),
    output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """Epoch every staged Fast and Slow run of the selected subjects, per stream and lock.

    The marks drop what they touch; then the cohort's outlier thresholds
    (:func:`epoch_thresholds`) drop what stands out against the other people.
    """
    layout = DerivativeLayout(project.bids_root, task=project.task)
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    thresholds = {
        stream: load_table(layout.epoch_thresholds(stream=stream)).set_index("lock")
        for stream in settings.streams
    }
    outputs: list[Path] = []
    for subject in subjects:
        for run, stream, lock, epochs, record in _cut_epochs(project, subject, settings):
            path = destination.epochs(
                subject=run.subject,
                run=run.run,
                condition=run.condition,
                alignment=lock,
                stream=stream,
            )
            cleaned = drop_outliers(epochs, thresholds[stream].loc[lock])
            outputs.append(save_epochs(cleaned, path, record))

    return WorkflowResult(
        stage="meg_epoching",
        outputs=tuple(outputs),
        settings={
            "subjects": list(subjects),
            "locks": list(settings.locks),
            "streams": list(settings.streams),
            "outlier_sd": OUTLIER_SD,
        },
    )
