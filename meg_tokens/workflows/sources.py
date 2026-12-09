"""Source reconstruction over the cleaned recordings: per-subject models, then
per-run forward and per-stream inverse operators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import mne
import numpy as np

from meg_tokens.core import STREAMS, ProjectConfig, RunSpec, WorkflowResult
from meg_tokens.io import DerivativeLayout, require_file, runtime_provenance, save_sidecar
from meg_tokens.meg.meg_bids import nearest_emptyroom, task_meg_sessions
from meg_tokens.meg.preprocessing import stream_paths
from meg_tokens.meg.sources import (
    COVARIANCE_METHOD,
    DEPTH,
    LOOSE,
    MINDIST_MM,
    SPACING,
    VOLUME_SPACING_MM,
    band_noise_covariances,
    cleaning_operator,
    deep_structures,
    head_model,
    inverse,
    preprocess_emptyroom,
)


def source_models(
    project: ProjectConfig,
    *,
    subjects: Sequence[str],
    output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """Each subject's noise covariance, BEM solution and source space."""
    layout = DerivativeLayout(output_root or project.bids_root, task=project.task)
    subjects_dir = Path(project.subjects_dir)
    outputs: list[Path] = []
    for subject in subjects:
        paths = layout.source_models(subject=subject)
        paths["cov"].parent.mkdir(parents=True, exist_ok=True)

        emptyroom, hours = nearest_emptyroom(project.bids_root, subject)
        er_raw, er_record = preprocess_emptyroom(emptyroom)
        meta = runtime_provenance(packages=("mne",))
        cov = mne.compute_raw_covariance(
            er_raw, picks="mag", method=COVARIANCE_METHOD, verbose=False
        )
        cov.save(paths["cov"], overwrite=True, verbose=False)
        save_sidecar(
            paths["cov"],
            {
                **meta,
                **er_record,
                "method": COVARIANCE_METHOD,
                "hours_from_recording": round(hours, 1),
            },
        )
        band_covs, band_records = band_noise_covariances(er_raw)
        for band, band_cov in band_covs.items():
            band_path = layout.band_noise_cov(subject=subject, band=band)
            band_cov.save(band_path, overwrite=True, verbose=False)
            save_sidecar(
                band_path,
                {
                    **meta,
                    **er_record,
                    **band_records[band],
                    "hours_from_recording": round(hours, 1),
                },
            )
            outputs.append(band_path)
        del er_raw

        bem, src, bem_record = head_model(subject, subjects_dir)
        mne.write_bem_solution(paths["bem"], bem, overwrite=True, verbose=False)
        src.save(paths["src"], overwrite=True, verbose=False)
        save_sidecar(paths["bem"], {**meta, **bem_record})
        save_sidecar(
            paths["src"],
            {
                **meta,
                "spacing": SPACING,
                "volume_spacing_mm": VOLUME_SPACING_MM,
                "n_sources": int(sum(space["nuse"] for space in src)),
                "n_cortical_sources": int(src[0]["nuse"] + src[1]["nuse"]),
                "n_deep_sources": {
                    name: int(where.size)
                    for name, where in deep_structures(src, subjects_dir).items()
                },
            },
        )

        outputs.extend(paths.values())
    return WorkflowResult(
        stage="source_models",
        outputs=tuple(outputs),
        settings={"subjects": list(subjects)},
    )


def load_cleaning_map(
    layout: DerivativeLayout,
    run: RunSpec,
    stream: str,
) -> tuple[mne.io.BaseRaw, np.ndarray, int, dict]:
    """Read a stream's cleaned run, artifact estimate, and rank, and fit its linear cleaning map."""
    paths = stream_paths(layout, run.subject, run.condition, run.run, stream)
    label = f"{run.subject} {run.condition} {run.run} {stream}"
    raw = mne.io.read_raw_fif(
        require_file(paths["cleaned"], purpose=f"{label} cleaned"),
        preload=True,
        verbose=False,
    )
    artifact = mne.io.read_raw_fif(
        require_file(paths["artifact"], purpose=f"{label} artifact"),
        preload=True,
        verbose=False,
    )
    sidecar = require_file(paths["sidecar"], purpose=f"{label} sidecar")
    rank = json.loads(sidecar.read_text(encoding="utf-8"))["rank"]
    operator, record = cleaning_operator(raw, artifact, rank)
    return raw, operator, rank, record


def source_operators(
    project: ProjectConfig,
    run: RunSpec,
    *,
    streams: Sequence[str] = STREAMS,
    output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """One recording's forward model and, per stream, its inverse operator."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    models = {
        kind: require_file(
            path,
            purpose=f"{run.subject} {kind}; run `meg source-models` first",
        )
        for kind, path in destination.source_models(subject=run.subject).items()
    }
    trans = require_file(
        layout.trans(
            subject=run.subject,
            run=run.run,
            condition=run.condition,
        ),
        purpose=f"{run.subject} {run.condition} {run.run} transform; run `meg coreg` first",
    )
    run_label = f"{run.subject} {run.condition} {run.run}"
    recordings = {
        stream: {
            kind: require_file(path, purpose=f"{run_label} {stream} {kind}")
            for kind, path in stream_paths(
                layout, run.subject, run.condition, run.run, stream
            ).items()
        }
        for stream in streams
    }
    entities = dict(subject=run.subject, run=run.run, condition=run.condition)

    # Every stream carries the run's own head position and channels; the
    # forward model is one per recording.
    fwd = mne.make_forward_solution(
        mne.io.read_info(recordings[streams[0]]["cleaned"], verbose=False),
        trans=str(trans),
        src=mne.read_source_spaces(models["src"], verbose=False),
        bem=mne.read_bem_solution(models["bem"], verbose=False),
        meg=True,
        eeg=False,
        mindist=MINDIST_MM,
        verbose=False,
    )
    meta = runtime_provenance(packages=("mne",))
    fwd_path = destination.forward(**entities)
    fwd_path.parent.mkdir(parents=True, exist_ok=True)
    mne.write_forward_solution(fwd_path, fwd, overwrite=True, verbose=False)
    save_sidecar(
        fwd_path,
        {
            **meta,
            "subject": run.subject,
            "condition": run.condition,
            "run": run.run,
            "n_sources": int(fwd["nsource"]),
        },
    )
    outputs = [fwd_path]

    cov = mne.read_cov(models["cov"], verbose=False)
    for stream in streams:
        raw, cleaning, rank, record = load_cleaning_map(layout, run, stream)
        operator = inverse(raw.info, fwd, cov, cleaning, rank)
        inv_path = destination.inverse(**entities, stream=stream)
        mne.minimum_norm.write_inverse_operator(inv_path, operator, overwrite=True, verbose=False)
        save_sidecar(
            inv_path,
            {
                **meta,
                **record,
                "stream": stream,
                "loose": LOOSE,
                "depth": DEPTH,
            },
        )
        outputs.append(inv_path)

    return WorkflowResult(
        stage="source_operators",
        outputs=tuple(outputs),
        settings={"run": f"{run.subject} {run.condition} {run.run}", "streams": list(streams)},
    )


def source_operator_subjects(
    project: ProjectConfig,
    *,
    subjects: Sequence[str],
    streams: Sequence[str] = STREAMS,
    output_root: Optional[str | Path] = None,
) -> WorkflowResult:
    """Every Fast and Slow recording of the selected subjects."""
    results = [
        source_operators(project, run, streams=streams, output_root=output_root)
        for subject in subjects
        for run, _ in task_meg_sessions(project.bids_root, subject, task=project.task)
    ]
    return WorkflowResult(
        stage="source_operators",
        outputs=tuple(path for result in results for path in result.outputs),
        settings={"subjects": list(subjects), "streams": list(streams)},
    )
