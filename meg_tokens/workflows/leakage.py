"""Deep-structure leakage per run and stream, through MNE's resolution functions.

For each Fast and Slow run and stream it writes one JSON file with, per deep
structure, the shares of its estimate that come from itself, the cortex and
the other deep structures, how often its own test sources peak inside it, and
how many cortical test sources peak inside it (``sources.leakage_from_resolution``):

    sLORETA      the stored inverse, as band power applies it
    band LCMV    filters from the participant's pooled band covariance (the reference),
                 and with ``--per-run`` from the run's own band covariance

``summary`` takes the median of every quantity over the files of a directory.
Specification: ``docs/meg.md``.

    meg-tokens --config tokens.toml meg leakage --subjects H01 --out DIR [--bands beta] [--per-run]
    meg-tokens --config tokens.toml meg leakage --summary DIR --out summary.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import mne
import numpy as np

from meg_tokens.core import STREAMS, ProjectConfig, RunSpec
from meg_tokens.io import DerivativeLayout, require_file, runtime_provenance, save_sidecar
from meg_tokens.meg.meg_bids import task_meg_sessions
from meg_tokens.meg.sources import (
    beamformer,
    deep_structures,
    empirical_band_covariance,
    leakage_from_resolution,
    resolution_matrix,
)
from meg_tokens.workflows.beamformer_power import pooled_covariances
from meg_tokens.workflows.sources import load_cleaning_map

SHARES = ("own", "cortex", "other_deep", "unassigned_volume", "found", "found_in_cortex", "ghosts")


def recording(
    project: ProjectConfig,
    run: RunSpec,
    stream: str,
    *,
    bands: Sequence[str],
    pooled: dict[str, mne.Covariance],
    per_run: bool = False,
    source_root: Optional[str | Path] = None,
) -> dict:
    """One run and stream: sLORETA leakage and band LCMV leakage per band."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    sources_layout = DerivativeLayout(source_root or project.bids_root, task=project.task)
    subjects_dir = Path(project.subjects_dir)
    entities = dict(subject=run.subject, run=run.run, condition=run.condition)
    raw, operator, rank, _ = load_cleaning_map(layout, run, stream)
    fwd_path = require_file(sources_layout.forward(**entities), purpose="forward")
    fwd = mne.read_forward_solution(fwd_path, verbose=False)
    inv_path = require_file(sources_layout.inverse(**entities, stream=stream), purpose="inverse")
    inv = mne.minimum_norm.read_inverse_operator(inv_path, verbose=False)
    structures = deep_structures(fwd["src"], subjects_dir)
    assigned = np.zeros(fwd["src"][-1]["nuse"], dtype=bool)
    for where in structures.values():
        assigned[where] = True

    def _audit(estimator, src):
        resmat = resolution_matrix(raw.info, estimator, fwd, operator)
        return leakage_from_resolution(resmat, src, structures)

    record = {
        **runtime_provenance(packages=("mne",)),
        "subject": run.subject,
        "condition": run.condition,
        "run": run.run,
        "stream": stream,
        "rank": rank,
        "n_cortex": int(fwd["src"][0]["nuse"] + fwd["src"][1]["nuse"]),
        "unassigned_volume_sources": int((~assigned).sum()),
        "empty_structures": [name for name, where in structures.items() if where.size == 0],
        "sloreta": _audit(inv, inv["src"]),
        "lcmv": {},
    }
    for band in bands:
        noise = mne.read_cov(
            require_file(
                sources_layout.band_noise_cov(subject=run.subject, band=band),
                purpose=f"{run.subject} {band} noise covariance; run `meg source-models` first",
            ),
            verbose=False,
        )
        covariances = {"pooled": pooled[band]}
        if per_run:
            covariances["per_run"] = empirical_band_covariance(raw, band, n_jobs=1)[0]
        record["lcmv"][band] = {
            label: _audit(beamformer(raw.info, fwd, noise, data_cov, operator, rank), fwd["src"])
            for label, data_cov in covariances.items()
        }
    return record


def subject(
    project: ProjectConfig,
    subject_id: str,
    out: Path,
    *,
    streams: Sequence[str] = STREAMS,
    bands: Sequence[str] = ("beta",),
    per_run: bool = False,
    source_root: Optional[str | Path] = None,
) -> list[Path]:
    """Every Fast and Slow run of one participant, both streams; a file already written is kept."""
    out.mkdir(parents=True, exist_ok=True)
    runs = [run for run, _ in task_meg_sessions(project.bids_root, subject_id, task=project.task)]
    written = []
    for stream in streams:
        targets = {
            run: out / f"leakage_{run.subject}_{run.condition}{run.run}_{stream}.json"
            for run in runs
        }
        todo = [run for run, target in targets.items() if not target.exists()]
        pooled = pooled_covariances(project, runs, stream, bands) if todo else {}
        for run in todo:
            record = recording(
                project,
                run,
                stream,
                bands=bands,
                pooled=pooled,
                per_run=per_run,
                source_root=source_root,
            )
            save_sidecar(targets[run], record)
            print("wrote", targets[run], flush=True)
        written.extend(targets.values())
    return written


def summary(directory: Path) -> dict:
    """Medians over run files of ``directory``, per stream, method, and structure.

    Methods cover sLORETA and LCMV per band and covariance; ``n_records`` counts
    the files of each stream.
    """
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(directory).glob("leakage_*.json"))
    ]
    if not records:
        raise FileNotFoundError(f"no leakage_*.json in {directory}")
    collected: dict[str, dict[str, dict[str, list[float]]]] = {}
    for record in records:
        methods = {"sloreta": record["sloreta"]}
        for band, by_cov in record["lcmv"].items():
            methods.update({f"lcmv_{band}_{label}": shares for label, shares in by_cov.items()})
        for method, by_structure in methods.items():
            key = f"{record['stream']}|{method}"
            for name, shares in by_structure.items():
                by_key = collected.setdefault(key, {})
                bucket = by_key.setdefault(name, {part: [] for part in SHARES})
                for part in SHARES:
                    value = shares.get(part)
                    if value is not None and np.isfinite(value):
                        bucket[part].append(float(value))
    streams_seen = sorted({r["stream"] for r in records})
    return {
        **runtime_provenance(packages=("mne",)),
        "n_records": {
            stream: sum(r["stream"] == stream for r in records) for stream in streams_seen
        },
        "medians": {
            key: {
                name: {
                    part: (round(float(np.median(v)), 4) if v else None)
                    for part, v in parts.items()
                }
                for name, parts in by_structure.items()
            }
            for key, by_structure in collected.items()
        },
    }
