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

    python -m meg_tokens.workflows.leakage --config tokens.toml --subject H01 --out DIR [--bands beta] [--per-run]
    python -m meg_tokens.workflows.leakage --summary DIR --out summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import mne
import numpy as np

from meg_tokens.core import STREAMS, ProjectConfig, RunSpec
from meg_tokens.io import DerivativeLayout, require_file
from meg_tokens.meg.epoching import EPOCH_CONDITIONS
from meg_tokens.meg.meg_bids import raw_meg_sessions
from meg_tokens.meg.preprocessing import stream_paths
from meg_tokens.meg.sources import (
    BEAMFORMER_REG,
    beamformer,
    cleaning_operator,
    deep_structures,
    empirical_band_covariance,
    leakage_from_resolution,
    provenance_metadata,
    require_rebuilt_operator,
    resolution_matrix,
)
from meg_tokens.workflows.beamformer_power import pooled_covariances

SHARES = ("own", "cortex", "other_deep", "unassigned_volume", "found", "found_in_cortex", "ghosts")


def recording(
    project: ProjectConfig, run: RunSpec, stream: str, *, bands: Sequence[str], pooled: dict[str, mne.Covariance],
    per_run: bool = False, source_root: Optional[str | Path] = None, output_root: Optional[str | Path] = None,
    reg: float = BEAMFORMER_REG,
) -> dict:
    """One run and stream: sLORETA leakage, and band LCMV leakage per band (pooled, and per-run if asked)."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    sources_layout = DerivativeLayout(source_root or output_root or project.bids_root, task=project.task)
    subjects_dir = Path(project.subjects_dir)
    entities = dict(subject=run.subject, run=run.run, condition=run.condition)
    paths = stream_paths(layout, run.subject, run.condition, run.run, stream)
    raw = mne.io.read_raw_fif(require_file(paths["cleaned"], purpose="cleaned recording"), preload=True, verbose=False)
    artifact = mne.io.read_raw_fif(require_file(paths["artifact"], purpose="artifact estimate"), preload=True, verbose=False)
    rank = json.loads(paths["sidecar"].read_text(encoding="utf-8"))["rank"]
    operator, _ = cleaning_operator(raw, artifact, rank)
    del artifact
    fwd = mne.read_forward_solution(require_rebuilt_operator(sources_layout.forward(**entities), purpose="forward"), verbose=False)
    inv = mne.minimum_norm.read_inverse_operator(
        require_rebuilt_operator(sources_layout.inverse(**entities, stream=stream), purpose="inverse"), verbose=False,
    )
    structures = deep_structures(fwd["src"], subjects_dir)
    assigned = np.zeros(fwd["src"][-1]["nuse"], dtype=bool)
    for where in structures.values():
        assigned[where] = True

    def _audit(estimator, src):
        resmat = resolution_matrix(raw.info, estimator, fwd, operator)
        try:
            return leakage_from_resolution(resmat, src, structures)
        finally:
            del resmat

    record = {
        **provenance_metadata(),
        "subject": run.subject, "condition": run.condition, "run": run.run, "stream": stream, "rank": rank,
        "n_cortex": int(fwd["src"][0]["nuse"] + fwd["src"][1]["nuse"]),
        "unassigned_volume_sources": int((~assigned).sum()),
        "empty_structures": [name for name, where in structures.items() if where.size == 0],
        "sloreta": _audit(inv, inv["src"]),
        "lcmv": {},
    }
    for band in bands:
        noise = mne.read_cov(require_rebuilt_operator(
            sources_layout.band_noise_cov(subject=run.subject, band=band),
            purpose=f"{run.subject} {band} noise covariance; run `meg source-models` first", require_gain_fix=False,
        ), verbose=False)
        covariances = {"pooled": pooled[band]}
        if per_run:
            covariances["per_run"] = empirical_band_covariance(raw, band, n_jobs=1)[0]
        record["lcmv"][band] = {
            label: _audit(beamformer(raw.info, fwd, noise, data_cov, operator, rank, reg=reg), fwd["src"])
            for label, data_cov in covariances.items()
        }
    return record


def subject(
    project: ProjectConfig, subject_id: str, out: Path, *, streams: Sequence[str] = STREAMS,
    bands: Sequence[str] = ("beta",), per_run: bool = False,
    source_root: Optional[str | Path] = None, output_root: Optional[str | Path] = None,
) -> list[Path]:
    """Every Fast and Slow run of one participant, both streams; a file already written is kept."""
    out.mkdir(parents=True, exist_ok=True)
    runs = [run for run, _ in raw_meg_sessions(project.bids_root, subject_id, task=project.task)
            if run.condition in EPOCH_CONDITIONS]
    written = []
    for stream in streams:
        targets = {run: out / f"leakage_{run.subject}_{run.condition}{run.run}_{stream}.json" for run in runs}
        todo = [run for run, target in targets.items() if not target.exists()]
        pooled = pooled_covariances(project, runs, stream, bands) if todo else {}
        for run in todo:
            record = recording(project, run, stream, bands=bands, pooled=pooled, per_run=per_run,
                               source_root=source_root, output_root=output_root)
            targets[run].write_text(json.dumps(record, indent=1), encoding="utf-8")
            print("wrote", targets[run], flush=True)
        written.extend(targets.values())
    return written


def summary(directory: Path) -> dict:
    """Medians over the run files of ``directory``, per stream, method (sLORETA, LCMV per band and covariance)
    and structure; ``n_records`` counts the files of each stream."""
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(Path(directory).glob("leakage_*.json"))]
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
                bucket = collected.setdefault(key, {}).setdefault(name, {part: [] for part in SHARES})
                for part in SHARES:
                    value = shares.get(part)
                    if value is not None and np.isfinite(value):
                        bucket[part].append(float(value))
    return {
        **provenance_metadata(),
        "n_records": {stream: sum(r["stream"] == stream for r in records) for stream in sorted({r["stream"] for r in records})},
        "medians": {
            key: {name: {part: (round(float(np.median(v)), 4) if v else None) for part, v in parts.items()}
                  for name, parts in by_structure.items()}
            for key, by_structure in collected.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config")
    parser.add_argument("--subject")
    parser.add_argument("--summary", help="a directory of leakage_*.json files to summarise into --out")
    parser.add_argument("--out", required=True)
    parser.add_argument("--source-root", help="where the rebuilt source models, forwards and inverses are")
    parser.add_argument("--output-root", help="used for the source operators when --source-root is not given")
    parser.add_argument("--streams", nargs="+", default=list(STREAMS))
    parser.add_argument("--bands", nargs="+", default=["beta"])
    parser.add_argument("--per-run", action="store_true", help="also filters from each run's own band covariance")
    args = parser.parse_args(argv)
    if args.summary:
        Path(args.out).write_text(json.dumps(summary(Path(args.summary)), indent=1), encoding="utf-8")
        return
    if not (args.config and args.subject):
        parser.error("--config and --subject are required unless --summary is given")
    subject(ProjectConfig.from_toml(args.config), args.subject, Path(args.out), streams=args.streams,
            bands=args.bands, per_run=args.per_run, source_root=args.source_root, output_root=args.output_root)


if __name__ == "__main__":
    main()
