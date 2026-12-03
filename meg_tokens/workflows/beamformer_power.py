"""Single-trial band power through the band LCMV beamformers, in the layout of the minimum-norm band power.

One job per subject, stream and band. The band's data covariance is pooled
over the subject's Fast and Slow runs, the two conditions weighted equally
(``deep_check.pooled_covariances``), so that the filters favour neither
condition. For each run, filters are built from that covariance through the
run's own forward model and cleaning map (``sources.beamformer``: max-power
orientation, ``reduce_rank``, unit-noise-gain), the run's analytic signal in
the band is passed through them, and each source's power |w^T z|^2 is
averaged over the sources of each HCP-MMP1 region and each deep structure.
Every lock's kept epochs are cut from these time courses. A sample whose band
filter reaches a flux jump or the recording's end is NaN, as in
``band_power_part``.

The parts are written with the variant ``lcmv``; ``band_power_merge`` and
``band_power_means`` with ``variant="lcmv"`` assemble them exactly as they
assemble the minimum-norm parts.

    python -m meg_tokens.workflows.beamformer_power --config tokens.toml --subject H01 --stream dss --band beta
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import h5py
import mne
import numpy as np
from scipy import sparse

from meg_tokens.core import EPOCH_LOCKS, ProjectConfig, RunSpec, WorkflowResult
from meg_tokens.io import DerivativeLayout, require_file
from meg_tokens.meg.band_power import (
    BANDS,
    LOCKS,
    PARCELLATION,
    analytic,
    half_length,
    hcp_labels,
    invalid_samples,
    morph_map,
    window,
)
from meg_tokens.meg.deep import filter_matrix
from meg_tokens.meg.epoching import EPOCH_CONDITIONS
from meg_tokens.meg.meg_bids import raw_meg_sessions
from meg_tokens.meg.preprocessing import stream_paths
from meg_tokens.meg.sources import (
    BEAMFORMER_REG,
    VOLUME_LABELS,
    beamformer,
    cleaning_operator,
    deep_structures,
    whitened_spectrum_metrics,
)
from meg_tokens.workflows.deep_check import band_covariance, pooled_covariances

VARIANT = "lcmv"
# Samples passed through the filters at once: sources x CHUNK complex values in memory.
CHUNK = 6000


def averaging_matrix(src: mne.SourceSpaces, labels: list[mne.Label], structures: dict[str, np.ndarray]) -> tuple[sparse.csr_matrix, np.ndarray]:
    """A (regions + structures) x sources matrix whose rows average a region's or structure's sources, and the counts.

    Sources are in the forward's order: left cortex, right cortex, then the
    volume. A region with no source has an empty row (its power is set to NaN).
    """
    n_left, n_right = src[0]["nuse"], src[1]["nuse"]
    n_cortex = n_left + n_right
    n_sources = sum(space["nuse"] for space in src)
    rows, cols, counts = [], [], []
    for row, label in enumerate(labels):
        hemi = 0 if label.hemi == "lh" else 1
        where = np.flatnonzero(np.isin(src[hemi]["vertno"], label.vertices)) + (0 if hemi == 0 else n_left)
        rows.extend([row] * where.size)
        cols.extend(where.tolist())
        counts.append(where.size)
    for offset, name in enumerate(VOLUME_LABELS):
        where = n_cortex + structures.get(name, np.array([], dtype=int))
        rows.extend([len(labels) + offset] * where.size)
        cols.extend(where.tolist())
        counts.append(where.size)
    counts = np.asarray(counts)
    weights = np.repeat(1.0 / np.maximum(counts, 1), counts)
    matrix = sparse.csr_matrix((weights, (rows, cols)), shape=(len(labels) + len(VOLUME_LABELS), n_sources))
    return matrix, counts


def region_power(weights: np.ndarray, signal: np.ndarray, matrix: sparse.csr_matrix) -> np.ndarray:
    """(regions + structures) x samples: each source's |w^T z|^2, averaged by ``matrix``, in chunks of samples."""
    out = np.empty((matrix.shape[0], signal.shape[1]), dtype=np.float32)
    weights = weights.astype(np.float32)
    for start in range(0, signal.shape[1], CHUNK):
        estimate = weights @ signal[:, start:start + CHUNK]
        out[:, start:start + CHUNK] = matrix @ (estimate.real ** 2 + estimate.imag ** 2)
    return out


def run_part(
    project: ProjectConfig,
    run: RunSpec,
    *,
    stream: str,
    band: str,
    shared: mne.Covariance | None,
    locks: Sequence[str] = LOCKS,
    source_root: Optional[str | Path] = None,
    output_root: Optional[str | Path] = None,
    n_jobs: int = 1,
    reg: float = BEAMFORMER_REG,
    pick_ori: str = "max-power",
) -> Path | None:
    """One run's LCMV band power in one band, every lock with kept epochs; returns the part's path."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    sources_layout = DerivativeLayout(source_root or output_root or project.bids_root, task=project.task)
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    subjects_dir = Path(project.subjects_dir)
    entities = dict(subject=run.subject, run=run.run, condition=run.condition)
    kept = {}
    for lock in locks:
        path = layout.epochs(**entities, alignment=lock, stream=stream)
        if path.is_file():
            epochs = mne.read_epochs(path, preload=False, verbose=False)
            if len(epochs):
                kept[lock] = epochs
    if not kept:
        return None

    paths = stream_paths(layout, run.subject, run.condition, run.run, stream)
    raw = mne.io.read_raw_fif(require_file(paths["cleaned"], purpose="cleaned recording"), preload=True, verbose=False)
    artifact = mne.io.read_raw_fif(require_file(paths["artifact"], purpose="artifact estimate"), preload=True, verbose=False)
    rank = json.loads(paths["sidecar"].read_text(encoding="utf-8"))["rank"]
    operator, _ = cleaning_operator(raw, artifact, rank)
    del artifact
    band_cov_path = sources_layout.band_noise_cov(subject=run.subject, band=band)
    cov = mne.read_cov(
        require_file(band_cov_path, purpose=f"{run.subject} {band} noise covariance; run `meg source-models` first"),
        verbose=False,
    )
    fwd = mne.read_forward_solution(require_file(sources_layout.forward(**entities), purpose="forward"), verbose=False)
    if shared is None:
        cov_arr, channels, n_valid, _ = band_covariance(project, run, stream, band)
        data_cov = mne.Covariance(cov_arr, channels, [], [], n_valid, verbose=False)
        cov_label = "band, per-run valid samples"
    else:
        data_cov = shared
        cov_label = "band, pooled over Fast and Slow runs, conditions equal"
    filters = beamformer(raw.info, fwd, cov, data_cov, operator, rank, reg=reg, pick_ori=pick_ori)
    spectrum = whitened_spectrum_metrics(data_cov, filters, rank, reg)
    names = list(filters["ch_names"])
    weights, imaginary = filter_matrix(raw.info, filters, names)

    src = fwd["src"]
    anatomy = src[0]["subject_his_id"]
    morph_map(anatomy, subjects_dir)
    labels = hcp_labels(anatomy, subjects_dir)
    structures = deep_structures(src, subjects_dir)
    matrix, counts = averaging_matrix(src, labels, structures)

    sfreq = raw.info["sfreq"]
    invalid = invalid_samples(raw, half_length(sfreq, band))
    signal = analytic(raw, band, n_jobs=n_jobs).get_data(picks=names).astype(np.complex64)
    power = region_power(weights, signal, matrix)
    del signal
    power[counts == 0] = np.nan
    power[:, invalid] = np.nan

    out = destination.band_power_part(**entities, stream=stream, band=band, space=PARCELLATION, variant=VARIANT)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    with h5py.File(partial, "w") as handle:
        handle.attrs.update({
            "subject": run.subject, "run": run.run, "condition": run.condition, "stream": stream, "band": band,
            "method": "LCMV", "parcellation": PARCELLATION, "sfreq": sfreq, "event_responses": "kept",
            "orientation": f"{pick_ori} per source", "covariance": cov_label,
            "noise_covariance": "band-matched empty room", "rank": rank, "reg": reg,
            "loading_over_median_kept": spectrum["loading_over_median_kept"],
            "filter_imaginary_ratio": imaginary,
        })
        handle.create_dataset("sources", data=np.array([label.name for label in labels] + list(VOLUME_LABELS), dtype="S"))
        handle.create_dataset("n_sources", data=counts)
        for lock, epochs in kept.items():
            offsets = window(sfreq, lock)
            samples = epochs.events[:, 0, None] - raw.first_samp + offsets
            handle.create_dataset(f"{lock}/power", data=power[:, samples].transpose(1, 0, 2), dtype="float32",
                                  chunks=(1, counts.size, offsets.size))
            handle.create_dataset(f"{lock}/times", data=offsets / sfreq)
    partial.rename(out)
    return out


def subject_band(
    project: ProjectConfig, subject: str, *, stream: str, band: str,
    source_root: Optional[str | Path] = None, output_root: Optional[str | Path] = None,
    n_jobs: int = 1, overwrite: bool = False, locks: Sequence[str] = LOCKS,
    reg: float = BEAMFORMER_REG, covariance: str = "pooled",
) -> WorkflowResult:
    """Every Fast and Slow run of one subject in one stream and band, through band LCMV filters."""
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    runs = [run for run, _ in raw_meg_sessions(project.bids_root, subject, task=project.task)
            if run.condition in EPOCH_CONDITIONS]
    todo = [run for run in runs if overwrite or not destination.band_power_part(
        subject=subject, run=run.run, condition=run.condition, stream=stream, band=band, space=PARCELLATION,
        variant=VARIANT).is_file()]
    outputs = []
    if todo:
        shared = pooled_covariances(project, runs, stream, [band])[band] if covariance == "pooled" else None
        for run in todo:
            written = run_part(project, run, stream=stream, band=band, shared=shared, locks=locks,
                               source_root=source_root, output_root=output_root, n_jobs=n_jobs, reg=reg)
            if written is not None:
                outputs.append(written)
                print("wrote", written, flush=True)
    return WorkflowResult(stage="beamformer_power", inputs=(), outputs=tuple(outputs),
                          settings={"subject": subject, "stream": stream, "band": band, "reg": reg,
                                    "covariance": covariance})


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--stream", required=True)
    parser.add_argument("--band", required=True, choices=list(BANDS))
    parser.add_argument("--source-root", help="where source models and forwards are; defaults to --output-root or bids_root")
    parser.add_argument("--output-root")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--reg", type=float, default=BEAMFORMER_REG)
    parser.add_argument("--covariance", choices=("pooled", "per-run"), default="pooled")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--locks", nargs="+", choices=EPOCH_LOCKS, help="default: go, decision, enter")
    args = parser.parse_args(argv)
    project = ProjectConfig.from_toml(args.config)
    subject_band(project, args.subject, stream=args.stream, band=args.band,
                 source_root=args.source_root, output_root=args.output_root,
                 n_jobs=args.n_jobs, overwrite=args.overwrite, locks=args.locks or LOCKS,
                 reg=args.reg, covariance=args.covariance)


if __name__ == "__main__":
    main()
