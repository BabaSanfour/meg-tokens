"""Single-trial band power through the band LCMV beamformers, in the layout of the minimum-norm band power.

One job per subject, stream and band. The band's data covariance is pooled
over the subject's Fast and Slow runs, the two conditions weighted equally
(:func:`pooled_covariances`), so that the filters favour neither condition. For each run,
filters are built from that covariance through the run's own forward model and
cleaning map (``sources.beamformer``: max-power orientation, ``reduce_rank``,
unit-noise-gain), the run's analytic signal in
the band is passed through them, and each source's power |w^T z|^2 is
averaged over the sources of each HCP-MMP1 region and each deep structure.
Every lock's kept epochs are cut from these time courses. A sample whose band
filter reaches a flux jump or the recording's end is NaN, as in
``band_power_run``.

The parts are written with the variant ``lcmv``; ``band_power_merge`` and
``band_power_means`` with ``variant="lcmv"`` assemble them exactly as they
assemble the minimum-norm parts.

    python -m meg_tokens.workflows.beamformer_power --config tokens.toml --subject H01 --stream dss --band beta
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import mne
import numpy as np

from meg_tokens.core import EPOCH_LOCKS, ProjectConfig, RunSpec, WorkflowResult
from meg_tokens.io import DerivativeLayout, require_file
from meg_tokens.meg.band_power import BANDS, LOCKS, PARCELLATION
from meg_tokens.meg.meg_bids import task_meg_sessions
from meg_tokens.meg.preprocessing import stream_paths
from meg_tokens.meg.sources import (
    BEAMFORMER_REG,
    beamformer,
    beamformer_matrix,
    empirical_band_covariance,
    require_rebuilt_operator,
)
from meg_tokens.workflows.band_power import band_power_run
from meg_tokens.workflows.sources import load_cleaning_map

VARIANT = "lcmv"
# Samples passed through the filters at once: sources x CHUNK complex values in memory.
CHUNK = 6000


def pooled_covariances(project: ProjectConfig, runs: Sequence[RunSpec], stream: str,
                       bands: Sequence[str]) -> dict[str, mne.Covariance]:
    """Per band, one empirical covariance shared by a participant's Fast and Slow runs.

    Each condition's covariance is the sample-weighted mean over its runs'
    valid samples, and Fast and Slow carry equal weight. Each run keeps its
    own rank when its filters are built.
    """
    layout = DerivativeLayout(project.bids_root, task=project.task)
    pooled = {}
    for band in bands:
        by_condition, names, count = {}, None, 0
        for run in runs:
            paths = stream_paths(layout, run.subject, run.condition, run.run, stream)
            raw = mne.io.read_raw_fif(
                require_file(paths["cleaned"], purpose="cleaned recording"), preload=True, verbose=False,
            )
            cov = empirical_band_covariance(raw, band, n_jobs=1)[0]
            names = names or list(cov.ch_names)
            order = [cov.ch_names.index(name) for name in names]
            total, samples = by_condition.get(run.condition, (0.0, 0))
            by_condition[run.condition] = (total + cov.data[np.ix_(order, order)] * cov["nfree"], samples + cov["nfree"])
            count += cov["nfree"]
        shared = np.mean([total / samples for total, samples in by_condition.values()], axis=0)
        pooled[band] = mne.Covariance(shared, names, [], [], count, verbose=False)
    return pooled


def run_part(
    project: ProjectConfig,
    run: RunSpec,
    *,
    stream: str,
    band: str,
    shared: mne.Covariance,
    locks: Sequence[str] = LOCKS,
    source_root: Optional[str | Path] = None,
    output_root: Optional[str | Path] = None,
    n_jobs: int = 1,
) -> Path | None:
    """One run's LCMV band power in one band, every lock with kept epochs; returns the part's path."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    sources_layout = DerivativeLayout(source_root or output_root or project.bids_root, task=project.task)
    entities = dict(subject=run.subject, run=run.run, condition=run.condition)
    has_epochs = any(
        (path := layout.epochs(**entities, alignment=lock, stream=stream)).is_file()
        and len(mne.read_epochs(path, preload=False, verbose=False))
        for lock in locks
    )
    if not has_epochs:
        return None

    raw, operator, rank, _ = load_cleaning_map(layout, run, stream)
    cov = mne.read_cov(
        require_rebuilt_operator(
            sources_layout.band_noise_cov(subject=run.subject, band=band),
            purpose=f"{run.subject} {band} noise covariance; run `meg source-models` first",
            require_gain_fix=False,
        ),
        verbose=False,
    )
    fwd = mne.read_forward_solution(
        require_rebuilt_operator(sources_layout.forward(**entities), purpose="forward"), verbose=False,
    )
    filters = beamformer(raw.info, fwd, cov, shared, operator, rank)
    names = list(filters["ch_names"])
    white = np.asarray(filters["whitener"])
    order = [shared.ch_names.index(name) for name in names]
    cm_w = white @ shared.data[np.ix_(order, order)] @ white.T
    cm_w = 0.5 * (cm_w + cm_w.T)
    eig = np.linalg.eigvalsh(cm_w)[::-1]
    loading_over_median_kept = float(BEAMFORMER_REG * np.mean(eig) / np.median(eig[:rank]))
    weights, imaginary = beamformer_matrix(filters)
    n_cortex = int(fwd["src"][0]["nuse"] + fwd["src"][1]["nuse"])

    result = band_power_run(
        project, run, stream=stream, bands=(band,), locks=locks,
        source_root=source_root, output_root=output_root, n_jobs=n_jobs,
        variant=VARIANT, raw=raw, operator=(fwd["src"], names, weights, n_cortex, 0),
        attrs={
            "method": "LCMV", "event_responses": "kept",
            "orientation": "max-power per source",
            "covariance": "band, pooled over Fast and Slow runs, conditions equal",
            "noise_covariance": "band-matched empty room", "rank": rank, "reg": BEAMFORMER_REG,
            "loading_over_median_kept": loading_over_median_kept,
            "filter_imaginary_ratio": imaginary,
        },
        dtype=np.float32, chunk=CHUNK,
    )
    return result.outputs[0]


def subject_band(
    project: ProjectConfig, subject: str, *, stream: str, band: str,
    source_root: Optional[str | Path] = None, output_root: Optional[str | Path] = None,
    n_jobs: int = 1, overwrite: bool = False, locks: Sequence[str] = LOCKS,
) -> WorkflowResult:
    """Every Fast and Slow run of one subject in one stream and band, through band LCMV filters."""
    destination = DerivativeLayout(output_root or project.bids_root, task=project.task)
    runs = [run for run, _ in task_meg_sessions(project.bids_root, subject, task=project.task)]
    todo = [run for run in runs if overwrite or not destination.band_power_part(
        subject=subject, run=run.run, condition=run.condition, stream=stream, band=band, space=PARCELLATION,
        variant=VARIANT).is_file()]
    outputs = []
    if todo:
        shared = pooled_covariances(project, runs, stream, [band])[band]
        for run in todo:
            written = run_part(project, run, stream=stream, band=band, shared=shared, locks=locks,
                               source_root=source_root, output_root=output_root, n_jobs=n_jobs)
            if written is not None:
                outputs.append(written)
                print("wrote", written, flush=True)
    return WorkflowResult(stage="beamformer_power", inputs=(), outputs=tuple(outputs),
                          settings={"subject": subject, "stream": stream, "band": band, "variant": VARIANT})


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--stream", required=True)
    parser.add_argument("--band", required=True, choices=list(BANDS))
    parser.add_argument("--source-root", help="where source models and forwards are; defaults to --output-root or bids_root")
    parser.add_argument("--output-root")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--locks", nargs="+", choices=EPOCH_LOCKS, help="default: go, decision, enter")
    args = parser.parse_args(argv)
    project = ProjectConfig.from_toml(args.config)
    subject_band(project, args.subject, stream=args.stream, band=args.band,
                 source_root=args.source_root, output_root=args.output_root,
                 n_jobs=args.n_jobs, overwrite=args.overwrite, locks=args.locks or LOCKS)


if __name__ == "__main__":
    main()
