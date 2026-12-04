"""Deep-source check over one subject's Fast and Slow recordings, both streams.

For every recording, stream and band it reads the stored band LCMV filters
(``meg source-beamformers``) and writes the LCMV power of each deep
structure and of the precentral cortex in each epoch window and press hand,
with the cortex-only null beside it, and the share of each structure's filter
cross-talk that comes from the cortex. Specification: ``docs/meg.md``.

    python -m meg_tokens.workflows.deep_check --config tokens.toml --subject H01 --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import mne
import numpy as np

from meg_tokens.core import STREAMS, ProjectConfig, RunSpec
from meg_tokens.io import DerivativeLayout, require_file
from meg_tokens.meg.band_power import band_passed
from meg_tokens.meg.deep import (
    BANDS,
    HANDS,
    WINDOWS,
    cortical_reprojector,
    filter_matrix,
    free_gain,
    overcorrection,
    vector_filter_matrix,
    roi_sources,
    source_power,
    window_covariance,
)
from meg_tokens.meg.epoching import EPOCH_CONDITIONS
from meg_tokens.meg.meg_bids import raw_meg_sessions
from meg_tokens.meg.preprocessing import stream_paths
from meg_tokens.meg.sources import (
    BEAMFORMER_REG,
    beamformer_deep_leakage,
    cleaned_emptyroom_csd,
    cleaning_operator,
    require_rebuilt_operator,
    cleaned_noise,
    deep_structures,
    valid_sample_mask,
    whitened_spectrum_metrics,
)


def _magnetometer_names(info: mne.Info) -> list[str]:
    return [info.ch_names[pick] for pick in mne.pick_types(info, meg="mag", ref_meg=False, exclude=[])]


def _window_data(data: np.ndarray, first_samp: int, sfreq: float, epochs: mne.BaseEpochs,
                 window: tuple[float, float]) -> np.ndarray:
    """The band-passed recording (sensors x samples) cut at the kept epochs' lock samples, over ``window``."""
    onsets = epochs.events[:, 0] - first_samp
    start, stop = (int(round(edge * sfreq)) for edge in window)
    span = np.arange(start, stop)
    return data[:, onsets[:, np.newaxis] + span[np.newaxis, :]].transpose(1, 0, 2)


def dics_windows(
    raw: mne.io.BaseRaw, epochs: dict, band: str, fwd: mne.Forward, operator: np.ndarray, rank: int,
    names: list[str], reprojector: np.ndarray, selected: dict[str, np.ndarray], *,
    noise_csd: mne.time_frequency.CrossSpectralDensity | None = None,
    reg: float = BEAMFORMER_REG,
) -> tuple[dict, int]:
    """The same windows through DICS: filters from the band's cross-spectrum over the recording's clean
    time (1 s segments, multitaper), whitened with empty-room ``noise_csd`` through ``operator`` and
    ``depth=None`` (matching LCMV). Returns window powers and count of zeroed whitener channels."""
    from meg_tokens.meg.band_power import BANDS as _BANDS
    from meg_tokens.meg.deep import _identity, real_part
    from meg_tokens.meg.sources import cleaned_forward

    low, high = _BANDS[band]
    mags = raw.copy().pick(names)
    segments = mne.make_fixed_length_epochs(mags, duration=1.0, reject_by_annotation=True, preload=True, verbose=False)
    csd = mne.time_frequency.csd_multitaper(segments, fmin=low, fmax=high, verbose=False).mean()
    filters = mne.beamformer.make_dics(
        mags.info, cleaned_forward(raw.info, fwd, operator), csd, reg=reg, noise_csd=noise_csd,
        pick_ori="max-power", reduce_rank=True, weight_norm="unit-noise-gain-invariant",
        depth=None, real_filter=True, rank={"mag": rank}, verbose=False,
    )
    whitener_col_energy = np.sum(np.abs(filters["whitener"]) ** 2, axis=0)
    n_zeroed = int(np.count_nonzero(whitener_col_energy == 0))
    identity = _identity(mags.info, names)
    stc = mne.beamformer.apply_dics(identity, filters, verbose=False)
    weights, _ = real_part(np.asarray(stc.data))
    out = {}
    for (lock, window_name), window in WINDOWS.items():
        if lock not in epochs:
            continue
        side = epochs[lock].metadata["choice_side"].to_numpy(dtype=float)
        for hand, code in HANDS.items():
            mask = np.flatnonzero(side == code)
            if not mask.size:
                continue
            cut = epochs[lock][mask].copy().load_data().pick(names).crop(*window, include_tmax=False)
            spectrum = mne.time_frequency.csd_multitaper(cut, fmin=low, fmax=high, verbose=False).mean()
            c = np.real(spectrum.get_data())
            order = [spectrum.ch_names.index(n) for n in names]
            c = c[np.ix_(order, order)]
            c_null = reprojector @ c @ reprojector.T
            power, null = source_power(weights, c), source_power(weights, c_null)
            out[f"{lock}_{window_name}_{hand}"] = {
                name: {"power": float(power[where].mean()), "null": float(null[where].mean())}
                for name, where in selected.items() if where.size
            }
    return out, n_zeroed


def band_covariance(project: ProjectConfig, run: RunSpec, stream: str, band: str) -> tuple[np.ndarray, list[str], int, int]:
    """The band's empirical covariance over valid samples (outside BAD annotations and FIR edge/jump spillover)."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    paths = stream_paths(layout, run.subject, run.condition, run.run, stream)
    raw = mne.io.read_raw_fif(paths["cleaned"], preload=True, verbose=False)
    rank = json.loads(paths["sidecar"].read_text(encoding="utf-8"))["rank"]
    band_raw = band_passed(raw, band, n_jobs=1)
    valid = valid_sample_mask(raw, band)
    data = band_raw.get_data()[:, valid]
    data = data - data.mean(axis=1, keepdims=True)
    return data @ data.T / data.shape[1], band_raw.ch_names, data.shape[1], rank


def pooled_covariances(project: ProjectConfig, runs: Sequence[RunSpec], stream: str,
                       bands: Sequence[str]) -> dict[str, mne.Covariance]:
    """Per band, one empirical covariance shared across a participant's Fast and Slow runs.

    Each condition's covariance is the sample-weighted mean over its runs'
    valid samples, and Fast and Slow carry equal weight. Each run retains its
    own sidecar rank when filters are constructed (no minimum-rank clamping).
    """
    pooled = {}
    for band in bands:
        by_condition, names, count = {}, None, 0
        for run in runs:
            cov, channels, n, _ = band_covariance(project, run, stream, band)
            if names is None:
                names = channels
            order = [channels.index(name) for name in names]
            total, samples = by_condition.get(run.condition, (0.0, 0))
            by_condition[run.condition] = (total + cov[np.ix_(order, order)] * n, samples + n)
            count += n
        shared = np.mean([total / samples for total, samples in by_condition.values()], axis=0)
        pooled[band] = mne.Covariance(shared, names, [], [], count, verbose=False)
    return pooled


def recording(
    project: ProjectConfig, run: RunSpec, stream: str, *, bands: Sequence[str] = tuple(BANDS), dics: bool = False,
    pooled: dict[str, mne.Covariance] | None = None,
    source_root: str | Path | None = None,
    output_root: str | Path | None = None,
    reg: float = BEAMFORMER_REG,
) -> dict:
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
    models = sources_layout.source_models(subject=run.subject)
    cov = mne.read_cov(require_rebuilt_operator(models["cov"], purpose="noise covariance", require_gain_fix=False), verbose=False)
    fwd = mne.read_forward_solution(require_rebuilt_operator(sources_layout.forward(**entities), purpose="forward"), verbose=False)
    inv = mne.minimum_norm.read_inverse_operator(
        require_rebuilt_operator(sources_layout.inverse(**entities, stream=stream), purpose="inverse"), verbose=False,
    )

    src = fwd["src"]
    n_cortex = src[0]["nuse"] + src[1]["nuse"]
    n_sources = sum(space["nuse"] for space in src)
    structures = deep_structures(src, subjects_dir)
    n_vol = src[-1]["nuse"]
    assigned = np.zeros(n_vol, dtype=bool)
    for where in structures.values():
        assigned[where] = True
    rois = roi_sources(src, run.subject, subjects_dir)

    names = list(inv["eigen_fields"]["col_names"])
    gain = free_gain(raw.info, fwd, operator, names)
    _, reprojector = cortical_reprojector(raw.info, inv, gain, n_cortex)
    noise = cleaned_noise(raw.info, cov, operator)
    noise = noise.data[np.ix_([noise.ch_names.index(n) for n in names], [noise.ch_names.index(n) for n in names])]

    locks = {lock for lock, _ in WINDOWS}
    epochs = {
        lock: mne.read_epochs(require_file(
            layout.epochs(subject=run.subject, run=run.run, condition=run.condition, alignment=lock, stream=stream),
            purpose=f"{lock} epochs",
        ), preload=False, verbose=False)
        for lock in locks
    }

    # A lock with no kept epochs (an empty run) has no windows.
    epochs = {lock: ep for lock, ep in epochs.items()
              if len(ep) and ep.metadata is not None and "choice_side" in ep.metadata}
    windows = {key: span for key, span in WINDOWS.items() if key[0] in epochs}

    record = {
        "subject": run.subject, "condition": run.condition, "run": run.run, "stream": stream,
        "rank": rank, "n_cortex": int(n_cortex),
        "unassigned_volume_sources": int((~assigned).sum()),
        "empty_structures": [name for name, where in structures.items() if where.size == 0],
        "bands": {}, "locks_without_epochs": sorted(locks - set(epochs)),
    }

    # How the stream's cleaning map changes each source's field, before any inverse.
    raw_gain = mne.convert_forward_solution(fwd, surf_ori=False, force_fixed=False, verbose=False)
    raw_gain = raw_gain["sol"]["data"][[raw_gain["sol"]["row_names"].index(n) for n in names]]
    order = [list(_magnetometer_names(raw.info)).index(n) for n in names]
    distortion = overcorrection(operator[np.ix_(order, order)], raw_gain)
    record["overcorrection"] = {
        name: {key: round(float(np.median(values[where])), 4) for key, values in distortion.items()}
        for name, where in ({"cortex": np.arange(n_cortex)}
                            | {s: n_cortex + w for s, w in structures.items() if w.size}).items()
    }

    er_raw = None
    if dics:
        er_path = require_file(
            sources_layout.emptyroom_raw(subject=run.subject),
            purpose=f"{run.subject} preprocessed empty room for DICS noise_csd; run `meg source-models` first",
        )
        er_raw = mne.io.read_raw_fif(er_path, preload=True, verbose=False)

    # The broadband filters the pipeline stored before the band filters, for comparison.
    old_path = sources_layout.source(subject=run.subject, run=run.run, condition=run.condition, processing=stream,
                                     suffix="lcmv", extension=".h5")
    old_weights = None
    if old_path.is_file():
        old_weights, _ = vector_filter_matrix(raw.info, mne.beamformer.read_beamformer(old_path), names)
    for band in bands:
        band_raw = band_passed(raw, band, n_jobs=1)
        band_raw.pick(names)
        band_noise_path = sources_layout.band_noise_cov(subject=run.subject, band=band)
        band_cov = mne.read_cov(
            require_rebuilt_operator(
                band_noise_path,
                purpose=f"{run.subject} {band} noise covariance; run `meg source-models` first",
                require_gain_fix=False,
            ),
            verbose=False,
        )
        band_noise = cleaned_noise(raw.info, band_cov, operator)
        band_noise = band_noise.data[np.ix_(
            [band_noise.ch_names.index(n) for n in names], [band_noise.ch_names.index(n) for n in names],
        )]
        filters = mne.beamformer.read_beamformer(require_rebuilt_operator(
            sources_layout.beamformer(**entities, stream=stream, band=band),
            purpose=f"{band} LCMV filters; run `meg source-beamformers` first",
        ))
        weights, imaginary = filter_matrix(raw.info, filters, names)
        selected = {name: n_cortex + where for name, where in structures.items()} | rois

        entry = {"windows": {}, "crosstalk": {}, "n_epochs": {}, "filter_imaginary_ratio": imaginary}
        continuous = band_raw.get_data()
        continuous_for_pooled, band_raw_first, sfreq = continuous, band_raw.first_samp, band_raw.info["sfreq"]
        for (lock, window_name), window in windows.items():
            data = _window_data(continuous, band_raw.first_samp, band_raw.info["sfreq"], epochs[lock], window)
            side = epochs[lock].metadata["choice_side"].to_numpy(dtype=float)
            for hand, code in HANDS.items():
                mask = side == code
                key = f"{lock}_{window_name}_{hand}"
                entry["n_epochs"][key] = int(mask.sum())
                if not mask.any():
                    continue
                c = window_covariance(data[mask])
                c_null = reprojector @ c @ reprojector.T
                power, null = source_power(weights, c), source_power(weights, c_null)
                floor = source_power(weights, band_noise)
                entry["windows"][key] = {
                    name: {
                        "power": float(power[where].mean()),
                        "null": float(null[where].mean()),
                        "noise": float(floor[where].mean()),
                    }
                    for name, where in selected.items() if where.size
                }
                if old_weights is not None:
                    # Three orientations per source: power summed over them.
                    old_power = source_power(old_weights, c).reshape(-1, 3).sum(axis=1)
                    old_null = source_power(old_weights, c_null).reshape(-1, 3).sum(axis=1)
                    entry.setdefault("broadband_windows", {})[key] = {
                        name: {"power": float(old_power[where].mean()), "null": float(old_null[where].mean())}
                        for name, where in selected.items() if where.size
                    }
        entry["crosstalk"] = beamformer_deep_leakage(
            raw.info, filters, fwd, operator, subjects_dir, structures=structures,
        )
        if dics:
            noise_csd = cleaned_emptyroom_csd(er_raw, raw.info, operator, band)
            entry["dics_windows"], entry["dics_zeroed_channels"] = dics_windows(
                raw, epochs, band, fwd, operator, rank, names, reprojector, selected,
                noise_csd=noise_csd, reg=reg,
            )
        if pooled is not None:
            # Filters from the participant's covariance pooled over all their Fast and Slow runs,
            # using this run's own rank and the band-matched empty-room noise covariance.
            from meg_tokens.meg.sources import beamformer as make_beamformer
            shared = pooled[band]
            filters_pooled = make_beamformer(raw.info, fwd, band_cov, shared, operator, rank, reg=reg)
            entry["pooled_whitened_spectrum"] = whitened_spectrum_metrics(shared, filters_pooled, rank, reg)
            entry["pooled_crosstalk"] = beamformer_deep_leakage(
                raw.info, filters_pooled, fwd, operator, subjects_dir, structures=structures,
            )
            pooled_weights, _ = filter_matrix(raw.info, filters_pooled, names)
            entry["pooled_windows"] = {}
            for (lock, window_name), window in windows.items():
                data = _window_data(continuous_for_pooled, band_raw_first, sfreq, epochs[lock], window)
                side = epochs[lock].metadata["choice_side"].to_numpy(dtype=float)
                for hand, code in HANDS.items():
                    mask = side == code
                    if not mask.any():
                        continue
                    c = window_covariance(data[mask])
                    power = source_power(pooled_weights, c)
                    null = source_power(pooled_weights, reprojector @ c @ reprojector.T)
                    entry["pooled_windows"][f"{lock}_{window_name}_{hand}"] = {
                        name: {"power": float(power[where].mean()), "null": float(null[where].mean())}
                        for name, where in selected.items() if where.size
                    }
        record["bands"][band] = entry
        del band_raw, continuous, continuous_for_pooled
    return record


def subject(project: ProjectConfig, subject_id: str, out: Path, *, streams: Sequence[str] = STREAMS,
            bands: Sequence[str] = tuple(BANDS), dics: bool = False, pooled: bool = False,
            source_root: str | Path | None = None, output_root: str | Path | None = None) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    runs = [run for run, _ in raw_meg_sessions(project.bids_root, subject_id, task=project.task)
            if run.condition in EPOCH_CONDITIONS]
    shared = {stream: pooled_covariances(project, runs, stream, bands) for stream in streams} if pooled else {}
    for run in runs:
        for stream in streams:
            target = out / f"deep_{run.subject}_{run.condition}{run.run}_{stream}.json"
            if target.exists():
                written.append(target)
                continue
            target.write_text(json.dumps(recording(project, run, stream, bands=bands, dics=dics,
                                                   pooled=shared.get(stream), source_root=source_root,
                                                   output_root=output_root), indent=1),
                              encoding="utf-8")
            written.append(target)
            print("wrote", target, flush=True)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--source-root", help="where rebuilt source models, forwards, inverses and beamformers are")
    parser.add_argument("--output-root", help="fallback root for rebuilt source operators when --source-root is omitted")
    parser.add_argument("--streams", nargs="+", default=list(STREAMS))
    parser.add_argument("--bands", nargs="+", default=list(BANDS))
    parser.add_argument("--first-only", action="store_true", help="only the subject's first Fast recording")
    parser.add_argument("--dics", action="store_true", help="also run the DICS cross-check")
    parser.add_argument("--pooled", action="store_true",
                        help="also build filters from the participant's covariance pooled over all Fast and Slow runs")
    args = parser.parse_args(argv)
    project = ProjectConfig.from_toml(args.config)
    if args.first_only:
        run = next(run for run, _ in raw_meg_sessions(project.bids_root, args.subject, task=project.task)
                   if run.condition in EPOCH_CONDITIONS)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for stream in args.streams:
            target = out / f"deep_{run.subject}_{run.condition}{run.run}_{stream}.json"
            target.write_text(json.dumps(recording(project, run, stream, bands=args.bands, dics=args.dics,
                                                   source_root=args.source_root, output_root=args.output_root), indent=1),
                              encoding="utf-8")
            print("wrote", target, flush=True)
        return
    subject(project, args.subject, Path(args.out), streams=args.streams, bands=args.bands, dics=args.dics,
            pooled=args.pooled, source_root=args.source_root, output_root=args.output_root)


if __name__ == "__main__":
    main()
