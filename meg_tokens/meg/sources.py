"""Source reconstruction: noise covariance, head model, forward and inverse
operators. Specification and rationale: ``docs/meg.md``.

    empty room -> trunk's temporal steps -> noise covariance     (per subject)
    BEM, source space: cortex and deep structures                 (per subject)
    forward                                                       (per run)
    stream's cleaning map, estimated -> inverse                  (per run and stream)

No source estimate is stored: an inverse is one matrix, applied to the epochs
by whichever analysis needs it.
"""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import subprocess

import mne
import numpy as np
from mne.io.constants import FIFF

from meg_tokens.meg.preprocessing import (
    HIGH_PASS,
    LINE_FREQ,
    LINE_HARMONICS,
    LOW_PASS,
    RESAMPLE_HZ,
    HEAD_COILS,
    read_staged_raw,
    repair_flux_jumps,
)

COVARIANCE_METHOD = "diagonal_fixed"
BAND_COVARIANCE_METHOD = "shrunk"
BEM_CONDUCTIVITY = (0.3,)
BEM_ICO = 4
SPACING = "oct6"
# The deep structures of the paper's mixed source space, from FreeSurfer 6's
# aseg, on a 5 mm grid: its speed-accuracy effects were found there.
VOLUME_LABELS = (
    "Left-Accumbens-area", "Left-Pallidum", "Left-Caudate", "Left-Putamen", "Left-Amygdala",
    "Left-Hippocampus", "Left-Thalamus-Proper", "Left-Cerebellum-Cortex", "Brain-Stem",
    "Right-Accumbens-area", "Right-Pallidum", "Right-Caudate", "Right-Putamen", "Right-Amygdala",
    "Right-Hippocampus", "Right-Thalamus-Proper", "Right-Cerebellum-Cortex",
)
VOLUME_SPACING_MM = 5.0
MINDIST_MM = 5.0
# A volume source has no surface to be normal to, so its orientation is free.
LOOSE = {"surface": 0.2, "volume": 1.0}
DEPTH = 0.8
# How analyses apply the operator (docs/meg.md, Decisions), and so how the
# deep structures' leakage is measured.
METHOD = "sLORETA"
LAMBDA2 = 1.0
BEAMFORMER_REG = 0.05


def _git_commit() -> str | None:
    """Short git commit hash of this package checkout, or None outside a git tree."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def rebuild_metadata() -> dict[str, object]:
    """Provenance tags written into rebuilt source-model and operator sidecars."""
    return {
        "gain_fix": True,
        "bem_layers": len(BEM_CONDUCTIVITY),
        "mne_version": mne.__version__,
        "git_commit": _git_commit(),
    }


def require_rebuilt_operator(
    path: str | Path,
    *,
    purpose: str,
    require_gain_fix: bool = True,
) -> Path:
    """Validate that a source model or operator exists and was written by the rebuilt pipeline.

    Refuses operators from the pre-rebuild root (whose sidecars lack
    ``gain_fix: true`` and ``bem_layers: 1``, or have no sidecar at all), so a
    missing ``--source-root`` flag can never silently read pre-rebuild files.
    """
    from meg_tokens.io.contract import require_file, sidecar_path

    resolved = require_file(path, purpose=purpose)
    sc = sidecar_path(resolved)
    if not sc.is_file():
        raise ValueError(
            f"{purpose}: missing rebuild sidecar {sc} for {resolved}; "
            "refusing pre-rebuild operator (pass --source-root pointing to the rebuilt root)"
        )
    meta = json.loads(sc.read_text(encoding="utf-8"))
    if meta.get("bem_layers") != len(BEM_CONDUCTIVITY):
        raise ValueError(
            f"{purpose}: {resolved} has bem_layers={meta.get('bem_layers')!r} (expected {len(BEM_CONDUCTIVITY)}); "
            "refusing pre-rebuild operator (pass --source-root pointing to the rebuilt root)"
        )
    if require_gain_fix and meta.get("gain_fix") is not True:
        raise ValueError(
            f"{purpose}: {resolved} has gain_fix={meta.get('gain_fix')!r} (expected True); "
            "refusing pre-rebuild operator (pass --source-root pointing to the rebuilt root)"
        )
    return resolved


def preprocess_emptyroom(path: str | Path) -> tuple[mne.io.BaseRaw, dict]:
    """Take an empty-room recording through the trunk's temporal steps.

    The cleaned recordings are at compensation grade 3, ZapLine'd, band-passed
    0.5-150 Hz and at 600 Hz; the empty rooms were acquired at grade 0 and
    unfiltered. A covariance of the empty room as acquired would describe other
    sensors and another band.
    """
    from mne_denoise.zapline import ZapLine

    raw, grade = read_staged_raw(path)
    jump_annotations, jumps = repair_flux_jumps(raw)
    raw.set_annotations(jump_annotations)
    raw = ZapLine(sfreq=raw.info["sfreq"], line_freq=LINE_FREQ, n_harmonics=LINE_HARMONICS).fit_transform(raw)
    raw.filter(HIGH_PASS, LOW_PASS, picks="mag", fir_design="firwin", verbose=False)
    raw.resample(RESAMPLE_HZ, verbose=False)
    return raw, {
        "emptyroom": Path(path).name,
        "compensation_grade_source": grade,
        "flux_jumps": len(jumps),
        "seconds": float(raw.times[-1]),
    }


def noise_covariance(
    path: str | Path,
    *,
    method: str = COVARIANCE_METHOD,
    raw: mne.io.BaseRaw | None = None,
    record: dict | None = None,
) -> tuple[mne.Covariance, dict]:
    """Broadband empty-room noise covariance (0.5-150 Hz, 600 Hz, grade 3)."""
    if raw is None:
        raw, record = preprocess_emptyroom(path)
    else:
        record = dict(record or {"emptyroom": Path(path).name, "seconds": float(raw.times[-1])})
    cov = mne.compute_raw_covariance(raw, picks="mag", method=method, verbose=False)
    return cov, {**record, "method": method}


def valid_sample_mask(raw: mne.io.BaseRaw, band: str) -> np.ndarray:
    """Boolean mask of samples outside all BAD annotations and outside FIR edge/jump spillover."""
    from meg_tokens.meg.band_power import half_length, invalid_samples

    annotated_bad = np.isnan(raw.get_data(picks=[0], reject_by_annotation="NaN", verbose=False)[0])
    edge_bad = invalid_samples(raw, half_length(raw.info["sfreq"], band))
    return ~(annotated_bad | edge_bad)


def empirical_band_covariance(
    raw: mne.io.BaseRaw,
    band: str,
    *,
    n_jobs: int = 1,
) -> tuple[mne.Covariance, int]:
    """Empirical magnetometer covariance in ``band`` over valid samples (outside BAD and FIR spillover).

    Shared by per-run LCMV filters (``workflows/sources.band_beamformers``),
    per-run ``beamformer_power``, and ``deep_check.pooled_covariances`` so
    per-run and pooled filters use the exact same data-covariance estimator.
    """
    from meg_tokens.meg.band_power import band_passed

    band_raw = band_passed(raw, band, n_jobs=n_jobs)
    valid = valid_sample_mask(raw, band)
    data = band_raw.get_data()[:, valid]
    data = data - data.mean(axis=1, keepdims=True)
    n_valid = int(data.shape[1])
    cov = mne.Covariance(data @ data.T / n_valid, band_raw.ch_names, [], [], n_valid, verbose=False)
    return cov, n_valid


def band_noise_covariances(
    raw: mne.io.BaseRaw,
    *,
    bands: Sequence[str] | None = None,
    method: str = BAND_COVARIANCE_METHOD,
    n_jobs: int = 1,
) -> tuple[dict[str, mne.Covariance], dict[str, dict]]:
    """Empty-room noise covariance per band, filtered with the band-power FIR and trimmed of invalid samples."""
    from meg_tokens.meg.band_power import BANDS, band_passed

    selected = tuple(BANDS) if bands is None else tuple(bands)
    covariances: dict[str, mne.Covariance] = {}
    records: dict[str, dict] = {}
    for band in selected:
        band_raw = band_passed(raw, band, n_jobs=n_jobs)
        valid = valid_sample_mask(raw, band)
        if not valid.any():
            raise ValueError(f"empty-room recording has no valid samples left after trimming {band} filter edges")
        kept = mne.io.RawArray(band_raw.get_data()[:, valid], band_raw.info.copy(), verbose=False)
        covariances[band] = mne.compute_raw_covariance(kept, picks="mag", method=method, verbose=False)
        records[band] = {
            "band": band,
            "method": method,
            "valid_samples": int(valid.sum()),
            "valid_seconds": round(float(valid.sum() / raw.info["sfreq"]), 2),
        }
        del band_raw, kept
    return covariances, records


def head_model(
    subject: str,
    subjects_dir: str | Path,
    *,
    conductivity: tuple[float, ...] = BEM_CONDUCTIVITY,
    spacing: str = SPACING,
) -> tuple[mne.bem.ConductorModel, mne.SourceSpaces, dict]:
    """The subject's one-layer BEM solution and mixed source space: cortex and deep structures.

    Study 1 is MEG-only, so MNE's homogeneous inner-skull BEM (``conductivity=(0.3,)``,
    ``ico=4``) is used directly without outer-skull or scalp shells or surface repair.
    The 17 deep structures of :data:`VOLUME_LABELS` form one volume source space
    (``single_volume=True``, ``add_interpolator=False``); structure memberships are read
    from ``aseg.mgz`` through MNE's volume-label extraction.
    """
    model = mne.make_bem_model(
        subject, ico=BEM_ICO, conductivity=conductivity, subjects_dir=subjects_dir, verbose=False,
    )
    bem = mne.make_bem_solution(model, verbose=False)
    record = {"conductivity": list(conductivity), "ico": BEM_ICO, "n_layers": len(conductivity)}
    src = mne.setup_source_space(subject, spacing=spacing, add_dist=False, subjects_dir=subjects_dir, verbose=False)
    src += mne.setup_volume_source_space(
        subject, pos=VOLUME_SPACING_MM, mri="aseg.mgz", bem=bem, volume_label=list(VOLUME_LABELS),
        subjects_dir=subjects_dir, single_volume=True, add_interpolator=False, verbose=False,
    )
    return bem, src, record


def deep_label_averaging(
    src: mne.SourceSpaces,
    subjects_dir: str | Path | None = None,
    *,
    names: Sequence[str] = VOLUME_LABELS,
    aseg: str | Path | None = None,
) -> np.ndarray:
    """Structure-by-volume-source averaging matrix from MNE's aseg volume-label extraction.

    Applies :func:`mne.extract_label_time_course` (``mode="mean"``,
    ``mri_resolution=False``, ``allow_empty="ignore"``) to an identity
    :class:`mne.VolSourceEstimate`. Works identically whether ``src`` is in MRI
    or head coordinates because MNE maps volume grid indices via ``src_mri_t``.
    An empty structure has an all-zero row.
    """
    vol_src = src[2:] if src.kind == "mixed" else src
    if vol_src.kind != "volume" or len(vol_src) != 1:
        raise ValueError(f"expected a single volume source space (or mixed space with one volume), got kind={src.kind!r}")
    volume = vol_src[0]
    subject = volume["subject_his_id"]
    if aseg is None:
        if subjects_dir is None:
            raise ValueError("deep_label_averaging requires either subjects_dir or aseg")
        aseg = Path(subjects_dir) / subject / "mri" / "aseg.mgz"
    n_vol = int(volume["nuse"])
    marker = mne.VolSourceEstimate(
        np.eye(n_vol, dtype=np.float64), [volume["vertno"]], 0.0, 1.0, subject,
    )
    return mne.extract_label_time_course(
        marker, (str(aseg), list(names)), vol_src, mode="mean",
        mri_resolution=False, allow_empty="ignore", verbose=False,
    )


def deep_structures(
    src: mne.SourceSpaces,
    subjects_dir: str | Path | None = None,
    *,
    names: Sequence[str] = VOLUME_LABELS,
    aseg: str | Path | None = None,
) -> dict[str, np.ndarray]:
    """For each deep structure, the indices of its sources among the volume's, from MNE's aseg lookup."""
    weights = deep_label_averaging(src, subjects_dir, names=names, aseg=aseg)
    return {name: np.flatnonzero(weights[index] > 0) for index, name in enumerate(names)}


def deep_volume(subject: str, subjects_dir: str | Path, bem: mne.bem.ConductorModel | None = None,
                *, interpolator: bool = False) -> mne.SourceSpaces:
    """The 17 deep structures as one volume source space, as the subject models build it.

    With ``interpolator`` it also carries the map to the MRI grid that MNE's
    volume morph needs (the stored models leave it out: it is the size of
    the MRI grid). ``bem`` limits the grid to the inner skull, as the models
    do; fsaverage's volume, the target of the morph, takes none.
    """
    return mne.setup_volume_source_space(
        subject, pos=VOLUME_SPACING_MM, mri="aseg.mgz", bem=bem, volume_label=list(VOLUME_LABELS),
        subjects_dir=subjects_dir, single_volume=True, add_interpolator=interpolator, verbose=False,
    )


def deep_morph(volume: mne.SourceSpaces, subjects_dir: str | Path) -> mne.SourceMorph:
    """The morph of a subject's deep sources onto the same structures' grid on ``fsaverage``.

    MNE's volume morph: the subject's ``brain.mgz`` registered to fsaverage's,
    affine then symmetric diffeomorphic (dipy), at the grid's 5 mm; its matrix
    computed once, so applying it is one sparse product.
    """
    morph = mne.compute_source_morph(
        volume, volume[0]["subject_his_id"], "fsaverage", subjects_dir=subjects_dir,
        src_to=deep_volume("fsaverage", subjects_dir), verbose=False,
    )
    return morph.compute_vol_morph_mat(verbose=False)


def forward(info: mne.Info, trans: str | Path, src: mne.SourceSpaces, bem: mne.bem.ConductorModel) -> mne.Forward:
    """The run's forward model: magnetometers at the run's compensation grade, from its own transform."""
    return mne.make_forward_solution(info, trans=str(trans), src=src, bem=bem, meg=True, eeg=False, mindist=MINDIST_MM, verbose=False)


def cleaning_operator(cleaned: mne.io.BaseRaw, artifact: mne.io.BaseRaw, rank: int) -> tuple[np.ndarray, dict]:
    """The linear map the stream applied to the magnetometers, estimated from its own output.

    DSS, ICA and the tonic stages subtract components through their own
    patterns and filters: the cleaned magnetometers are ``M`` times the trunk's,
    an oblique map of rank ``rank``. The trunk is the cleaned recording plus
    the artifact estimate, so ``M`` is the least-squares fit of the one on the
    other, with the head-coil channels as further regressors for the
    head-movement step. ASR acts window by window and is not linear; what it
    leaves unexplained is the fit's residual.
    """
    picks = mne.pick_types(cleaned.info, meg="mag", ref_meg=False, exclude=[])
    names = [cleaned.ch_names[pick] for pick in picks]
    output = cleaned.get_data(picks=names)
    trunk = output + artifact.get_data(picks=names)
    coils = cleaned.get_data(picks=[name for name in cleaned.ch_names if name.startswith(HEAD_COILS)])
    regressors = np.vstack([trunk, coils])
    regressors -= regressors.mean(axis=1, keepdims=True)
    output = output - output.mean(axis=1, keepdims=True)
    scale = regressors.std(axis=1)
    varying = scale > 0
    coefficients, *_ = np.linalg.lstsq((regressors[varying] / scale[varying, np.newaxis]).T, output.T, rcond=None)
    residual = np.sum((output - coefficients.T @ (regressors[varying] / scale[varying, np.newaxis])) ** 2) / np.sum(output ** 2)
    # A regressor without variance takes no part in the fit, and a zero column in the map.
    full = np.zeros((len(names), regressors.shape[0]))
    full[:, varying] = coefficients.T / scale[varying]
    operator = full[:, : len(names)]
    singular = np.linalg.svd(operator, compute_uv=False)
    return operator, {
        "rank": rank,
        "operator_residual": float(residual),
        # How sharply the fitted map falls to zero beyond the recorded rank.
        "operator_rank_gap": float(singular[rank - 1] / singular[rank]) if rank < len(names) else None,
    }


def _magnetometers(info: mne.Info) -> list[str]:
    return [info.ch_names[pick] for pick in mne.pick_types(info, meg="mag", ref_meg=False, exclude=[])]


def cleaned_forward(info: mne.Info, fwd: mne.Forward, operator: np.ndarray) -> mne.Forward:
    """The forward the stream's output carries, ``M G``, updated in both gain copies.

    MNE's :func:`mne.convert_forward_solution` rebuilds ``fwd["sol"]["data"]``
    from ``fwd["_orig_sol"]`` whenever orientations are converted (including
    inside :func:`mne.minimum_norm.make_inverse_operator` for loose cortical
    inverses and inside :func:`mne.minimum_norm.make_inverse_resolution_matrix`).
    Both arrays must therefore hold ``M G`` in the free Cartesian basis.
    """
    if fwd.get("sol_grad") is not None:
        raise ValueError("cleaned_forward does not support forwards with gradient matrices (sol_grad)")
    if fwd["surf_ori"] or fwd["source_ori"] != FIFF.FIFFV_MNE_FREE_ORI:
        raise ValueError("cleaned_forward requires a free-orientation Cartesian forward (surf_ori=False)")
    if not np.array_equal(fwd["sol"]["data"], fwd["_orig_sol"]):
        raise ValueError("fwd['sol']['data'] and fwd['_orig_sol'] must match before applying the cleaning map")
    names = _magnetometers(info)
    fwd = fwd.copy()
    rows = [fwd["sol"]["row_names"].index(name) for name in names]
    gain = fwd["sol"]["data"].astype(np.float64, copy=True)
    gain[rows] = operator @ gain[rows]
    fwd["sol"]["data"] = gain
    fwd["_orig_sol"] = gain.copy()
    return fwd


def cleaned_noise(info: mne.Info, cov: mne.Covariance, operator: np.ndarray) -> mne.Covariance:
    """The noise covariance the stream's output carries, ``M C M^T``."""
    names = _magnetometers(info)
    order = [cov.ch_names.index(name) for name in names]
    noise = operator @ cov.data[np.ix_(order, order)] @ operator.T
    return mne.Covariance(noise, names, [], [], cov["nfree"], method=cov.get("method"))


def cleaned_emptyroom_csd(
    raw_er: mne.io.BaseRaw,
    info: mne.Info,
    operator: np.ndarray,
    band: str,
    *,
    duration: float = 1.0,
) -> mne.time_frequency.CrossSpectralDensity:
    """Empty-room multitaper cross-spectral density in ``band``, passed through ``operator`` (``M``).

    Used as ``noise_csd`` in :func:`mne.beamformer.make_dics` so DICS whitens
    against the rank-matched cleaned empty-room noise rather than MNE's
    identity default.
    """
    from meg_tokens.meg.band_power import BANDS

    low, high = BANDS[band]
    names = _magnetometers(info)
    er = raw_er.copy().pick(names)
    data = operator @ er.get_data()
    cleaned_er = mne.io.RawArray(data, er.info.copy(), first_samp=er.first_samp, verbose=False)
    cleaned_er.set_annotations(er.annotations.copy())
    segments = mne.make_fixed_length_epochs(
        cleaned_er, duration=duration, reject_by_annotation=True, preload=True, verbose=False,
    )
    return mne.time_frequency.csd_multitaper(segments, fmin=low, fmax=high, verbose=False).mean()


def inverse(
    info: mne.Info,
    fwd: mne.Forward,
    cov: mne.Covariance,
    operator: np.ndarray,
    rank: int,
    *,
    loose: dict[str, float] = LOOSE,
    depth: float | None = DEPTH,
) -> mne.minimum_norm.InverseOperator:
    """Minimum-norm inverse of what the stream left: forward and noise both through its map.

    The cleaned data hold ``M G s + M n``, so the inverse is built from the
    forward ``M G`` and the noise covariance ``M C M^T``, in the ``rank``
    dimensions the stream kept.
    """
    return mne.minimum_norm.make_inverse_operator(
        info, cleaned_forward(info, fwd, operator), cleaned_noise(info, cov, operator),
        loose=loose, depth=depth, rank={"mag": rank}, verbose=False,
    )


def cortical_forward(fwd: mne.Forward) -> mne.Forward:
    """Slice a mixed free-orientation Cartesian forward to its two cortical hemispheres."""
    if fwd["surf_ori"] or fwd["source_ori"] != FIFF.FIFFV_MNE_FREE_ORI:
        raise ValueError("cortical_forward requires a free-orientation Cartesian forward (surf_ori=False)")
    if fwd["src"].kind == "surface":
        return fwd.copy()
    if fwd["src"].kind != "mixed":
        raise ValueError(f"expected a mixed or surface forward, got src.kind={fwd['src'].kind!r}")
    src_cortex = mne.SourceSpaces([fwd["src"][0].copy(), fwd["src"][1].copy()])
    n_cortex = int(src_cortex[0]["nuse"] + src_cortex[1]["nuse"])
    out = fwd.copy()
    out["src"] = src_cortex
    out["nsource"] = n_cortex
    out["source_rr"] = fwd["source_rr"][:n_cortex].copy()
    out["source_nn"] = fwd["source_nn"][: 3 * n_cortex].copy()
    out["sol"] = dict(fwd["sol"])
    out["sol"]["data"] = fwd["sol"]["data"][:, : 3 * n_cortex].copy()
    out["sol"]["ncol"] = 3 * n_cortex
    out["_orig_sol"] = fwd["_orig_sol"][:, : 3 * n_cortex].copy()
    return out


def cortical_normal_beamformer(
    info: mne.Info,
    fwd: mne.Forward,
    cov: mne.Covariance,
    data_cov: mne.Covariance,
    operator: np.ndarray,
    rank: int,
    *,
    reg: float = BEAMFORMER_REG,
) -> mne.beamformer.Beamformer:
    """Cortical-only LCMV filters fixed to the surface normal (Decision 16 sensitivity analysis).

    Uses ``surf_ori=True`` with ``pick_ori="normal"`` and ``reduce_rank=False``
    so MNE selects the true cortical surface normal without projecting out a
    radial direction first; shares the same ``data_cov``, ``cov``, ``operator``,
    ``rank``, and ``reg`` as :func:`beamformer`.
    """
    fwd_cortex = cortical_forward(fwd)
    fwd_clean = cleaned_forward(info, fwd_cortex, operator)
    fwd_surf = mne.convert_forward_solution(fwd_clean, surf_ori=True, copy=True, verbose=False)
    return mne.beamformer.make_lcmv(
        info, fwd_surf, data_cov, reg=reg,
        noise_cov=cleaned_noise(info, cov, operator), pick_ori="normal", reduce_rank=False,
        weight_norm="unit-noise-gain-invariant", rank={"mag": rank}, verbose=False,
    )


def beamformer(
    info: mne.Info,
    fwd: mne.Forward,
    cov: mne.Covariance,
    data_cov: mne.Covariance,
    operator: np.ndarray,
    rank: int,
    *,
    reg: float = BEAMFORMER_REG,
    pick_ori: str = "max-power",
) -> mne.beamformer.Beamformer:
    """LCMV filters for one frequency band, through the stream's map.

    ``cov`` is the band-matched empty-room noise covariance, ``data_cov`` is
    the band-passed recording covariance (pooled over Fast and Slow runs or
    per-run), and ``rank`` is the recording's own retained rank. Each source
    keeps one orientation (default ``max-power``) with ``reduce_rank=True``
    dropping the weakest direction of the 3-axis MEG leadfield before
    inversion and ``unit-noise-gain-invariant`` normalisation.
    """
    return mne.beamformer.make_lcmv(
        info, cleaned_forward(info, fwd, operator), data_cov, reg=reg,
        noise_cov=cleaned_noise(info, cov, operator), pick_ori=pick_ori, reduce_rank=True,
        weight_norm="unit-noise-gain-invariant", rank={"mag": rank}, verbose=False,
    )


def whitened_spectrum_metrics(
    data_cov: mne.Covariance,
    filters: mne.beamformer.Beamformer,
    rank: int,
    reg: float = BEAMFORMER_REG,
) -> dict[str, float | int | list[float]]:
    """Whitened data-covariance eigenvalue spectrum and effective Tikhonov loading (MNE ``_reg_pinv``)."""
    names = list(filters["ch_names"])
    white = np.asarray(filters["whitener"])
    order = [data_cov.ch_names.index(name) for name in names]
    cm = data_cov.data[np.ix_(order, order)]
    cm_w = white @ cm @ white.T
    cm_w = 0.5 * (cm_w + cm_w.T)
    eig = np.linalg.eigvalsh(cm_w)[::-1]
    kept = eig[:rank]
    loading = float(reg * np.mean(eig))
    median_kept = float(np.median(kept))
    min_kept = float(kept[-1])
    max_kept = float(kept[0])
    return {
        "rank": int(rank),
        "n_channels": len(names),
        "reg": float(reg),
        "loading_factor": loading,
        "mean_all_eig": float(np.mean(eig)),
        "mean_kept_eig": float(np.mean(kept)),
        "loading_over_mean_kept": float(loading / np.mean(kept)),
        "loading_over_median_kept": float(loading / median_kept),
        "loading_over_min_kept": float(loading / min_kept) if min_kept > 0 else float("inf"),
        "loading_over_max_kept": float(loading / max_kept),
        "kept_eig_max_med_min": [max_kept, median_kept, min_kept],
        "condition_kept_unreg": float(max_kept / min_kept) if min_kept > 0 else float("inf"),
        "condition_kept_reg": float((max_kept + loading) / (min_kept + loading)),
        "n_kept_eig_below_loading": int(np.sum(kept < loading)),
        "frac_kept_eig_below_loading": float(np.mean(kept < loading)),
    }


def _identity(info: mne.Info, names: list[str]) -> mne.EvokedArray:
    """An "evoked" whose every sample is one sensor's unit field: applied, it gives an operator's matrix."""
    picks = mne.pick_types(info, meg=True, ref_meg=True, exclude=[])
    sub = mne.pick_info(info, picks)
    sub["bads"] = []
    identity = np.zeros((len(sub.ch_names), len(names)))
    identity[[sub.ch_names.index(name) for name in names], np.arange(len(names))] = 1.0
    return mne.EvokedArray(identity, sub, verbose=False)


def kernel(
    info: mne.Info, inv: mne.minimum_norm.InverseOperator, *, method: str = METHOD, lambda2: float = LAMBDA2,
) -> tuple[list[str], np.ndarray]:
    """The operator as a matrix on the sensors, applied as ``method`` at ``lambda2`` (by default as analyses
    apply it: sLORETA at their λ²).

    Returns the sensors it reads and an array of sources x 3 x sensors, each
    source's three components in head coordinates. MNE refuses a normal
    orientation on a mixed source space, so callers take the cortex's normal
    component from it themselves; dSPM's and sLORETA's scaling is one factor
    per source, so each source's rows stand on their own.
    """
    names = list(inv["eigen_fields"]["col_names"])
    return names, mne.minimum_norm.apply_inverse(
        _identity(info, names), inv, lambda2, method, pick_ori="vector", verbose=False,
    ).data


def beamformer_kernel(info: mne.Info, filters: mne.beamformer.Beamformer, names: list[str]) -> np.ndarray:
    """LCMV filters as a matrix on the sensors, sources x 3 x sensors, sensors in ``names``' order.

    Each source's single filter is placed along its orientation, so the three
    rows carry the filter's output in that direction and the energy of any
    true source through them is the filter's own.
    """
    channels = list(filters["ch_names"])
    if set(channels) != set(names):
        raise ValueError(f"the filters and the sensors asked for differ: only in the filters "
                         f"{sorted(set(channels) - set(names))}, only asked for {sorted(set(names) - set(channels))}")
    data = mne.beamformer.apply_lcmv(_identity(info, channels), filters).data
    data = data[..., [channels.index(name) for name in names]]
    if data.ndim == 3:
        return data
    # Max-power filters come back complex; the imaginary part is rounding error.
    if np.iscomplexobj(data) and np.abs(data.imag).max() > 1e-6 * np.abs(data.real).max():
        raise ValueError("the beamformer filters have a non-negligible imaginary part")
    orientation = np.real(np.asarray(filters["max_power_ori"]))
    return orientation[:, :, np.newaxis] * np.real(data)[:, np.newaxis, :]


def carried_gain(info: mne.Info, fwd: mne.Forward, operator: np.ndarray, names: list[str]) -> tuple[np.ndarray, mne.Forward]:
    """The leadfield the stream's output carries (``M G``) on ``names``, the cortex along its normals: sensors x
    (3 per cortical source, normal last; 3 per deep source), and the surface-oriented forward it comes from."""
    carried = mne.convert_forward_solution(cleaned_forward(info, fwd, operator), surf_ori=True, verbose=False)
    rows = [carried["sol"]["row_names"].index(name) for name in names]
    return carried["sol"]["data"][rows], carried


def _zero_cortical_tangential_columns(resmat: np.ndarray, n_cortex: int) -> None:
    """Zero cortical tangential test-dipole columns in place on a surf_ori=True resolution matrix.

    With ``surf_ori=True``, cortical columns are ordered ``(tan1, tan2, normal)``
    and deep volume columns are ``(x, y, z)``. Zeroing columns ``3*i`` and
    ``3*i + 1`` for ``i < n_cortex`` leaves shape ``(..., 3 * n_sources)`` intact
    for MNE's :func:`mne.minimum_norm.get_cross_talk` and
    :func:`mne.minimum_norm.get_point_spread` while restricting cortical test
    dipoles strictly to the surface normal.
    """
    for axis in (0, 1):
        resmat[:, axis : 3 * n_cortex : 3] = 0.0


def _project_cortical_rows_to_normal(
    resmat: np.ndarray, inv: mne.minimum_norm.InverseOperator, n_cortex: int, *, block_cols: int = 2048,
) -> None:
    """Project cortical estimate rows onto their head-frame normals in place.

    ``make_inverse_resolution_matrix`` returns vector rows in head Cartesian
    ``(x, y, z)`` coordinates. Replacing each cortical triple ``R[3i:3i+3, :]``
    with ``(0, 0, n_i . R[3i:3i+3, :])`` keeps shape ``(3 * n_sources, ...)``
    valid for MNE while making ``get_point_spread(vector=False)`` return the
    normal-projected cortical amplitude (matching band power). Deep rows retain
    all three axes.
    """
    if inv._is_surf_ori:
        normals = inv["source_nn"][2 : 3 * n_cortex : 3]
    else:
        normals = np.vstack([space["nn"][space["vertno"]] for space in inv["src"][:2]])
    for start in range(0, resmat.shape[1], block_cols):
        end = min(start + block_cols, resmat.shape[1])
        block = resmat[: 3 * n_cortex, start:end].reshape(n_cortex, 3, -1)
        assert np.shares_memory(block, resmat)
        projected = np.einsum("ij,ijk->ik", normals, block)
        block[:, 0, :] = 0.0
        block[:, 1, :] = 0.0
        block[:, 2, :] = projected


def inverse_resolution_matrix(
    info: mne.Info,
    inv: mne.minimum_norm.InverseOperator,
    fwd: mne.Forward,
    operator: np.ndarray,
    *,
    method: str = METHOD,
    lambda2: float = LAMBDA2,
    project_cortex_rows: bool = True,
    cortex_normal_columns: bool = True,
) -> np.ndarray:
    """Resolution matrix via MNE's :func:`mne.minimum_norm.make_inverse_resolution_matrix`.

    Evaluated against the cleaned surface-oriented forward (``M G``). By default,
    cortical test-dipole columns are restricted to the surface normal (tangential
    columns zeroed) and cortical estimate rows are projected onto the surface
    normal, while deep sources keep all three axes on both sides.
    """
    fwd_clean = cleaned_forward(info, fwd, operator)
    fwd_surf = mne.convert_forward_solution(fwd_clean, surf_ori=True, force_fixed=False, copy=True, verbose=False)
    resmat = mne.minimum_norm.make_inverse_resolution_matrix(
        fwd_surf, inv, method=method, lambda2=lambda2, verbose=False,
    )
    n_cortex = inv["src"][0]["nuse"] + inv["src"][1]["nuse"] if inv["src"].kind in ("surface", "mixed") else 0
    if n_cortex and cortex_normal_columns:
        _zero_cortical_tangential_columns(resmat, n_cortex)
    if n_cortex and project_cortex_rows and resmat.shape[0] == 3 * inv["nsource"]:
        _project_cortical_rows_to_normal(resmat, inv, n_cortex)
    return resmat


def lcmv_resolution_matrix(
    info: mne.Info,
    filters: mne.beamformer.Beamformer,
    fwd: mne.Forward,
    operator: np.ndarray,
    *,
    cortex_normal_columns: bool = True,
) -> np.ndarray:
    """Resolution matrix via MNE's :func:`mne.beamformer.make_lcmv_resolution_matrix`.

    Asserts that ``filters['ch_names']`` matches the good channel order of
    ``filters['noise_cov']['names']`` (guarding channel alignment between the
    identity evoked and forward rows in MNE), drops negligible rounding
    imaginary parts, and zeros cortical tangential test-dipole columns so the
    test-dipole basis matches :func:`inverse_resolution_matrix`.
    """
    from meg_tokens.meg.deep import real_part

    good_noise_ch = [
        name for name in filters["noise_cov"]["names"] if name not in filters["noise_cov"]["bads"]
    ]
    if list(filters["ch_names"]) != good_noise_ch:
        raise ValueError(
            "LCMV filter channel order does not match noise covariance channel order "
            "required by mne.beamformer.make_lcmv_resolution_matrix"
        )
    fwd_clean = cleaned_forward(info, fwd, operator)
    fwd_surf = mne.convert_forward_solution(fwd_clean, surf_ori=True, force_fixed=False, copy=True, verbose=False)
    resmat = mne.beamformer.make_lcmv_resolution_matrix(filters, fwd_surf, info)
    resmat, _ = real_part(resmat)
    n_cortex = fwd_surf["src"][0]["nuse"] + fwd_surf["src"][1]["nuse"] if fwd_surf["src"].kind in ("surface", "mixed") else 0
    if n_cortex and cortex_normal_columns:
        _zero_cortical_tangential_columns(resmat, n_cortex)
    return resmat


def leakage_from_resolution(
    resmat: np.ndarray,
    src: mne.SourceSpaces,
    structures: dict[str, np.ndarray],
    *,
    ghost_chunk: int = 1024,
) -> dict[str, dict[str, float | int]]:
    """Deep-structure cross-talk shares and point-spread peaks via MNE's ``get_cross_talk`` / ``get_point_spread``.

    Unassigned volume sources (if any) are tracked separately from cortex under
    ``unassigned_volume``. Empty structures report ``NaN`` for shares and peak
    fractions (never 0).
    """
    n_cortex = int(src[0]["nuse"] + src[1]["nuse"])
    n_sources = int(sum(space["nuse"] for space in src))
    # Region map: -1 = cortex, 0..len(structures)-1 = named deep structure, -2 = unassigned volume.
    region = np.full(n_sources, -2, dtype=int)
    region[:n_cortex] = -1
    for index, where in enumerate(structures.values()):
        region[n_cortex + where] = index
    unassigned_mask = region == -2

    # Chunked cortical point-spread peak count (ghosts) using only normal columns (2::3).
    ghosts = np.zeros(len(structures), dtype=int)
    for start in range(0, n_cortex, ghost_chunk):
        chunk_idx = list(range(start, min(start + ghost_chunk, n_cortex)))
        psf_c = mne.minimum_norm.get_point_spread(
            resmat, src, chunk_idx, mode=None, vector=False, verbose=False,
        )
        peaks_c = np.abs(psf_c.data[:, 2::3]).argmax(axis=0)
        hit = region[peaks_c]
        for index in range(len(structures)):
            ghosts[index] += int(np.sum(hit == index))

    record: dict[str, dict[str, float | int]] = {}
    for index, (name, where) in enumerate(structures.items()):
        if where.size == 0:
            record[name] = {
                "own": float("nan"),
                "cortex": float("nan"),
                "other_deep": float("nan"),
                "unassigned_volume": float("nan"),
                "found": float("nan"),
                "found_in_cortex": float("nan"),
                "ghosts": int(ghosts[index]),
                "n_sources": 0,
            }
            continue
        idx = (n_cortex + where).tolist()
        ctf = mne.minimum_norm.get_cross_talk(
            resmat, src, idx, mode=None, vector=False, verbose=False,
        )
        energy = (ctf.data ** 2).sum(axis=1)
        total = float(energy.sum())
        own_e = float(energy[region == index].sum())
        cortex_e = float(energy[:n_cortex].sum())
        unassigned_e = float(energy[unassigned_mask].sum())
        other_e = float(total - own_e - cortex_e - unassigned_e)

        psf = mne.minimum_norm.get_point_spread(
            resmat, src, idx, mode=None, vector=False, verbose=False,
        )
        peaks = np.abs(psf.data).argmax(axis=0)
        record[name] = {
            "own": round(own_e / total, 4),
            "cortex": round(cortex_e / total, 4),
            "other_deep": round(other_e / total, 4),
            "unassigned_volume": round(unassigned_e / total, 4),
            "found": round(float(np.mean(region[peaks] == index)), 4),
            "found_in_cortex": round(float(np.mean(peaks < n_cortex)), 4),
            "ghosts": int(ghosts[index]),
            "n_sources": int(where.size),
        }
    return record


def deep_leakage(
    info: mne.Info,
    inv: mne.minimum_norm.InverseOperator,
    fwd: mne.Forward,
    operator: np.ndarray,
    subjects_dir: str | Path,
    *,
    method: str = METHOD,
    lambda2: float = LAMBDA2,
    structures: dict[str, np.ndarray] | None = None,
    project_cortex_rows: bool = True,
) -> dict[str, dict[str, float | int]]:
    """Deep-structure cross-talk and point-spread audit for a minimum-norm inverse via MNE."""
    if structures is None:
        structures = deep_structures(inv["src"], subjects_dir)
    resmat = inverse_resolution_matrix(
        info, inv, fwd, operator, method=method, lambda2=lambda2,
        project_cortex_rows=project_cortex_rows,
    )
    try:
        return leakage_from_resolution(resmat, inv["src"], structures)
    finally:
        del resmat


def beamformer_deep_leakage(
    info: mne.Info,
    filters: mne.beamformer.Beamformer,
    fwd: mne.Forward,
    operator: np.ndarray,
    subjects_dir: str | Path,
    *,
    structures: dict[str, np.ndarray] | None = None,
) -> dict[str, dict[str, float | int]]:
    """Deep-structure cross-talk and point-spread audit for an LCMV beamformer via MNE."""
    if structures is None:
        structures = deep_structures(fwd["src"], subjects_dir)
    resmat = lcmv_resolution_matrix(info, filters, fwd, operator)
    try:
        return leakage_from_resolution(resmat, fwd["src"], structures)
    finally:
        del resmat


__all__ = [
    "COVARIANCE_METHOD", "BAND_COVARIANCE_METHOD", "BEM_CONDUCTIVITY", "SPACING", "VOLUME_LABELS", "VOLUME_SPACING_MM", "LOOSE", "DEPTH",
    "METHOD", "LAMBDA2", "BEAMFORMER_REG", "rebuild_metadata", "require_rebuilt_operator",
    "preprocess_emptyroom", "noise_covariance", "valid_sample_mask", "empirical_band_covariance", "band_noise_covariances",
    "head_model", "deep_label_averaging", "deep_structures", "forward", "cleaning_operator",
    "cleaned_forward", "cleaned_noise", "cleaned_emptyroom_csd", "inverse", "cortical_forward",
    "cortical_normal_beamformer", "beamformer", "whitened_spectrum_metrics",
    "kernel", "beamformer_kernel", "carried_gain",
    "inverse_resolution_matrix", "lcmv_resolution_matrix", "leakage_from_resolution",
    "deep_leakage", "beamformer_deep_leakage",
]
