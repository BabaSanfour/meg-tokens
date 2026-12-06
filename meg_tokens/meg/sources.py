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

from collections.abc import Mapping, Sequence
import importlib.metadata
import json
from pathlib import Path
import subprocess
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

import mne
import numpy as np
from mne.io.constants import FIFF

from meg_tokens.meg.preprocessing import (
    HEAD_COILS,
    RESAMPLE_HZ,
    apply_temporal_trunk,
    magnetometer_names,
    read_staged_raw,
)

COVARIANCE_METHOD = "diagonal_fixed"
BAND_COVARIANCE_METHOD = "shrunk"
BEM_CONDUCTIVITY = (0.3,)
BEM_ICO = 4
SPACING = "oct6"
# Deep structures of the mixed source space, from FreeSurfer's aseg, on a 5 mm grid.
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
IMAGINARY_TOLERANCE = 1e-6
GHOST_CHUNK = 1024


_GIT_DIR = Path(__file__).resolve().parent


def _run_git(cwd: Path, *args: str) -> tuple[str | None, str | None]:
    """Run ``git`` in ``cwd``; return ``(stdout, None)`` or ``(None, error_detail)``."""
    try:
        out = subprocess.check_output(
            ["git", "-C", str(cwd), *args], stderr=subprocess.PIPE, text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
        return None, detail or f"git {' '.join(args)} failed"
    return out, None


def provenance_metadata(*, hdf5: bool = False) -> dict[str, str | bool | None]:
    """Commit, dirty flag, and MNE version stored on every source-space output.

    Pass ``hdf5=True`` when updating HDF5 attributes, where ``None`` cannot be
    stored: an unavailable commit is written as ``""`` and ``git_dirty`` is
    omitted when git is unavailable.
    """
    commit, _ = _run_git(_GIT_DIR, "rev-parse", "HEAD")
    commit = commit or None
    dirty, _ = (None, None) if commit is None else _run_git(_GIT_DIR, "status", "--porcelain", "--untracked-files=no")
    record: dict[str, str | bool | None] = {
        "git_commit": "" if hdf5 and commit is None else commit,
        "mne_version": mne.__version__,
    }
    if dirty is not None:
        record["git_dirty"] = bool(dirty)
    return record


def package_provenance(dist_name: str, repo_dir: Path) -> dict[str, Any]:
    """Commit, branch, and dirty state for an editable checkout or installed package.

    Checks ``git rev-parse --show-toplevel == repo_dir`` first so a nested
    ``.venv/.../site-packages`` cannot inherit an enclosing checkout's commit,
    then falls back to the distribution's PEP 610 ``direct_url.json``.
    """
    resolved = repo_dir.resolve()

    def _fail(reason: str, path: Path) -> dict[str, Any]:
        return {"commit": None, "branch": None, "dirty": None, "source": None, "reason": reason, "path": str(path)}

    def _git_checkout(target: Path) -> dict[str, Any]:
        top, err = _run_git(target, "rev-parse", "--show-toplevel")
        if top is None:
            return _fail(err or "git rev-parse failed", target)
        toplevel = Path(top).resolve()
        if toplevel != target:
            return _fail(f"{target} is not a git checkout root (enclosing repo: {toplevel})", target)
        commit, err = _run_git(target, "rev-parse", "HEAD")
        if commit is None:
            return _fail(err or "git rev-parse failed", target)
        branch, err = _run_git(target, "rev-parse", "--abbrev-ref", "HEAD")
        if branch is None:
            return _fail(err or "git rev-parse failed", target)
        status, err = _run_git(target, "status", "--porcelain")
        if status is None:
            return _fail(err or "git status failed", target)
        return {
            "commit": commit,
            "branch": branch,
            "dirty": bool(status),
            "source": "git",
            "reason": None,
            "path": str(target),
        }

    git_info = _git_checkout(resolved)
    if git_info["commit"] is not None:
        return git_info

    try:
        raw = importlib.metadata.distribution(dist_name).read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        raw, direct_reason = None, f"distribution {dist_name!r} is not installed"
    else:
        direct_reason = f"distribution {dist_name!r} has no direct_url.json" if not raw else ""

    if raw:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            direct_reason = f"invalid direct_url.json for {dist_name!r}: {exc}"
        else:
            vcs_info = data.get("vcs_info")
            commit = vcs_info.get("commit_id") if isinstance(vcs_info, Mapping) else None
            if commit:
                return {
                    "commit": str(commit),
                    "branch": None,
                    "dirty": False,
                    "source": "direct_url.json",
                    "reason": None,
                    "path": str(resolved),
                }
            url = data.get("url")
            if isinstance(url, str) and url.startswith("file://"):
                src_dir = Path(url2pathname(urlparse(url).path)).resolve()
                file_info = _git_checkout(src_dir)
                if file_info["commit"] is not None:
                    return file_info
                direct_reason = str(file_info["reason"])
            else:
                direct_reason = f"direct_url.json for {dist_name!r} has no vcs_info.commit_id"

    git_info["reason"] = f"{git_info['reason']}; {direct_reason}"
    return git_info


def preprocess_emptyroom(path: str | Path) -> tuple[mne.io.BaseRaw, dict]:
    """Take an empty-room recording through the trunk's temporal steps.

    The cleaned recordings are at compensation grade 3, ZapLine'd, band-passed
    0.5-150 Hz and at 600 Hz; the empty rooms were acquired at grade 0 and
    unfiltered. A covariance of the empty room as acquired would describe other
    sensors and another band.
    """
    raw, grade = read_staged_raw(path)
    raw, jump_annotations, jumps = apply_temporal_trunk(raw, filter_picks="mag")
    raw.set_annotations(jump_annotations)
    raw.resample(RESAMPLE_HZ, verbose=False)
    return raw, {
        "emptyroom": Path(path).name,
        "compensation_grade_source": grade,
        "flux_jumps": len(jumps),
        "seconds": float(raw.times[-1]),
    }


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

    Shared by the pooled and the per-run band LCMV filters
    (``workflows/beamformer_power``, ``workflows/leakage``), so both use the same
    data-covariance estimator.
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
) -> tuple[dict[str, mne.Covariance], dict[str, dict]]:
    """Empty-room noise covariance per band, filtered with the band-power FIR and trimmed of invalid samples."""
    from meg_tokens.meg.band_power import BANDS, band_passed

    selected = tuple(BANDS) if bands is None else tuple(bands)
    covariances: dict[str, mne.Covariance] = {}
    records: dict[str, dict] = {}
    for band in selected:
        band_raw = band_passed(raw, band)
        valid = valid_sample_mask(raw, band)
        if not valid.any():
            raise ValueError(f"empty-room recording has no valid samples left after trimming {band} filter edges")
        kept = mne.io.RawArray(band_raw.get_data()[:, valid], band_raw.info.copy(), verbose=False)
        covariances[band] = mne.compute_raw_covariance(kept, picks="mag", method=BAND_COVARIANCE_METHOD, verbose=False)
        records[band] = {
            "band": band,
            "method": BAND_COVARIANCE_METHOD,
            "valid_samples": int(valid.sum()),
            "valid_seconds": round(float(valid.sum() / raw.info["sfreq"]), 2),
        }
        del band_raw, kept
    return covariances, records


def head_model(
    subject: str,
    subjects_dir: str | Path,
) -> tuple[mne.bem.ConductorModel, mne.SourceSpaces, dict]:
    """The subject's one-layer BEM solution and mixed source space: cortex and deep structures.

    Study 1 is MEG-only, so MNE's homogeneous inner-skull BEM (``conductivity=(0.3,)``,
    ``ico=4``) is used directly. The 17 deep structures of :data:`VOLUME_LABELS`
    form one volume source space (``single_volume=True``, ``add_interpolator=False``).
    """
    model = mne.make_bem_model(
        subject, ico=BEM_ICO, conductivity=BEM_CONDUCTIVITY, subjects_dir=subjects_dir, verbose=False,
    )
    bem = mne.make_bem_solution(model, verbose=False)
    record = {"conductivity": list(BEM_CONDUCTIVITY), "ico": BEM_ICO, "n_layers": len(BEM_CONDUCTIVITY)}
    src = mne.setup_source_space(subject, spacing=SPACING, add_dist=False, subjects_dir=subjects_dir, verbose=False)
    src += mne.setup_volume_source_space(
        subject, pos=VOLUME_SPACING_MM, mri="aseg.mgz", bem=bem, volume_label=list(VOLUME_LABELS),
        subjects_dir=subjects_dir, single_volume=True, add_interpolator=False, verbose=False,
    )
    return bem, src, record


def aseg_path(subject: str, subjects_dir: str | Path) -> Path:
    """Path to a FreeSurfer subject's ``aseg.mgz`` volume."""
    return Path(subjects_dir) / subject / "mri" / "aseg.mgz"


def deep_structures(
    src: mne.SourceSpaces,
    subjects_dir: str | Path,
) -> dict[str, np.ndarray]:
    """For each deep structure, the indices of its sources among the volume's, from MNE's aseg lookup.

    Applies :func:`mne.extract_label_time_course` to an identity volume source
    estimate so MNE maps volume grid indices via ``src_mri_t`` in either MRI or
    head coordinates.
    """
    vol_src = src[2:]
    volume = vol_src[0]
    subject = volume["subject_his_id"]
    aseg = aseg_path(subject, subjects_dir)
    marker = mne.VolSourceEstimate(
        np.eye(int(volume["nuse"]), dtype=np.float64), [volume["vertno"]], 0.0, 1.0, subject,
    )
    weights = mne.extract_label_time_course(
        marker, (str(aseg), list(VOLUME_LABELS)), vol_src, mode="mean",
        mri_resolution=False, allow_empty="ignore", verbose=False,
    )
    return {name: np.flatnonzero(weights[index] > 0) for index, name in enumerate(VOLUME_LABELS)}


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
    names = magnetometer_names(cleaned.info)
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
    names = magnetometer_names(info)
    fwd = fwd.copy()
    rows = [fwd["sol"]["row_names"].index(name) for name in names]
    gain = fwd["sol"]["data"].astype(np.float64, copy=True)
    gain[rows] = operator @ gain[rows]
    fwd["sol"]["data"] = gain
    fwd["_orig_sol"] = gain.copy()
    return fwd


def cleaned_noise(info: mne.Info, cov: mne.Covariance, operator: np.ndarray) -> mne.Covariance:
    """The noise covariance the stream's output carries, ``M C M^T``."""
    names = magnetometer_names(info)
    order = [cov.ch_names.index(name) for name in names]
    noise = operator @ cov.data[np.ix_(order, order)] @ operator.T
    return mne.Covariance(noise, names, [], [], cov["nfree"], method=cov.get("method"))


def inverse(
    info: mne.Info,
    fwd: mne.Forward,
    cov: mne.Covariance,
    operator: np.ndarray,
    rank: int,
) -> mne.minimum_norm.InverseOperator:
    """Minimum-norm inverse of what the stream left: forward and noise both through its map.

    The cleaned data hold ``M G s + M n``, so the inverse is built from the
    forward ``M G`` and the noise covariance ``M C M^T``, in the ``rank``
    dimensions the stream kept.
    """
    return mne.minimum_norm.make_inverse_operator(
        info, cleaned_forward(info, fwd, operator), cleaned_noise(info, cov, operator),
        loose=LOOSE, depth=DEPTH, rank={"mag": rank}, verbose=False,
    )


def beamformer(
    info: mne.Info,
    fwd: mne.Forward,
    cov: mne.Covariance,
    data_cov: mne.Covariance,
    operator: np.ndarray,
    rank: int,
) -> mne.beamformer.Beamformer:
    """LCMV filters for one frequency band, through the stream's map.

    ``cov`` is the band-matched empty-room noise covariance, ``data_cov`` is
    the band-passed recording covariance, and ``rank`` is the recording's own
    retained rank. Each source keeps its ``max-power`` orientation with
    ``reduce_rank=True`` and ``unit-noise-gain-invariant`` normalisation.
    """
    return mne.beamformer.make_lcmv(
        info, cleaned_forward(info, fwd, operator), data_cov, reg=BEAMFORMER_REG,
        noise_cov=cleaned_noise(info, cov, operator), pick_ori="max-power", reduce_rank=True,
        weight_norm="unit-noise-gain-invariant", rank={"mag": rank}, verbose=False,
    )


def _identity(info: mne.Info, names: list[str]) -> mne.EvokedArray:
    """An "evoked" whose every sample is one sensor's unit field: applied, it gives an operator's matrix."""
    picks = mne.pick_types(info, meg=True, ref_meg=True)
    sub = mne.pick_info(info, picks)
    sub["bads"] = []
    identity = np.zeros((len(sub.ch_names), len(names)))
    identity[[sub.ch_names.index(name) for name in names], np.arange(len(names))] = 1.0
    return mne.EvokedArray(identity, sub, verbose=False)


def inverse_matrix(
    info: mne.Info,
    inv: mne.minimum_norm.InverseOperator,
) -> tuple[list[str], np.ndarray, int, int]:
    """The inverse as a matrix on the sensors: cortex rows projected onto normals, deep rows kept on x, y, z.

    Built the way MNE builds the inverse matrix of its resolution functions
    (``_get_matrix_from_inverse_operator``: the inverse applied to an identity
    :class:`mne.EvokedArray`), the cortical rows projected once with
    :meth:`mne.VectorSourceEstimate.project`. Returns the sensors it reads, the
    matrix, and the numbers of cortical and deep sources.
    """
    if info["projs"] or inv["projs"]:
        raise ValueError(
            f"inverse_matrix expects zero SSP projectors (got info={len(info['projs'])}, inv={len(inv['projs'])})"
        )
    names = list(inv["eigen_fields"]["col_names"])
    ev_id = _identity(info, names)
    stc_id = mne.minimum_norm.apply_inverse(
        ev_id, inv, LAMBDA2, METHOD, pick_ori="vector", verbose=False,
    )
    src = inv["src"]
    k_cortex = stc_id.surface().project("normal", src[:2])[0].data
    k_vol = stc_id.volume().data.reshape(-1, len(names))
    n_cortex = int(k_cortex.shape[0])
    n_vol = int(stc_id.volume().data.shape[0])
    matrix = np.ascontiguousarray(np.vstack([k_cortex, k_vol]), dtype=np.float64)
    return names, matrix, n_cortex, n_vol


def beamformer_matrix(filters: mne.beamformer.Beamformer) -> tuple[np.ndarray, float]:
    """Single-orientation LCMV filters as a sources x sensors matrix, whitening included.

    MNE returns the max-power filters as complex numbers. Their imaginary part
    is rounding error; it is dropped, and its size relative to the real part
    is returned so that a filter set where it is not rounding error fails.
    """
    return real_part(filters["weights"] @ filters["whitener"])


def real_part(data: np.ndarray) -> tuple[np.ndarray, float]:
    """``data``'s real part and the largest imaginary part relative to the largest real part; raises above ``IMAGINARY_TOLERANCE``."""
    if not np.iscomplexobj(data):
        return data, 0.0
    ratio = float(np.abs(data.imag).max() / np.abs(data.real).max())
    if ratio > IMAGINARY_TOLERANCE:
        raise ValueError(f"the filters have an imaginary part {ratio:.2e} of their real part")
    return data.real.copy(), ratio


def resolution_matrix(
    info: mne.Info,
    estimator: mne.minimum_norm.InverseOperator | mne.beamformer.Beamformer,
    fwd: mne.Forward,
    operator: np.ndarray,
) -> np.ndarray:
    """Resolution matrix for an sLORETA inverse or LCMV beamformer via MNE.

    Evaluated against the cleaned surface-oriented forward (``M G``). Cortical
    test-dipole columns are restricted to the surface normal (tangential columns
    zeroed), and for sLORETA cortical estimate rows are projected onto the
    surface normal in place (MNE has no mixed-space normal-only resolution
    option). Deep sources keep all three axes.
    """
    is_inverse = isinstance(estimator, mne.minimum_norm.InverseOperator)
    if not is_inverse:
        good_noise_ch = [
            name for name in estimator["noise_cov"]["names"] if name not in estimator["noise_cov"]["bads"]
        ]
        if list(estimator["ch_names"]) != good_noise_ch:
            raise ValueError(
                "LCMV filter channel order does not match noise covariance channel order "
                "required by mne.beamformer.make_lcmv_resolution_matrix"
            )
    fwd_surf = mne.convert_forward_solution(
        cleaned_forward(info, fwd, operator), surf_ori=True, force_fixed=False, copy=True, verbose=False,
    )
    if is_inverse:
        resmat = mne.minimum_norm.make_inverse_resolution_matrix(
            fwd_surf, estimator, method=METHOD, lambda2=LAMBDA2, verbose=False,
        )
        src = estimator["src"]
    else:
        resmat, _ = real_part(mne.beamformer.make_lcmv_resolution_matrix(estimator, fwd_surf, info))
        src = fwd_surf["src"]
    n_cortex = src[0]["nuse"] + src[1]["nuse"]
    for axis in (0, 1):
        resmat[:, axis : 3 * n_cortex : 3] = 0.0
    if is_inverse:
        normals = estimator["source_nn"][2 : 3 * n_cortex : 3]
        for start in range(0, resmat.shape[1], 2048):
            end = min(start + 2048, resmat.shape[1])
            block = resmat[: 3 * n_cortex, start:end].reshape(n_cortex, 3, -1)
            assert np.shares_memory(block, resmat)
            projected = np.einsum("ij,ijk->ik", normals, block)
            block[:, 0, :] = 0.0
            block[:, 1, :] = 0.0
            block[:, 2, :] = projected
    return resmat


def leakage_from_resolution(
    resmat: np.ndarray,
    src: mne.SourceSpaces,
    structures: dict[str, np.ndarray],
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
    for start in range(0, n_cortex, GHOST_CHUNK):
        chunk_idx = list(range(start, min(start + GHOST_CHUNK, n_cortex)))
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
