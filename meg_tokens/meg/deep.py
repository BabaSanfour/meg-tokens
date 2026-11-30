"""Deep-source check: band-limited LCMV beamformers held against a cortex-only null.

Per recording and stream, for each band:

    the stored band LCMV filters (``sources.beamformer``)
    band-passed recording, epoch windows x press hand -> sensor covariance C
    deep structures and precentral cortex: power w' C w (the data)
                                           power w' R C R' w (the cortex-only null)

``R`` re-projects the cortical part of the data: the minimum-norm estimate of
the cortex alone, passed back through the forward model the stream's output
carries. A deep result that the null reproduces is cortical activity seen
through the beamformer. Specification and rationale: ``docs/meg.md``.
"""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np

from meg_tokens.meg.band_power import BANDS
from meg_tokens.meg.sources import LAMBDA2, _identity, cleaned_forward, kernel

# Windows in seconds around each lock: the beta suppression before the press,
# the rebound after it, and the time before the go cue as a reference.
WINDOWS = {
    ("enter", "pre"): (-0.5, 0.0),
    ("enter", "post"): (0.5, 1.0),
    ("go", "baseline"): (-0.5, 0.0),
}
# choice_side 1 is a right-hand press, 2 a left-hand press.
HANDS = {"right": 1.0, "left": 2.0}
CORTICAL_ROIS = ("precentral-lh", "precentral-rh")


def filter_matrix(info: mne.Info, filters: mne.beamformer.Beamformer, names: list[str]) -> tuple[np.ndarray, float]:
    """Single-orientation LCMV filters as a sources x sensors matrix on ``names``, whitening included.

    MNE returns the max-power filters as complex numbers. Their imaginary part
    is rounding error; it is dropped, and its size relative to the real part
    is returned so that a filter set where it is not rounding error fails.
    """
    channels = list(filters["ch_names"])
    if set(channels) != set(names):
        raise ValueError("the filters and the sensors asked for differ")
    data = mne.beamformer.apply_lcmv(_identity(info, channels), filters).data
    data = data[:, [channels.index(name) for name in names]]
    return real_part(data)


def vector_filter_matrix(info: mne.Info, filters: mne.beamformer.Beamformer, names: list[str]) -> tuple[np.ndarray, float]:
    """Three-orientation LCMV filters as a (sources x 3) x sensors matrix on ``names``, whitening included."""
    channels = list(filters["ch_names"])
    if set(channels) != set(names):
        raise ValueError("the filters and the sensors asked for differ")
    data = mne.beamformer.apply_lcmv(_identity(info, channels), filters).data
    data = data[..., [channels.index(name) for name in names]]
    if data.ndim != 3:
        raise ValueError("expected three orientations per source")
    return real_part(data.reshape(-1, data.shape[-1]))


def overcorrection(operator: np.ndarray, gain: np.ndarray) -> dict[str, np.ndarray]:
    """How the stream's map changes each source's field: per source (three gain columns pooled).

    ``amplitude_change`` (norm of M l over norm of l, minus 1), ``correlation``
    between M l and l, and ``goodness_of_fit`` (1 - |M l - l|^2 / |l|^2), each
    over the source's three columns stacked. The definitions are mne-denoise's
    ``quantify_overcorrection``, applied per source rather than per column.
    """
    n = gain.shape[1] // 3
    field = gain.reshape(gain.shape[0], n, 3)
    mapped = np.einsum("ij,jsk->isk", operator, field)
    norm = np.sqrt((field ** 2).sum(axis=(0, 2)))
    mapped_norm = np.sqrt((mapped ** 2).sum(axis=(0, 2)))
    inner = (mapped * field).sum(axis=(0, 2))
    error = np.sqrt(((mapped - field) ** 2).sum(axis=(0, 2)))
    return {
        "amplitude_change": mapped_norm / norm - 1.0,
        "correlation": inner / (mapped_norm * norm),
        "goodness_of_fit": 1.0 - (error / norm) ** 2,
    }


def covariance_quality(cov: np.ndarray, rank: int) -> dict[str, float]:
    """Condition number within ``rank`` and the drop of the singular values at the rank (the "cliff")."""
    values = np.linalg.svd(cov, compute_uv=False)
    return {
        "condition_within_rank": float(values[0] / values[rank - 1]),
        "cliff_at_rank": float(values[rank - 1] / values[rank]) if rank < values.size else None,
    }


def real_part(data: np.ndarray, *, tolerance: float = 1e-6) -> tuple[np.ndarray, float]:
    """``data``'s real part and the largest imaginary part relative to the largest real part; raises above ``tolerance``."""
    if not np.iscomplexobj(data):
        return data, 0.0
    ratio = float(np.abs(data.imag).max() / np.abs(data.real).max())
    if ratio > tolerance:
        raise ValueError(f"the filters have an imaginary part {ratio:.2e} of their real part")
    return data.real.copy(), ratio


def free_gain(info: mne.Info, fwd: mne.Forward, operator: np.ndarray, names: list[str]) -> np.ndarray:
    """The leadfield the stream's output carries on ``names``: sensors x 3 per source, head coordinates."""
    carried = mne.convert_forward_solution(
        cleaned_forward(info, fwd, operator), surf_ori=False, force_fixed=False, verbose=False,
    )
    rows = [carried["sol"]["row_names"].index(name) for name in names]
    return carried["sol"]["data"][rows]


def cortical_reprojector(
    info: mne.Info,
    inv: mne.minimum_norm.InverseOperator,
    gain: np.ndarray,
    n_cortex: int,
) -> tuple[list[str], np.ndarray]:
    """``R``: sensors -> minimum-norm estimate of the cortex alone -> back to the sensors.

    The estimate is the plain minimum norm (MNE, the operator's own lambda2),
    whose kernel times the forward is the data-resolution matrix; keeping only
    the cortical sources gives the part of the data the cortex explains.
    """
    names, estimate = kernel(info, inv, method="MNE", lambda2=LAMBDA2)
    cortical = estimate[:n_cortex].reshape(3 * n_cortex, -1)
    return names, gain[:, : 3 * n_cortex] @ cortical


def window_covariance(data: np.ndarray) -> np.ndarray:
    """Mean over epochs of each epoch's sensor covariance in the window (epochs x sensors x samples)."""
    centred = data - data.mean(axis=2, keepdims=True)
    return np.einsum("eit,ejt->ij", centred, centred) / (centred.shape[0] * centred.shape[2])


def source_power(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Each filter's output power, ``w' C w``."""
    return np.einsum("si,ij,sj->s", weights, cov, weights)


def crosstalk_energy(weights: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Cross-talk energy the filters ``weights`` take from every true source (three gain columns each)."""
    energy = (weights @ gain) ** 2
    return energy.reshape(weights.shape[0], -1, 3).sum(axis=2).sum(axis=0)


def region_shares(energy: np.ndarray, region: np.ndarray, own: int) -> dict[str, float]:
    total = energy.sum()
    return {
        "own": round(float(energy[region == own].sum() / total), 4),
        "cortex": round(float(energy[region == -1].sum() / total), 4),
        "other_deep": round(float(energy[(region >= 0) & (region != own)].sum() / total), 4),
    }


def roi_sources(src: mne.SourceSpaces, subject: str, subjects_dir: str | Path) -> dict[str, np.ndarray]:
    """Positions of the precentral labels' vertices among the cortical sources."""
    labels = {
        label.name: label for label in mne.read_labels_from_annot(
            subject, "aparc", subjects_dir=subjects_dir, verbose=False,
        )
    }
    offsets = {"lh": 0, "rh": src[0]["nuse"]}
    found = {}
    for name in CORTICAL_ROIS:
        hemi = 0 if name.endswith("lh") else 1
        vertno = src[hemi]["vertno"]
        where = np.flatnonzero(np.isin(vertno, labels[name].vertices))
        found[name] = offsets[name[-2:]] + where
    return found


__all__ = [
    "BANDS", "WINDOWS", "HANDS", "CORTICAL_ROIS",
    "filter_matrix", "vector_filter_matrix", "real_part", "overcorrection", "covariance_quality", "free_gain", "cortical_reprojector",
    "window_covariance", "source_power", "crosstalk_energy", "region_shares", "roi_sources",
]
