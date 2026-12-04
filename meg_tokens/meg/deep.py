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


import mne
import numpy as np

from meg_tokens.meg.band_power import BANDS
from meg_tokens.meg.sources import _identity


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


def real_part(data: np.ndarray, *, tolerance: float = 1e-6) -> tuple[np.ndarray, float]:
    """``data``'s real part and the largest imaginary part relative to the largest real part; raises above ``tolerance``."""
    if not np.iscomplexobj(data):
        return data, 0.0
    ratio = float(np.abs(data.imag).max() / np.abs(data.real).max())
    if ratio > tolerance:
        raise ValueError(f"the filters have an imaginary part {ratio:.2e} of their real part")
    return data.real.copy(), ratio


__all__ = [
    "BANDS",
    "filter_matrix", "real_part",
]
