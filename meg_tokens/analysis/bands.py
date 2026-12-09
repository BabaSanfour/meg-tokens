"""Cohort frequency bands from sensor spectral peaks via specparam and bootstrap edges.

Fits specparam to every subject's sensor spectra and keeps the bands where the
histogram of peak centre frequencies rises above its mean bin, weighting every
subject equally (each subject's peaks as shares of its own); edge intervals
come from resampling subjects.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np


def peak_shares(
    centre_frequencies: np.ndarray,
    owners: np.ndarray,
    n_subjects: int,
    edges: np.ndarray,
) -> np.ndarray:
    """Each subject's peaks per bin as a percentage of its own peaks: subjects x bins."""
    if n_subjects == 0:
        return np.zeros((0, edges.size - 1))
    counts, _, _ = np.histogram2d(
        owners, centre_frequencies, bins=[np.arange(n_subjects + 1), edges]
    )
    totals = np.bincount(owners.astype(int), minlength=n_subjects)[:, None]
    return np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0) * 100


def bands_above(values: np.ndarray, edges: np.ndarray, line: float) -> list[tuple[float, float]]:
    """Frequency ranges where a histogram (``values`` per bin) lies above ``line``."""
    above = np.diff(np.r_[False, values > line, False].astype(int))
    starts = np.flatnonzero(above == 1)
    stops = np.flatnonzero(above == -1)
    return [(float(edges[a]), float(edges[b])) for a, b in zip(starts, stops, strict=True)]


def band_at(
    found: list[tuple[float, float]], band: tuple[float, float]
) -> tuple[float, float] | None:
    """The range of ``found`` holding ``band``'s centre, or ``None``."""
    centre = (band[0] + band[1]) / 2
    return next(((lo, hi) for lo, hi in found if lo <= centre < hi), None)


def resampled_bands(
    shares: np.ndarray,
    edges: np.ndarray,
    bands: Mapping[str, tuple[float, float]],
    resamples: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Resample subjects with replacement (``resamples``: resamples x subjects).

    Returns the mean shares of each resample (resamples x bins) and, per band,
    the edges of the range above that resample's mean bin holding the band's
    centre (resamples x 2, NaN where none does).
    """
    means = shares[resamples].mean(axis=1)
    found = {name: np.full((len(resamples), 2), np.nan) for name in bands}
    for i, mean in enumerate(means):
        above = bands_above(mean, edges, mean.mean())
        for name, band in bands.items():
            match = band_at(above, band)
            if match is not None:
                found[name][i] = match
    return means, found


def line_sweep(shares: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Mask of bins above each threshold in ``lines`` (multiples of the mean bin)."""
    return shares[None, :] > lines[:, None] * shares.mean()
