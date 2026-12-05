"""Typed settings for preprocessing, source, and state-space analysis workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


# The events epochs are locked to; their windows are in meg_tokens.meg.epoching.
EPOCH_LOCKS = ("go", "enter", "feedback", "decision")
STREAMS = ("dss", "ica")
SOURCE_METHODS = ("sloreta", "induced", "lcmv", "lcmv-normal")
BAND_NAMES = ("theta", "alpha", "beta", "gamma", "highgamma")
CONDITION_SETS = (
    "4groups",
    "12classes",
    "fast_only",
    "slow_only",
    "8groups",
    "feedback_4groups",
)
FIT_MATRICES = ("grandaverage", "stacked")
PCA_MEASURES = ("db_run", "log10", "db_trial")


@dataclass(frozen=True)
class PreprocessingConfig:
    """Preprocessing settings. ``streams`` names the cleaners to run per recording.

    The band and every cleaner parameter are fixed by the specification in
    ``meg/preprocessing.py`` rather than settable here: the streams are
    only comparable across recordings if no run was cleaned differently.
    """

    streams: Optional[Tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if self.streams is not None and not self.streams:
            raise ValueError("streams must name at least one cleaner")


@dataclass(frozen=True)
class RawStagingConfig:
    """Settings for Stage 0 raw-BIDSification (media -> BIDS/sub-*/meg,beh)."""

    slowfast_nominal_duration: float = 315.0
    rt_nominal_duration: float = 135.0
    duration_tolerance: float = 20.0
    count_tolerance: int = 3
    fingerprint_max_error_ms: float = 5.0
    fingerprint_min_separation: float = 20.0

    def __post_init__(self) -> None:
        if self.slowfast_nominal_duration <= 0 or self.rt_nominal_duration <= 0:
            raise ValueError("Nominal durations must be positive")
        if self.duration_tolerance < 0:
            raise ValueError("duration_tolerance must be non-negative")
        if self.count_tolerance < 0:
            raise ValueError("count_tolerance must be non-negative")
        if self.fingerprint_max_error_ms <= 0:
            raise ValueError("fingerprint_max_error_ms must be positive")
        if self.fingerprint_min_separation < 1:
            raise ValueError("fingerprint_min_separation must be at least 1")


@dataclass(frozen=True)
class EpochingConfig:
    """Which locks to epoch, from which preprocessing streams."""

    locks: Tuple[str, ...] = EPOCH_LOCKS
    streams: Tuple[str, ...] = STREAMS

    def __post_init__(self) -> None:
        for name, values, allowed in (("lock", self.locks, EPOCH_LOCKS), ("stream", self.streams, STREAMS)):
            unknown = sorted(set(values) - set(allowed))
            if unknown or not values:
                raise ValueError(f"{name}s must be a non-empty subset of {list(allowed)}, got {list(values)}")


@dataclass(frozen=True)
class CoregistrationConfig:
    """How the MEG-MRI fit is run, and what a subject must reach to pass QC."""

    coarse_iterations: int = 6
    fine_iterations: int = 20
    omit_distance: float = 0.005
    template_subject: str = "fsaverage"
    scale_template: bool = True
    max_median_distance_mm: float = 4.0
    max_landmark_residual_mm: float = 8.0

    def __post_init__(self) -> None:
        if self.omit_distance <= 0:
            raise ValueError("omit_distance must be positive")
        if self.coarse_iterations < 0 or self.fine_iterations < 0:
            raise ValueError("ICP iteration counts must not be negative")
        if not self.template_subject.strip():
            raise ValueError("template_subject must not be empty")


@dataclass(frozen=True)
class SpectralConfig:
    """Each subject's sensor spectra: the magnetometers around one lock (meg.md §2, Bands)."""

    lock: str = "enter"
    fmin: float = 1.0
    fmax: float = 90.0
    n_fft: int = 1200
    n_overlap: int = 600

    def __post_init__(self) -> None:
        if self.fmin < 0 or self.fmax <= self.fmin:
            raise ValueError("Spectral bounds must satisfy 0 <= fmin < fmax")
        if self.n_fft <= 0 or not 0 <= self.n_overlap < self.n_fft:
            raise ValueError("n_fft must be positive and 0 <= n_overlap < n_fft")


@dataclass(frozen=True)
class BandChoiceConfig:
    """The preprint's band choice from spectral peaks (its Fig S1), and the checks of it."""

    lock: str = "enter"
    fmin: float = 1.0
    fmax: float = 35.0
    aperiodic: str = "fixed"
    bin_hz: float = 1.0
    n_resamples: int = 2000
    min_r2: float = 0.9

    def __post_init__(self) -> None:
        if self.fmin <= 0 or self.fmax <= self.fmin:
            raise ValueError("Band-choice bounds must satisfy 0 < fmin < fmax")
        if self.aperiodic not in {"fixed", "knee"}:
            raise ValueError(f"aperiodic must be 'fixed' or 'knee', got {self.aperiodic!r}")
        if self.bin_hz <= 0 or self.n_resamples < 1 or not 0 < self.min_r2 < 1:
            raise ValueError("bin_hz must be positive, n_resamples at least 1 and min_r2 in (0, 1)")

