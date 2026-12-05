"""Typed settings for preprocessing, source, and state-space analysis workflows."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple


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


def _resolve_path(value: str | Path, *, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


@dataclass(frozen=True)
class StateSpaceConfig:
    """One TOML-driven state-space analysis specification (HCP-MMP1 regions).

    Defaults implement the main specification: DSS x total sLORETA in the 360
    HCP-MMP1 cortical regions, press-locked fit on -1.25 to +1.2 s, 4 groups
    (Fast/Slow x chosen side, all trials), dB against per-run -0.5 to -0.2 s
    pre-go reference (``db_run``), grand-average fit, centred projection, all
    components stored, leave-one-out and split-half replication checks, and
    trajectory geometry settings.
    """

    # [paths]
    bids_root: Path
    behavior_root: Path
    output_root: Path
    subjects: Optional[Tuple[str, ...]] = None
    task: str = "tokens"

    # [data]
    stream: str = "dss"
    source_method: str = "sloreta"
    bands: Tuple[str, ...] = BAND_NAMES
    fit_lock: str = "enter"
    project_locks: Tuple[str, ...] = ("go", "decision", "enter", "feedback")

    # [pca]
    condition_set: str = "4groups"
    fit_window_s: Tuple[float, float] = (-1.25, 1.2)
    fit_matrix: str = "grandaverage"
    measure: str = "db_run"
    n_components: Optional[int] = None
    single_trial_components: int = 20
    top_k_check: int = 4
    loo_median_min: float = 0.90
    loo_min_min: float = 0.80
    split_half_n: int = 200
    split_half_seed: int = 0
    split_half_median_min: Optional[float] = 0.80
    split_half_q05_min: Optional[float] = 0.60

    # [geometry]
    smooth_sigma_ms: float = 25.0
    smooth_checks_ms: Tuple[float, ...] = (10.0, 50.0)
    equalize_trials: bool = True
    equalize_draws: int = 50
    equalize_seed: int = 0
    turn_window_s: Tuple[float, float] = (-1.0, 0.13)
    turn_margin_s: float = 0.10
    turn_step_ms: float = 10.0
    turn_wide_window_s: Tuple[float, float] = (-1.0, 0.30)
    angular_min_speed_fraction: float = 0.25

    def __post_init__(self) -> None:
        object.__setattr__(self, "bids_root", Path(self.bids_root).expanduser())
        object.__setattr__(self, "behavior_root", Path(self.behavior_root).expanduser())
        object.__setattr__(self, "output_root", Path(self.output_root).expanduser())
        if self.subjects is not None:
            from .entities import normalize_subject_id

            normalized = tuple(normalize_subject_id(s) for s in self.subjects)
            if not normalized:
                raise ValueError("subjects must be non-empty when specified")
            object.__setattr__(self, "subjects", normalized)

        object.__setattr__(self, "bands", tuple(self.bands))
        object.__setattr__(self, "project_locks", tuple(self.project_locks))
        object.__setattr__(self, "fit_window_s", (float(self.fit_window_s[0]), float(self.fit_window_s[1])))
        object.__setattr__(self, "smooth_checks_ms", tuple(float(s) for s in self.smooth_checks_ms))
        object.__setattr__(self, "turn_window_s", (float(self.turn_window_s[0]), float(self.turn_window_s[1])))
        object.__setattr__(
            self, "turn_wide_window_s", (float(self.turn_wide_window_s[0]), float(self.turn_wide_window_s[1]))
        )
        if self.split_half_median_min is not None:
            object.__setattr__(self, "split_half_median_min", float(self.split_half_median_min))
        if self.split_half_q05_min is not None:
            object.__setattr__(self, "split_half_q05_min", float(self.split_half_q05_min))

        # Protect read-only input roots (and any path inside them) from accidental writes.
        out_res = self.output_root.resolve()
        for label, root in (("bids_root", self.bids_root), ("behavior_root", self.behavior_root)):
            root_res = root.resolve()
            if out_res == root_res or out_res.is_relative_to(root_res):
                raise ValueError(
                    f"output_root ({out_res}) must not equal or lie inside read-only {label} ({root_res})"
                )
        if self.stream not in STREAMS:
            raise ValueError(f"stream must be one of {STREAMS}, got {self.stream!r}")
        if self.source_method not in SOURCE_METHODS:
            raise ValueError(f"source_method must be one of {SOURCE_METHODS}, got {self.source_method!r}")
        if not self.bands or set(self.bands) - set(BAND_NAMES):
            raise ValueError(f"bands must be a non-empty subset of {BAND_NAMES}, got {self.bands}")
        if self.fit_lock not in EPOCH_LOCKS:
            raise ValueError(f"fit_lock must be one of {EPOCH_LOCKS}, got {self.fit_lock!r}")
        if not self.project_locks or set(self.project_locks) - set(EPOCH_LOCKS):
            raise ValueError(f"project_locks must be a non-empty subset of {EPOCH_LOCKS}, got {self.project_locks}")
        if self.condition_set not in CONDITION_SETS:
            raise ValueError(f"condition_set must be one of {CONDITION_SETS}, got {self.condition_set!r}")
        if not self.fit_window_s[0] < self.fit_window_s[1]:
            raise ValueError(f"fit_window_s must satisfy tmin < tmax, got {self.fit_window_s}")
        if self.fit_matrix not in FIT_MATRICES:
            raise ValueError(f"fit_matrix must be one of {FIT_MATRICES}, got {self.fit_matrix!r}")
        if self.measure not in PCA_MEASURES:
            raise ValueError(f"measure must be one of {PCA_MEASURES}, got {self.measure!r}")
        if self.n_components is not None and self.n_components < 1:
            raise ValueError("n_components must be positive or None")
        if self.single_trial_components < 1 or self.top_k_check < 1:
            raise ValueError("single_trial_components and top_k_check must be positive")
        if self.split_half_n < 0:
            raise ValueError("split_half_n must be non-negative")
        if (self.split_half_median_min is None) != (self.split_half_q05_min is None):
            raise ValueError(
                "split_half_median_min and split_half_q05_min must either both be set or both be None"
            )
        for label, val in (
            ("split_half_median_min", self.split_half_median_min),
            ("split_half_q05_min", self.split_half_q05_min),
        ):
            if val is not None and not 0.0 <= val <= 1.0:
                raise ValueError(f"{label} must be in [0, 1], got {val!r}")
        if self.smooth_sigma_ms < 0 or any(s < 0 for s in self.smooth_checks_ms):
            raise ValueError("smoothing sigmas must be non-negative")
        if self.equalize_draws < 1:
            raise ValueError("equalize_draws must be positive")
        for label, win in (("turn_window_s", self.turn_window_s), ("turn_wide_window_s", self.turn_wide_window_s)):
            if not win[0] + 2 * self.turn_margin_s < win[1]:
                raise ValueError(f"{label} {win} too narrow for turn_margin_s={self.turn_margin_s}")
        if self.turn_step_ms <= 0:
            raise ValueError("turn_step_ms must be positive")
        if not 0.0 <= self.angular_min_speed_fraction <= 1.0:
            raise ValueError("angular_min_speed_fraction must be in [0, 1]")

    @property
    def source_variant(self) -> Optional[str]:
        """DerivativeLayout variant string for ``source_method``."""
        return None if self.source_method == "sloreta" else self.source_method

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation of the resolved analysis config."""
        raw = asdict(self)
        for key in ("bids_root", "behavior_root", "output_root"):
            raw[key] = str(raw[key])
        return raw

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any], *, base_dir: str | Path = ".") -> "StateSpaceConfig":
        """Build a ``StateSpaceConfig`` from nested TOML tables."""
        allowed_sections = {"paths", "data", "pca", "geometry"}
        unknown_sections = sorted(set(values) - allowed_sections)
        if unknown_sections:
            raise ValueError(f"Unknown state-space config sections: {unknown_sections}")
        if "paths" not in values or not isinstance(values["paths"], Mapping):
            raise ValueError("State-space config requires a [paths] table")

        section_fields = {
            "paths": {"bids_root", "behavior_root", "output_root", "subjects", "task"},
            "data": {"stream", "source_method", "bands", "fit_lock", "project_locks"},
            "pca": {
                "condition_set",
                "fit_window_s",
                "fit_matrix",
                "measure",
                "n_components",
                "single_trial_components",
                "top_k_check",
                "loo_median_min",
                "loo_min_min",
                "split_half_n",
                "split_half_seed",
                "split_half_median_min",
                "split_half_q05_min",
            },
            "geometry": {
                "smooth_sigma_ms",
                "smooth_checks_ms",
                "equalize_trials",
                "equalize_draws",
                "equalize_seed",
                "turn_window_s",
                "turn_margin_s",
                "turn_step_ms",
                "turn_wide_window_s",
                "angular_min_speed_fraction",
            },
        }
        root = Path(base_dir).expanduser()
        kwargs: dict[str, Any] = {}
        for section, allowed in section_fields.items():
            table = values.get(section, {})
            if not isinstance(table, Mapping):
                raise ValueError(f"[{section}] must be a TOML table")
            unknown = sorted(set(table) - allowed)
            if unknown:
                raise ValueError(f"Unknown fields in [{section}]: {unknown}")
            kwargs.update(table)

        for required in ("bids_root", "behavior_root", "output_root"):
            if required not in kwargs:
                raise ValueError(f"[paths] requires {required!r}")
            kwargs[required] = _resolve_path(kwargs[required], base_dir=root)
        return cls(**kwargs)

    @classmethod
    def from_toml(cls, path: str | Path) -> "StateSpaceConfig":
        """Load a state-space analysis configuration from a TOML file."""
        config_path = Path(path).expanduser()
        if not config_path.is_file():
            raise FileNotFoundError(f"State-space config does not exist: {config_path}")
        with config_path.open("rb") as stream:
            values = tomllib.load(stream)
        return cls.from_mapping(values, base_dir=config_path.parent)
