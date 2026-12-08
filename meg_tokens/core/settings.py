"""Typed settings for epoching, band-choice, and state-space analysis workflows."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

from .constants import (
    APERIODIC_MODES,
    BAND_NAMES,
    CONDITION_SETS,
    DEFAULT_APERIODIC_MODE,
    DEFAULT_CONDITION_SET,
    DEFAULT_FIT_LOCK,
    DEFAULT_SOURCE_SPEC,
    DEFAULT_STATE_SPACE_MEASURE,
    DEFAULT_STREAM,
    DEFAULT_TASK,
    EPOCH_LOCKS,
    EQUALIZE_DRAWS,
    EQUALIZE_SEED,
    EQUALIZE_TRIALS,
    FIT_WINDOW_S,
    LOO_MEDIAN_MIN,
    LOO_MIN_MIN,
    PROJECT_LOCKS,
    SINGLE_TRIAL_COMPONENTS,
    SMOOTH_CHECKS_MS,
    SMOOTH_SIGMA_MS,
    SPLIT_HALF_MEDIAN_MIN,
    SPLIT_HALF_N,
    SPLIT_HALF_Q05_MIN,
    SPLIT_HALF_SEED,
    STATE_SPACE_MEASURES,
    STATE_SPACE_SOURCE_SPECS,
    STREAMS,
    TOP_K_COMPONENTS,
    TURN_MARGIN_S,
    TURN_STEP_MS,
    TURN_WIDE_WINDOW_S,
    TURN_WINDOW_S,
    WINDOWS,
)

__all__ = [
    "BandChoiceConfig",
    "EPOCH_LOCKS",
    "EpochingConfig",
    "STREAMS",
    "StateSpaceConfig",
    "WINDOWS",
]


@dataclass(frozen=True)
class EpochingConfig:
    """Which locks to epoch, from which preprocessing streams."""

    locks: Tuple[str, ...] = EPOCH_LOCKS
    streams: Tuple[str, ...] = STREAMS

    def __post_init__(self) -> None:
        for name, values, allowed in (
            ("lock", self.locks, EPOCH_LOCKS),
            ("stream", self.streams, STREAMS),
        ):
            unknown = sorted(set(values) - set(allowed))
            if unknown or not values:
                raise ValueError(
                    f"{name}s must be a non-empty subset of {list(allowed)}, got {list(values)}"
                )


@dataclass(frozen=True)
class BandChoiceConfig:
    """Settings for cohort band-edge selection from sensor spectral peaks."""

    lock: str = DEFAULT_FIT_LOCK
    aperiodic: str = DEFAULT_APERIODIC_MODE

    def __post_init__(self) -> None:
        if self.lock not in EPOCH_LOCKS:
            raise ValueError(f"lock must be one of {EPOCH_LOCKS}, got {self.lock!r}")
        if self.aperiodic not in APERIODIC_MODES:
            raise ValueError(
                f"aperiodic must be one of {APERIODIC_MODES}, got {self.aperiodic!r}"
            )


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
    task: str = DEFAULT_TASK

    # [data]
    stream: str = DEFAULT_STREAM
    source_method: str = DEFAULT_SOURCE_SPEC
    bands: Tuple[str, ...] = BAND_NAMES
    fit_lock: str = DEFAULT_FIT_LOCK
    project_locks: Tuple[str, ...] = PROJECT_LOCKS

    # [pca]
    condition_set: str = DEFAULT_CONDITION_SET
    fit_window_s: Tuple[float, float] = FIT_WINDOW_S
    measure: str = DEFAULT_STATE_SPACE_MEASURE
    n_components: Optional[int] = None
    single_trial_components: int = SINGLE_TRIAL_COMPONENTS
    top_k_check: int = TOP_K_COMPONENTS
    loo_median_min: float = LOO_MEDIAN_MIN
    loo_min_min: float = LOO_MIN_MIN
    split_half_n: int = SPLIT_HALF_N
    split_half_seed: int = SPLIT_HALF_SEED
    split_half_median_min: float = SPLIT_HALF_MEDIAN_MIN
    split_half_q05_min: float = SPLIT_HALF_Q05_MIN

    # [geometry]
    smooth_sigma_ms: float = SMOOTH_SIGMA_MS
    smooth_checks_ms: Tuple[float, ...] = SMOOTH_CHECKS_MS
    equalize_trials: bool = EQUALIZE_TRIALS
    equalize_draws: int = EQUALIZE_DRAWS
    equalize_seed: int = EQUALIZE_SEED
    turn_window_s: Tuple[float, float] = TURN_WINDOW_S
    turn_margin_s: float = TURN_MARGIN_S
    turn_step_ms: float = TURN_STEP_MS
    turn_wide_window_s: Tuple[float, float] = TURN_WIDE_WINDOW_S

    def __post_init__(self) -> None:
        for key in ("bids_root", "behavior_root", "output_root"):
            object.__setattr__(self, key, Path(getattr(self, key)).expanduser())
        if self.subjects is not None:
            from .entities import normalize_subject_id

            normalized = tuple(normalize_subject_id(s) for s in self.subjects)
            if not normalized:
                raise ValueError("subjects must be non-empty when specified")
            object.__setattr__(self, "subjects", normalized)

        object.__setattr__(self, "bands", tuple(self.bands))
        object.__setattr__(self, "project_locks", tuple(self.project_locks))
        object.__setattr__(
            self, "smooth_checks_ms", tuple(float(s) for s in self.smooth_checks_ms)
        )
        for key in ("fit_window_s", "turn_window_s", "turn_wide_window_s"):
            lo, hi = getattr(self, key)
            object.__setattr__(self, key, (float(lo), float(hi)))

        # Protect read-only input roots (and any path inside them) from accidental writes.
        out_res = self.output_root.resolve()
        for label, root in (
            ("bids_root", self.bids_root),
            ("behavior_root", self.behavior_root),
        ):
            root_res = root.resolve()
            if out_res.is_relative_to(root_res):
                raise ValueError(
                    f"output_root ({out_res}) must not equal or lie inside read-only {label} ({root_res})"
                )
        for name, allowed in (
            ("stream", STREAMS),
            ("source_method", STATE_SPACE_SOURCE_SPECS),
            ("fit_lock", EPOCH_LOCKS),
            ("condition_set", CONDITION_SETS),
            ("measure", STATE_SPACE_MEASURES),
        ):
            val = getattr(self, name)
            if val not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {val!r}")
        for name, allowed in (("bands", BAND_NAMES), ("project_locks", EPOCH_LOCKS)):
            vals = getattr(self, name)
            if not vals or set(vals) - set(allowed):
                raise ValueError(
                    f"{name} must be a non-empty subset of {allowed}, got {vals}"
                )
        if not self.fit_window_s[0] < self.fit_window_s[1]:
            raise ValueError(
                f"fit_window_s must satisfy tmin < tmax, got {self.fit_window_s}"
            )
        if self.n_components is not None and self.n_components < 1:
            raise ValueError("n_components must be positive or None")
        if (
            self.single_trial_components < 1
            or self.top_k_check < 1
            or self.equalize_draws < 1
        ):
            raise ValueError(
                "single_trial_components, top_k_check, and equalize_draws must be positive"
            )
        if self.split_half_n < 0:
            raise ValueError("split_half_n must be non-negative")
        for key in (
            "loo_median_min",
            "loo_min_min",
            "split_half_median_min",
            "split_half_q05_min",
        ):
            val = float(getattr(self, key))
            object.__setattr__(self, key, val)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{key} must be in [0, 1], got {val!r}")
        if self.smooth_sigma_ms < 0 or any(s < 0 for s in self.smooth_checks_ms):
            raise ValueError("smoothing sigmas must be non-negative")
        if self.turn_margin_s < 0:
            raise ValueError("turn_margin_s must be non-negative")
        for label, win in (
            ("turn_window_s", self.turn_window_s),
            ("turn_wide_window_s", self.turn_wide_window_s),
        ):
            if not win[0] + 2 * self.turn_margin_s < win[1]:
                raise ValueError(
                    f"{label} {win} too narrow for turn_margin_s={self.turn_margin_s}"
                )
        if self.turn_step_ms <= 0:
            raise ValueError("turn_step_ms must be positive")

    @property
    def source_variant(self) -> Optional[str]:
        """DerivativeLayout variant string for ``source_method``."""
        return None if self.source_method == DEFAULT_SOURCE_SPEC else self.source_method

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation of the resolved analysis config."""
        raw = asdict(self)
        for key in ("bids_root", "behavior_root", "output_root"):
            raw[key] = str(raw[key])
        return raw

    @classmethod
    def from_toml(cls, path: str | Path) -> "StateSpaceConfig":
        """Load a state-space analysis configuration from a TOML file."""
        config_path = Path(path).expanduser()
        if not config_path.is_file():
            raise FileNotFoundError(f"State-space config does not exist: {config_path}")
        with config_path.open("rb") as stream:
            values = tomllib.load(stream)

        allowed_sections = ("paths", "data", "pca", "geometry")
        unknown_sections = sorted(set(values) - set(allowed_sections))
        if unknown_sections:
            raise ValueError(f"Unknown state-space config sections: {unknown_sections}")
        if "paths" not in values or not isinstance(values["paths"], Mapping):
            raise ValueError("State-space config requires a [paths] table")

        known = {item.name for item in fields(cls)}
        kwargs: dict[str, Any] = {}
        for section in allowed_sections:
            table = values.get(section, {})
            if not isinstance(table, Mapping):
                raise ValueError(f"[{section}] must be a TOML table")
            unknown = sorted(set(table) - known)
            if unknown:
                raise ValueError(f"Unknown fields in [{section}]: {unknown}")
            duplicates = sorted(set(table) & set(kwargs))
            if duplicates:
                raise ValueError(f"Duplicate fields in [{section}]: {duplicates}")
            kwargs.update(table)

        root = config_path.parent
        for required in ("bids_root", "behavior_root", "output_root"):
            if required not in values["paths"]:
                raise ValueError(f"[paths] requires {required!r}")
            resolved = Path(kwargs[required]).expanduser()
            kwargs[required] = (
                resolved if resolved.is_absolute() else (root / resolved).resolve()
            )
        return cls(**kwargs)
