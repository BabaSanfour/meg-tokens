"""Typed settings for epoching, band-choice, and state-space analysis workflows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
import tomllib
from typing import Any, Mapping, Optional, Tuple

from . import constants as const
from .constants import EPOCH_LOCKS, STREAMS

__all__ = [
    "BandChoiceConfig",
    "EpochingConfig",
    "StateSpaceAnalysisConfig",
    "StateSpaceConfig",
]

_STATE_SPACE_SECTIONS: Tuple[str, ...] = ("paths", "data", "pca", "geometry")
_ANALYSIS_SECTIONS: Tuple[str, ...] = (*_STATE_SPACE_SECTIONS, "analysis")
_ANALYSIS_FIELDS: frozenset[str] = frozenset({"analysis_root", "cells", "shift_s"})


def _read_state_space_toml(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"State-space config does not exist: {config_path}")
    with config_path.open("rb") as stream:
        values = tomllib.load(stream)
    return values, config_path.parent


def _resolve_toml_path(value: str | Path, root: Path) -> Path:
    resolved = Path(value).expanduser()
    return resolved if resolved.is_absolute() else (root / resolved).resolve()


def _parse_state_space_tables(values: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Validate and parse [paths], [data], [pca], and [geometry] TOML tables."""
    unknown_sections = sorted(set(values) - set(_STATE_SPACE_SECTIONS))
    if unknown_sections:
        raise ValueError(f"Unknown state-space config sections: {unknown_sections}")
    if "paths" not in values or not isinstance(values["paths"], Mapping):
        raise ValueError("State-space config requires a [paths] table")

    known = {item.name for item in fields(StateSpaceConfig)}
    kwargs: dict[str, Any] = {}
    for section in _STATE_SPACE_SECTIONS:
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

    for required in ("bids_root", "behavior_root", "output_root"):
        if required not in values["paths"]:
            raise ValueError(f"[paths] requires {required!r}")
        kwargs[required] = _resolve_toml_path(kwargs[required], root)
    return kwargs


@dataclass(frozen=True)
class EpochingConfig:
    """Which locks to epoch, from which preprocessing streams."""

    locks: Tuple[str, ...] = EPOCH_LOCKS
    streams: Tuple[str, ...] = STREAMS

    def __post_init__(self) -> None:
        specs = (
            ("lock", self.locks, EPOCH_LOCKS),
            ("stream", self.streams, STREAMS),
        )
        for name, values, allowed in specs:
            unknown = sorted(set(values) - set(allowed))
            if unknown or not values:
                raise ValueError(
                    f"{name}s must be a non-empty subset of {list(allowed)}, got {list(values)}"
                )


@dataclass(frozen=True)
class BandChoiceConfig:
    """Settings for cohort band-edge selection from sensor spectral peaks."""

    lock: str = const.DEFAULT_FIT_LOCK
    aperiodic: str = const.DEFAULT_APERIODIC_MODE

    def __post_init__(self) -> None:
        if self.lock not in EPOCH_LOCKS:
            raise ValueError(f"lock must be one of {EPOCH_LOCKS}, got {self.lock!r}")
        if self.aperiodic not in const.APERIODIC_MODES:
            raise ValueError(
                f"aperiodic must be one of {const.APERIODIC_MODES}, got {self.aperiodic!r}"
            )


@dataclass(frozen=True)
class StateSpaceConfig:
    """One TOML-driven state-space analysis specification (HCP-MMP1 regions)."""

    # [paths]
    bids_root: Path
    behavior_root: Path
    output_root: Path
    subjects: Optional[Tuple[str, ...]] = None
    task: str = const.DEFAULT_TASK

    # [data]
    stream: str = const.DEFAULT_STREAM
    source_method: str = const.DEFAULT_SOURCE_SPEC
    bands: Tuple[str, ...] = const.BAND_NAMES
    fit_lock: str = const.DEFAULT_FIT_LOCK
    project_locks: Tuple[str, ...] = const.PROJECT_LOCKS

    # [pca]
    fit_window_s: Tuple[float, float] = const.FIT_WINDOW_S
    measure: str = const.DEFAULT_STATE_SPACE_MEASURE
    n_components: int = const.PCA_N_COMPONENTS
    single_trial_components: int = const.SINGLE_TRIAL_COMPONENTS
    top_k: int = const.TOP_K_COMPONENTS
    split_half_n: int = const.SPLIT_HALF_N
    split_half_seed: int = const.SPLIT_HALF_SEED
    split_half_median_min: float = const.SPLIT_HALF_MEDIAN_MIN
    split_half_q05_min: float = const.SPLIT_HALF_Q05_MIN

    # [geometry]
    smooth_sigmas_ms: Tuple[float, ...] = const.SMOOTH_SIGMAS_MS
    equalize_draws: int = const.EQUALIZE_DRAWS
    equalize_seed: int = const.EQUALIZE_SEED
    turn_window_s: Tuple[float, float] = const.TURN_WINDOW_S
    turn_margin_s: float = const.TURN_MARGIN_S
    turn_step_ms: float = const.TURN_STEP_MS
    turn_wide_window_s: Tuple[float, float] = const.TURN_WIDE_WINDOW_S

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
        object.__setattr__(self, "smooth_sigmas_ms", tuple(float(s) for s in self.smooth_sigmas_ms))
        for key in ("fit_window_s", "turn_window_s", "turn_wide_window_s"):
            lo, hi = getattr(self, key)
            object.__setattr__(self, key, (float(lo), float(hi)))

        for name, allowed in (
            ("stream", STREAMS),
            ("source_method", const.STATE_SPACE_SOURCE_SPECS),
            ("fit_lock", EPOCH_LOCKS),
            ("measure", const.STATE_SPACE_MEASURES),
        ):
            val = getattr(self, name)
            if val not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {val!r}")
        for name, allowed in (("bands", const.BAND_NAMES), ("project_locks", EPOCH_LOCKS)):
            vals = getattr(self, name)
            if not vals or set(vals) - set(allowed):
                raise ValueError(f"{name} must be a non-empty subset of {allowed}, got {vals}")
        if not self.fit_window_s[0] < self.fit_window_s[1]:
            raise ValueError(f"fit_window_s must satisfy tmin < tmax, got {self.fit_window_s}")
        if (
            self.n_components < 1
            or self.single_trial_components < 1
            or self.top_k < 1
            or self.equalize_draws < 1
        ):
            raise ValueError(
                "n_components, single_trial_components, top_k, and equalize_draws must be positive"
            )
        if self.split_half_n < 1:
            raise ValueError("split_half_n must be positive")
        for key in ("split_half_median_min", "split_half_q05_min"):
            val = float(getattr(self, key))
            object.__setattr__(self, key, val)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{key} must be in [0, 1], got {val!r}")
        if not self.smooth_sigmas_ms or any(s < 0 for s in self.smooth_sigmas_ms):
            raise ValueError("smooth_sigmas_ms must be non-empty and non-negative")
        if self.turn_margin_s < 0:
            raise ValueError("turn_margin_s must be non-negative")
        turn_windows = (
            ("turn_window_s", self.turn_window_s),
            ("turn_wide_window_s", self.turn_wide_window_s),
        )
        for label, win in turn_windows:
            if not win[0] + 2 * self.turn_margin_s < win[1]:
                raise ValueError(f"{label} {win} too narrow for turn_margin_s={self.turn_margin_s}")
        if self.turn_step_ms <= 0:
            raise ValueError("turn_step_ms must be positive")

    @property
    def source_variant(self) -> Optional[str]:
        """DerivativeLayout variant string for ``source_method``."""
        return None if self.source_method == const.DEFAULT_SOURCE_SPEC else self.source_method

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation of the resolved state-space config."""
        raw = asdict(self)
        for key in ("bids_root", "behavior_root", "output_root"):
            raw[key] = str(raw[key])
        return raw

    @classmethod
    def from_toml(cls, path: str | Path) -> "StateSpaceConfig":
        """Load a state-space analysis configuration from a TOML file."""
        values, root = _read_state_space_toml(path)
        return cls(**_parse_state_space_tables(values, root))


@dataclass(frozen=True)
class StateSpaceAnalysisConfig:
    """Configuration for state-space statistical analyses over completed step outputs."""

    state_space: StateSpaceConfig
    analysis_root: Optional[Path] = None
    cells: Tuple[str, ...] = (const.DEFAULT_STATE_SPACE_CELL,)
    shift_s: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.state_space, StateSpaceConfig):
            raise TypeError(
                f"state_space must be a StateSpaceConfig, got {type(self.state_space).__name__}"
            )
        if self.analysis_root is not None:
            object.__setattr__(self, "analysis_root", Path(self.analysis_root).expanduser())
        if isinstance(self.cells, str):
            raise ValueError(f"cells must be a sequence of cell names, got {self.cells!r}")
        cells = tuple(self.cells)
        if not cells or set(cells) - set(const.STATE_SPACE_CELLS):
            raise ValueError(
                f"cells must be a non-empty subset of {const.STATE_SPACE_CELLS}, got {cells}"
            )
        if len(set(cells)) != len(cells):
            raise ValueError(f"cells must not contain duplicates, got {cells}")
        object.__setattr__(self, "cells", cells)
        if isinstance(self.shift_s, bool):
            raise ValueError(f"shift_s must be a finite float, got {self.shift_s!r}")
        shift = float(self.shift_s)
        if not math.isfinite(shift):
            raise ValueError(f"shift_s must be finite, got {self.shift_s!r}")
        object.__setattr__(self, "shift_s", shift)

    @property
    def resolved_analysis_root(self) -> Path:
        """Output derivative root for state-space statistical analyses."""
        derivatives = self.state_space.bids_root / "derivatives"
        root = self.analysis_root or derivatives / "state_space_analysis"
        input_roots = (derivatives / "state_space", self.state_space.output_root)
        if any(root.resolve().is_relative_to(inp.resolve()) for inp in input_roots):
            raise ValueError(f"Analysis output root {root} is inside the state-space inputs")
        return root

    @property
    def subjects_dir(self) -> Path:
        """FreeSurfer subjects directory holding ``fsaverage`` and its HCP-MMP1 annotation."""
        return self.state_space.bids_root.parent / "IRM"

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation of the resolved statistical analysis config."""
        return {
            "state_space": self.state_space.to_dict(),
            "analysis_root": str(self.analysis_root) if self.analysis_root is not None else None,
            "cells": list(self.cells),
            "shift_s": self.shift_s,
        }

    def to_toml(self) -> str:
        """TOML text of the resolved configuration that ``from_toml`` reads back."""
        data = {k: v for k, v in self.state_space.to_dict().items() if v is not None}
        paths = {k: data.pop(k) for k in ("bids_root", "behavior_root", "output_root")}
        analysis = {k: v for k, v in self.to_dict().items() if k != "state_space" and v is not None}
        tables = (("paths", paths), ("data", data), ("analysis", analysis))
        return "\n".join(
            f"[{name}]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in table.items())
            for name, table in tables
        )

    @classmethod
    def from_toml(cls, path: str | Path) -> "StateSpaceAnalysisConfig":
        """Load a state-space statistical analysis configuration from a TOML file."""
        values, root = _read_state_space_toml(path)
        unknown_sections = sorted(set(values) - set(_ANALYSIS_SECTIONS))
        if unknown_sections:
            raise ValueError(f"Unknown state-space config sections: {unknown_sections}")
        ss_values = {key: val for key, val in values.items() if key != "analysis"}
        state_space = StateSpaceConfig(**_parse_state_space_tables(ss_values, root))

        analysis_table = values.get("analysis", {})
        if not isinstance(analysis_table, Mapping):
            raise ValueError("[analysis] must be a TOML table")
        unknown_analysis = sorted(set(analysis_table) - _ANALYSIS_FIELDS)
        if unknown_analysis:
            raise ValueError(f"Unknown fields in [analysis]: {unknown_analysis}")
        analysis_kwargs: dict[str, Any] = dict(analysis_table)
        if analysis_kwargs.get("analysis_root") is not None:
            analysis_kwargs["analysis_root"] = _resolve_toml_path(
                analysis_kwargs["analysis_root"], root
            )
        return cls(state_space=state_space, **analysis_kwargs)
