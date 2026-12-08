"""Project-level paths and defaults loaded from a portable TOML file."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Mapping, Optional

from .constants import DEFAULT_TASK
from .entities import normalize_subject_id


@dataclass(frozen=True)
class ProjectConfig:
    """Filesystem roots and stable naming defaults for a Tokens project."""

    data_root: Path
    subjects_dir: Optional[Path] = None
    task: str = DEFAULT_TASK
    behavior_ignore_files: tuple[str, ...] = ()
    subject_exclusions: tuple[str, ...] = ()
    # Classify random ('x') trials from the correct-target design profile.
    # Set False to use recorded 'e'/'a'/'m' labels only; see
    # docs/behavior.md, Findings: trial-classification reference frame.
    infer_random_classes: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_root", Path(self.data_root).expanduser())
        object.__setattr__(
            self, "behavior_ignore_files", tuple(self.behavior_ignore_files)
        )
        object.__setattr__(
            self,
            "subject_exclusions",
            tuple(normalize_subject_id(subject) for subject in self.subject_exclusions),
        )
        if self.subjects_dir is None:
            object.__setattr__(self, "subjects_dir", self.data_root / "IRM")
        else:
            object.__setattr__(self, "subjects_dir", Path(self.subjects_dir).expanduser())
        if not self.task.strip():
            raise ValueError("task must not be empty")

    @property
    def raw_meg_root(self) -> Path:
        return self.data_root / "raw"

    @property
    def behavior_root(self) -> Path:
        return self.data_root / "tdms"

    @property
    def bids_root(self) -> Path:
        return self.data_root / "BIDS"

    @classmethod
    def from_toml(cls, path: str | Path) -> "ProjectConfig":
        """Load a project configuration from TOML."""
        config_path = Path(path).expanduser()
        if not config_path.is_file():
            raise FileNotFoundError(f"Project configuration does not exist: {config_path}")
        with config_path.open("rb") as stream:
            values = tomllib.load(stream)

        section = values.get("project", values)
        if not isinstance(section, Mapping):
            raise ValueError("Project configuration must be a table")

        known = {item.name for item in fields(cls)}
        unknown = sorted(set(section) - known)
        if unknown:
            raise ValueError(f"Unknown project configuration fields: {unknown}")
        if "data_root" not in section:
            raise ValueError("Project configuration requires 'data_root'")

        root = config_path.parent
        kwargs = dict(section)
        for name in ("data_root", "subjects_dir"):
            if name in kwargs and kwargs[name] is not None:
                resolved = Path(str(kwargs[name])).expanduser()
                kwargs[name] = resolved if resolved.is_absolute() else root / resolved
        return cls(**kwargs)
