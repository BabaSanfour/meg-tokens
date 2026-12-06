"""Stable project models shared by domain, workflow, and CLI layers."""

from .config import ProjectConfig
from .entities import RunSpec, normalize_subject_id, parse_run_label
from .results import WorkflowResult
from .settings import (
    EPOCH_LOCKS,
    STREAMS,
    WINDOWS,
    BandChoiceConfig,
    EpochingConfig,
    StateSpaceConfig,
)

__all__ = [
    "BandChoiceConfig",
    "EPOCH_LOCKS",
    "EpochingConfig",
    "ProjectConfig",
    "RunSpec",
    "STREAMS",
    "StateSpaceConfig",
    "WINDOWS",
    "WorkflowResult",
    "normalize_subject_id",
    "parse_run_label",
]
