"""Stable project models and constants shared by domain, workflow, and CLI layers."""

from .config import ProjectConfig
from .constants import (
    BAND_NAMES,
    BANDS,
    EPOCH_LOCKS,
    PARCELLATION,
    PROJECT_LOCKS,
    STREAMS,
    TASK_CONDITIONS,
    WINDOWS,
)
from .entities import RunSpec, normalize_subject_id, parse_run_label
from .results import WorkflowResult
from .settings import (
    BandChoiceConfig,
    EpochingConfig,
    StateSpaceConfig,
)

__all__ = [
    "BANDS",
    "BAND_NAMES",
    "BandChoiceConfig",
    "EPOCH_LOCKS",
    "EpochingConfig",
    "PARCELLATION",
    "PROJECT_LOCKS",
    "ProjectConfig",
    "RunSpec",
    "STREAMS",
    "StateSpaceConfig",
    "TASK_CONDITIONS",
    "WINDOWS",
    "WorkflowResult",
    "normalize_subject_id",
    "parse_run_label",
]
