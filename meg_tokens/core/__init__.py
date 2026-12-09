"""Stable project models and constants shared by domain, workflow, and CLI layers."""

from .config import ProjectConfig
from .constants import (
    BAND_NAMES,
    BANDS,
    BASELINE_LOCK,
    EPOCH_LOCKS,
    PARCELLATION,
    PCA_N_COMPONENTS,
    PROJECT_LOCKS,
    SINGLE_TRIAL_COMPONENTS,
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
    "BASELINE_LOCK",
    "BandChoiceConfig",
    "EPOCH_LOCKS",
    "EpochingConfig",
    "PARCELLATION",
    "PCA_N_COMPONENTS",
    "PROJECT_LOCKS",
    "ProjectConfig",
    "RunSpec",
    "SINGLE_TRIAL_COMPONENTS",
    "STREAMS",
    "StateSpaceConfig",
    "TASK_CONDITIONS",
    "WINDOWS",
    "WorkflowResult",
    "normalize_subject_id",
    "parse_run_label",
]
