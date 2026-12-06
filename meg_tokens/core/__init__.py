"""Stable project models shared by domain, workflow, and CLI layers."""

from .config import ProjectConfig
from .entities import RunSpec, normalize_subject_id, parse_run_label
from .results import WorkflowResult
from .settings import (
    EPOCH_LOCKS,
    STREAMS,
    BandChoiceConfig,
    CoregistrationConfig,
    EpochingConfig,
    PreprocessingConfig,
    RawStagingConfig,
    SpectralConfig,
    StateSpaceConfig,
)

__all__ = [
    "BandChoiceConfig",
    "CoregistrationConfig",
    "EPOCH_LOCKS",
    "EpochingConfig",
    "PreprocessingConfig",
    "ProjectConfig",
    "RawStagingConfig",
    "RunSpec",
    "STREAMS",
    "SpectralConfig",
    "StateSpaceConfig",
    "WorkflowResult",
    "normalize_subject_id",
    "parse_run_label",
]
