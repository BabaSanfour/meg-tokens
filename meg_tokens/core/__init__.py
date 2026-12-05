"""Stable project models shared by domain, workflow, and CLI layers."""

from .config import ProjectConfig
from .entities import RunSpec, normalize_subject_id, parse_run_label
from .results import WorkflowResult
from .settings import (
    BAND_NAMES,
    CONDITION_SETS,
    EPOCH_LOCKS,
    FIT_MATRICES,
    PCA_MEASURES,
    SOURCE_METHODS,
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
    "BAND_NAMES",
    "BandChoiceConfig",
    "CONDITION_SETS",
    "CoregistrationConfig",
    "EPOCH_LOCKS",
    "EpochingConfig",
    "FIT_MATRICES",
    "PCA_MEASURES",
    "PreprocessingConfig",
    "ProjectConfig",
    "RawStagingConfig",
    "RunSpec",
    "SOURCE_METHODS",
    "STREAMS",
    "SpectralConfig",
    "StateSpaceConfig",
    "WorkflowResult",
    "normalize_subject_id",
    "parse_run_label",
]
