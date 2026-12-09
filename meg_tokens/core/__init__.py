"""Stable project models and constants shared by domain, workflow, and CLI layers."""

from .config import ProjectConfig
from .constants import (
    BAND_NAMES,
    BANDS,
    BASELINE_LOCK,
    CONDITION_GROUP_QUERIES,
    ELIGIBLE_QUERY,
    EMPTYROOM_SUBJECT,
    EPOCH_LOCKS,
    ERROR_CHOSEN_SIDE_QUERIES,
    ERROR_EVIDENCE_SIDE_QUERIES,
    GEOMETRY_PAIR_SPECS,
    PARCELLATION,
    PCA_N_COMPONENTS,
    PROJECT_LOCKS,
    SINGLE_TRIAL_COMPONENTS,
    STREAMS,
    TASK_CONDITIONS,
    TWELVE_CONDITION_QUERIES,
    URGENCY_MODEL,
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
    "CONDITION_GROUP_QUERIES",
    "ELIGIBLE_QUERY",
    "EMPTYROOM_SUBJECT",
    "EPOCH_LOCKS",
    "ERROR_CHOSEN_SIDE_QUERIES",
    "ERROR_EVIDENCE_SIDE_QUERIES",
    "EpochingConfig",
    "GEOMETRY_PAIR_SPECS",
    "PARCELLATION",
    "PCA_N_COMPONENTS",
    "PROJECT_LOCKS",
    "ProjectConfig",
    "RunSpec",
    "SINGLE_TRIAL_COMPONENTS",
    "STREAMS",
    "StateSpaceConfig",
    "TASK_CONDITIONS",
    "TWELVE_CONDITION_QUERIES",
    "URGENCY_MODEL",
    "WINDOWS",
    "WorkflowResult",
    "normalize_subject_id",
    "parse_run_label",
]
