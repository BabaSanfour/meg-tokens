"""Shared package-wide constants for MEG, behaviour, and state-space analyses."""

from __future__ import annotations

from typing import Final

# Task, spaces, and parcellation
DEFAULT_TASK: Final[str] = "tokens"
PARCELLATION: Final[str] = "HCPMMP1"
FSAVERAGE_SPACE: Final[str] = "fsaverage"

# Canonical frequency bands (Hz)
BANDS: Final[dict[str, tuple[float, float]]] = {
    "theta": (5.0, 8.0),
    "alpha": (9.0, 13.0),
    "beta": (16.0, 24.0),
    "gamma": (30.0, 60.0),
    "highgamma": (60.0, 90.0),
}
BAND_NAMES: Final[tuple[str, ...]] = tuple(BANDS)

# Cleaning-check high-frequency tonic-muscle band (65-100 Hz avoids 60 Hz line)
CLEANING_HIGH_FREQ_BAND_NAME: Final[str] = "65-100"
CLEANING_HIGH_FREQ_BAND_HZ: Final[tuple[float, float]] = (65.0, 100.0)
CLEANING_CHECK_BANDS: Final[tuple[tuple[str, tuple[float, float]], ...]] = (
    ("alpha", BANDS["alpha"]),
    ("beta", BANDS["beta"]),
    (CLEANING_HIGH_FREQ_BAND_NAME, CLEANING_HIGH_FREQ_BAND_HZ),
)

APERIODIC_MODES: Final[tuple[str, ...]] = ("fixed", "knee")
DEFAULT_APERIODIC_MODE: Final[str] = "fixed"
BAND_CHOICE_MIN_R2: Final[float] = 0.9

# Per-lock epoch windows (s), lock orderings, and quintiles
WINDOWS: Final[dict[str, tuple[float, float]]] = {
    "go": (-0.5, 1.0),
    "enter": (-1.5, 2.0),
    "feedback": (-1.5, 2.0),
    "decision": (-1.5, 2.0),
}
EPOCH_LOCKS: Final[tuple[str, ...]] = tuple(WINDOWS)
PROJECT_LOCKS: Final[tuple[str, ...]] = ("go", "decision", "enter", "feedback")
DEFAULT_FIT_LOCK: Final[str] = "enter"
BASELINE_LOCK: Final[str] = "go"
QUINTILE_LOCKS: Final[tuple[str, ...]] = ("go", "enter")
QUINTILE_COUNT: Final[int] = 5

# Baseline windows (s) and streaming block sizes
DB_RUN_BASELINE_S: Final[tuple[float, float]] = (-0.5, -0.2)
GO_BASELINE_WINDOW_S: Final[tuple[float, float]] = (-0.2, 0.0)
RUN_BASELINE_MIN_TRIALS: Final[int] = 10
POWER_MEANS_TRIAL_BLOCK: Final[int] = 32
STATE_SPACE_TRIAL_BLOCK: Final[int] = 16
FSAVERAGE_PART_BLOCK: Final[int] = 8

# Conditions, trial classes, and chosen sides
TASK_CONDITIONS: Final[tuple[str, ...]] = ("fast", "slow")
TASK_CONDITION_LABELS: Final[tuple[str, ...]] = ("Fast", "Slow")
BEHAVIOR_ANALYSIS_CONDITIONS: Final[tuple[str, ...]] = ("all", *TASK_CONDITIONS)

CLASS_NAMES: Final[dict[int, str]] = {1: "easy", 2: "ambiguous", 3: "misleading"}
TRIAL_CLASSES: Final[tuple[str, ...]] = tuple(CLASS_NAMES.values())

SIDE_NAMES: Final[dict[int, str]] = {1: "right", 2: "left"}
SIDE_LABELS: Final[tuple[str, ...]] = tuple(SIDE_NAMES.values())

TWELVE_CONDITIONS: Final[tuple[str, ...]] = tuple(
    f"{speed}-{trial_class}-{side}"
    for speed in TASK_CONDITIONS
    for trial_class in TRIAL_CLASSES
    for side in SIDE_LABELS
)

CONDITION_SETS: Final[tuple[str, ...]] = (
    "4groups",
    "12classes",
    "fast_only",
    "slow_only",
    "8groups",
)
DEFAULT_CONDITION_SET: Final[str] = "4groups"

# Streams, source methods / power variants, and measures
STREAMS: Final[tuple[str, ...]] = ("dss", "ica")
DEFAULT_STREAM: Final[str] = "dss"

SOURCE_METHODS: Final[tuple[str, ...]] = ("sloreta", "lcmv")
POWER_VARIANT_INDUCED: Final[str] = "induced"
POWER_VARIANT_LCMV: Final[str] = "lcmv"
STATE_SPACE_SOURCE_SPECS: Final[tuple[str, ...]] = ("sloreta", "induced", "lcmv")
DEFAULT_SOURCE_SPEC: Final[str] = "sloreta"

POWER_MEANS_MEASURES: Final[tuple[str, ...]] = ("power", "log10", "db")
STATE_SPACE_MEASURES: Final[tuple[str, ...]] = ("db_run", "log10")
DEFAULT_STATE_SPACE_MEASURE: Final[str] = "db_run"

# State-space PCA, replication, and trajectory geometry defaults
PCA_METHOD: Final[str] = "PCA"
PCA_PARAMS: Final[dict[str, object]] = {"svd_solver": "covariance_eigh"}
FIT_WINDOW_S: Final[tuple[float, float]] = (-1.25, 1.2)
PCA_N_COMPONENTS: Final[int] = 20
SINGLE_TRIAL_COMPONENTS: Final[int] = 20
TOP_K_COMPONENTS: Final[int] = 4

LOO_MEDIAN_MIN: Final[float] = 0.90
LOO_MIN_MIN: Final[float] = 0.80
SPLIT_HALF_N: Final[int] = 200
SPLIT_HALF_SEED: Final[int] = 0
SPLIT_HALF_MEDIAN_MIN: Final[float] = 0.80
SPLIT_HALF_Q05_MIN: Final[float] = 0.60

SMOOTH_SIGMA_MS: Final[float] = 25.0
SMOOTH_CHECKS_MS: Final[tuple[float, ...]] = (10.0, 50.0)
EQUALIZE_TRIALS: Final[bool] = True
EQUALIZE_DRAWS: Final[int] = 50
EQUALIZE_SEED: Final[int] = 0
TURN_WINDOW_S: Final[tuple[float, float]] = (-1.0, 0.13)
TURN_MARGIN_S: Final[float] = 0.10
TURN_STEP_MS: Final[float] = 10.0
TURN_WIDE_WINDOW_S: Final[tuple[float, float]] = (-1.0, 0.30)
GEOMETRY_CV_SPLIT_HALVES: Final[int] = 20

# Sequential-sampling latent models and figure export formats
LATENT_MODELS: Final[tuple[str, ...]] = ("urgency", "urgency_logodds")
MAIN_LATENT_MODEL: Final[str] = "urgency"
FIGURE_FORMATS: Final[tuple[str, ...]] = (".pdf", ".png")
