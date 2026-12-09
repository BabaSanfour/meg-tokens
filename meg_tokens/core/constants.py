"""Shared package-wide constants for MEG, behaviour, and state-space analyses."""

from __future__ import annotations

import math
from typing import Final

# Task, subjects, spaces, and parcellation
DEFAULT_TASK: Final[str] = "tokens"
EMPTYROOM_SUBJECT: Final[str] = "emptyroom"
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

# Cleaning high-frequency tonic-muscle band (65-100 Hz avoids 60 Hz line)
CLEANING_HIGH_FREQ_BAND_NAME: Final[str] = "65-100"
CLEANING_HIGH_FREQ_BAND_HZ: Final[tuple[float, float]] = (65.0, 100.0)
CLEANING_CHECK_BANDS: Final[tuple[tuple[str, tuple[float, float]], ...]] = (
    ("alpha", BANDS["alpha"]),
    ("beta", BANDS["beta"]),
    (CLEANING_HIGH_FREQ_BAND_NAME, CLEANING_HIGH_FREQ_BAND_HZ),
)

# Sensor spectra (Welch) and cohort band-choice (specparam) settings
SPECTRAL_FMIN_HZ: Final[float] = 1.0
SPECTRAL_FMAX_HZ: Final[float] = 90.0
SPECTRAL_N_FFT: Final[int] = 1200
SPECTRAL_N_OVERLAP: Final[int] = 600

APERIODIC_MODES: Final[tuple[str, ...]] = ("fixed", "knee")
DEFAULT_APERIODIC_MODE: Final[str] = "fixed"
BAND_CHOICE_FMIN_HZ: Final[float] = 1.0
BAND_CHOICE_FMAX_HZ: Final[float] = 35.0
BAND_CHOICE_BIN_HZ: Final[float] = 1.0
BAND_CHOICE_MIN_R2: Final[float] = 0.9
BAND_CHOICE_N_RESAMPLES: Final[int] = 2000
BAND_CHOICE_SEED: Final[int] = 0
BAND_CHOICE_CI_PERCENTILES: Final[tuple[float, float]] = (2.5, 97.5)
BAND_CHOICE_SWEEP_RANGE: Final[tuple[float, float]] = (0.5, 2.0)
BAND_CHOICE_SWEEP_STEPS: Final[int] = 61
FOOOF_SETTINGS: Final[dict[str, object]] = {
    "peak_width_limits": (0.5, 12.0),
    "max_n_peaks": math.inf,
    "min_peak_height": 0.0,
    "peak_threshold": 2.0,
}

# Per-lock epoch windows (s), lock orderings, units, and quintiles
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
QUINTILE_PREFIX: Final[str] = "q"
WINDOW_TOL_S: Final[float] = 1e-9
MS_PER_S: Final[float] = 1000.0

# Baseline windows (s) and streaming block sizes
DB_RUN_BASELINE_S: Final[tuple[float, float]] = (-0.5, -0.2)
GO_BASELINE_WINDOW_S: Final[tuple[float, float]] = (-0.2, 0.0)
RUN_BASELINE_MIN_TRIALS: Final[int] = 10
POWER_MEANS_TRIAL_BLOCK: Final[int] = 32
STATE_SPACE_TRIAL_BLOCK: Final[int] = 16
FSAVERAGE_PART_BLOCK: Final[int] = 8

# Conditions, trial classes, chosen sides, and MNE/pandas selection queries
TASK_CONDITIONS: Final[tuple[str, ...]] = ("fast", "slow")
TASK_CONDITION_LABELS: Final[tuple[str, ...]] = ("Fast", "Slow")
CONDITION_LABEL_BY_KEY: Final[dict[str, str]] = dict(
    zip(TASK_CONDITIONS, TASK_CONDITION_LABELS, strict=True)
)
BEHAVIOR_ANALYSIS_CONDITIONS: Final[tuple[str, ...]] = ("all", *TASK_CONDITIONS)

CLASS_NAMES: Final[dict[int, str]] = {1: "easy", 2: "ambiguous", 3: "misleading"}
TRIAL_CLASSES: Final[tuple[str, ...]] = tuple(CLASS_NAMES.values())

SIDE_NAMES: Final[dict[int, str]] = {1: "right", 2: "left"}
SIDE_LABELS: Final[tuple[str, ...]] = tuple(SIDE_NAMES.values())
SIDE_CODE_BY_LABEL: Final[dict[str, int]] = {
    label: code for code, label in SIDE_NAMES.items()
}

ELIGIBLE_QUERY: Final[str] = "primary_analysis_eligible == True"

TWELVE_CONDITIONS: Final[tuple[str, ...]] = tuple(
    f"{speed}-{trial_class}-{side}"
    for speed in TASK_CONDITIONS
    for trial_class in TRIAL_CLASSES
    for side in SIDE_LABELS
)

TWELVE_CONDITION_QUERIES: Final[dict[str, str]] = {
    f"{sp}-{cls}-{sd}": (
        f"{ELIGIBLE_QUERY} and condition == '{CONDITION_LABEL_BY_KEY[sp]}' "
        f"and trial_class_name == '{cls}' and choice_side == {SIDE_CODE_BY_LABEL[sd]}"
    )
    for sp in TASK_CONDITIONS
    for cls in TRIAL_CLASSES
    for sd in SIDE_LABELS
}

CONDITION_GROUP_QUERIES: Final[dict[str, dict[str, str]]] = {
    "4groups": {
        f"{sp}-{sd}": (
            f"{ELIGIBLE_QUERY} and condition == '{CONDITION_LABEL_BY_KEY[sp]}' "
            f"and choice_side == {SIDE_CODE_BY_LABEL[sd]}"
        )
        for sp in TASK_CONDITIONS
        for sd in SIDE_LABELS
    },
    "12classes": TWELVE_CONDITION_QUERIES,
    "fast_only": {
        f"fast-{sd}": (
            f"{ELIGIBLE_QUERY} and condition == '{CONDITION_LABEL_BY_KEY['fast']}' "
            f"and choice_side == {SIDE_CODE_BY_LABEL[sd]}"
        )
        for sd in SIDE_LABELS
    },
    "slow_only": {
        f"slow-{sd}": (
            f"{ELIGIBLE_QUERY} and condition == '{CONDITION_LABEL_BY_KEY['slow']}' "
            f"and choice_side == {SIDE_CODE_BY_LABEL[sd]}"
        )
        for sd in SIDE_LABELS
    },
    "8groups": {
        f"{sp}-{sd}-{outcome}": (
            f"{ELIGIBLE_QUERY} and condition == '{CONDITION_LABEL_BY_KEY[sp]}' "
            f"and choice_side == {SIDE_CODE_BY_LABEL[sd]} and isCorrect == {is_correct}"
        )
        for sp in TASK_CONDITIONS
        for sd in SIDE_LABELS
        for outcome, is_correct in (("correct", True), ("error", False))
    },
}
CONDITION_SETS: Final[tuple[str, ...]] = tuple(CONDITION_GROUP_QUERIES)
DEFAULT_CONDITION_SET: Final[str] = "4groups"

ERROR_EVIDENCE_SIDE_QUERIES: Final[dict[str, str]] = {
    f"{sp}-err-ev_{sd}": (
        f"{ELIGIBLE_QUERY} and condition == '{CONDITION_LABEL_BY_KEY[sp]}' "
        f"and isCorrect == False and evidence_side_at_decision == '{sd}'"
    )
    for sp in TASK_CONDITIONS
    for sd in SIDE_LABELS
}

ERROR_CHOSEN_SIDE_QUERIES: Final[dict[str, str]] = {
    f"{sp}-err-ch_{sd}": (
        f"{ELIGIBLE_QUERY} and condition == '{CONDITION_LABEL_BY_KEY[sp]}' "
        f"and isCorrect == False and choice_side == {SIDE_CODE_BY_LABEL[sd]}"
    )
    for sp in TASK_CONDITIONS
    for sd in SIDE_LABELS
}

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
SIGMA_TAG_FMT: Final[str] = "sigma{ms}ms"
EQUALIZE_DRAWS: Final[int] = 50
EQUALIZE_SEED: Final[int] = 0
TURN_WINDOW_S: Final[tuple[float, float]] = (-1.0, 0.13)
TURN_MARGIN_S: Final[float] = 0.10
TURN_STEP_MS: Final[float] = 10.0
TURN_WIDE_WINDOW_S: Final[tuple[float, float]] = (-1.0, 0.30)
CURVATURE_METHOD: Final[str] = "cosine"
GEOMETRY_CV_SPLIT_HALVES: Final[int] = 20
GEOMETRY_PAIR_SEED_STRIDE: Final[int] = 1009
GEOMETRY_SUBJECT_SEED_STRIDE: Final[int] = 37
GEOMETRY_CV_SEED_OFFSET: Final[int] = 10_000_000
GEOMETRY_PAIR_SPECS: Final[
    tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]
] = (
    ("fast-right_vs_slow-right", ("fast-right",), ("slow-right",)),
    ("fast-left_vs_slow-left", ("fast-left",), ("slow-left",)),
    ("fast-right_vs_fast-left", ("fast-right",), ("fast-left",)),
    ("slow-right_vs_slow-left", ("slow-right",), ("slow-left",)),
    ("fast_vs_slow", ("fast-right", "fast-left"), ("slow-right", "slow-left")),
    ("right_vs_left", ("fast-right", "slow-right"), ("fast-left", "slow-left")),
)

# Sequential-sampling latent models and figure export formats
LATENT_MODELS: Final[tuple[str, ...]] = ("urgency", "urgency_logodds")
URGENCY_MODEL: Final[str] = "urgency"
FIGURE_FORMATS: Final[tuple[str, ...]] = (".pdf", ".png")
