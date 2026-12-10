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
STREAM_CHANGE_BANDS: Final[tuple[tuple[str, tuple[float, float]], ...]] = (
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
WINDOW_TOL_S: Final[float] = 1e-9

# Baseline windows (s) and streaming block sizes
DB_RUN_BASELINE_S: Final[tuple[float, float]] = (-0.5, -0.2)
GO_BASELINE_WINDOW_S: Final[tuple[float, float]] = (-0.2, 0.0)
RUN_BASELINE_MIN_TRIALS: Final[int] = 10
POWER_MEANS_TRIAL_BLOCK: Final[int] = 32
STATE_SPACE_TRIAL_BLOCK: Final[int] = 16
FSAVERAGE_PART_BLOCK: Final[int] = 8

# Conditions, trial classes, chosen sides, and MNE/pandas selection queries
FAST_CONDITION: Final[str] = "Fast"
SLOW_CONDITION: Final[str] = "Slow"
RT_CONDITION: Final[str] = "RT"
TASK_CONDITIONS: Final[tuple[str, ...]] = (FAST_CONDITION, SLOW_CONDITION)
ALL_CONDITIONS: Final[tuple[str, ...]] = (*TASK_CONDITIONS, RT_CONDITION)
CONDITION_KEYS: Final[dict[str, str]] = {
    FAST_CONDITION: "fast",
    SLOW_CONDITION: "slow",
    RT_CONDITION: "rt",
}
CONDITION_BY_KEY: Final[dict[str, str]] = {key: label for label, key in CONDITION_KEYS.items()}
TASK_CONDITION_KEYS: Final[tuple[str, ...]] = tuple(
    CONDITION_KEYS[cond] for cond in TASK_CONDITIONS
)
BEHAVIOR_ANALYSIS_CONDITIONS: Final[tuple[str, ...]] = ("all", *TASK_CONDITION_KEYS)

CLASS_NAMES: Final[dict[int, str]] = {1: "easy", 2: "ambiguous", 3: "misleading"}
TRIAL_CLASSES: Final[tuple[str, ...]] = tuple(CLASS_NAMES.values())

SIDE_NAMES: Final[dict[int, str]] = {1: "right", 2: "left"}
SIDE_LABELS: Final[tuple[str, ...]] = tuple(SIDE_NAMES.values())
SIDE_CODE_BY_LABEL: Final[dict[str, int]] = {label: code for code, label in SIDE_NAMES.items()}

ELIGIBLE_QUERY: Final[str] = "primary_analysis_eligible == True"

TWELVE_CONDITIONS: Final[tuple[str, ...]] = tuple(
    f"{CONDITION_KEYS[speed]}-{trial_class}-{side}"
    for speed in TASK_CONDITIONS
    for trial_class in TRIAL_CLASSES
    for side in SIDE_LABELS
)

TWELVE_CONDITION_QUERIES: Final[dict[str, str]] = {
    f"{CONDITION_KEYS[sp]}-{cls}-{sd}": (
        f"{ELIGIBLE_QUERY} and condition == '{sp}' "
        f"and trial_class_name == '{cls}' and choice_side == {SIDE_CODE_BY_LABEL[sd]}"
    )
    for sp in TASK_CONDITIONS
    for cls in TRIAL_CLASSES
    for sd in SIDE_LABELS
}

FIT_GROUP_QUERIES: Final[dict[str, str]] = {
    f"{CONDITION_KEYS[sp]}-{sd}": (
        f"{ELIGIBLE_QUERY} and condition == '{sp}' and choice_side == {SIDE_CODE_BY_LABEL[sd]}"
    )
    for sp in TASK_CONDITIONS
    for sd in SIDE_LABELS
}

ERROR_EVIDENCE_SIDE_QUERIES: Final[dict[str, str]] = {
    f"{CONDITION_KEYS[sp]}-err-ev_{sd}": (
        f"{ELIGIBLE_QUERY} and condition == '{sp}' "
        f"and isCorrect == False and evidence_side_at_decision == '{sd}'"
    )
    for sp in TASK_CONDITIONS
    for sd in SIDE_LABELS
}

ERROR_CHOSEN_SIDE_QUERIES: Final[dict[str, str]] = {
    f"{CONDITION_KEYS[sp]}-err-ch_{sd}": (
        f"{ELIGIBLE_QUERY} and condition == '{sp}' "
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

SMOOTH_SIGMAS_MS: Final[tuple[float, ...]] = (25.0, 10.0, 50.0)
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
GEOMETRY_PAIR_SPECS: Final[tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]] = (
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

# Robust dispersion scaling (Gaussian-consistent MAD factor)
MAD_TO_SD: Final[float] = 1.4826

# Deep sources
VOLUME_LABELS: Final[tuple[str, ...]] = (
    "Left-Accumbens-area",
    "Left-Pallidum",
    "Left-Caudate",
    "Left-Putamen",
    "Left-Amygdala",
    "Left-Hippocampus",
    "Left-Thalamus-Proper",
    "Left-Cerebellum-Cortex",
    "Brain-Stem",
    "Right-Accumbens-area",
    "Right-Pallidum",
    "Right-Caudate",
    "Right-Putamen",
    "Right-Amygdala",
    "Right-Hippocampus",
    "Right-Thalamus-Proper",
    "Right-Cerebellum-Cortex",
)
CEREBELLUM_STRUCTURES: Final[tuple[str, ...]] = (
    "Right-Cerebellum-Cortex",
    "Left-Cerebellum-Cortex",
)
OMITTED_CONTROL_STRUCTURES: Final[tuple[str, ...]] = (
    "Right-VentralDC",
    "Right-Cerebellum-White-Matter",
)
NEAREST_CORTEX_TARGETS: Final[tuple[str, ...]] = ("Left-Hippocampus", "Left-Amygdala")
DEEP_CONTROL_SUBJECTS: Final[tuple[str, ...]] = ("H01", "H04", "H13", "H26")

DEEP_STRUCTURE_GROUPS: Final[dict[str, tuple[str, ...]]] = {
    "Cerebellum": CEREBELLUM_STRUCTURES,
    "Thalamus and basal ganglia": (
        "Left-Thalamus-Proper",
        "Right-Thalamus-Proper",
        "Left-Putamen",
        "Right-Putamen",
        "Left-Caudate",
        "Right-Caudate",
        "Left-Pallidum",
        "Right-Pallidum",
        "Left-Accumbens-area",
        "Right-Accumbens-area",
    ),
    "Medial temporal and brain stem": (
        "Left-Hippocampus",
        "Right-Hippocampus",
        "Left-Amygdala",
        "Right-Amygdala",
        "Brain-Stem",
    ),
}
DEEP_TARGET_STRUCTURES: Final[tuple[str, ...]] = tuple(
    name for names in DEEP_STRUCTURE_GROUPS.values() for name in names
)

MERGED_DEEP_UNITS: Final[dict[str, tuple[str, ...]]] = {
    "Left-Striatum-Pallidum": ("Left-Pallidum", "Left-Caudate", "Left-Putamen"),
    "Right-Striatum-Pallidum": ("Right-Pallidum", "Right-Caudate", "Right-Putamen"),
}
DEEP_UNITS: Final[tuple[str, ...]] = VOLUME_LABELS + tuple(MERGED_DEEP_UNITS)
# Simulation test directions; real-data D6 cerebellar gamma stays two-sided.
DEEP_UNIT_ALTERNATIVE: Final[dict[str, str]] = {
    "Left-Cerebellum-Cortex": "greater",
    "Right-Cerebellum-Cortex": "greater",
    "Left-Striatum-Pallidum": "two-sided",
    "Right-Striatum-Pallidum": "two-sided",
    "Brain-Stem": "two-sided",
}
CLOSED_LOOP_UNITS: Final[tuple[str, ...]] = tuple(DEEP_UNIT_ALTERNATIVE)

INSULA_PARCEL_CODES: Final[tuple[str, ...]] = ("AVI", "AAIC", "MI")
OPERCULAR_LID_CODES: Final[tuple[str, ...]] = (
    "FOP4",
    "FOP5",
    "FOP2",
    "FOP3",
    "FOP1",
    "43",
    "OP4",
    "44",
    "45",
    "47l",
)
MEDIAL_ROI_CODES: Final[tuple[str, ...]] = ("8BM", "SCEF", "24dv", "p24pr")
MEDIAL_NEIGHBOUR_CODES: Final[tuple[str, ...]] = ("6ma", "24dd", "a24pr", "p32pr")

# Dipole moments (nAm), simulation geometry, seeds, and storage defaults
DEEP_SIM_MOMENTS_NAM: Final[tuple[float, ...]] = (5.0, 10.0, 20.0, 40.0)
DEEP_BENCHMARK_MOMENT_NAM: Final[float] = 20.0
CLOSED_LOOP_MOMENTS_NAM: Final[tuple[float, ...]] = (20.0, 40.0)
BURIED_CORTEX_MOMENTS_NAM: Final[tuple[float, ...]] = (10.0, 20.0, 40.0)
DEEP_BENCHMARK_DEFAULT_BANDS: Final[tuple[str, ...]] = ("beta", "alpha")
DEEP_BENCHMARK_DERIVATIVE_SUBDIR: Final[tuple[str, ...]] = (
    "derivatives",
    "deep-validation",
    "checkpoint4",
)
DEEP_VERIFIED_MARKER_GLOB: Final[str] = "VERIFIED_*"

DEEP_BENCHMARK_SEED: Final[int] = 20261206
CLOSED_LOOP_SEED: Final[int] = 20261207
DEEP_NULL_BLOCKS: Final[int] = 5
DEEP_TRIALS_PER_BLOCK: Final[int] = 50
DEEP_LEAKAGE_REALISATIONS: Final[int] = 5
DEEP_SIM_BLOCK_S: Final[float] = 64.0
DEEP_TRIAL_HALF_S: Final[float] = 0.5
DEEP_TRIAL_MARGIN_EXTRA_S: Final[float] = 0.2
CTX_TUKEY_RAMP_S: Final[float] = 0.05
BURST_TUKEY_RAMP_S: Final[float] = 0.1
NULL_POWER_QUANTILE: Final[float] = 95.0
SINGLE_WINDOW_AUC_Q25: Final[float] = 25.0
LATERAL_X_QUANTILE: Final[float] = 75.0
NAM_TO_AM: Final[float] = 1e-9
M_TO_MM: Final[float] = 1000.0
DEEP_REF_RUN: Final[str] = "1"
HDF5_COMPRESS_MIN_SIZE: Final[int] = 1024
CLOSED_LOOP_HDF5_COMPRESSION: Final[int] = 4
BURIED_CORTEX_HDF5_COMPRESSION: Final[int] = 1

# Floors, numerical tolerances, evoked/Gamma-MAP, and cortical target window
DEEP_SNR_FLOOR: Final[float] = 0.1
LEAKAGE_GAIN_FLOOR_DB: Final[float] = 0.05
DB_POWER_FLOOR: Final[float] = 1e-300
GAMMA_MAP_ENERGY_FLOOR: Final[float] = 1e-30
DEEP_THRESHOLD_ATOL: Final[float] = 1e-9
TIME_MATCH_ATOL: Final[float] = 1e-6
MOMENT_MATCH_ATOL: Final[float] = 1e-6

GAMMA_MAP_MAXIT: Final[int] = 10000
GAMMA_MAP_TOL: Final[float] = 1e-6
GAMMA_MAP_ALPHAS: Final[tuple[float, ...]] = (0.5, 1.0)
DEEP_EVOKED_WINDOW_S: Final[tuple[float, float]] = (-0.2, 0.3)
DEEP_EVOKED_FWHM_S: Final[float] = 0.050
DEEP_EVOKED_MAX_SEGMENTS: Final[int] = 100
DEEP_EVOKED_VAR_FLOOR_FRAC: Final[float] = 0.01
DEEP_CORTEX_TARGET_WINDOW_S: Final[tuple[float, float]] = (-0.5, 0.0)

# Decision rules, calibration bounds, and resampling counts
DEEP_STRICT_RULE: Final[dict[str, float | int]] = {
    "c1_cohort_auc": 0.80,
    "c1_sw_auc_med": 0.70,
    "c1_sw_auc_q25": 0.65,
    "c2_leakage_gain_med": 0.10,
    "c2_min_valid_gain": 16,
    "c3_dle_mm_med": 15.0,
    "c3_min_peak_in_target_n": 16,
    "c3_min_peak_in_target_frac": 0.50,
    "c4_max_incoming_fpr": 0.15,
}
DEEP_LENIENT_RULE: Final[dict[str, float | int]] = {
    "c1_cohort_auc": 0.70,
    "c1_sw_auc_med": 0.60,
    "c1_sw_auc_q25": 0.55,
    "c2_leakage_gain_med": 0.50,
    "c2_min_valid_gain": 16,
    "c3_dle_mm_med": 20.0,
    "c3_min_peak_in_target_n": 11,
    "c3_min_peak_in_target_frac": 11.0 / 32.0,
    "c4_max_incoming_fpr": 0.25,
}
NULL_CALIBRATION_ALPHA: Final[float] = 0.05
POSITIVE_CONTROL_HIGH_MOMENT_NAM: Final[float] = 40.0
POSITIVE_CONTROL_MIN_DET_20: Final[float] = 0.80
POSITIVE_CONTROL_MIN_DET_40: Final[float] = 0.95
SENSITIVITY_UNDERPOWERED_DET_20: Final[float] = 0.50
Q80_THRESHOLD: Final[float] = 0.80
DEEP_DETECTION_RESAMPLES: Final[int] = 500
DEEP_INTERVAL_RESAMPLES: Final[int] = 10000
DEEP_PERM_RESAMPLES: Final[int] = 10000
DEEP_BONFERRONI_TESTS: Final[int] = 26
DEEP_BONFERRONI_ALPHA: Final[float] = NULL_CALIBRATION_ALPHA / DEEP_BONFERRONI_TESTS
DEEP_CI_LEVEL: Final[float] = 0.95
