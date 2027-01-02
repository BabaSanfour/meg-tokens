"""Shared package-wide constants for MEG, behaviour, and state-space analyses."""

from __future__ import annotations

import math
import sys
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
# High-frequency band of muscle activity, above the 60 Hz line and its first artefacts.
MUSCLE_BAND_HZ: Final[tuple[float, float]] = (110.0, 140.0)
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
CORRECT_QUERY: Final[str] = f"{ELIGIBLE_QUERY} and isCorrect == True"
# Trials of the decision-time slopes: eligible, with a decision time, speed, class and side.
SLOPE_TRIAL_QUERY: Final[str] = (
    f"{ELIGIBLE_QUERY} and 0 < dt_ms <= {sys.float_info.max} "
    f"and condition in {list(TASK_CONDITIONS)} and trial_class_name in {list(TRIAL_CLASSES)} "
    f"and choice_side in {list(SIDE_NAMES)}"
)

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
# Contrasts of the four fit groups: the mean of two groups minus the mean of the other two.
FIT_CONTRAST_GROUPS: Final[dict[str, tuple[tuple[str, str], tuple[str, str]]]] = {
    "fast_minus_slow": (("fast-right", "fast-left"), ("slow-right", "slow-left")),
    "right_minus_left": (("fast-right", "slow-right"), ("fast-left", "slow-left")),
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

POWER_VARIANT_INDUCED: Final[str] = "induced"
POWER_VARIANT_LCMV: Final[str] = "lcmv"
STATE_SPACE_SOURCE_SPECS: Final[tuple[str, ...]] = ("sloreta", "induced", "lcmv")
DEFAULT_SOURCE_SPEC: Final[str] = "sloreta"

POWER_MEANS_MEASURES: Final[tuple[str, ...]] = ("power", "log10", "db")
STATE_SPACE_MEASURES: Final[tuple[str, ...]] = ("db_run", "log10")
DEFAULT_STATE_SPACE_MEASURE: Final[str] = "db_run"

# State-space PCA and replication defaults
PCA_METHOD: Final[str] = "PCA"
PCA_PARAMS: Final[dict[str, object]] = {"svd_solver": "covariance_eigh"}
FIT_WINDOW_S: Final[tuple[float, float]] = (-1.25, 1.2)
PCA_N_COMPONENTS: Final[int] = 20
SINGLE_TRIAL_COMPONENTS: Final[int] = 20
TOP_K_COMPONENTS: Final[int] = 4

SPLIT_HALF_N: Final[int] = 200
SPLIT_HALF_SEED: Final[int] = 0
SPLIT_HALF_MEDIAN_MIN: Final[float] = 0.80
SPLIT_HALF_Q05_MIN: Final[float] = 0.60

SCORE_SMOOTH_S: Final[float] = 0.025
# Seconds from the press; tokens move at different speeds in Fast and Slow after it.
SEPARATION_WINDOW_S: Final[tuple[float, float]] = (FIT_WINDOW_S[0], 0.0)
SEPARATION_PAIR_SPECS: Final[tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]] = (
    ("fast_vs_slow", ("fast-right", "fast-left"), ("slow-right", "slow-left")),
    ("right_vs_left", ("fast-right", "slow-right"), ("fast-left", "slow-left")),
)

# Sequential-sampling latent models and figure export formats
LATENT_MODELS: Final[tuple[str, ...]] = ("urgency", "urgency_logodds")
URGENCY_MODEL: Final[str] = "urgency"
# Columns of the model predictions per trial and their names in the joined trial table.
SSM_PREDICTION_COLUMNS: Final[dict[str, str]] = {
    "criterion_at_decision": "criterion_at_decision",
    "decision_variable_at_decision": "filtered_evidence_at_decision",
    "predicted_accuracy": "predicted_accuracy",
}
FIGURE_FORMATS: Final[tuple[str, ...]] = (".pdf", ".png")

# Robust dispersion scaling (Gaussian-consistent MAD factor)
MAD_TO_SD: Final[float] = 1.4826

# State-space analysis cells and Glasser (2016) 22-section cortical partition
DEFAULT_STATE_SPACE_CELL: Final[str] = "dss_sloreta"
FULL_STATE_SPACE_CELLS: Final[tuple[str, ...]] = (
    DEFAULT_STATE_SPACE_CELL,
    "ica_sloreta",
    "dss_lcmv",
    "ica_lcmv",
)
GROUP_STATE_SPACE_CELLS: Final[tuple[str, ...]] = ("dss_induced", "dss_sloreta_log10")
ROBUSTNESS_CELLS: Final[tuple[str, ...]] = (
    "ica_sloreta",
    "dss_lcmv",
    "ica_lcmv",
    *GROUP_STATE_SPACE_CELLS,
)
STATE_SPACE_CELLS: Final[tuple[str, ...]] = (DEFAULT_STATE_SPACE_CELL, *ROBUSTNESS_CELLS)
# Cells with Fast - Slow at matched decision time, its checks, its per-bin table, the slopes on
# log decision time before estimated commitment and before the press. They use the component named
# "urgency" in the main analysis and, in the other cells, the component that matches its loadings.
FAST_SLOW_CELLS: Final[tuple[str, ...]] = (*FULL_STATE_SPACE_CELLS, "dss_induced")

GLASSER_SECTIONS: Final[dict[str, tuple[str, ...]]] = {
    "Primary Visual Cortex (V1)": ("V1",),
    "Early Visual Cortex": ("V2", "V3", "V4"),
    "Dorsal Stream Visual Cortex": ("V3A", "V3B", "V6", "V6A", "V7", "IPS1"),
    "Ventral Stream Visual Cortex": ("V8", "VVC", "PIT", "FFC", "VMV1", "VMV2", "VMV3"),
    "MT+ Complex and Neighboring Visual Areas": (
        "V3CD", "LO1", "LO2", "LO3", "V4t", "FST", "MT", "MST", "PH",
    ),
    "Somatosensory and Motor Cortex": ("4", "3a", "3b", "1", "2"),
    "Paracentral Lobular and Mid Cingulate Cortex": (
        "24dd", "24dv", "6mp", "6ma", "SCEF", "5m", "5L", "5mv",
    ),
    "Premotor Cortex": ("55b", "6d", "6a", "FEF", "6v", "6r", "PEF"),
    "Posterior Opercular Cortex": ("43", "FOP1", "OP4", "OP1", "OP2-3", "PFcm"),
    "Early Auditory Cortex": ("A1", "LBelt", "MBelt", "PBelt", "RI"),
    "Auditory Association Cortex": ("A4", "A5", "STSdp", "STSda", "STSvp", "STSva", "STGa", "TA2"),
    "Insular and Frontal Opercular Cortex": (
        "52", "PI", "Ig", "PoI1", "PoI2", "FOP2", "FOP3", "MI", "AVI", "AAIC", "Pir",
        "FOP4", "FOP5",
    ),
    "Medial Temporal Cortex": ("H", "PreS", "EC", "PeEc", "PHA1", "PHA2", "PHA3"),
    "Lateral Temporal Cortex": ("PHT", "TE1p", "TE1m", "TE1a", "TE2p", "TE2a", "TGv", "TGd", "TF"),
    "Temporo-Parieto-Occipital Junction": ("TPOJ1", "TPOJ2", "TPOJ3", "STV", "PSL"),
    "Superior Parietal Cortex": (
        "LIPv", "LIPd", "VIP", "AIP", "MIP", "7PC", "7AL", "7Am", "7PL", "7Pm",
    ),
    "Inferior Parietal Cortex": (
        "PGp", "PGs", "PGi", "PFm", "PF", "PFt", "PFop", "IP0", "IP1", "IP2",
    ),
    "Posterior Cingulate Cortex": (
        "DVT", "ProS", "POS1", "POS2", "RSC", "v23ab", "d23ab", "31pv", "31pd", "31a",
        "23d", "23c", "PCV", "7m",
    ),
    "Anterior Cingulate and Medial Prefrontal Cortex": (
        "33pr", "p24pr", "a24pr", "p24", "a24", "p32pr", "a32pr", "d32", "p32", "s32",
        "8BM", "9m", "10v", "10r", "25",
    ),
    "Orbital and Polar Frontal Cortex": (
        "47s", "47m", "a47r", "11l", "13l", "a10p", "p10p", "10pp", "10d", "OFC", "pOFC",
    ),
    "Inferior Frontal Cortex": ("44", "45", "IFJp", "IFJa", "IFSp", "IFSa", "47l", "p47r"),
    "DorsoLateral Prefrontal Cortex": (
        "8C", "8Av", "i6-8", "s6-8", "SFL", "8BL", "9p", "9a", "8Ad", "p9-46v", "a9-46v",
        "46", "9-46d",
    ),
}
GLASSER_SECTION_BY_STEM: Final[dict[str, str]] = {
    stem: section for section, stems in GLASSER_SECTIONS.items() for stem in stems
}
GLASSER_VISUAL_SECTIONS: Final[tuple[str, ...]] = (
    "Primary Visual Cortex (V1)",
    "Early Visual Cortex",
    "Dorsal Stream Visual Cortex",
    "Ventral Stream Visual Cortex",
    "MT+ Complex and Neighboring Visual Areas",
)
URGENCY_GATE_SECTIONS: Final[tuple[str, ...]] = (
    "Somatosensory and Motor Cortex",
    "Paracentral Lobular and Mid Cingulate Cortex",
    "Premotor Cortex",
    "Insular and Frontal Opercular Cortex",
    "Anterior Cingulate and Medial Prefrontal Cortex",
)
ANTERIOR_INSULA_STEMS: Final[tuple[str, ...]] = ("AVI", "AAIC", "MI")
CHOICE_GATE_SECTIONS: Final[tuple[str, ...]] = (
    "Somatosensory and Motor Cortex",
    "Paracentral Lobular and Mid Cingulate Cortex",
    "Premotor Cortex",
    "Superior Parietal Cortex",
)
MIN_ERROR_TRIALS_PER_SIDE: Final[int] = 5

# State-space statistical inference, naming gate, and evaluation windows
CLUSTER_PERMUTATION_SEED: Final[int] = 20261409
CLUSTER_N_PERMUTATIONS: Final[int] = 10_000
CLUSTER_FORMING_ALPHA: Final[float] = 0.05
FDR_ALPHA: Final[float] = 0.05

TOP_ANAT_SECTIONS_K: Final[int] = 3
# Fractions of the largest parcel weights searched for anterior insula and visual parcels.
INSULA_TOP_FRACTION: Final[float] = 0.05
VISUAL_TOP_FRACTION: Final[float] = 0.10

URGENCY_SLOPE_WINDOW_S: Final[tuple[float, float]] = (-1.0, 0.0)
# "Same rise": decision-time-matched Right - Left and Easy - Misleading slope differences on
# correct trials; passes if the largest absolute end of the 90% interval is below half the rise.
URGENCY_MATCH_SEED: Final[int] = 20261210
URGENCY_MATCH_DRAWS: Final[int] = 100
URGENCY_MATCH_MIN_TRIALS: Final[int] = 10
URGENCY_SAME_RISE_COVERAGE: Final[float] = 0.90
URGENCY_SAME_RISE_MAX_RATIO: Final[float] = 0.5
URGENCY_SAME_RISE_CONTRASTS: Final[tuple[str, ...]] = ("right_minus_left", "easy_minus_misleading")
# Window of the level before estimated commitment and before the press, and its table label.
LEVEL_WINDOW_S: Final[tuple[float, float]] = (-0.5, 0.0)
LEVEL_LOCKS: Final[tuple[str, ...]] = ("decision", "enter")
PRE_MOVEMENT_WINDOW_S: Final[tuple[float, float]] = (-0.5, -0.15)
LEVEL_WINDOW: Final[str] = "pre_500ms"
COMMITMENT_SHIFT_S: Final[float] = 0.1
COMMITMENT_SHIFT_WINDOW_S: Final[tuple[float, float]] = (-1.4, 1.9)
FIRST_TOKEN_S: Final[float] = 0.214
# Single trials followed from the first token to estimated commitment and the press: time of the
# first token before estimated commitment (s), path samples, and Gaussian smoothing of the scores.
PATH_FIRST_TOKEN_S: Final[tuple[float, float]] = (0.3, 1.4)
PATH_SAMPLES_TO_COMMITMENT: Final[int] = 61
PATH_SAMPLES_TO_PRESS: Final[int] = 44
PATH_SMOOTH_S: Final[float] = 0.075
# Slow trials are followed on after the press (s from the press), up to the end of the epoch of the
# participant with the longest motor baseline. Tokens then move every 170 ms in Slow and every
# 20 ms in Fast, so the blocks are neither compared nor averaged after the press.
PATH_AFTER_PRESS_S: Final[float] = 1.4
PATH_SAMPLES_AFTER_PRESS: Final[int] = 140
PATH_SEED: Final[int] = 20262029
# Trial-table column and levels of each grouping of the paths.
PATH_GROUPINGS: Final[dict[str, tuple[str, tuple[str, ...]]]] = {
    "trial_type": ("trial_class_name", TRIAL_CLASSES),
    "speed_block": ("condition", TASK_CONDITIONS),
}
# Time courses around commitment are shown up to this time after the mean press, tested up to it.
TIMECOURSE_AFTER_PRESS_S: Final[float] = 0.4

# Lateralization: cortical regions (HCP-MMP1 stems) reported inside the parcel maps.
LATERALIZATION_SEED: Final[int] = 20261909
LATERALIZATION_DECIMATE_FACTOR: Final[int] = 6
# Seed of the slopes of power at commitment on log decision time.
LATERALIZATION_DT_SEED: Final[int] = 20261959
PLANNED_ROI_STEMS: Final[dict[str, tuple[str, ...]]] = {
    "M1_S1": GLASSER_SECTIONS["Somatosensory and Motor Cortex"],
    "PMd": ("6d", "6a", "6mp", "6ma", "6v", "6r"),
    "superior_parietal": GLASSER_SECTIONS["Superior Parietal Cortex"],
    "inferior_parietal": GLASSER_SECTIONS["Inferior Parietal Cortex"],
    "visual": (
        "V1", "V2", "V3", "V4", "V3A", "V3B", "V3CD", "V4t", "MT", "MST", "LO1", "LO2", "LO3",
    ),
    "dlPFC": GLASSER_SECTIONS["DorsoLateral Prefrontal Cortex"],
    "pre_SMA": ("SCEF", "8BM"),
    "mid_cingulate": ("24dv", "p24pr", "a24pr"),
    "ACC": ("a24", "p32", "d32", "a32pr", "p32pr"),
    "anterior_insula": ANTERIOR_INSULA_STEMS,
}
MOTOR_BETA_ROIS: Final[tuple[str, ...]] = ("M1_S1", "PMd")
# Contrasts averaged before estimated commitment: side of the chosen hand, and side with more
# tokens at commitment.
LEVEL_FRAMES: Final[tuple[str, ...]] = ("choice", "evidence_window")
# (frame, band, cortical region) curves correlated with every replicated component; the first
# decides the lateralization term of the "choice" naming test, the others are descriptive.
ALIGNMENT_ROIS: Final[tuple[tuple[str, str, str], ...]] = (
    ("choice", "beta", "M1_S1"),
    ("choice", "beta", "PMd"),
    *(("evidence_window", "alpha", roi) for roi in PLANNED_ROI_STEMS),
    ("token_by_token", "alpha", "visual"),
)

# "Evidence" naming test (per-sample OLS slopes over time) and held-out R2 signal comparison
# over windows before estimated commitment.
EVIDENCE_SEED: Final[int] = 20261709
EVIDENCE_SLOPE_SEED: Final[int] = 20261759
EVIDENCE_SLOPE_SCOPES: Final[tuple[str, ...]] = ("all", "chosen_right", "chosen_left")
EVIDENCE_WINDOW_S: Final[tuple[float, float]] = (-0.8, 0.0)
# Table labels of the windows the evidence-signal R2 is averaged over: the planned one and 0.5 s.
EVIDENCE_MAIN_WINDOW: Final[str] = "{:+.1f},{:+.1f}".format(*EVIDENCE_WINDOW_S)
EVIDENCE_LEVEL_WINDOW: Final[str] = "{:+.1f},{:+.1f}".format(*LEVEL_WINDOW_S)
EVIDENCE_LAGS_MS: Final[tuple[int, ...]] = tuple(range(0, 501, 50))
EVIDENCE_MIN_TRIALS: Final[int] = 30
EVIDENCE_OUTER_FOLDS: Final[int] = 5
EVIDENCE_INNER_FOLDS: Final[int] = 4
EVIDENCE_MODELS: Final[dict[str, tuple[str, ...]]] = {
    "spd": ("spd",),
    "e_filt": ("e_filt",),
    "e_logodds": ("e_logodds",),
    "e_filt+u": ("e_filt", "u"),
    "e_filt+u+dv": ("e_filt", "u", "dv"),
}
EVIDENCE_GATE_MODELS: Final[tuple[str, ...]] = ("spd", "e_filt")
EVIDENCE_CONTRASTS: Final[tuple[tuple[str, str], ...]] = (
    ("e_filt", "spd"),
    ("e_filt", "e_logodds"),
    ("e_filt+u+dv", "e_filt+u"),
)
# Trial-table values at estimated commitment for the commitment-window fit.
COMMIT_SCALARS: Final[dict[str, str]] = {
    "e_filt": "urgency_filtered_evidence_at_decision",
    "e_logodds": "urgency_logodds_filtered_evidence_at_decision",
    "spd": "spd",
}
# Model time course and commitment-sample index of the same values at a shifted commitment.
COMMIT_LATENTS: Final[dict[str, tuple[str, str]]] = {
    "e_filt": ("urgency_filtered_evidence_correct", "urgency_commit_index"),
    "e_logodds": ("urgency_logodds_filtered_evidence_correct", "urgency_logodds_commit_index"),
}

# Single-trial separation, run-level tonic baselines, and feedback responses.
FAMILYWISE_AUC_SEED: Final[int] = 20261659
TONIC_SEED: Final[int] = 20261809
FEEDBACK_SEED: Final[int] = 20262009
OPERCULUM_CONTROL_STEMS: Final[tuple[str, ...]] = ("FOP4", "FOP5")
REGIONAL_ROI_STEMS: Final[dict[str, tuple[str, ...]]] = {
    **PLANNED_ROI_STEMS,
    "operculum_control": OPERCULUM_CONTROL_STEMS,
}
FRONTAL_THETA_ROI_STEMS: Final[tuple[str, ...]] = (
    *PLANNED_ROI_STEMS["pre_SMA"],
    *PLANNED_ROI_STEMS["mid_cingulate"],
    *PLANNED_ROI_STEMS["ACC"],
)
FEEDBACK_CLUSTER_WINDOW_S: Final[tuple[float, float]] = (0.0, 1.0)
FEEDBACK_SCALAR_WINDOW_S: Final[tuple[float, float]] = (0.2, 0.7)
FEEDBACK_CURVE_WINDOW_S: Final[tuple[float, float]] = (-0.5, 1.0)
# Components of the feedback figure: in theta, alpha and beta, the replicated component with the
# most consistent error - correct difference (mean / SD over participants).
FEEDBACK_COMPONENTS: Final[tuple[tuple[str, int], ...]] = (("theta", 4), ("alpha", 2), ("beta", 3))
# Eye-movement (EOG) and occipital-rim muscle signals kept next to the source power.
SENTINEL_EOG_BAND_HZ: Final[tuple[float, float]] = (1.0, 40.0)
SENTINEL_RIM_BANDS_HZ: Final[dict[str, tuple[float, float]]] = {
    "rim_65_100": CLEANING_HIGH_FREQ_BAND_HZ,
    "rim_110_140": MUSCLE_BAND_HZ,
}
SENTINEL_NAMES: Final[tuple[str, ...]] = ("veog", "heog", *SENTINEL_RIM_BANDS_HZ)

# Token-sensitivity kernels, commitment-timing lag regression, and choice-vs-evidence tests.
TOKEN_KERNEL_TRIAL_QUERY: Final[str] = (
    f"{ELIGIBLE_QUERY} and condition in {list(TASK_CONDITIONS)} "
    f"and choice_side in {list(SIDE_NAMES)} "
    f"and design_time_alignment_valid == True "
    f"and 0 <= motor_baseline_ms <= {sys.float_info.max}"
)
TOKEN_KERNEL_SEED: Final[int] = 20262309
TOKEN_KERNEL_LOCK: Final[str] = "enter"
TOKEN_KERNEL_WINDOW_S: Final[tuple[float, float]] = (-0.10, 0.60)
TOKEN_KERNEL_DROP_WINDOW_S: Final[tuple[float, float]] = (0.0, 0.50)
TOKEN_KERNEL_PREMOVE_MARGIN_S: Final[float] = 0.15
TOKEN_KERNEL_MAX_FOLLOWING_SLOTS: Final[int] = 3
TOKEN_KERNEL_PERIODS: Final[tuple[str, ...]] = (
    "pre",
    "pre_slow",
    "post_premove",
    "after_press_slow",
)
TOKEN_KERNEL_EYE_CHANNELS: Final[tuple[str, str]] = ("veog", "heog")
CHOICE_EVIDENCE_PERIODS: Final[tuple[str, ...]] = ("pre", "post_premove", "after_press_slow")
CROSSING_SEED: Final[int] = 20262509
CROSSING_LOCK: Final[str] = "decision"
CROSSING_WINDOW_S: Final[tuple[float, float]] = (-0.6, 0.3)
CROSSING_SCALAR_WINDOW_S: Final[tuple[float, float]] = (-0.4, -0.05)
CROSSING_MIN_LEAD_MARGIN_S: Final[float] = 0.3
CROSSING_MIN_TRIALS: Final[int] = 10
COMMITMENT_TIMING_LOCKS: Final[tuple[str, ...]] = ("enter", "decision")
COMMITMENT_TIMING_PRIMARY_LOCK: Final[str] = "enter"
COMMITMENT_TIMING_HANDS: Final[tuple[str, ...]] = ("right", "left")
COMMITMENT_TIMING_WINDOW_S: Final[tuple[float, float]] = (-0.80, 0.40)
COMMITMENT_TIMING_MAX_LAG_S: Final[float] = 0.25
COMMITMENT_TIMING_MIN_VALID: Final[int] = 24
COMMITMENT_TIMING_MIN_MEDIAN_R: Final[float] = 0.5
COMMITMENT_TIMING_NULL_SLOPES: Final[dict[str, tuple[float, ...]]] = {
    "enter": (0.0, -1.0),
    "decision": (0.0, 1.0),
}

# Error minus correct from the feedback to the go cue of the next trial, by lock: the samples
# kept and where the tests start, the eye-movement covariate, and the windows of parcel power.
# The two windows after the feedback are the clusters of AFTER_ERROR_COMPONENT.
AFTER_ERROR_SEED: Final[int] = 20262809
AFTER_ERROR_CURVE_WINDOWS_S: Final[dict[str, tuple[float, float]]] = {
    "feedback": (-0.5, 2.0),
    "go": (-0.5, 0.0),
}
AFTER_ERROR_TEST_START_S: Final[dict[str, float]] = {"feedback": 0.0, "go": -0.5}
AFTER_ERROR_EYE_WINDOWS_S: Final[dict[str, tuple[float, float]]] = {
    "feedback": (0.0, 1.0),
    "go": (-0.5, 0.0),
}
AFTER_ERROR_WINDOWS_S: Final[dict[str, tuple[tuple[float, float], ...]]] = {
    "feedback": ((0.16, 0.61), (0.76, 2.0)),
    "go": ((-0.5, -0.2),),
}
# Component of the figure: its error - correct difference lasts longest after the feedback. The
# supplement shows every replicated component.
AFTER_ERROR_COMPONENT: Final[tuple[str, int]] = ("theta", 1)
BOTH_BLOCKS: Final[str] = "both"

# Previous-hand carryover, choice model, and individual differences.
PRETRIAL_HISTORY_SEED: Final[int] = 20262609
PRETRIAL_PRIMARY_WINDOW_S: Final[tuple[float, float]] = (-0.5, -0.2)
PRETRIAL_SUPP_WINDOW_S: Final[tuple[float, float]] = (-0.5, 0.0)
PRETRIAL_CELLS: Final[tuple[str, ...]] = FAST_SLOW_CELLS
PRETRIAL_CHOICE_SUBSETS: Final[tuple[str, ...]] = ("all", "ambiguous")
PRETRIAL_TRIAL_CLASSES: Final[tuple[int, ...]] = (1, 2, 3)
PRETRIAL_SENTINEL_NAMES: Final[tuple[str, ...]] = (*SENTINEL_NAMES, "heog_signed")

INDIVIDUAL_DIFFS_SEED: Final[int] = 20262709
INDIVIDUAL_DIFFS_PREDICTORS: Final[tuple[str, ...]] = (
    "mean_dt_ms",
    "sat_adjustment_ms",
    "urgency_rate",
)
INDIVIDUAL_DIFFS_TARGETS: Final[tuple[str, ...]] = ("U", "T", "K", "S")
INDIVIDUAL_DIFFS_EXPANDED_CONFIG: Final[str] = "expanded_bounds"
INDIVIDUAL_DIFFS_U_BAND: Final[str] = "beta"
INDIVIDUAL_DIFFS_T_BAND: Final[str] = "beta"
INDIVIDUAL_DIFFS_T_ROI: Final[str] = "M1_S1"
INDIVIDUAL_DIFFS_K_BAND: Final[str] = "beta"
INDIVIDUAL_DIFFS_K_REP: Final[str] = "roi_pair"
INDIVIDUAL_DIFFS_K_TARGET: Final[str] = "M1_S1"
INDIVIDUAL_DIFFS_S_BAND: Final[str] = "beta"
INDIVIDUAL_DIFFS_ALPHA_BAND: Final[str] = "alpha"
INDIVIDUAL_DIFFS_ALPHA_TARGET: Final[str] = "S_alpha"
INDIVIDUAL_DIFFS_WINDOW_S: Final[tuple[float, float]] = LEVEL_WINDOW_S
