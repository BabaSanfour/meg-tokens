"""Shared constants and boundary helpers for deep-source validation workflows."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import mne_bids
import numpy as np
from scipy import stats

from meg_tokens.meg.sources import VOLUME_LABELS, VOLUME_SPACING_MM

# Dipole moments (nAm).
OSC_MOMENTS_NAM: tuple[float, ...] = (5.0, 10.0, 20.0, 40.0)
BENCHMARK_MOMENT_NAM: float = 20.0
CLOSED_LOOP_MOMENTS_NAM: tuple[float, ...] = (20.0, 40.0)
POSITIVE_CONTROL_MOMENTS_NAM: tuple[float, ...] = (20.0, 40.0)
BURIED_CORTEX_MOMENTS_NAM: tuple[float, ...] = (10.0, 20.0, 40.0)

# Seeds, recording defaults, and simulation geometry.
DEFAULT_OSC_SEED: int = 20261206
DEFAULT_CLOSED_LOOP_SEED: int = 20261207
DEFAULT_BAND: str = "beta"
DEFAULT_N_NULL_BLOCKS: int = 5
DEFAULT_N_TRIALS_PER_BLOCK: int = 50
DEFAULT_R_LEAK: int = 5
SIM_BLOCK_SEC: float = 64.0
TRIAL_HALF_SEC: float = 0.5
TRIAL_MARGIN_EXTRA_SEC: float = 0.2
CTX_TUKEY_RAMP_SEC: float = 0.05
BURST_TUKEY_RAMP_SEC: float = 0.1
NULL_POWER_QUANTILE: float = 95.0
SW_AUC_Q25: float = 25.0
LATERAL_X_QUANTILE: float = 75.0
NAM_TO_AM: float = 1e-9
M_TO_MM: float = 1000.0
REF_RUN: str = "1"
REF_CONDITION: str = "Fast"
EVOKED_HANDS: tuple[str, ...] = ("right", "left")
FIG_DPI: int = 200
HDF5_COMPRESS_MIN_SIZE: int = 1024
CLOSED_LOOP_HDF5_COMPRESSION: int = 4
BURIED_CORTEX_HDF5_COMPRESSION: int = 1

# Floors and numerical tolerances.
SNR_FLOOR: float = 0.1
LEAKAGE_GAIN_FLOOR_DB: float = 0.05
DB_POWER_FLOOR: float = 1e-300
GMAP_TOTAL_ENERGY_FLOOR: float = 1e-30
THRESHOLD_ATOL: float = 1e-9
TIME_MATCH_ATOL: float = 1e-6
MOMENT_MATCH_ATOL: float = 1e-6

# Evoked, Gamma-MAP, and cortical template constants.
GAMMA_MAP_MAXIT: int = 10000
GAMMA_MAP_TOL: float = 1e-6
GAMMA_MAP_ALPHAS: tuple[float, ...] = (0.5, 1.0)
EVOKED_TMIN: float = -0.2
EVOKED_TMAX: float = 0.3
EVOKED_FWHM_SEC: float = 0.050
EVOKED_MAX_SEGMENTS: int = 100
EVOKED_VAR_FLOOR_FRAC: float = 0.01
CTX_BASE_LOCK: str = "go"
CTX_BASE_WINDOW: tuple[float, float] = (-0.2, 0.0)
CTX_TARG_LOCK: str = "enter"
CTX_TARG_WINDOW: tuple[float, float] = (-0.5, 0.0)
N_HCP_PARCELS: int = 360
ASEG_FILE: str = "aseg.mgz"

# Decision rules, calibration bounds, and resampling counts.
STRICT_RULE: dict[str, float | int] = {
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
LENIENT_RULE: dict[str, float | int] = {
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
NULL_CALIBRATION_ALPHA: float = 0.05
NULL_CALIBRATION_CI_CONF: float = 0.95
POSITIVE_CONTROL_HIGH_MOMENT_NAM: float = 40.0
POSITIVE_CONTROL_MIN_DET_20: float = 0.80
POSITIVE_CONTROL_MIN_DET_40: float = 0.95
SENSITIVITY_UNDERPOWERED_DET_20: float = 0.50
Q80_THRESHOLD: float = 0.80
DEFAULT_DETECTION_RESAMPLES: int = 500
DEFAULT_INTERVAL_RESAMPLES: int = 10000
DEFAULT_PERM_RESAMPLES: int = 10000
BH_FDR_ALPHA: float = 0.05
F_DEEP_PRIMARY_M: int = 26
CI_LEVEL: float = 0.95

# Inverse methods, anatomical groups, units, control targets, and parcel codes.
OSC_METHODS: tuple[str, ...] = ("sloreta", "lcmv")
CEREBELLUM_STRUCTURES: tuple[str, ...] = ("Right-Cerebellum-Cortex", "Left-Cerebellum-Cortex")
OMITTED_CONTROL_STRUCTURES: tuple[str, ...] = ("Right-VentralDC", "Right-Cerebellum-White-Matter")
NEAREST_CORTEX_TARGETS: tuple[str, ...] = ("Left-Hippocampus", "Left-Amygdala")
CTRL_SUBJECTS: tuple[str, ...] = ("H01", "H04", "H13", "H26")

STRUCTURE_GROUPS: dict[str, tuple[str, ...]] = {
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
TARGET_STRUCTURES: tuple[str, ...] = tuple(
    name for names in STRUCTURE_GROUPS.values() for name in names
)

MERGED_DEEP_UNITS: dict[str, tuple[str, ...]] = {
    "Left-Striatum-Pallidum": ("Left-Pallidum", "Left-Caudate", "Left-Putamen"),
    "Right-Striatum-Pallidum": ("Right-Pallidum", "Right-Caudate", "Right-Putamen"),
}
DEEP_UNITS: tuple[str, ...] = VOLUME_LABELS + tuple(MERGED_DEEP_UNITS)
CLOSED_LOOP_UNITS: tuple[str, ...] = (
    "Left-Cerebellum-Cortex",
    "Right-Cerebellum-Cortex",
    "Left-Striatum-Pallidum",
    "Right-Striatum-Pallidum",
    "Brain-Stem",
)
UNIT_PRIMARY_ALTERNATIVE: dict[str, str] = {
    "Left-Cerebellum-Cortex": "greater",
    "Right-Cerebellum-Cortex": "greater",
    "Left-Striatum-Pallidum": "two-sided",
    "Right-Striatum-Pallidum": "two-sided",
    "Brain-Stem": "two-sided",
}

INSULA_PARCEL_CODES: tuple[str, ...] = ("AVI", "AAIC", "MI")
OPERCULAR_LID_CODES: tuple[str, ...] = (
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
MEDIAL_ROI_CODES: tuple[str, ...] = ("8BM", "SCEF", "24dv", "p24pr")
MEDIAL_NEIGHBOUR_CODES: tuple[str, ...] = ("6ma", "24dd", "a24pr", "p32pr")

__all__ = [
    "ASEG_FILE",
    "BENCHMARK_MOMENT_NAM",
    "BH_FDR_ALPHA",
    "BURIED_CORTEX_HDF5_COMPRESSION",
    "BURIED_CORTEX_MOMENTS_NAM",
    "BURST_TUKEY_RAMP_SEC",
    "CEREBELLUM_STRUCTURES",
    "CI_LEVEL",
    "CLOSED_LOOP_HDF5_COMPRESSION",
    "CLOSED_LOOP_MOMENTS_NAM",
    "CLOSED_LOOP_UNITS",
    "CTRL_SUBJECTS",
    "CTX_BASE_LOCK",
    "CTX_BASE_WINDOW",
    "CTX_TARG_LOCK",
    "CTX_TARG_WINDOW",
    "CTX_TUKEY_RAMP_SEC",
    "DB_POWER_FLOOR",
    "DEEP_UNITS",
    "DEFAULT_BAND",
    "DEFAULT_CLOSED_LOOP_SEED",
    "DEFAULT_DETECTION_RESAMPLES",
    "DEFAULT_INTERVAL_RESAMPLES",
    "DEFAULT_N_NULL_BLOCKS",
    "DEFAULT_N_TRIALS_PER_BLOCK",
    "DEFAULT_OSC_SEED",
    "DEFAULT_PERM_RESAMPLES",
    "DEFAULT_R_LEAK",
    "EVOKED_FWHM_SEC",
    "EVOKED_HANDS",
    "EVOKED_MAX_SEGMENTS",
    "EVOKED_TMAX",
    "EVOKED_TMIN",
    "EVOKED_VAR_FLOOR_FRAC",
    "FIG_DPI",
    "F_DEEP_PRIMARY_M",
    "GAMMA_MAP_ALPHAS",
    "GAMMA_MAP_MAXIT",
    "GAMMA_MAP_TOL",
    "GMAP_TOTAL_ENERGY_FLOOR",
    "HDF5_COMPRESS_MIN_SIZE",
    "INSULA_PARCEL_CODES",
    "LATERAL_X_QUANTILE",
    "LEAKAGE_GAIN_FLOOR_DB",
    "LENIENT_RULE",
    "MEDIAL_NEIGHBOUR_CODES",
    "MEDIAL_ROI_CODES",
    "MERGED_DEEP_UNITS",
    "MOMENT_MATCH_ATOL",
    "M_TO_MM",
    "NAM_TO_AM",
    "NEAREST_CORTEX_TARGETS",
    "NULL_CALIBRATION_ALPHA",
    "NULL_CALIBRATION_CI_CONF",
    "NULL_POWER_QUANTILE",
    "N_HCP_PARCELS",
    "OMITTED_CONTROL_STRUCTURES",
    "OPERCULAR_LID_CODES",
    "OSC_METHODS",
    "OSC_MOMENTS_NAM",
    "POSITIVE_CONTROL_HIGH_MOMENT_NAM",
    "POSITIVE_CONTROL_MIN_DET_20",
    "POSITIVE_CONTROL_MIN_DET_40",
    "POSITIVE_CONTROL_MOMENTS_NAM",
    "Q80_THRESHOLD",
    "REF_CONDITION",
    "REF_RUN",
    "SENSITIVITY_UNDERPOWERED_DET_20",
    "SIM_BLOCK_SEC",
    "SNR_FLOOR",
    "STRICT_RULE",
    "STRUCTURE_GROUPS",
    "SW_AUC_Q25",
    "TARGET_STRUCTURES",
    "THRESHOLD_ATOL",
    "TIME_MATCH_ATOL",
    "TRIAL_HALF_SEC",
    "TRIAL_MARGIN_EXTRA_SEC",
    "UNIT_PRIMARY_ALTERNATIVE",
    "VOLUME_SPACING_MM",
    "binomial_fpr_upper_bound",
    "cohort_subjects",
    "passes_criterion2",
    "power_to_db",
    "require_complete_cohort",
]


def power_to_db(targ: np.ndarray | float, base: np.ndarray | float) -> np.ndarray | float:
    """Convert target-to-baseline power ratios to decibels using ``DB_POWER_FLOOR``."""
    num = np.maximum(targ, DB_POWER_FLOOR)
    den = np.maximum(base, DB_POWER_FLOOR)
    return 10.0 * np.log10(num / den)


def passes_criterion2(
    gain_med: float, n_valid: int, rule: Mapping[str, float | int] = STRICT_RULE
) -> bool:
    """Evaluate Criterion 2 (leakage gain and valid-subject count) under ``rule``."""
    min_valid = int(rule["c2_min_valid_gain"])
    max_gain = float(rule["c2_leakage_gain_med"])
    return bool(int(n_valid) >= min_valid and float(gain_med) <= max_gain + THRESHOLD_ATOL)


def require_complete_cohort(
    seen: Collection[tuple[str, str | None, str]],
    expected_subjects: Sequence[str],
    streams: Sequence[str],
    bands: Sequence[str | None],
    stage_label: str,
) -> None:
    """Raise ``ValueError`` if any ``(stream, band, subject)`` cell is absent from ``seen``."""
    seen_set = set(seen)
    expected = tuple(expected_subjects)
    missing_entries: list[str] = []
    for stream in streams:
        for band in bands:
            missing = [sub for sub in expected if (stream, band, sub) not in seen_set]
            if missing:
                if band is None:
                    label = f"{stage_label}({stream})"
                else:
                    label = f"{stage_label}({stream}, {band})"
                joined = ", ".join(missing)
                missing_entries.append(
                    f"{label}: missing {len(missing)}/{len(expected)} [{joined}]"
                )
    if missing_entries:
        raise ValueError(f"Incomplete {stage_label} cohort: " + "; ".join(missing_entries))


def cohort_subjects(
    *,
    bids_root: str | Path | None = None,
    subjects: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Return sorted staged BIDS subject IDs (excluding ``emptyroom``) or explicit ``subjects``."""
    if subjects is not None:
        resolved = tuple(subjects)
        if not resolved:
            raise ValueError("subjects must not be empty")
        return resolved
    if bids_root is None:
        raise ValueError("Provide either subjects or bids_root to resolve cohort subjects")
    resolved = tuple(
        sorted(mne_bids.get_entity_vals(Path(bids_root), "subject", ignore_subjects="emptyroom"))
    )
    if not resolved:
        raise ValueError(f"No staged BIDS subjects found under {bids_root}")
    return resolved


def binomial_fpr_upper_bound(
    n_tests: int,
    alpha: float = NULL_CALIBRATION_ALPHA,
    confidence: float = NULL_CALIBRATION_CI_CONF,
) -> float:
    """Exact binomial upper-quantile FPR threshold for ``n_tests`` at level ``alpha``."""
    count = int(n_tests)
    if count <= 0:
        raise ValueError(f"n_tests must be positive (got {n_tests})")
    max_reject = float(stats.binom.ppf(float(confidence), count, float(alpha)))
    return float(max_reject / count)
