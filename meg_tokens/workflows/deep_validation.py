"""Checkpoint 4: Deep-source validation workflow (sLORETA, band LCMV, descriptive Gamma-MAP).

Implements Parts (a), (b), (c), the literature controls (omitted structures,
nearest-cortex confusion, Meyer et al. 2017 random fiducial co-registration
perturbation), and cohort aggregation with the frozen Section 3 decision rule.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import time
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import mne
import numpy as np
from mne.io.constants import FIFF
from scipy import signal, stats

from meg_tokens.core import STREAMS, ProjectConfig, RunSpec, WorkflowResult
from meg_tokens.io import DerivativeLayout, require_file
from meg_tokens.meg.band_power import (
    BANDS,
    _filter_kwargs,
    analytic,
    averaging_matrix,
    band_passed,
    half_length,
    hcp_labels,
    matrix_power,
)
from meg_tokens.meg.meg_bids import nearest_emptyroom
from meg_tokens.meg.preprocessing import magnetometer_names
from meg_tokens.meg.sources import (
    BEAMFORMER_REG,
    DEPTH,
    LOOSE,
    MINDIST_MM,
    VOLUME_LABELS,
    beamformer,
    beamformer_matrix,
    cleaned_forward,
    cleaned_noise,
    deep_structures,
    empirical_band_covariance,
    inverse,
    inverse_matrix,
    preprocess_emptyroom,
    provenance_metadata,
    resolution_matrix,
)
from meg_tokens.workflows.sources import load_cleaning_map

# ---------------------------------------------------------------------------
# Public constants (frozen Checkpoint 4 specification)
# ---------------------------------------------------------------------------

DEEP_VAL_BANDS: tuple[str, ...] = ("theta", "alpha", "beta", "gamma", "highgamma")
DEEP_VAL_NEW_BANDS: tuple[str, ...] = ("theta", "gamma", "highgamma")
DEEP_VAL_CARRIERS_HZ: dict[str, float] = {
    "theta": 6.5,
    "alpha": 11.0,
    "beta": 20.0,
    "gamma": 45.0,
    "highgamma": 75.0,
}
DEEP_VAL_MOMENTS_NAM: tuple[float, ...] = (5.0, 10.0, 20.0, 40.0)
BENCHMARK_MOMENT_NAM: float = 20.0
DEFAULT_N_NULL_BLOCKS: int = 5
DEFAULT_N_TRIALS_PER_BLOCK: int = 50
LEAKAGE_GAIN_FLOOR_DB: float = 0.05
GAMMA_MAP_ALPHAS: tuple[float, ...] = (0.5, 1.0)
GAMMA_MAP_DEFAULTS: dict[str, int | float] = {
    "maxit": 10000,
    "tol": 1e-6,
    "update_mode": 1,
}

FROZEN_RULE: dict[str, float | int] = {
    "moment_nam": 20.0,
    "c1_cohort_auc": 0.80,
    "c1_sw_auc_med": 0.70,
    "c1_sw_auc_q25": 0.65,
    "c2_leakage_gain_med": 0.10,
    "c2_min_valid_gain": 16,
    "c2_denom_floor_db": 0.05,
    "c3_dle_mm_med": 15.0,
    "c3_min_peak_in_target_n": 16,
    "c3_min_peak_in_target_frac": 0.50,
    "c4_max_incoming_fpr": 0.15,
    "c5_coreg_fiducial_sd_mm": 3.0,
    "c5_coreg_cohort_auc": 0.75,
    "c5_coreg_min_peak_in_target_n": 13,
    "c5_coreg_min_peak_in_target_frac": 0.40,
}

EXPLORATORY_RULE: dict[str, float | int] = {
    "moment_nam": 20.0,
    "c1_cohort_auc": 0.70,
    "c1_sw_auc_med": 0.60,
    "c1_sw_auc_q25": 0.55,
    "c2_leakage_gain_med": 0.50,
    "c2_min_valid_gain": 16,
    "c2_denom_floor_db": 0.05,
    "c3_dle_mm_med": 20.0,
    "c3_min_peak_in_target_n": 11,
    "c3_min_peak_in_target_frac": 11.0 / 32.0,
    "c4_max_incoming_fpr": 0.25,
    "c5_coreg_fiducial_sd_mm": 3.0,
    "c5_coreg_cohort_auc": 0.65,
    "c5_coreg_min_peak_in_target_n": 9,
    "c5_coreg_min_peak_in_target_frac": 9.0 / 32.0,
}

# Absolute tolerance for floating-point criterion comparisons (e.g. median of k/50 = 0.15 -> 0.15000000000000002).
THRESHOLD_ATOL: float = 1e-9

CEREBELLAR_LATERAL_STRUCTURES: tuple[str, ...] = (
    "Right-Cerebellum-Cortex",
    "Left-Cerebellum-Cortex",
)
OMITTED_CONTROL_STRUCTURES: tuple[str, ...] = (
    "Right-VentralDC",
    "Right-Cerebellum-White-Matter",
)
NEAREST_CORTEX_TARGETS: tuple[str, ...] = (
    "Left-Hippocampus",
    "Left-Amygdala",
)
CONTROL_SUBJECTS: tuple[str, ...] = ("H01", "H04", "H13", "H26")
ALL_SUBJECTS: tuple[str, ...] = tuple(f"H{i:02d}" for i in range(1, 33))

# Tiered reporting order across all 17 deep structures (Section 2.1).
STRUCTURE_TIERS: dict[str, tuple[str, ...]] = {
    "Tier 1: Cerebellum": (
        "Right-Cerebellum-Cortex",
        "Left-Cerebellum-Cortex",
    ),
    "Tier 2: Thalamus & Basal Ganglia": (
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
    "Tier 3: Medial Temporal & Brain-Stem": (
        "Left-Hippocampus",
        "Right-Hippocampus",
        "Left-Amygdala",
        "Right-Amygdala",
        "Brain-Stem",
    ),
}
TIERED_STRUCTURES: tuple[str, ...] = tuple(
    name for names in STRUCTURE_TIERS.values() for name in names
)

_BURST_FREQ_HZ: dict[str, float] = DEEP_VAL_CARRIERS_HZ
_OSC_METHODS: tuple[str, ...] = ("sloreta", "lcmv")

# Exact output TSV schemas (Section 8.1).
TABLE1_COLUMNS: tuple[str, ...] = (
    "structure",
    "method",
    "stream",
    "band",
    "n_subjects",
    "n_null_blocks",
    "n_null_trials_per_sub",
    "snr_rec_med",
    "null_db_med",
    "null_db_iqr",
    "ctx_driver_db_med",
    "leakage_gain_med",
    "leakage_gain_iqr",
    "n_valid_gain",
    "n_fallback_abs_denom",
    "n_nan_denom",
    "pass_criterion2",
)
TABLE2_COLUMNS: tuple[str, ...] = (
    "structure",
    "locus",
    "method",
    "stream",
    "band",
    "moment_nam",
    "n_subjects",
    "inj_sensor_power_ratio_med",
    "inj_sensor_power_ratio_iqr",
    "inj_sensor_snr_db_med",
    "cohort_auc_db",
    "single_win_auc_pow_med",
    "single_win_auc_pow_q25",
    "single_win_auc_db_med",
    "single_win_auc_db_q25",
    "dle_excess_mm_med",
    "dle_raw_mm_med",
    "peak_in_target_frac",
    "peak_in_target_n",
    "peak_in_cortex_frac",
    "max_incoming_fpr",
    "worst_incoming_source",
    "max_other_deep_fpr",
    "worst_other_deep",
    "max_cortex_fpr",
    "worst_cortex_roi",
)
TABLE4_COLUMNS: tuple[str, ...] = (
    "structure",
    "hand",
    "stream",
    "alpha",
    "moment_nam",
    "converged_frac",
    "n_iter_med",
    "null_active_frac",
    "null_energy_share_med",
    "cohort_auc_energy",
    "dle_all_mm_med",
    "dle_vol_mm_med",
    "active_in_target_frac",
    "max_incoming_active_frac",
    "worst_incoming_source",
    "max_other_deep_active_frac",
    "worst_other_deep",
)
TABLE5_COLUMNS: tuple[str, ...] = (
    "control_type",
    "injected_locus",
    "method",
    "stream",
    "band",
    "moment_nam",
    "n_subjects",
    "fiducial_sd_mm",
    "mean_disp_mm",
    "target_structure",
    "cohort_auc_or_attr_frac",
    "fpr_at_p95",
    "dle_mm_med",
    "peak_in_target_frac",
    "peak_in_target_n",
)
TABLE6_COLUMNS: tuple[str, ...] = (
    "structure",
    "method",
    "band",
    "n_subjects",
    "c1_cohort_auc_dss",
    "c1_cohort_auc_ica",
    "c1_sw_auc_med_dss",
    "c1_sw_auc_med_ica",
    "c1_sw_auc_q25_dss",
    "c1_sw_auc_q25_ica",
    "c2_leak_gain_dss",
    "c2_leak_gain_ica",
    "c3_dle_dss",
    "c3_dle_ica",
    "c3_peak_in_n_dss",
    "c3_peak_in_n_ica",
    "c4_max_in_spill_dss",
    "c4_max_in_spill_ica",
    "c5_coreg_auc_dss",
    "c5_coreg_auc_ica",
    "c5_coreg_peak_in_n_dss",
    "c5_coreg_peak_in_n_ica",
    "verdict",
    "failing_criteria",
)
TABLE7_COLUMNS: tuple[str, ...] = (
    "array_name",
    "job_id",
    "n_tasks",
    "completed_ok",
    "failed",
    "elapsed_med_s",
    "elapsed_max_s",
    "maxrss_max_gib",
    "core_hours",
    "git_commit",
    "mne_version",
    "account",
)
TABLE8_COLUMNS: tuple[str, ...] = (
    "structure_a",
    "structure_b",
    "n_subjects",
    "centroid_dist_mm_med",
    "centroid_dist_mm_min",
    "centroid_dist_mm_max",
    "centroid_dist_mm_iqr",
)

# Reference imported constants so static checks know they are part of the locked config.
_LOCKED_SOURCE_CONSTANTS = (BANDS, BEAMFORMER_REG, DEPTH, LOOSE, MINDIST_MM, STREAMS, inverse)


# ---------------------------------------------------------------------------
# Internal utilities: deterministic RNG, atomic I/O, statistics
# ---------------------------------------------------------------------------


def _child_rng(*parts: Any) -> np.random.Generator:
    """Create a deterministic NumPy Generator from arbitrary key parts."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:16], "little")
    return np.random.default_rng(seed_int)


def _random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    """Draw a unit vector uniformly on S^2."""
    vec = rng.standard_normal(3)
    norm = float(np.linalg.norm(vec))
    while norm == 0.0:
        vec = rng.standard_normal(3)
        norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float64)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _atomic_tmp_path(path: Path) -> Path:
    return path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")


def _atomic_write_text(path: Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(path)
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return path


def _atomic_write_json(path: Path, payload: Any) -> Path:
    text = json.dumps(payload, indent=2, default=_json_default) + "\n"
    return _atomic_write_text(path, text)


def _format_tsv_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if np.isnan(v):
            return "NaN"
        return f"{v:.6g}"
    return str(value)


def _atomic_write_tsv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> Path:
    lines = ["\t".join(columns)]
    for row in rows:
        lines.append("\t".join(_format_tsv_value(row.get(col)) for col in columns))
    return _atomic_write_text(path, "\n".join(lines) + "\n")


def _atomic_write_hdf5(path: Path, writer: Callable[[h5py.File], None]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(path)
    try:
        with h5py.File(tmp, "w") as handle:
            writer(handle)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return path


def _atomic_save_figure(fig: Any, path: Path, **kwargs: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(path)
    try:
        fig.savefig(tmp, **kwargs)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return path


def _atomic_copy_file(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_tmp_path(dst)
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return dst


def _roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Exact Mann-Whitney U / (n_pos * n_neg) ROC-AUC with midrank tie handling."""
    p = np.asarray(pos, dtype=np.float64).ravel()
    n = np.asarray(neg, dtype=np.float64).ravel()
    p = p[np.isfinite(p)]
    n = n[np.isfinite(n)]
    if p.size == 0 or n.size == 0:
        raise ValueError(f"ROC-AUC requires non-empty finite pos ({p.size}) and neg ({n.size}) arrays")
    combined = np.concatenate([p, n])
    ranks = stats.rankdata(combined, method="average")
    u = float(np.sum(ranks[: p.size]) - p.size * (p.size + 1) / 2.0)
    return float(u / (p.size * n.size))


def _iqr(values: Sequence[float] | np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    return float(q75 - q25)


def _decode_str(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def _pick_mag_info(info: mne.Info, ch_names: Sequence[str]) -> mne.Info:
    picks = [info["ch_names"].index(name) for name in ch_names]
    sub = mne.pick_info(info, picks, copy=True, verbose=False)
    sub["bads"] = []
    return sub


def _tukey_envelope(length: int, ramp_samples: int) -> np.ndarray:
    if length <= 0:
        return np.zeros(0, dtype=np.float64)
    ramp = max(0, min(int(ramp_samples), length // 2))
    alpha = min(1.0, (2.0 * ramp) / float(length))
    return signal.windows.tukey(length, alpha=alpha).astype(np.float64)


def _full_brain_target_power(
    weights: np.ndarray,
    sig_targ: np.ndarray,
    *,
    n_vol: int = 0,
    chunk: int = 4000,
) -> np.ndarray:
    """Mean target-window power across all sources without allocating full-brain x time."""
    w = np.ascontiguousarray(weights, dtype=np.float64)
    n_samples = int(sig_targ.shape[1])
    if n_samples == 0:
        raise ValueError("sig_targ must contain at least one sample")
    if n_vol > 0:
        n_cortex = w.shape[0] - 3 * n_vol
        total = np.zeros(n_cortex + n_vol, dtype=np.float64)
    else:
        n_cortex = w.shape[0]
        total = np.zeros(w.shape[0], dtype=np.float64)
    for start in range(0, n_samples, chunk):
        end = min(start + chunk, n_samples)
        zr = np.ascontiguousarray(sig_targ[:, start:end].real, dtype=np.float64)
        zi = np.ascontiguousarray(sig_targ[:, start:end].imag, dtype=np.float64)
        pr = w @ zr
        pi = w @ zi
        p_sum = np.sum(pr * pr + pi * pi, axis=1)
        if n_vol > 0:
            total[:n_cortex] += p_sum[:n_cortex]
            total[n_cortex:] += p_sum[n_cortex:].reshape(n_vol, 3).sum(axis=1)
        else:
            total += p_sum
    return total / float(n_samples)


# ---------------------------------------------------------------------------
# 1. slice_cortical_forward
# ---------------------------------------------------------------------------


def slice_cortical_forward(
    fwd_clean: mne.Forward,
    ch_names: Sequence[str] | None = None,
) -> mne.Forward:
    """Extract the 2-space cortical forward carrying M G_ctx in both sol['data'] and _orig_sol."""
    if fwd_clean.get("sol_grad") is not None:
        raise ValueError("slice_cortical_forward does not support forwards with sol_grad")
    if fwd_clean["surf_ori"] or fwd_clean["source_ori"] != FIFF.FIFFV_MNE_FREE_ORI:
        raise ValueError("slice_cortical_forward requires a free-orientation Cartesian forward (surf_ori=False)")
    if not np.array_equal(fwd_clean["sol"]["data"], fwd_clean["_orig_sol"]):
        raise ValueError("fwd_clean['sol']['data'] and fwd_clean['_orig_sol'] must match before slicing")
    if len(fwd_clean["src"]) < 2:
        raise ValueError(f"Expected at least 2 cortical surface spaces, got {len(fwd_clean['src'])}")

    fwd_ctx = fwd_clean.copy()
    src_ctx = mne.SourceSpaces([fwd_ctx["src"][0].copy(), fwd_ctx["src"][1].copy()])
    n_cortex = int(src_ctx[0]["nuse"] + src_ctx[1]["nuse"])
    n_cols = 3 * n_cortex

    fwd_ctx["src"] = src_ctx
    fwd_ctx["nsource"] = n_cortex
    fwd_ctx["source_rr"] = fwd_ctx["source_rr"][:n_cortex].copy()
    fwd_ctx["source_nn"] = fwd_ctx["source_nn"][:n_cols].copy()
    fwd_ctx["sol"]["data"] = fwd_ctx["sol"]["data"][:, :n_cols].copy()
    fwd_ctx["sol"]["ncol"] = n_cols
    if fwd_ctx["sol"].get("col_names") is not None:
        fwd_ctx["sol"]["col_names"] = list(fwd_ctx["sol"]["col_names"])[:n_cols]
    fwd_ctx["_orig_sol"] = fwd_ctx["_orig_sol"][:, :n_cols].copy()

    if ch_names is not None:
        fwd_ctx = mne.pick_channels_forward(fwd_ctx, list(ch_names), ordered=True, verbose=False)
        if not np.array_equal(fwd_ctx["sol"]["data"], fwd_ctx["_orig_sol"]):
            raise ValueError(
                "fwd_ctx['sol']['data'] and fwd_ctx['_orig_sol'] diverged after mne.pick_channels_forward"
            )
    return fwd_ctx


# ---------------------------------------------------------------------------
# 2. cortical_task_weights
# ---------------------------------------------------------------------------


def cortical_task_weights(
    layout: DerivativeLayout,
    subject: str,
    stream: str,
    band: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load trial-weighted cortical amplitude weights (w_base from go [-0.2, 0] s, w_targ from enter [-0.5, 0] s).

    Reads only cortical rows 0:360 from locked HCP-MMP1 powermeans.h5 files;
    all 17 deep rows (360:377) are strictly excluded.
    """
    def _load_window_amp(lock: str, tmin: float, tmax: float) -> np.ndarray:
        path = require_file(
            layout.band_power_means(subject=subject, stream=stream, lock=lock),
            purpose=f"{subject} {stream} {lock} regional power means",
        )
        with h5py.File(path, "r") as handle:
            bands = [_decode_str(b) for b in handle["bands"][:]]
            if band not in bands:
                raise ValueError(f"Band {band!r} not found in {path} (available: {bands})")
            band_idx = bands.index(band)
            times = handle["times"][:]
            span = (times >= tmin - 1e-9) & (times <= tmax + 1e-9)
            if not np.any(span):
                raise ValueError(f"No samples in [{tmin}, {tmax}] s for {path}")
            cond_n = np.asarray(handle["condition_n"][:], dtype=np.float64)
            # Shape: (12, 360, n_span) -- strictly exclude deep rows 360:377.
            cond_pow = np.asarray(handle["condition_power"][:, band_idx, :360, :][:, :, span], dtype=np.float64)

        win_mean = np.nanmean(cond_pow, axis=-1)  # (12, 360)
        valid = np.isfinite(win_mean) & (cond_n[:, None] > 0)
        weights = np.where(valid, cond_n[:, None], 0.0)
        denom = weights.sum(axis=0)
        weighted = np.zeros(360, dtype=np.float64)
        np.divide(
            np.where(valid, win_mean * weights, 0.0).sum(axis=0),
            denom,
            out=weighted,
            where=denom > 0,
        )
        return np.sqrt(np.maximum(weighted, 0.0))

    w_base = _load_window_amp("go", -0.2, 0.0)
    w_targ = _load_window_amp("enter", -0.5, 0.0)
    return w_base, w_targ


# ---------------------------------------------------------------------------
# 3. cleaned_emptyroom_data
# ---------------------------------------------------------------------------


def cleaned_emptyroom_data(
    project: ProjectConfig,
    subject: str,
    info: mne.Info,
    operator: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Preprocess the participant's nearest empty-room recording once and apply cleaning map M."""
    er_path, hours = nearest_emptyroom(project.bids_root, subject)
    er_raw, er_record = preprocess_emptyroom(er_path)
    mag_names = magnetometer_names(info)
    er_mag = er_raw.get_data(picks=mag_names).astype(np.float64, copy=False)
    er_clean = np.ascontiguousarray(operator @ er_mag, dtype=np.float64)
    meta: dict[str, Any] = {
        **er_record,
        "hours_from_recording": round(float(hours), 1),
        "sfreq": float(er_raw.info["sfreq"]),
        "n_times": int(er_clean.shape[1]),
    }
    return er_clean, meta


# ---------------------------------------------------------------------------
# 4. recorded_band_snr
# ---------------------------------------------------------------------------


def recorded_band_snr(
    raw_real: mne.io.BaseRaw,
    er_clean_raw: mne.io.BaseRaw,
    band: str,
) -> float:
    """Band-limited excess brain power over cleaned empty-room noise power across magnetometers."""
    cov_real, _ = empirical_band_covariance(raw_real, band, n_jobs=1)
    cov_er, _ = empirical_band_covariance(er_clean_raw, band, n_jobs=1)
    p_real = float(np.trace(cov_real.data))
    p_er = float(np.trace(cov_er.data))
    if p_er <= 0.0:
        raise ValueError(f"Empty-room {band} covariance trace must be positive (got {p_er})")
    return float(max((p_real - p_er) / p_er, 0.1))


# ---------------------------------------------------------------------------
# 5. make_trial_grid
# ---------------------------------------------------------------------------


def make_trial_grid(
    sfreq: float,
    n_valid_total: int,
    half_len: int,
    n_trials: int = DEFAULT_N_TRIALS_PER_BLOCK,
) -> tuple[np.ndarray, int, int]:
    """Place non-overlapping 1.0 s trials (0.5 s base + 0.5 s target) safely inside FIR margins."""
    base_len = int(round(0.5 * sfreq))
    targ_len = int(round(0.5 * sfreq))
    trial_len = base_len + targ_len
    margin = int(half_len) + int(round(0.2 * sfreq))
    usable = int(n_valid_total) - 2 * margin
    if usable < trial_len:
        raise ValueError(
            f"Usable span ({usable} samples) cannot fit even 1 trial of {trial_len} samples "
            f"(n_valid_total={n_valid_total}, half_len={half_len}, sfreq={sfreq})"
        )
    actual_trials = min(int(n_trials), usable // trial_len)
    step = usable // actual_trials
    onsets = margin + np.arange(actual_trials, dtype=int) * step
    return onsets, base_len, targ_len


# ---------------------------------------------------------------------------
# 6. simulate_cortical_null_raw (S5 public projection route)
# ---------------------------------------------------------------------------


def simulate_cortical_null_raw(
    info: mne.Info,
    fwd_ctx_mag: mne.Forward,
    labels: list[mne.Label],
    w_base: np.ndarray,
    w_targ: np.ndarray,
    er_seg: np.ndarray,
    snr_rec: float,
    band: str,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    rng: np.random.Generator,
) -> tuple[mne.io.RawArray, float]:
    """Generate one SNR-matched cortex-only null block via SourceSimulator.get_stc() + apply_forward_raw."""
    ch_names = list(fwd_ctx_mag["sol"]["row_names"])
    n_ch, n_sim = er_seg.shape
    if n_ch != len(ch_names):
        raise ValueError(f"er_seg has {n_ch} channels, expected {len(ch_names)} matching fwd_ctx_mag")
    sim_info = _pick_mag_info(info, ch_names)
    sfreq = float(sim_info["sfreq"])

    env = np.zeros(n_sim, dtype=np.float64)
    ramp_ctx = int(round(0.05 * sfreq))
    win_ctx = _tukey_envelope(targ_len, ramp_ctx)
    for onset in onsets:
        t0 = int(onset) + base_len
        t1 = t0 + targ_len
        env[t0:t1] = win_ctx

    raw_noise = rng.standard_normal((len(labels), n_sim))
    filtered = mne.filter.filter_data(
        raw_noise, sfreq, **_filter_kwargs(band), n_jobs=1, verbose=False,
    )
    std = filtered.std(axis=1, keepdims=True)
    unit_waves = np.divide(filtered, np.where(std > 0.0, std, 1.0))

    sim = mne.simulation.SourceSimulator(
        fwd_ctx_mag["src"], tstep=1.0 / sfreq, duration=n_sim / sfreq, first_samp=0,
    )
    events = np.array([[0, 0, 1]], dtype=int)
    n_added = 0
    for idx, label in enumerate(labels):
        hemi = 0 if label.hemi == "lh" else 1
        n_vert = int(np.isin(fwd_ctx_mag["src"][hemi]["vertno"], label.vertices).sum())
        if n_vert == 0:
            continue
        wb = float(w_base[idx])
        wt = float(w_targ[idx])
        if wb == 0.0 and wt == 0.0:
            continue
        wf = unit_waves[idx] * (((1.0 - env) * wb + env * wt) / float(n_vert))
        sim.add_data(label, wf, events)
        n_added += 1

    if n_added == 0:
        raise ValueError("No cortical labels had both source-space vertices and non-zero weights")

    stc = sim.get_stc()
    raw_ctx = mne.apply_forward_raw(fwd_ctx_mag, stc, sim_info, verbose=False)
    y_ctx = raw_ctx.get_data()
    if y_ctx.shape[1] > n_sim:
        y_ctx = y_ctx[:, :n_sim]
        raw_ctx = mne.io.RawArray(y_ctx, sim_info.copy(), verbose=False)
    elif y_ctx.shape[1] < n_sim:
        padded = np.zeros((n_ch, n_sim), dtype=np.float64)
        padded[:, : y_ctx.shape[1]] = y_ctx
        y_ctx = padded
        raw_ctx = mne.io.RawArray(y_ctx, sim_info.copy(), verbose=False)

    er_raw = mne.io.RawArray(er_seg.astype(np.float64, copy=True), sim_info.copy(), verbose=False)
    cov_ctx_sim, _ = empirical_band_covariance(raw_ctx, band, n_jobs=1)
    cov_er_sim, _ = empirical_band_covariance(er_raw, band, n_jobs=1)
    p_ctx = float(np.trace(cov_ctx_sim.data))
    p_er = float(np.trace(cov_er_sim.data))
    if p_ctx <= 0.0 or p_er <= 0.0:
        raise ValueError(f"Non-positive simulated band power trace (p_ctx={p_ctx}, p_er={p_er})")

    scale_ctx = float(np.sqrt(float(snr_rec) * p_er / p_ctx))
    y_null = scale_ctx * y_ctx + er_seg
    raw_null = mne.io.RawArray(y_null, sim_info.copy(), verbose=False)
    return raw_null, scale_ctx


# ---------------------------------------------------------------------------
# 7. cortical_ctf_weights (S7)
# ---------------------------------------------------------------------------


def cortical_ctf_weights(
    resmat: np.ndarray,
    src: mne.SourceSpaces,
    labels: list[mne.Label],
    structures: dict[str, np.ndarray],
) -> np.ndarray:
    """Compute normalised (n_structures x n_labels) cortical CTF energy weights from a resolution matrix."""
    n_left = int(src[0]["nuse"])
    n_right = int(src[1]["nuse"])
    n_cortex = n_left + n_right
    n_vol = int(src[2]["nuse"])
    n_total = n_cortex + n_vol

    if resmat.shape[0] == 3 * n_total:
        is_vector_rows = True
    elif resmat.shape[0] == n_total:
        is_vector_rows = False
    else:
        raise ValueError(
            f"Unexpected resmat row count {resmat.shape[0]} for n_cortex={n_cortex}, n_vol={n_vol}"
        )

    if resmat.shape[1] == 3 * n_total:
        ctx_normal_cols = 2 + 3 * np.arange(n_cortex, dtype=int)
    elif resmat.shape[1] == n_total:
        ctx_normal_cols = np.arange(n_cortex, dtype=int)
    else:
        raise ValueError(
            f"Unexpected resmat col count {resmat.shape[1]} for n_cortex={n_cortex}, n_vol={n_vol}"
        )

    vol_row_start = 3 * n_cortex if is_vector_rows else n_cortex
    vol_ctx = np.asarray(resmat[vol_row_start:, ctx_normal_cols], dtype=np.float64)
    if is_vector_rows:
        vol_ctx_sq = (vol_ctx * vol_ctx).reshape(n_vol, 3, n_cortex).sum(axis=1)
    else:
        vol_ctx_sq = vol_ctx * vol_ctx

    parcel_verts: list[np.ndarray] = []
    for label in labels:
        hemi = 0 if label.hemi == "lh" else 1
        offset = 0 if hemi == 0 else n_left
        parcel_verts.append(np.flatnonzero(np.isin(src[hemi]["vertno"], label.vertices)) + offset)

    struct_names = (
        list(VOLUME_LABELS)
        if all(name in structures for name in VOLUME_LABELS)
        else list(structures.keys())
    )
    weights = np.zeros((len(struct_names), len(labels)), dtype=np.float64)
    for s_idx, name in enumerate(struct_names):
        where = np.asarray(structures.get(name, np.array([], dtype=int)), dtype=int)
        if where.size == 0:
            continue
        col_energy = vol_ctx_sq[where].sum(axis=0)
        for c_idx, verts in enumerate(parcel_verts):
            if verts.size > 0:
                weights[s_idx, c_idx] = float(col_energy[verts].sum())
        row_sum = float(weights[s_idx].sum())
        if row_sum > 0.0:
            weights[s_idx] /= row_sum
    return weights


# ---------------------------------------------------------------------------
# 8. compute_leakage_gain (S7)
# ---------------------------------------------------------------------------


def compute_leakage_gain(
    deep_null_db: np.ndarray,
    ctx_null_db: np.ndarray,
    ctf_weights: np.ndarray,
    floor_db: float = LEAKAGE_GAIN_FLOOR_DB,
) -> dict[str, np.ndarray]:
    """Compute CTF-weighted leakage gain with 0.05 dB unsigned-shift fallback and NaN handling."""
    deep = np.asarray(deep_null_db, dtype=np.float64)
    ctx = np.asarray(ctx_null_db, dtype=np.float64)
    w = np.asarray(ctf_weights, dtype=np.float64)
    if w.shape != (deep.size, ctx.size):
        raise ValueError(f"ctf_weights shape {w.shape} does not match ({deep.size}, {ctx.size})")

    ctx_safe = np.where(np.isfinite(ctx), ctx, 0.0)
    driver_signed = w @ ctx_safe
    driver_abs = w @ np.abs(ctx_safe)

    n_struct = deep.size
    gain = np.empty(n_struct, dtype=np.float64)
    used_abs_fallback = np.zeros(n_struct, dtype=bool)
    is_nan_denom = np.zeros(n_struct, dtype=bool)

    for s_idx in range(n_struct):
        num = abs(float(deep[s_idx]))
        d_signed = abs(float(driver_signed[s_idx]))
        d_abs = float(driver_abs[s_idx])
        if d_signed >= floor_db:
            gain[s_idx] = num / d_signed
        elif d_abs >= floor_db:
            used_abs_fallback[s_idx] = True
            gain[s_idx] = num / d_abs
        else:
            is_nan_denom[s_idx] = True
            gain[s_idx] = np.nan

    return {
        "leakage_gain": gain,
        "ctx_driver_db": driver_signed,
        "ctx_driver_abs_db": driver_abs,
        "used_abs_fallback": used_abs_fallback,
        "is_nan_denom": is_nan_denom,
    }


# ---------------------------------------------------------------------------
# 9. select_deep_dipole
# ---------------------------------------------------------------------------


def select_deep_dipole(
    fwd: mne.Forward,
    structures: dict[str, np.ndarray],
    name: str,
    locus: str = "centroid",
) -> tuple[int, np.ndarray]:
    """Select the volume grid vertex closest to a structure's centroid or lateral cerebellar locus."""
    where = np.asarray(structures[name], dtype=int)
    if where.size == 0:
        raise ValueError(f"Structure {name!r} has no volume vertices")
    n_cortex = int(fwd["src"][0]["nuse"] + fwd["src"][1]["nuse"])
    rr = np.asarray(fwd["source_rr"][n_cortex + where], dtype=np.float64)

    if locus == "centroid":
        target = rr.mean(axis=0)
    elif locus == "lateral":
        abs_x = np.abs(rr[:, 0])
        q75 = float(np.percentile(abs_x, 75.0))
        lat_mask = abs_x >= q75
        sign_x = 1.0 if float(np.mean(rr[lat_mask, 0])) >= 0.0 else -1.0
        mean_yz = rr[lat_mask, 1:].mean(axis=0)
        target = np.array([sign_x * q75, mean_yz[0], mean_yz[1]], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported locus {locus!r}; expected 'centroid' or 'lateral'")

    best_local = int(np.argmin(np.linalg.norm(rr - target, axis=1)))
    return int(where[best_local]), rr[best_local].copy()


# ---------------------------------------------------------------------------
# 10. simulate_deep_injection_raw
# ---------------------------------------------------------------------------


def simulate_deep_injection_raw(
    info: mne.Info,
    fwd_clean: mne.Forward,
    vert_in_vol: int,
    ori_unit: np.ndarray,
    moment_nam: float,
    band: str,
    n_times: int,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    rng: np.random.Generator,
) -> tuple[mne.io.RawArray, np.ndarray]:
    """Project a narrow-band deep dipole burst through M G via MixedVectorSourceEstimate + apply_forward_raw."""
    mag_names = magnetometer_names(info)
    sim_info = _pick_mag_info(info, mag_names)
    fwd_mag = mne.pick_channels_forward(fwd_clean, mag_names, ordered=True, verbose=False)
    if not np.array_equal(fwd_mag["sol"]["data"], fwd_mag["_orig_sol"]):
        raise ValueError("fwd_mag['sol']['data'] and fwd_mag['_orig_sol'] must match")

    ori = np.asarray(ori_unit, dtype=np.float64)
    ori_norm = float(np.linalg.norm(ori))
    if ori_norm == 0.0:
        raise ValueError("ori_unit must be non-zero")
    ori = ori / ori_norm

    sfreq = float(sim_info["sfreq"])
    f0 = _BURST_FREQ_HZ[band]
    moment_am = float(moment_nam) * 1e-9

    ramp_deep = int(round(0.1 * sfreq))
    win_deep = _tukey_envelope(targ_len, ramp_deep)
    t_win = np.arange(targ_len, dtype=np.float64) / sfreq

    scalar_wave = np.zeros(int(n_times), dtype=np.float64)
    for onset in onsets:
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        t0 = int(onset) + base_len
        t1 = t0 + targ_len
        scalar_wave[t0:t1] = moment_am * win_deep * np.sin(2.0 * np.pi * f0 * t_win + phi)

    vol_vertno = int(fwd_mag["src"][2]["vertno"][int(vert_in_vol)])
    vertices = [
        np.array([], dtype=int),
        np.array([], dtype=int),
        np.array([vol_vertno], dtype=int),
    ]
    vec_data = (ori[:, None] * scalar_wave[None, :])[None, :, :]
    stc_deep = mne.MixedVectorSourceEstimate(
        vec_data, vertices=vertices, tmin=0.0, tstep=1.0 / sfreq,
    )
    raw_deep = mne.apply_forward_raw(fwd_mag, stc_deep, sim_info, verbose=False)
    return raw_deep, scalar_wave


# ---------------------------------------------------------------------------
# 11. reconstruct_oscillatory
# ---------------------------------------------------------------------------


def reconstruct_oscillatory(
    sim_raw: mne.io.BaseRaw,
    band: str,
    inv_names: list[str],
    k_inv: np.ndarray,
    n_vol: int,
    fwd: mne.Forward,
    band_noise_cov: mne.Covariance,
    operator: np.ndarray,
    rank: int,
    avg_mat: Any,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    return_lcmv_filters: bool = False,
) -> dict[str, Any]:
    """Reconstruct sLORETA and refitted band LCMV trial powers, dB shifts, and full-brain target maps."""
    analytic_raw = analytic(sim_raw, band, n_jobs=1)
    sig_inv = analytic_raw.get_data(picks=inv_names)

    base_idx = onsets[:, None] + np.arange(base_len, dtype=int)[None, :]
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    targ_flat = targ_idx.ravel()

    # 1. sLORETA
    reg_pow_sl = matrix_power(k_inv, sig_inv, avg_mat, n_vol=n_vol, dtype=np.float64)
    base_pow_sl = reg_pow_sl[:, base_idx].mean(axis=2).T
    targ_pow_sl = reg_pow_sl[:, targ_idx].mean(axis=2).T
    db_sl = 10.0 * np.log10(np.maximum(targ_pow_sl, 1e-300) / np.maximum(base_pow_sl, 1e-300))
    full_targ_sl = _full_brain_target_power(k_inv, sig_inv[:, targ_flat], n_vol=n_vol)
    del reg_pow_sl

    # 2. Band LCMV (refitted to this simulated recording's own band covariance)
    data_cov, n_valid = empirical_band_covariance(sim_raw, band, n_jobs=1)
    filters = beamformer(sim_raw.info, fwd, band_noise_cov, data_cov, operator, rank)
    w_lcmv, imag_ratio = beamformer_matrix(filters)
    lcmv_names = list(filters["ch_names"])
    if lcmv_names == inv_names:
        sig_lcmv = sig_inv
    else:
        sig_lcmv = analytic_raw.get_data(picks=lcmv_names)

    reg_pow_lc = matrix_power(w_lcmv, sig_lcmv, avg_mat, n_vol=0, dtype=np.float64)
    base_pow_lc = reg_pow_lc[:, base_idx].mean(axis=2).T
    targ_pow_lc = reg_pow_lc[:, targ_idx].mean(axis=2).T
    db_lc = 10.0 * np.log10(np.maximum(targ_pow_lc, 1e-300) / np.maximum(base_pow_lc, 1e-300))
    full_targ_lc = _full_brain_target_power(w_lcmv, sig_lcmv[:, targ_flat], n_vol=0)
    del reg_pow_lc, analytic_raw

    result: dict[str, Any] = {
        "sloreta": {
            "base_power": base_pow_sl,
            "targ_power": targ_pow_sl,
            "db": db_sl,
            "full_targ_power": full_targ_sl,
        },
        "lcmv": {
            "base_power": base_pow_lc,
            "targ_power": targ_pow_lc,
            "db": db_lc,
            "full_targ_power": full_targ_lc,
            "imag_ratio": float(imag_ratio),
        },
        "n_valid_cov": int(n_valid),
    }
    if return_lcmv_filters:
        result["lcmv_filters"] = filters
    return result


# ---------------------------------------------------------------------------
# 12. score_injection
# ---------------------------------------------------------------------------


def score_injection(
    null_rec: dict[str, Any],
    inj_rec: dict[str, Any],
    y_deep_band: np.ndarray,
    y_null_band: np.ndarray,
    struct_idx: int,
    pos_head: np.ndarray,
    all_rr: np.ndarray,
    n_cortex: int,
    struct_vol_indices: np.ndarray,
    targ_idx: np.ndarray,
    tau_pow: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score one injected cell: S8 sensor SNR, single-window AUCs, excess/raw DLE, and spillover FPRs."""
    targ_flat = np.asarray(targ_idx, dtype=int).ravel()
    yd = np.asarray(y_deep_band[:, targ_flat], dtype=np.float64)
    yn = np.asarray(y_null_band[:, targ_flat], dtype=np.float64)
    yd_c = yd - yd.mean(axis=1, keepdims=True)
    yn_c = yn - yn.mean(axis=1, keepdims=True)
    p_deep = float(np.sum(yd_c * yd_c) / yd_c.shape[1])
    p_null = float(np.sum(yn_c * yn_c) / yn_c.shape[1])
    power_ratio = float(p_deep / p_null) if p_null > 0.0 else 0.0
    snr_db = float(10.0 * np.log10(max(power_ratio, 1e-300)))

    null_pow = np.asarray(null_rec["targ_power"], dtype=np.float64)
    null_db = np.asarray(null_rec["db"], dtype=np.float64)
    inj_pow = np.asarray(inj_rec["targ_power"], dtype=np.float64)
    inj_db = np.asarray(inj_rec["db"], dtype=np.float64)

    n_reg_total = int(null_pow.shape[1])
    if "n_ctx_labels" in null_rec:
        n_ctx_labels = int(null_rec["n_ctx_labels"])
    elif n_reg_total >= len(VOLUME_LABELS):
        n_ctx_labels = n_reg_total - len(VOLUME_LABELS)
    else:
        n_ctx_labels = 0
    n_deep = n_reg_total - n_ctx_labels

    if 0 <= struct_idx < n_deep:
        deep_local_idx = int(struct_idx)
        target_col = n_ctx_labels + deep_local_idx
    elif n_ctx_labels <= struct_idx < n_reg_total:
        target_col = int(struct_idx)
        deep_local_idx = target_col - n_ctx_labels
    else:
        raise IndexError(
            f"struct_idx={struct_idx} out of range for n_ctx_labels={n_ctx_labels}, n_deep={n_deep}"
        )

    sw_auc_pow = _roc_auc(inj_pow[:, target_col], null_pow[:, target_col])
    sw_auc_db = _roc_auc(inj_db[:, target_col], null_db[:, target_col])

    pos = np.asarray(pos_head, dtype=np.float64)
    rr = np.asarray(all_rr, dtype=np.float64)
    full_inj = np.asarray(inj_rec["full_targ_power"], dtype=np.float64)
    full_null = np.asarray(null_rec["full_targ_power"], dtype=np.float64)

    v_peak = int(np.argmax(full_inj - full_null))
    v_raw = int(np.argmax(full_inj))
    dle_excess_mm = float(1000.0 * np.linalg.norm(rr[v_peak] - pos))
    dle_raw_mm = float(1000.0 * np.linalg.norm(rr[v_raw] - pos))

    target_global = set((int(n_cortex) + np.asarray(struct_vol_indices, dtype=int)).tolist())
    peak_in_target = bool(v_peak in target_global)
    peak_in_cortex = bool(v_peak < int(n_cortex))
    peak_in_other_deep = bool((v_peak >= int(n_cortex)) and (not peak_in_target))

    if tau_pow is None:
        thresholds = np.percentile(null_pow, 95.0, axis=0)
    else:
        thresholds = np.asarray(tau_pow, dtype=np.float64)

    fpr_all = np.mean(inj_pow > thresholds[None, :], axis=0)
    deep_fpr = fpr_all[n_ctx_labels:].astype(np.float64)
    ctx_fpr = fpr_all[:n_ctx_labels].astype(np.float64)

    other_mask = np.ones(n_deep, dtype=bool)
    if 0 <= deep_local_idx < n_deep:
        other_mask[deep_local_idx] = False
    if np.any(other_mask):
        other_indices = np.flatnonzero(other_mask)
        best_other = int(other_indices[int(np.argmax(deep_fpr[other_indices]))])
        max_other_deep_fpr = float(deep_fpr[best_other])
    else:
        best_other = -1
        max_other_deep_fpr = 0.0

    if ctx_fpr.size > 0:
        best_ctx = int(np.argmax(ctx_fpr))
        max_cortex_fpr = float(ctx_fpr[best_ctx])
    else:
        best_ctx = -1
        max_cortex_fpr = 0.0

    return {
        "inj_sensor_power_ratio": power_ratio,
        "inj_sensor_snr_db": snr_db,
        "single_win_auc_pow": sw_auc_pow,
        "single_win_auc_db": sw_auc_db,
        "inj_db_mean": float(np.mean(inj_db[:, target_col])),
        "inj_pow_mean": float(np.mean(inj_pow[:, target_col])),
        "dle_excess_mm": dle_excess_mm,
        "dle_raw_mm": dle_raw_mm,
        "v_peak_excess": v_peak,
        "v_peak_raw": v_raw,
        "peak_in_target": peak_in_target,
        "peak_in_other_deep": peak_in_other_deep,
        "peak_in_cortex": peak_in_cortex,
        "deep_fpr": deep_fpr,
        "max_other_deep_fpr": max_other_deep_fpr,
        "worst_other_deep_idx": best_other,
        "max_cortex_fpr": max_cortex_fpr,
        "worst_cortex_idx": best_ctx,
    }


# ---------------------------------------------------------------------------
# Shared run-asset loader for osc / ctrl / coreg
# ---------------------------------------------------------------------------


def _load_subject_run1_assets(
    project: ProjectConfig,
    subject: str,
    stream: str,
    band: str | None = None,
) -> dict[str, Any]:
    """Load Fast run 1 cleaned run, cleaning map, forward, inverse, labels, structures, and empty room."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    subjects_dir = Path(project.subjects_dir)
    run = RunSpec(subject=subject, run="1", condition="Fast")
    raw_real, operator, rank, op_record = load_cleaning_map(layout, run, stream)

    fwd_path = require_file(
        layout.forward(subject=subject, run="1", condition="Fast"),
        purpose=f"{subject} Fast run 1 forward",
    )
    inv_path = require_file(
        layout.inverse(subject=subject, run="1", condition="Fast", stream=stream),
        purpose=f"{subject} Fast run 1 {stream} inverse",
    )
    fwd = mne.read_forward_solution(fwd_path, verbose=False)
    inv = mne.minimum_norm.read_inverse_operator(inv_path, verbose=False)
    fwd_clean = cleaned_forward(raw_real.info, fwd, operator)

    inv_names, k_inv, n_cortex, n_vol = inverse_matrix(raw_real.info, inv)
    mag_names = magnetometer_names(raw_real.info)
    sim_info = _pick_mag_info(raw_real.info, mag_names)
    fwd_ctx_mag = slice_cortical_forward(fwd_clean, mag_names)

    anatomy = fwd["src"][0]["subject_his_id"]
    labels = hcp_labels(anatomy, subjects_dir)
    structures = deep_structures(fwd["src"], subjects_dir)
    avg_mat, avg_counts = averaging_matrix(fwd["src"], labels, structures)

    er_clean, er_meta = cleaned_emptyroom_data(project, subject, sim_info, operator)
    er_clean_raw = mne.io.RawArray(er_clean, sim_info.copy(), verbose=False)

    assets: dict[str, Any] = {
        "layout": layout,
        "subjects_dir": subjects_dir,
        "raw_real": raw_real,
        "operator": operator,
        "rank": int(rank),
        "op_record": op_record,
        "fwd_path": fwd_path,
        "inv_path": inv_path,
        "fwd": fwd,
        "inv": inv,
        "fwd_clean": fwd_clean,
        "fwd_ctx_mag": fwd_ctx_mag,
        "inv_names": inv_names,
        "mag_names": mag_names,
        "k_inv": k_inv,
        "n_cortex": int(n_cortex),
        "n_vol": int(n_vol),
        "sim_info": sim_info,
        "anatomy": anatomy,
        "labels": labels,
        "structures": structures,
        "avg_mat": avg_mat,
        "avg_counts": avg_counts,
        "er_clean": er_clean,
        "er_meta": er_meta,
        "er_clean_raw": er_clean_raw,
    }
    if band is not None:
        noise_cov_path = require_file(
            layout.band_noise_cov(subject=subject, band=band),
            purpose=f"{subject} {band} band noise covariance",
        )
        assets["noise_cov_path"] = noise_cov_path
        assets["band_noise_cov"] = mne.read_cov(noise_cov_path, verbose=False)
        assets["snr_rec"] = recorded_band_snr(raw_real, er_clean_raw, band)
    return assets


def _emptyroom_block_segment(
    er_clean: np.ndarray,
    n_sim: int,
    block_idx: int,
    n_blocks: int,
) -> np.ndarray:
    if block_idx == 0:
        return er_clean[:, :n_sim]
    if (block_idx + 1) * n_sim <= er_clean.shape[1]:
        return er_clean[:, block_idx * n_sim : (block_idx + 1) * n_sim]
    shift = int((block_idx * n_sim) // max(n_blocks, 1))
    return np.roll(er_clean[:, :n_sim], shift, axis=1)


# ---------------------------------------------------------------------------
# 13. run_oscillatory_subject_band
# ---------------------------------------------------------------------------


def run_oscillatory_subject_band(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    seed: int = 20261206,
    n_null_blocks: int = DEFAULT_N_NULL_BLOCKS,
) -> WorkflowResult:
    """Execute Part (a) (n_null_blocks) and Part (b) (76 injected cells) for one (subject, stream, band)."""
    t_start = time.perf_counter()
    assets = _load_subject_run1_assets(project, subject, stream, band=band)
    layout: DerivativeLayout = assets["layout"]
    sim_info: mne.Info = assets["sim_info"]
    fwd: mne.Forward = assets["fwd"]
    inv: mne.minimum_norm.InverseOperator = assets["inv"]
    fwd_clean: mne.Forward = assets["fwd_clean"]
    fwd_ctx_mag: mne.Forward = assets["fwd_ctx_mag"]
    inv_names: list[str] = assets["inv_names"]
    mag_names: list[str] = assets["mag_names"]
    k_inv: np.ndarray = assets["k_inv"]
    n_cortex: int = assets["n_cortex"]
    n_vol: int = assets["n_vol"]
    operator: np.ndarray = assets["operator"]
    rank: int = assets["rank"]
    labels: list[mne.Label] = assets["labels"]
    structures: dict[str, np.ndarray] = assets["structures"]
    avg_mat = assets["avg_mat"]
    er_clean: np.ndarray = assets["er_clean"]
    band_noise_cov: mne.Covariance = assets["band_noise_cov"]
    snr_rec: float = assets["snr_rec"]

    # Free real raw recording once SNR is measured.
    del assets["raw_real"], assets["er_clean_raw"]

    w_base, w_targ = cortical_task_weights(layout, subject, stream, band)
    sfreq = float(sim_info["sfreq"])
    n_sim = min(int(round(64.0 * sfreq)), int(er_clean.shape[1]))
    hl = half_length(sfreq, band)
    onsets, base_len, targ_len = make_trial_grid(sfreq, n_sim, hl, DEFAULT_N_TRIALS_PER_BLOCK)
    n_trials = int(onsets.size)
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]

    all_rr = np.asarray(fwd["source_rr"], dtype=np.float64)
    centroids_head_m = np.zeros((len(VOLUME_LABELS), 3), dtype=np.float64)
    for s_idx, name in enumerate(VOLUME_LABELS):
        where = structures[name]
        centroids_head_m[s_idx] = all_rr[n_cortex + where].mean(axis=0)

    # Part (a): n_null_blocks independent 64 s null blocks
    null_base_lists: dict[str, list[np.ndarray]] = {m: [] for m in _OSC_METHODS}
    null_targ_lists: dict[str, list[np.ndarray]] = {m: [] for m in _OSC_METHODS}
    null_db_lists: dict[str, list[np.ndarray]] = {m: [] for m in _OSC_METHODS}
    block0_full_targ: dict[str, np.ndarray] = {}
    block0_db_mean: dict[str, np.ndarray] = {}
    scale_ctx_blocks: list[float] = []
    lcmv_imag_ratios_null: list[float] = []

    y_null_0: np.ndarray | None = None
    y_null_0_band: np.ndarray | None = None
    lcmv_filters_0 = None

    for b in range(int(n_null_blocks)):
        er_seg = _emptyroom_block_segment(er_clean, n_sim, b, int(n_null_blocks))
        b_rng = _child_rng(seed, subject, stream, band, "null", b)
        raw_null_b, scale_b = simulate_cortical_null_raw(
            sim_info, fwd_ctx_mag, labels, w_base, w_targ, er_seg, snr_rec, band,
            onsets, base_len, targ_len, b_rng,
        )
        scale_ctx_blocks.append(float(scale_b))
        rec_b = reconstruct_oscillatory(
            raw_null_b, band, inv_names, k_inv, n_vol, fwd, band_noise_cov,
            operator, rank, avg_mat, onsets, base_len, targ_len,
            return_lcmv_filters=(b == 0),
        )
        lcmv_imag_ratios_null.append(float(rec_b["lcmv"]["imag_ratio"]))
        for m in _OSC_METHODS:
            null_base_lists[m].append(rec_b[m]["base_power"])
            null_targ_lists[m].append(rec_b[m]["targ_power"])
            null_db_lists[m].append(rec_b[m]["db"])
        if b == 0:
            y_null_0 = raw_null_b.get_data()
            y_null_0_band = band_passed(raw_null_b, band, n_jobs=1).get_data(picks=mag_names)
            lcmv_filters_0 = rec_b["lcmv_filters"]
            for m in _OSC_METHODS:
                block0_full_targ[m] = rec_b[m]["full_targ_power"]
                block0_db_mean[m] = rec_b[m]["db"].mean(axis=0)
        del raw_null_b, rec_b

    assert y_null_0 is not None and y_null_0_band is not None and lcmv_filters_0 is not None

    # Compute CTF weights once per method via sources.resolution_matrix
    resmat_sl = resolution_matrix(sim_info, inv, fwd, operator)
    ctf_w: dict[str, np.ndarray] = {
        "sloreta": cortical_ctf_weights(resmat_sl, inv["src"], labels, structures),
    }
    del resmat_sl
    resmat_lc = resolution_matrix(sim_info, lcmv_filters_0, fwd, operator)
    ctf_w["lcmv"] = cortical_ctf_weights(resmat_lc, fwd["src"], labels, structures)
    del resmat_lc, lcmv_filters_0

    n_ctx_labels = len(labels)
    label_names = [label.name for label in labels]

    null_pooled: dict[str, dict[str, Any]] = {}
    null_summary_json: dict[str, dict[str, Any]] = {}
    for m in _OSC_METHODS:
        base_all = np.vstack(null_base_lists[m])
        targ_all = np.vstack(null_targ_lists[m])
        db_all = np.vstack(null_db_lists[m])
        tau_pow = np.percentile(targ_all, 95.0, axis=0)
        tau_db = np.percentile(db_all, 95.0, axis=0)
        db_mean = db_all.mean(axis=0)
        lg = compute_leakage_gain(db_mean[n_ctx_labels:], db_mean[:n_ctx_labels], ctf_w[m])
        null_pooled[m] = {
            "base_power": base_all,
            "targ_power": targ_all,
            "db": db_all,
            "full_targ_power": block0_full_targ[m],
            "tau_pow": tau_pow,
            "tau_db": tau_db,
            "n_ctx_labels": n_ctx_labels,
        }
        null_summary_json[m] = {
            "null_db_mean": db_mean[n_ctx_labels:].tolist(),
            "null_b0_db_mean": block0_db_mean[m][n_ctx_labels:].tolist(),
            "ctx_driver_db": lg["ctx_driver_db"].tolist(),
            "ctx_driver_abs_db": lg["ctx_driver_abs_db"].tolist(),
            "leakage_gain": lg["leakage_gain"].tolist(),
            "used_abs_fallback": lg["used_abs_fallback"].tolist(),
            "is_nan_denom": lg["is_nan_denom"].tolist(),
            "tau_pow": tau_pow[n_ctx_labels:].tolist(),
            "tau_db": tau_db[n_ctx_labels:].tolist(),
        }

    # Part (b): 76 injected cells (17 centroid x 4 + 2 lateral cerebellum x 4)
    cells: list[tuple[str, str]] = [(name, "centroid") for name in TIERED_STRUCTURES] + [
        (name, "lateral") for name in CEREBELLAR_LATERAL_STRUCTURES
    ]
    n_moments = len(DEEP_VAL_MOMENTS_NAM)
    n_deep = len(VOLUME_LABELS)
    spillover_h5 = {m: np.zeros((n_moments, n_deep, n_deep), dtype=np.float64) for m in _OSC_METHODS}
    inj_db_mean_h5 = {m: np.zeros((n_moments, n_deep), dtype=np.float64) for m in _OSC_METHODS}
    inj_targ_pow_h5 = {m: np.zeros((n_moments, n_deep, n_trials), dtype=np.float64) for m in _OSC_METHODS}
    inj_db_h5 = {m: np.zeros((n_moments, n_deep, n_trials), dtype=np.float64) for m in _OSC_METHODS}

    fwd_clean_rows = [fwd_clean["sol"]["row_names"].index(n) for n in mag_names]
    injection_records: list[dict[str, Any]] = []

    for name, locus in cells:
        s_idx = VOLUME_LABELS.index(name)
        vert_in_vol, pos_head = select_deep_dipole(fwd, structures, name, locus=locus)
        ori_rng = _child_rng(seed, subject, stream, band, name, locus, "ori")
        ori_unit = _random_unit_vector(ori_rng)

        col0 = 3 * (n_cortex + vert_in_vol)
        g_v = fwd_clean["sol"]["data"][fwd_clean_rows, col0 : col0 + 3]
        sv1 = float(np.linalg.svd(g_v, compute_uv=False)[0])
        ori_gain_ratio = float(np.linalg.norm(g_v @ ori_unit) / sv1) if sv1 > 0.0 else 0.0

        for m_idx, moment_nam in enumerate(DEEP_VAL_MOMENTS_NAM):
            inj_rng = _child_rng(seed, subject, stream, band, name, locus, float(moment_nam))
            raw_deep, _ = simulate_deep_injection_raw(
                sim_info, fwd_clean, vert_in_vol, ori_unit, moment_nam, band,
                n_sim, onsets, base_len, targ_len, inj_rng,
            )
            y_deep_band = band_passed(raw_deep, band, n_jobs=1).get_data(picks=mag_names)
            raw_inj = mne.io.RawArray(y_null_0 + raw_deep.get_data(), sim_info.copy(), verbose=False)
            rec_inj = reconstruct_oscillatory(
                raw_inj, band, inv_names, k_inv, n_vol, fwd, band_noise_cov,
                operator, rank, avg_mat, onsets, base_len, targ_len,
            )
            del raw_deep, raw_inj

            for m in _OSC_METHODS:
                sc = score_injection(
                    null_pooled[m],
                    rec_inj[m],
                    y_deep_band,
                    y_null_0_band,
                    s_idx,
                    pos_head,
                    all_rr,
                    n_cortex,
                    structures[name],
                    targ_idx,
                    tau_pow=null_pooled[m]["tau_pow"],
                )
                worst_other_name = (
                    VOLUME_LABELS[sc["worst_other_deep_idx"]]
                    if sc["worst_other_deep_idx"] >= 0
                    else "none"
                )
                worst_ctx_name = (
                    label_names[sc["worst_cortex_idx"]]
                    if sc["worst_cortex_idx"] >= 0
                    else "none"
                )
                injection_records.append(
                    {
                        "structure": name,
                        "locus": locus,
                        "method": m,
                        "moment_nam": float(moment_nam),
                        "vert_in_vol": int(vert_in_vol),
                        "pos_head_m": pos_head.tolist(),
                        "ori_unit": ori_unit.tolist(),
                        "ori_gain_ratio": ori_gain_ratio,
                        "inj_sensor_power_ratio": sc["inj_sensor_power_ratio"],
                        "inj_sensor_snr_db": sc["inj_sensor_snr_db"],
                        "inj_db_mean": sc["inj_db_mean"],
                        "inj_pow_mean": sc["inj_pow_mean"],
                        "single_win_auc_pow": sc["single_win_auc_pow"],
                        "single_win_auc_db": sc["single_win_auc_db"],
                        "dle_excess_mm": sc["dle_excess_mm"],
                        "dle_raw_mm": sc["dle_raw_mm"],
                        "peak_in_target": sc["peak_in_target"],
                        "peak_in_other_deep": sc["peak_in_other_deep"],
                        "peak_in_cortex": sc["peak_in_cortex"],
                        "deep_fpr": sc["deep_fpr"].tolist(),
                        "max_other_deep_fpr": sc["max_other_deep_fpr"],
                        "worst_other_deep": worst_other_name,
                        "max_cortex_fpr": sc["max_cortex_fpr"],
                        "worst_cortex_roi": worst_ctx_name,
                    }
                )
                if locus == "centroid":
                    spillover_h5[m][m_idx, s_idx, :] = sc["deep_fpr"]
                    inj_db_mean_h5[m][m_idx, s_idx] = sc["inj_db_mean"]
                    inj_targ_pow_h5[m][m_idx, s_idx, :] = rec_inj[m]["targ_power"][:, n_ctx_labels + s_idx]
                    inj_db_h5[m][m_idx, s_idx, :] = rec_inj[m]["db"][:, n_ctx_labels + s_idx]
            del rec_inj, y_deep_band

    elapsed_s = float(time.perf_counter() - t_start)
    osc_dir = Path(out_dir) / "osc"
    json_path = osc_dir / f"sub-{subject}_proc-{stream}_band-{band}_osc.json"
    h5_path = osc_dir / f"sub-{subject}_proc-{stream}_band-{band}_osc.h5"

    json_payload = {
        **provenance_metadata(),
        "subject": subject,
        "stream": stream,
        "band": band,
        "seed": int(seed),
        "rank": int(rank),
        "sfreq": sfreq,
        "n_sim": int(n_sim),
        "n_null_blocks": int(n_null_blocks),
        "n_trials_per_block": n_trials,
        "n_null_trials": int(n_null_blocks) * n_trials,
        "snr_rec": float(snr_rec),
        "scale_ctx_blocks": scale_ctx_blocks,
        "lcmv_imag_ratio_null_max": float(max(lcmv_imag_ratios_null)),
        "emptyroom": assets["er_meta"],
        "structures": list(VOLUME_LABELS),
        "centroids_head_m": centroids_head_m.tolist(),
        "null": null_summary_json,
        "injections": injection_records,
        "elapsed_s": round(elapsed_s, 3),
    }
    _atomic_write_json(json_path, json_payload)

    def _write_h5(handle: h5py.File) -> None:
        handle.attrs.update(
            {
                "subject": subject,
                "stream": stream,
                "band": band,
                "seed": int(seed),
                "rank": int(rank),
                "snr_rec": float(snr_rec),
                "n_null_blocks": int(n_null_blocks),
                "n_trials_per_block": n_trials,
                "elapsed_s": elapsed_s,
                **provenance_metadata(hdf5=True),
            }
        )
        handle.create_dataset("structures", data=np.array(VOLUME_LABELS, dtype="S"))
        handle.create_dataset("moments_nam", data=np.array(DEEP_VAL_MOMENTS_NAM, dtype=np.float64))
        handle.create_dataset("centroids_head_m", data=centroids_head_m)
        for m in _OSC_METHODS:
            grp = handle.create_group(m)
            grp.create_dataset("null_deep_base_power", data=null_pooled[m]["base_power"][:, n_ctx_labels:])
            grp.create_dataset("null_deep_targ_power", data=null_pooled[m]["targ_power"][:, n_ctx_labels:])
            grp.create_dataset("null_deep_db", data=null_pooled[m]["db"][:, n_ctx_labels:])
            grp.create_dataset("null_ctx_db_mean", data=null_pooled[m]["db"][:, :n_ctx_labels].mean(axis=0))
            grp.create_dataset("null_b0_deep_db_mean", data=block0_db_mean[m][n_ctx_labels:])
            grp.create_dataset("tau_pow_deep", data=null_pooled[m]["tau_pow"][n_ctx_labels:])
            grp.create_dataset("tau_db_deep", data=null_pooled[m]["tau_db"][n_ctx_labels:])
            grp.create_dataset("ctf_weights", data=ctf_w[m])
            grp.create_dataset("spillover_fpr", data=spillover_h5[m])
            grp.create_dataset("inj_deep_db_mean", data=inj_db_mean_h5[m])
            grp.create_dataset("inj_deep_targ_power", data=inj_targ_pow_h5[m])
            grp.create_dataset("inj_deep_db", data=inj_db_h5[m])

    _atomic_write_hdf5(h5_path, _write_h5)

    return WorkflowResult(
        stage="deep_validation_osc",
        inputs=(assets["fwd_path"], assets["inv_path"], assets["noise_cov_path"]),
        outputs=(json_path, h5_path),
        settings={
            "subject": subject,
            "stream": stream,
            "band": band,
            "n_null_blocks": int(n_null_blocks),
            "elapsed_s": round(elapsed_s, 3),
        },
    )


# ---------------------------------------------------------------------------
# 14. simulate_button_press_evoked
# ---------------------------------------------------------------------------


def _real_button_press_sensor_rms(
    layout: DerivativeLayout,
    subject: str,
    stream: str,
    ch_names: Sequence[str],
    hand: str,
    tmin: float,
    tmax: float,
) -> float:
    """Measure the participant's real enter-lock sensor evoked RMS for the chosen hand."""
    candidate_paths: list[Path] = []
    primary = layout.evoked_sensors(
        subject=subject, run="1", condition="Fast", stream=stream, lock="enter",
    )
    if primary.is_file():
        candidate_paths.append(primary)
    meg_dir = primary.parent
    if meg_dir.is_dir():
        for extra in sorted(meg_dir.glob(f"sub-{subject}_*_proc-{stream}_desc-*enter_ave.fif")):
            if extra not in candidate_paths:
                candidate_paths.append(extra)
    if not candidate_paths:
        raise FileNotFoundError(
            f"No sensor evoked files (*enter_ave.fif) found for {subject} {stream} in {meg_dir}"
        )

    suffix = f"-{hand}"
    weighted_sum: np.ndarray | None = None
    total_nave = 0.0
    for path in candidate_paths:
        evokeds = mne.read_evokeds(path, verbose=False)
        for ev in evokeds:
            if not ev.comment.endswith(suffix):
                continue
            ev_sel = ev.copy().pick(list(ch_names)).crop(tmin=tmin, tmax=tmax)
            nave = max(float(ev_sel.nave), 1.0)
            if weighted_sum is None:
                weighted_sum = nave * ev_sel.data.astype(np.float64)
            elif ev_sel.data.shape == weighted_sum.shape:
                weighted_sum += nave * ev_sel.data.astype(np.float64)
            total_nave += nave
        if total_nave > 0.0:
            break

    if weighted_sum is None or total_nave <= 0.0:
        raise ValueError(f"No {hand}-hand enter-lock sensor evokeds found for {subject} {stream}")
    real_avg = weighted_sum / total_nave
    return float(np.sqrt(np.mean(real_avg * real_avg)))


def simulate_button_press_evoked(
    layout: DerivativeLayout,
    subject: str,
    stream: str,
    fwd_clean: mne.Forward,
    fwd_ctx_mag: mne.Forward,
    labels: list[mne.Label],
    er_clean: np.ndarray,
    sim_info: mne.Info,
    hand: str,
    rng: np.random.Generator,
) -> tuple[mne.EvokedArray, int, dict[str, Any]]:
    """Simulate a trial-averaged cortical button-press evoked response ([-0.2, +0.3] s) + averaged empty-room noise."""
    if hand not in ("right", "left"):
        raise ValueError(f"hand must be 'right' or 'left', got {hand!r}")
    _ = (fwd_clean, rng)  # Retained in signature for caller symmetry.

    erp_path = require_file(
        layout.evoked(subject=subject, stream=stream, lock="enter", space="HCPMMP1"),
        purpose=f"{subject} {stream} enter HCP-MMP1 ERP",
    )
    with h5py.File(erp_path, "r") as handle:
        conditions = [_decode_str(c) for c in handle["conditions"][:]]
        n_trials = np.asarray(handle["n_trials"][:], dtype=np.float64)
        times = np.asarray(handle["times"][:], dtype=np.float64)
        t_mask = (times >= -0.2 - 1e-6) & (times <= 0.3 + 1e-6)
        t_win = times[t_mask]
        if t_win.size == 0:
            raise ValueError(f"Empty [-0.2, +0.3] s window in {erp_path}")
        cond_idx = [i for i, c in enumerate(conditions) if c.endswith(f"-{hand}")]
        if not cond_idx:
            raise ValueError(f"No {hand}-hand conditions in {erp_path}")
        erp_sub = np.asarray(handle["erp"][cond_idx, :360, :][:, :, t_mask], dtype=np.float64)
        weights = n_trials[cond_idx]

    valid = np.isfinite(erp_sub) & (weights[:, None, None] > 0.0)
    w_arr = np.where(valid, weights[:, None, None], 0.0)
    denom = w_arr.sum(axis=0)
    ctx_erp = np.zeros((360, t_win.size), dtype=np.float64)
    np.divide(
        np.where(valid, erp_sub * w_arr, 0.0).sum(axis=0),
        denom,
        out=ctx_erp,
        where=denom > 0.0,
    )

    active_labels: list[mne.Label] = []
    scaled_rows: list[np.ndarray] = []
    for idx, label in enumerate(labels):
        hemi = 0 if label.hemi == "lh" else 1
        n_vert = int(np.isin(fwd_ctx_mag["src"][hemi]["vertno"], label.vertices).sum())
        if n_vert == 0:
            continue
        active_labels.append(label)
        scaled_rows.append(ctx_erp[idx] / float(n_vert))

    if not active_labels:
        raise ValueError("No active cortical labels available for button-press evoked simulation")

    sfreq = float(sim_info["sfreq"])
    n_win = int(t_win.size)
    stc_ctx = mne.simulation.simulate_stc(
        fwd_ctx_mag["src"],
        active_labels,
        np.vstack(scaled_rows),
        tmin=float(t_win[0]),
        tstep=1.0 / sfreq,
    )
    ev_ctx = mne.simulation.simulate_evoked(
        fwd_ctx_mag, stc_ctx, sim_info, cov=None, verbose=False,
    )
    ctx_data = ev_ctx.data[:, :n_win].astype(np.float64, copy=True)

    n_seg = min(100, int(er_clean.shape[1]) // n_win)
    if n_seg < 1:
        raise ValueError(f"Empty-room recording ({er_clean.shape[1]} samples) shorter than window ({n_win})")
    er_avg = er_clean[:, : n_seg * n_win].reshape(er_clean.shape[0], n_seg, n_win).mean(axis=1)

    real_rms = _real_button_press_sensor_rms(
        layout, subject, stream, sim_info["ch_names"], hand, float(t_win[0]), float(t_win[-1]),
    )
    rms_ctx = float(np.sqrt(np.mean(ctx_data * ctx_data)))
    rms_er = float(np.sqrt(np.mean(er_avg * er_avg)))
    target_ctx_rms = float(np.sqrt(max(real_rms * real_rms - rms_er * rms_er, 0.01 * real_rms * real_rms)))
    scale = float(target_ctx_rms / rms_ctx) if rms_ctx > 0.0 else 0.0

    ev_data = scale * ctx_data + er_avg
    ev_null = mne.EvokedArray(
        ev_data,
        sim_info.copy(),
        tmin=float(t_win[0]),
        nave=int(n_seg),
        comment=f"null-{hand}",
        verbose=False,
    )
    meta = {
        "hand": hand,
        "n_seg": int(n_seg),
        "n_times": n_win,
        "tmin_s": float(t_win[0]),
        "tmax_s": float(t_win[-1]),
        "real_sensor_rms": real_rms,
        "er_avg_rms": rms_er,
        "ctx_scale": scale,
        "total_sensor_rms": float(np.sqrt(np.mean(ev_data * ev_data))),
    }
    return ev_null, int(n_seg), meta


# ---------------------------------------------------------------------------
# 15. run_gamma_map_subject (S1, S4 — descriptive only)
# ---------------------------------------------------------------------------


class _MneLogCapture(logging.Handler):
    """Capture MNE INFO log records during a single gamma_map call."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


_GMAP_ITER_RE = re.compile(r"Iteration:\s*(\d+).*?convergence:\s*([0-9.eE+-]+)")


def _run_gamma_map_call(
    evoked: mne.EvokedArray,
    fwd_clean: mne.Forward,
    cov_scaled: mne.Covariance,
    rank: int,
    alpha: float,
    structures: dict[str, np.ndarray],
    all_rr: np.ndarray,
    n_cortex: int,
    *,
    target_struct_idx: int | None = None,
    pos_head: np.ndarray | None = None,
) -> dict[str, Any]:
    """Execute one MNE 1.13.2-default Gamma-MAP call with convergence logging and S4 scoring."""
    mne_logger = logging.getLogger("mne")
    prev_level = mne_logger.level
    handler = _MneLogCapture()
    mne_logger.addHandler(handler)
    if prev_level == logging.NOTSET or prev_level > logging.INFO:
        mne_logger.setLevel(logging.INFO)

    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stc = mne.inverse_sparse.gamma_map(
                evoked,
                fwd_clean,
                cov_scaled,
                alpha=float(alpha),
                loose=LOOSE,
                depth=DEPTH,
                xyz_same_gamma=True,
                maxit=int(GAMMA_MAP_DEFAULTS["maxit"]),
                tol=float(GAMMA_MAP_DEFAULTS["tol"]),
                update_mode=int(GAMMA_MAP_DEFAULTS["update_mode"]),
                pca=True,
                rank={"mag": int(rank)},
                pick_ori=None,
                return_residual=False,
                return_as_dipoles=False,
                verbose="INFO",
            )
    finally:
        mne_logger.removeHandler(handler)
        mne_logger.setLevel(prev_level)
    elapsed_s = float(time.perf_counter() - t0)

    n_iterations = 0
    final_err = float("nan")
    converged_msg = False
    for msg in handler.messages:
        match = _GMAP_ITER_RE.search(msg)
        if match:
            n_iterations = int(match.group(1))
            final_err = float(match.group(2))
        if "convergence reached" in msg.lower():
            converged_msg = True

    warnings_captured = [str(w.message) for w in caught]
    if not np.isfinite(final_err):
        final_err = 0.0 if converged_msg else float(GAMMA_MAP_DEFAULTS["tol"]) * 10.0
    converged = bool(converged_msg or (final_err <= float(GAMMA_MAP_DEFAULTS["tol"]) and n_iterations > 0))

    # Score active vertices and 17-structure energies (S4).
    data = np.asarray(stc.data, dtype=np.float64)
    vert_energy = np.sum(data * data, axis=tuple(range(1, data.ndim)))
    total_energy = float(np.sum(vert_energy))

    lh_v, rh_v, vol_v = stc.vertices[0], stc.vertices[1], stc.vertices[2]
    n_act_lh = int(len(lh_v))
    n_act_rh = int(len(rh_v))
    n_act_ctx = n_act_lh + n_act_rh
    n_act_vol = int(len(vol_v))

    src = fwd_clean["src"]
    lh_map = {int(v): i for i, v in enumerate(src[0]["vertno"])}
    rh_map = {int(v): int(src[0]["nuse"]) + i for i, v in enumerate(src[1]["vertno"])}
    vol_map = {int(v): i for i, v in enumerate(src[2]["vertno"])}

    vol_to_struct = np.full(int(src[2]["nuse"]), -1, dtype=int)
    for s_idx, name in enumerate(VOLUME_LABELS):
        vol_to_struct[structures[name]] = s_idx

    struct_energies = np.zeros(len(VOLUME_LABELS), dtype=np.float64)
    for k, vno in enumerate(vol_v):
        u = vol_map.get(int(vno), -1)
        if u >= 0:
            s_idx = int(vol_to_struct[u])
            if s_idx >= 0:
                struct_energies[s_idx] += float(vert_energy[n_act_ctx + k])

    dle_all_mm: float | None = None
    dle_vol_mm: float | None = None
    active_in_target: bool | None = None

    if pos_head is not None and target_struct_idx is not None:
        pos = np.asarray(pos_head, dtype=np.float64)
        active_global_idx = (
            [lh_map[int(v)] for v in lh_v]
            + [rh_map[int(v)] for v in rh_v]
            + [int(n_cortex) + vol_map[int(v)] for v in vol_v]
        )
        if active_global_idx:
            best_all = active_global_idx[int(np.argmax(vert_energy))]
            dle_all_mm = float(1000.0 * np.linalg.norm(all_rr[best_all] - pos))
        else:
            dle_all_mm = float("nan")
        if n_act_vol > 0:
            vol_energies = vert_energy[n_act_ctx:]
            best_vol_vno = int(vol_v[int(np.argmax(vol_energies))])
            best_vol_global = int(n_cortex) + vol_map[best_vol_vno]
            dle_vol_mm = float(1000.0 * np.linalg.norm(all_rr[best_vol_global] - pos))
        else:
            # Explicitly allowed NaN per Section 4.3 when no volume vertex is active.
            dle_vol_mm = float("nan")
        active_in_target = bool(struct_energies[int(target_struct_idx)] > 0.0)

    return {
        "converged": converged,
        "n_iterations": int(n_iterations),
        "final_convergence_err": float(final_err),
        "warnings_captured": warnings_captured,
        "elapsed_s": round(elapsed_s, 3),
        "n_active_cortex": n_act_ctx,
        "n_active_volume": n_act_vol,
        "total_energy": total_energy,
        "structure_energies": struct_energies.tolist(),
        "dle_all_mm": dle_all_mm,
        "dle_vol_mm": dle_vol_mm,
        "active_in_target": active_in_target,
    }


def _simulate_deep_evoked_transient(
    sim_info: mne.Info,
    fwd_mag: mne.Forward,
    vert_in_vol: int,
    ori_unit: np.ndarray,
    moment_nam: float,
    times: np.ndarray,
) -> mne.EvokedArray:
    """Project a 50 ms FWHM Gaussian deep dipole transient peaking at t=0 through M G."""
    sigma = 0.050 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    pulse = (float(moment_nam) * 1e-9) * np.exp(-0.5 * (times / sigma) ** 2)
    vol_vertno = int(fwd_mag["src"][2]["vertno"][int(vert_in_vol)])
    vertices = [
        np.array([], dtype=int),
        np.array([], dtype=int),
        np.array([vol_vertno], dtype=int),
    ]
    vec_data = (ori_unit[:, None] * pulse[None, :])[None, :, :]
    stc_deep = mne.MixedVectorSourceEstimate(
        vec_data,
        vertices=vertices,
        tmin=float(times[0]),
        tstep=1.0 / float(sim_info["sfreq"]),
    )
    return mne.simulation.simulate_evoked(fwd_mag, stc_deep, sim_info, cov=None, verbose=False)


def run_gamma_map_subject(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    out_dir: str | Path,
    seed: int = 20261206,
) -> WorkflowResult:
    """Execute all 83 descriptive Gamma-MAP calls at MNE 1.13.2 defaults for one (subject, stream)."""
    t_start = time.perf_counter()
    assets = _load_subject_run1_assets(project, subject, stream, band=None)
    layout: DerivativeLayout = assets["layout"]
    sim_info: mne.Info = assets["sim_info"]
    fwd: mne.Forward = assets["fwd"]
    fwd_clean: mne.Forward = assets["fwd_clean"]
    fwd_ctx_mag: mne.Forward = assets["fwd_ctx_mag"]
    mag_names: list[str] = assets["mag_names"]
    n_cortex: int = assets["n_cortex"]
    operator: np.ndarray = assets["operator"]
    rank: int = assets["rank"]
    labels: list[mne.Label] = assets["labels"]
    structures: dict[str, np.ndarray] = assets["structures"]
    er_clean: np.ndarray = assets["er_clean"]
    del assets["raw_real"], assets["er_clean_raw"]

    cov_path = require_file(
        layout.source_models(subject=subject)["cov"],
        purpose=f"{subject} broadband empty-room noise covariance",
    )
    cov_broad = mne.read_cov(cov_path, verbose=False)
    cov_clean_base = cleaned_noise(sim_info, cov_broad, operator)
    fwd_mag = mne.pick_channels_forward(fwd_clean, mag_names, ordered=True, verbose=False)
    all_rr = np.asarray(fwd["source_rr"], dtype=np.float64)

    # Simulate right-hand and left-hand button-press null evokeds
    ev_null_by_hand: dict[str, mne.EvokedArray] = {}
    cov_by_hand: dict[str, mne.Covariance] = {}
    ev_meta_by_hand: dict[str, dict[str, Any]] = {}
    for hand in ("right", "left"):
        ev_null, n_seg, ev_meta = simulate_button_press_evoked(
            layout,
            subject,
            stream,
            fwd_clean,
            fwd_ctx_mag,
            labels,
            er_clean,
            sim_info,
            hand,
            _child_rng(seed, subject, stream, "gmap_evoked", hand),
        )
        cov_scaled = cov_clean_base.copy()
        cov_scaled["data"] = cov_scaled["data"] / float(n_seg)
        ev_null_by_hand[hand] = ev_null
        cov_by_hand[hand] = cov_scaled
        ev_meta_by_hand[hand] = ev_meta

    # Schedule exact 83 calls:
    # - alpha=0.5 (74 calls): right null + 17x4 right injected + left null + 4 left Left-Cerebellum-Cortex
    # - alpha=1.0 (9 calls): right null + 4 Right-Cerebellum-Cortex + 4 Left-Cerebellum-Cortex on right bg
    call_plan: list[tuple[float, str, str | None, float]] = [
        (0.5, "right", None, 0.0),
        *[
            (0.5, "right", name, moment)
            for name in TIERED_STRUCTURES
            for moment in DEEP_VAL_MOMENTS_NAM
        ],
        (0.5, "left", None, 0.0),
        *[(0.5, "left", "Left-Cerebellum-Cortex", moment) for moment in DEEP_VAL_MOMENTS_NAM],
        (1.0, "right", None, 0.0),
        *[(1.0, "right", "Right-Cerebellum-Cortex", moment) for moment in DEEP_VAL_MOMENTS_NAM],
        *[(1.0, "right", "Left-Cerebellum-Cortex", moment) for moment in DEEP_VAL_MOMENTS_NAM],
    ]

    # Pre-draw deterministic orientations per (hand, structure)
    ori_cache: dict[tuple[str, str], np.ndarray] = {}
    dipole_cache: dict[str, tuple[int, np.ndarray]] = {}
    calls: list[dict[str, Any]] = []

    for alpha, hand, struct_name, moment_nam in call_plan:
        ev_null = ev_null_by_hand[hand]
        cov_scaled = cov_by_hand[hand]
        if struct_name is None:
            res = _run_gamma_map_call(
                ev_null,
                fwd_clean,
                cov_scaled,
                rank,
                alpha,
                structures,
                all_rr,
                n_cortex,
            )
            calls.append(
                {
                    "kind": "null",
                    "hand": hand,
                    "alpha": float(alpha),
                    "structure": "null",
                    "moment_nam": 0.0,
                    **res,
                }
            )
        else:
            if struct_name not in dipole_cache:
                dipole_cache[struct_name] = select_deep_dipole(fwd, structures, struct_name, locus="centroid")
            vert_in_vol, pos_head = dipole_cache[struct_name]
            ori_key = (hand, struct_name)
            if ori_key not in ori_cache:
                ori_cache[ori_key] = _random_unit_vector(
                    _child_rng(seed, subject, stream, "gmap_ori", hand, struct_name)
                )
            ori_unit = ori_cache[ori_key]
            ev_deep = _simulate_deep_evoked_transient(
                sim_info, fwd_mag, vert_in_vol, ori_unit, moment_nam, ev_null.times,
            )
            ev_inj = mne.EvokedArray(
                ev_null.data + ev_deep.data[:, : ev_null.data.shape[1]],
                sim_info.copy(),
                tmin=float(ev_null.times[0]),
                nave=int(ev_null.nave),
                comment=f"{hand}-{struct_name}-{moment_nam:g}nAm",
                verbose=False,
            )
            s_idx = VOLUME_LABELS.index(struct_name)
            res = _run_gamma_map_call(
                ev_inj,
                fwd_clean,
                cov_scaled,
                rank,
                alpha,
                structures,
                all_rr,
                n_cortex,
                target_struct_idx=s_idx,
                pos_head=pos_head,
            )
            calls.append(
                {
                    "kind": "injected",
                    "hand": hand,
                    "alpha": float(alpha),
                    "structure": struct_name,
                    "moment_nam": float(moment_nam),
                    "vert_in_vol": int(vert_in_vol),
                    "pos_head_m": pos_head.tolist(),
                    "ori_unit": ori_unit.tolist(),
                    **res,
                }
            )

    elapsed_s = float(time.perf_counter() - t_start)
    gmap_dir = Path(out_dir) / "gmap"
    json_path = gmap_dir / f"sub-{subject}_proc-{stream}_gmap.json"
    payload = {
        **provenance_metadata(),
        "descriptive_only": True,
        "subject": subject,
        "stream": stream,
        "seed": int(seed),
        "rank": int(rank),
        "gamma_map_defaults": dict(GAMMA_MAP_DEFAULTS),
        "alphas": list(GAMMA_MAP_ALPHAS),
        "structures": list(VOLUME_LABELS),
        "evoked_meta": ev_meta_by_hand,
        "n_calls": len(calls),
        "calls": calls,
        "elapsed_s": round(elapsed_s, 3),
    }
    _atomic_write_json(json_path, payload)

    return WorkflowResult(
        stage="deep_validation_gmap",
        inputs=(assets["fwd_path"], cov_path),
        outputs=(json_path,),
        settings={
            "subject": subject,
            "stream": stream,
            "n_calls": len(calls),
            "elapsed_s": round(elapsed_s, 3),
        },
    )


# ---------------------------------------------------------------------------
# 16. run_omitted_and_nearest_controls (Sections 5.1 & 5.2)
# ---------------------------------------------------------------------------


def _build_omitted_structure_forward(
    sim_info: mne.Info,
    anatomy: str,
    subjects_dir: Path,
    bem: mne.bem.ConductorModel,
    trans_path: Path,
    omitted_name: str,
    operator: np.ndarray,
) -> tuple[mne.Forward, int, np.ndarray]:
    """Build a temporary volume forward for an omitted aseg structure and pick its centroid vertex."""
    vol_src = mne.setup_volume_source_space(
        anatomy,
        pos=5.0,
        mri="aseg.mgz",
        bem=bem,
        volume_label=omitted_name,
        subjects_dir=subjects_dir,
        single_volume=True,
        add_interpolator=False,
        verbose=False,
    )
    fwd_omit = mne.make_forward_solution(
        sim_info,
        trans=str(trans_path),
        src=vol_src,
        bem=bem,
        meg=True,
        eeg=False,
        mindist=MINDIST_MM,
        verbose=False,
    )
    if fwd_omit["nsource"] == 0:
        fwd_omit = mne.make_forward_solution(
            sim_info,
            trans=str(trans_path),
            src=vol_src,
            bem=bem,
            meg=True,
            eeg=False,
            mindist=0.0,
            verbose=False,
        )
    fwd_omit_clean = cleaned_forward(sim_info, fwd_omit, operator)
    rr = np.asarray(fwd_omit_clean["source_rr"], dtype=np.float64)
    centroid = rr.mean(axis=0)
    best_idx = int(np.argmin(np.linalg.norm(rr - centroid, axis=1)))
    return fwd_omit_clean, best_idx, rr[best_idx].copy()


def _simulate_vol_only_injection_raw(
    sim_info: mne.Info,
    fwd_vol_clean: mne.Forward,
    vert_idx: int,
    ori_unit: np.ndarray,
    moment_nam: float,
    band: str,
    n_times: int,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    rng: np.random.Generator,
) -> mne.io.RawArray:
    """Project a single-vertex burst through a 1-space volume forward."""
    sfreq = float(sim_info["sfreq"])
    f0 = _BURST_FREQ_HZ[band]
    moment_am = float(moment_nam) * 1e-9
    win_deep = _tukey_envelope(targ_len, int(round(0.1 * sfreq)))
    t_win = np.arange(targ_len, dtype=np.float64) / sfreq

    scalar_wave = np.zeros(int(n_times), dtype=np.float64)
    for onset in onsets:
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        t0 = int(onset) + base_len
        t1 = t0 + targ_len
        scalar_wave[t0:t1] = moment_am * win_deep * np.sin(2.0 * np.pi * f0 * t_win + phi)

    vertno = int(fwd_vol_clean["src"][0]["vertno"][int(vert_idx)])
    vec_data = (ori_unit[:, None] * scalar_wave[None, :])[None, :, :]
    stc = mne.VolVectorSourceEstimate(
        vec_data,
        vertices=[np.array([vertno], dtype=int)],
        tmin=0.0,
        tstep=1.0 / sfreq,
    )
    fwd_mag = mne.pick_channels_forward(fwd_vol_clean, sim_info["ch_names"], ordered=True, verbose=False)
    return mne.apply_forward_raw(fwd_mag, stc, sim_info, verbose=False)


def _simulate_single_cortex_vertex_raw(
    sim_info: mne.Info,
    fwd_ctx_mag: mne.Forward,
    ctx_vert_global: int,
    moment_nam: float,
    band: str,
    n_times: int,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    rng: np.random.Generator,
) -> mne.io.RawArray:
    """Project a single cortical surface-normal burst through M G_ctx."""
    sfreq = float(sim_info["sfreq"])
    f0 = _BURST_FREQ_HZ[band]
    moment_am = float(moment_nam) * 1e-9
    win_deep = _tukey_envelope(targ_len, int(round(0.1 * sfreq)))
    t_win = np.arange(targ_len, dtype=np.float64) / sfreq

    scalar_wave = np.zeros(int(n_times), dtype=np.float64)
    for onset in onsets:
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        t0 = int(onset) + base_len
        t1 = t0 + targ_len
        scalar_wave[t0:t1] = moment_am * win_deep * np.sin(2.0 * np.pi * f0 * t_win + phi)

    n_left = int(fwd_ctx_mag["src"][0]["nuse"])
    if ctx_vert_global < n_left:
        vno = int(fwd_ctx_mag["src"][0]["vertno"][ctx_vert_global])
        vertices = [np.array([vno], dtype=int), np.array([], dtype=int)]
    else:
        vno = int(fwd_ctx_mag["src"][1]["vertno"][ctx_vert_global - n_left])
        vertices = [np.array([], dtype=int), np.array([vno], dtype=int)]
    stc = mne.SourceEstimate(
        scalar_wave[None, :],
        vertices=vertices,
        tmin=0.0,
        tstep=1.0 / sfreq,
    )
    return mne.apply_forward_raw(fwd_ctx_mag, stc, sim_info, verbose=False)


def run_omitted_and_nearest_controls(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    seed: int = 20261206,
) -> WorkflowResult:
    """Run Section 5.1 omitted-structure and Section 5.2 nearest-cortex controls at 20 nAm."""
    t_start = time.perf_counter()
    assets = _load_subject_run1_assets(project, subject, stream, band=band)
    layout: DerivativeLayout = assets["layout"]
    subjects_dir: Path = assets["subjects_dir"]
    sim_info: mne.Info = assets["sim_info"]
    fwd: mne.Forward = assets["fwd"]
    fwd_clean: mne.Forward = assets["fwd_clean"]
    fwd_ctx_mag: mne.Forward = assets["fwd_ctx_mag"]
    inv_names: list[str] = assets["inv_names"]
    mag_names: list[str] = assets["mag_names"]
    k_inv: np.ndarray = assets["k_inv"]
    n_cortex: int = assets["n_cortex"]
    n_vol: int = assets["n_vol"]
    operator: np.ndarray = assets["operator"]
    rank: int = assets["rank"]
    labels: list[mne.Label] = assets["labels"]
    structures: dict[str, np.ndarray] = assets["structures"]
    avg_mat = assets["avg_mat"]
    er_clean: np.ndarray = assets["er_clean"]
    band_noise_cov: mne.Covariance = assets["band_noise_cov"]
    snr_rec: float = assets["snr_rec"]
    del assets["raw_real"], assets["er_clean_raw"]

    bem_path = require_file(
        layout.source_models(subject=subject)["bem"],
        purpose=f"{subject} BEM solution",
    )
    trans_path = require_file(
        layout.trans(subject=subject, run="1", condition="Fast"),
        purpose=f"{subject} Fast run 1 transform",
    )
    bem = mne.read_bem_solution(bem_path, verbose=False)

    w_base, w_targ = cortical_task_weights(layout, subject, stream, band)
    sfreq = float(sim_info["sfreq"])
    n_sim = min(int(round(64.0 * sfreq)), int(er_clean.shape[1]))
    hl = half_length(sfreq, band)
    onsets, base_len, targ_len = make_trial_grid(sfreq, n_sim, hl, DEFAULT_N_TRIALS_PER_BLOCK)
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    all_rr = np.asarray(fwd["source_rr"], dtype=np.float64)
    n_ctx_labels = len(labels)

    # Generate the same 5 null blocks so tau_pow and Block 0 match Part (a).
    null_targ: dict[str, list[np.ndarray]] = {m: [] for m in _OSC_METHODS}
    null_db: dict[str, list[np.ndarray]] = {m: [] for m in _OSC_METHODS}
    block0_full: dict[str, np.ndarray] = {}
    block0_db_mean: dict[str, np.ndarray] = {}
    y_null_0: np.ndarray | None = None
    y_null_0_band: np.ndarray | None = None

    for b in range(DEFAULT_N_NULL_BLOCKS):
        er_seg = _emptyroom_block_segment(er_clean, n_sim, b, DEFAULT_N_NULL_BLOCKS)
        raw_null_b, _ = simulate_cortical_null_raw(
            sim_info, fwd_ctx_mag, labels, w_base, w_targ, er_seg, snr_rec, band,
            onsets, base_len, targ_len, _child_rng(seed, subject, stream, band, "null", b),
        )
        rec_b = reconstruct_oscillatory(
            raw_null_b, band, inv_names, k_inv, n_vol, fwd, band_noise_cov,
            operator, rank, avg_mat, onsets, base_len, targ_len,
        )
        for m in _OSC_METHODS:
            null_targ[m].append(rec_b[m]["targ_power"])
            null_db[m].append(rec_b[m]["db"])
        if b == 0:
            y_null_0 = raw_null_b.get_data()
            y_null_0_band = band_passed(raw_null_b, band, n_jobs=1).get_data(picks=mag_names)
            for m in _OSC_METHODS:
                block0_full[m] = rec_b[m]["full_targ_power"]
                block0_db_mean[m] = rec_b[m]["db"].mean(axis=0)
        del raw_null_b, rec_b

    assert y_null_0 is not None and y_null_0_band is not None
    null_pooled: dict[str, dict[str, Any]] = {}
    for m in _OSC_METHODS:
        tp = np.vstack(null_targ[m])
        db = np.vstack(null_db[m])
        null_pooled[m] = {
            "targ_power": tp,
            "db": db,
            "full_targ_power": block0_full[m],
            "tau_pow": np.percentile(tp, 95.0, axis=0),
            "n_ctx_labels": n_ctx_labels,
        }

    vol_to_struct = np.full(n_vol, -1, dtype=int)
    for s_idx, name in enumerate(VOLUME_LABELS):
        vol_to_struct[structures[name]] = s_idx

    # Section 5.1: Omitted-structure controls
    omitted_records: list[dict[str, Any]] = []
    for omitted_name in OMITTED_CONTROL_STRUCTURES:
        fwd_omit_clean, vert_idx, pos_omit = _build_omitted_structure_forward(
            sim_info, assets["anatomy"], subjects_dir, bem, trans_path, omitted_name, operator,
        )
        ori_unit = _random_unit_vector(_child_rng(seed, subject, stream, band, "omitted_ori", omitted_name))
        raw_omit = _simulate_vol_only_injection_raw(
            sim_info, fwd_omit_clean, vert_idx, ori_unit, BENCHMARK_MOMENT_NAM, band,
            n_sim, onsets, base_len, targ_len,
            _child_rng(seed, subject, stream, band, "omitted_wave", omitted_name),
        )
        raw_inj = mne.io.RawArray(y_null_0 + raw_omit.get_data(), sim_info.copy(), verbose=False)
        rec_inj = reconstruct_oscillatory(
            raw_inj, band, inv_names, k_inv, n_vol, fwd, band_noise_cov,
            operator, rank, avg_mat, onsets, base_len, targ_len,
        )
        del raw_omit, raw_inj

        for m in _OSC_METHODS:
            tau = null_pooled[m]["tau_pow"]
            inj_pow = rec_inj[m]["targ_power"]
            inj_db = rec_inj[m]["db"]
            fpr_deep = np.mean(inj_pow[:, n_ctx_labels:] > tau[None, n_ctx_labels:], axis=0)
            db_mean_deep = np.mean(inj_db[:, n_ctx_labels:], axis=0)

            excess = rec_inj[m]["full_targ_power"] - null_pooled[m]["full_targ_power"]
            v_peak = int(np.argmax(excess))
            dle_mm = float(1000.0 * np.linalg.norm(all_rr[v_peak] - pos_omit))
            peak_in_cortex = bool(v_peak < n_cortex)
            peak_vol_idx = int(np.argmax(excess[n_cortex:]))
            peak_deep_struct = (
                VOLUME_LABELS[int(vol_to_struct[peak_vol_idx])]
                if vol_to_struct[peak_vol_idx] >= 0
                else "unassigned"
            )
            global_peak_struct = (
                "cortex"
                if peak_in_cortex
                else (
                    VOLUME_LABELS[int(vol_to_struct[v_peak - n_cortex])]
                    if vol_to_struct[v_peak - n_cortex] >= 0
                    else "unassigned"
                )
            )
            omitted_records.append(
                {
                    "control_type": "omitted_structure",
                    "injected_locus": omitted_name,
                    "method": m,
                    "moment_nam": BENCHMARK_MOMENT_NAM,
                    "pos_head_m": pos_omit.tolist(),
                    "ori_unit": ori_unit.tolist(),
                    "dle_excess_mm": dle_mm,
                    "peak_in_cortex": peak_in_cortex,
                    "global_peak_structure": global_peak_struct,
                    "peak_deep_structure": peak_deep_struct,
                    "fpr_by_structure": {
                        VOLUME_LABELS[i]: float(fpr_deep[i]) for i in range(len(VOLUME_LABELS))
                    },
                    "db_mean_by_structure": {
                        VOLUME_LABELS[i]: float(db_mean_deep[i]) for i in range(len(VOLUME_LABELS))
                    },
                }
            )
        del rec_inj

    # Section 5.2: Nearest-cortex confusion controls (vs true deep injection)
    nearest_records: list[dict[str, Any]] = []
    for target_name in NEAREST_CORTEX_TARGETS:
        s_idx = VOLUME_LABELS.index(target_name)
        vert_in_vol, pos_deep = select_deep_dipole(fwd, structures, target_name, locus="centroid")
        ctx_dists = np.linalg.norm(all_rr[:n_cortex] - pos_deep[None, :], axis=1)
        v_ctx_near = int(np.argmin(ctx_dists))
        nearest_dist_mm = float(1000.0 * ctx_dists[v_ctx_near])
        pos_ctx_near = all_rr[v_ctx_near].copy()

        # (i) Nearest cortical vertex injection (surface-normal, 20 nAm)
        raw_ctx_near = _simulate_single_cortex_vertex_raw(
            sim_info, fwd_ctx_mag, v_ctx_near, BENCHMARK_MOMENT_NAM, band,
            n_sim, onsets, base_len, targ_len,
            _child_rng(seed, subject, stream, band, "nearest_ctx_wave", target_name),
        )
        y_ctx_near_band = band_passed(raw_ctx_near, band, n_jobs=1).get_data(picks=mag_names)
        raw_inj_near = mne.io.RawArray(y_null_0 + raw_ctx_near.get_data(), sim_info.copy(), verbose=False)
        rec_near = reconstruct_oscillatory(
            raw_inj_near, band, inv_names, k_inv, n_vol, fwd, band_noise_cov,
            operator, rank, avg_mat, onsets, base_len, targ_len,
        )
        del raw_ctx_near, raw_inj_near

        # (ii) True deep injection at target_name centroid (20 nAm)
        ori_deep = _random_unit_vector(_child_rng(seed, subject, stream, band, target_name, "centroid", "ori"))
        raw_true = simulate_deep_injection_raw(
            sim_info, fwd_clean, vert_in_vol, ori_deep, BENCHMARK_MOMENT_NAM, band,
            n_sim, onsets, base_len, targ_len,
            _child_rng(seed, subject, stream, band, target_name, "centroid", BENCHMARK_MOMENT_NAM),
        )[0]
        y_true_band = band_passed(raw_true, band, n_jobs=1).get_data(picks=mag_names)
        raw_inj_true = mne.io.RawArray(y_null_0 + raw_true.get_data(), sim_info.copy(), verbose=False)
        rec_true = reconstruct_oscillatory(
            raw_inj_true, band, inv_names, k_inv, n_vol, fwd, band_noise_cov,
            operator, rank, avg_mat, onsets, base_len, targ_len,
        )
        del raw_true, raw_inj_true

        for m in _OSC_METHODS:
            sc_near = score_injection(
                null_pooled[m], rec_near[m], y_ctx_near_band, y_null_0_band,
                s_idx, pos_ctx_near, all_rr, n_cortex, structures[target_name], targ_idx,
                tau_pow=null_pooled[m]["tau_pow"],
            )
            sc_true = score_injection(
                null_pooled[m], rec_true[m], y_true_band, y_null_0_band,
                s_idx, pos_deep, all_rr, n_cortex, structures[target_name], targ_idx,
                tau_pow=null_pooled[m]["tau_pow"],
            )
            for ctype, locus_lbl, sc in (
                ("nearest_cortex", f"nearest_cortex_to_{target_name}", sc_near),
                ("nearest_cortex_true_deep", target_name, sc_true),
            ):
                nearest_records.append(
                    {
                        "control_type": ctype,
                        "injected_locus": locus_lbl,
                        "target_structure": target_name,
                        "method": m,
                        "moment_nam": BENCHMARK_MOMENT_NAM,
                        "nearest_cortex_dist_mm": nearest_dist_mm,
                        "inj_db_mean": sc["inj_db_mean"],
                        "null_b0_db_mean": float(block0_db_mean[m][n_ctx_labels + s_idx]),
                        "single_win_auc_pow": sc["single_win_auc_pow"],
                        "single_win_auc_db": sc["single_win_auc_db"],
                        "fpr_at_p95": float(sc["deep_fpr"][s_idx]),
                        "dle_excess_mm": sc["dle_excess_mm"],
                        "peak_in_target": sc["peak_in_target"],
                        "peak_in_cortex": sc["peak_in_cortex"],
                    }
                )
        del rec_near, rec_true, y_ctx_near_band, y_true_band

    elapsed_s = float(time.perf_counter() - t_start)
    ctrl_dir = Path(out_dir) / "ctrl"
    json_path = ctrl_dir / f"sub-{subject}_proc-{stream}_band-{band}_ctrl.json"
    payload = {
        **provenance_metadata(),
        "subject": subject,
        "stream": stream,
        "band": band,
        "seed": int(seed),
        "rank": int(rank),
        "snr_rec": float(snr_rec),
        "structures": list(VOLUME_LABELS),
        "omitted_controls": omitted_records,
        "nearest_cortex_controls": nearest_records,
        "elapsed_s": round(elapsed_s, 3),
    }
    _atomic_write_json(json_path, payload)

    return WorkflowResult(
        stage="deep_validation_ctrl",
        inputs=(assets["fwd_path"], assets["inv_path"], bem_path, trans_path),
        outputs=(json_path,),
        settings={"subject": subject, "stream": stream, "band": band, "elapsed_s": round(elapsed_s, 3)},
    )


# ---------------------------------------------------------------------------
# 17. perturb_fiducials_trans (Section 5.3 — Meyer et al. 2017)
# ---------------------------------------------------------------------------


def perturb_fiducials_trans(
    raw_info: mne.Info,
    trans: mne.transforms.Transform,
    sd_mm: float = 3.0,
    rng: np.random.Generator | None = None,
) -> tuple[mne.transforms.Transform, dict[str, float]]:
    """Displace LPA, Nasion, RPA independently by N(0, sd_mm^2) per axis and solve rigid Procrustes transform."""
    if rng is None:
        rng = np.random.default_rng()
    dig = raw_info.get("dig") or []
    fiducials: dict[int, np.ndarray] = {}
    for point in dig:
        if (
            point.get("kind") == FIFF.FIFFV_POINT_CARDINAL
            and point.get("coord_frame") == FIFF.FIFFV_COORD_HEAD
        ):
            ident = int(point["ident"])
            if ident in (FIFF.FIFFV_POINT_LPA, FIFF.FIFFV_POINT_NASION, FIFF.FIFFV_POINT_RPA):
                fiducials[ident] = np.asarray(point["r"], dtype=np.float64)

    required = (FIFF.FIFFV_POINT_LPA, FIFF.FIFFV_POINT_NASION, FIFF.FIFFV_POINT_RPA)
    missing = [ident for ident in required if ident not in fiducials]
    if missing:
        raise ValueError(f"Missing head-frame fiducials in raw_info['dig']: {missing}")

    p_orig = np.vstack([fiducials[ident] for ident in required])  # (3, 3) in meters
    sd_m = float(sd_mm) / 1000.0
    disp = rng.normal(0.0, sd_m, size=(3, 3))
    q_disp = p_orig + disp

    # Exact Kabsch / Procrustes SVD mapping Q (displaced) -> P (original), guaranteeing det(R) == +1.
    p_mean = p_orig.mean(axis=0)
    q_mean = q_disp.mean(axis=0)
    p_cent = p_orig - p_mean
    q_cent = q_disp - q_mean
    h_mat = q_cent.T @ p_cent
    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    rot = vt_mat.T @ u_mat.T
    if np.linalg.det(rot) < 0.0:
        vt_mat[-1, :] *= -1.0
        rot = vt_mat.T @ u_mat.T
    t_vec = p_mean - rot @ q_mean

    t_pert = np.eye(4, dtype=np.float64)
    t_pert[:3, :3] = rot
    t_pert[:3, 3] = t_vec

    composed = np.asarray(trans["trans"], dtype=np.float64) @ t_pert
    trans_pert = mne.transforms.Transform("head", "mri", composed)

    disp_mm = np.linalg.norm(disp, axis=1) * 1000.0
    cos_theta = float(np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0))
    rotation_deg = float(np.degrees(np.arccos(cos_theta)))
    metadata: dict[str, float] = {
        "sd_mm": float(sd_mm),
        "lpa_disp_mm": float(disp_mm[0]),
        "nasion_disp_mm": float(disp_mm[1]),
        "rpa_disp_mm": float(disp_mm[2]),
        "mean_disp_mm": float(np.mean(disp_mm)),
        "translation_mm": float(np.linalg.norm(t_vec) * 1000.0),
        "rotation_deg": rotation_deg,
        "det_r": float(np.linalg.det(rot)),
    }
    return trans_pert, metadata


# ---------------------------------------------------------------------------
# 18. run_coreg_perturbation (Section 5.3 — Criterion 5)
# ---------------------------------------------------------------------------


def run_coreg_perturbation(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    structures_to_test: Sequence[str],
    out_dir: str | Path,
    seed: int = 20261206,
    sd_mm: float = 3.0,
) -> WorkflowResult:
    """Simulate with Meyer fiducial-perturbed forward and reconstruct with unchanged production operators."""
    t_start = time.perf_counter()
    assets = _load_subject_run1_assets(project, subject, stream, band=band)
    layout: DerivativeLayout = assets["layout"]
    raw_real: mne.io.BaseRaw = assets["raw_real"]
    sim_info: mne.Info = assets["sim_info"]
    fwd: mne.Forward = assets["fwd"]
    inv_names: list[str] = assets["inv_names"]
    mag_names: list[str] = assets["mag_names"]
    k_inv: np.ndarray = assets["k_inv"]
    n_cortex: int = assets["n_cortex"]
    n_vol: int = assets["n_vol"]
    operator: np.ndarray = assets["operator"]
    rank: int = assets["rank"]
    labels: list[mne.Label] = assets["labels"]
    structures: dict[str, np.ndarray] = assets["structures"]
    avg_mat = assets["avg_mat"]
    er_clean: np.ndarray = assets["er_clean"]
    band_noise_cov: mne.Covariance = assets["band_noise_cov"]
    snr_rec: float = assets["snr_rec"]

    models = layout.source_models(subject=subject)
    bem_path = require_file(models["bem"], purpose=f"{subject} BEM solution")
    src_path = require_file(models["src"], purpose=f"{subject} mixed source space")
    trans_path = require_file(
        layout.trans(subject=subject, run="1", condition="Fast"),
        purpose=f"{subject} Fast run 1 transform",
    )
    bem = mne.read_bem_solution(bem_path, verbose=False)
    src = mne.read_source_spaces(src_path, verbose=False)
    trans = mne.read_trans(trans_path, verbose=False)

    # Deterministic per-participant fiducial perturbation (consistent across streams/bands).
    fid_rng = _child_rng(seed, subject, "coreg_fiducial", float(sd_mm))
    trans_pert, pert_meta = perturb_fiducials_trans(raw_real.info, trans, sd_mm=sd_mm, rng=fid_rng)

    fwd_pert = mne.make_forward_solution(
        raw_real.info,
        trans=trans_pert,
        src=src,
        bem=bem,
        meg=True,
        eeg=False,
        mindist=MINDIST_MM,
        verbose=False,
    )
    if int(fwd_pert["nsource"]) != int(fwd["nsource"]):
        raise ValueError(
            f"Perturbed forward source count ({fwd_pert['nsource']}) != production ({fwd['nsource']})"
        )
    fwd_pert_clean = cleaned_forward(raw_real.info, fwd_pert, operator)
    fwd_pert_ctx_mag = slice_cortical_forward(fwd_pert_clean, mag_names)
    del raw_real, assets["raw_real"], assets["er_clean_raw"]

    w_base, w_targ = cortical_task_weights(layout, subject, stream, band)
    sfreq = float(sim_info["sfreq"])
    n_sim = min(int(round(64.0 * sfreq)), int(er_clean.shape[1]))
    hl = half_length(sfreq, band)
    onsets, base_len, targ_len = make_trial_grid(sfreq, n_sim, hl, DEFAULT_N_TRIALS_PER_BLOCK)
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    all_rr = np.asarray(fwd["source_rr"], dtype=np.float64)
    n_ctx_labels = len(labels)

    # Simulate Block 0 cortical background through perturbed forward; reconstruct with UNCHANGED operators.
    er_seg = er_clean[:, :n_sim]
    raw_null_pert, scale_ctx = simulate_cortical_null_raw(
        sim_info, fwd_pert_ctx_mag, labels, w_base, w_targ, er_seg, snr_rec, band,
        onsets, base_len, targ_len, _child_rng(seed, subject, stream, band, "null", 0),
    )
    y_null_pert = raw_null_pert.get_data()
    y_null_pert_band = band_passed(raw_null_pert, band, n_jobs=1).get_data(picks=mag_names)
    rec_null = reconstruct_oscillatory(
        raw_null_pert, band, inv_names, k_inv, n_vol, fwd, band_noise_cov,
        operator, rank, avg_mat, onsets, base_len, targ_len,
    )
    del raw_null_pert

    null_by_method: dict[str, dict[str, Any]] = {}
    for m in _OSC_METHODS:
        null_by_method[m] = {
            "targ_power": rec_null[m]["targ_power"],
            "db": rec_null[m]["db"],
            "full_targ_power": rec_null[m]["full_targ_power"],
            "tau_pow": np.percentile(rec_null[m]["targ_power"], 95.0, axis=0),
            "n_ctx_labels": n_ctx_labels,
        }

    records: list[dict[str, Any]] = []
    for name in structures_to_test:
        s_idx = VOLUME_LABELS.index(name)
        vert_in_vol, pos_head_unpert = select_deep_dipole(fwd, structures, name, locus="centroid")
        ori_unit = _random_unit_vector(_child_rng(seed, subject, stream, band, name, "centroid", "ori"))
        raw_deep, _ = simulate_deep_injection_raw(
            sim_info, fwd_pert_clean, vert_in_vol, ori_unit, BENCHMARK_MOMENT_NAM, band,
            n_sim, onsets, base_len, targ_len,
            _child_rng(seed, subject, stream, band, name, "centroid", BENCHMARK_MOMENT_NAM),
        )
        y_deep_band = band_passed(raw_deep, band, n_jobs=1).get_data(picks=mag_names)
        raw_inj = mne.io.RawArray(y_null_pert + raw_deep.get_data(), sim_info.copy(), verbose=False)
        rec_inj = reconstruct_oscillatory(
            raw_inj, band, inv_names, k_inv, n_vol, fwd, band_noise_cov,
            operator, rank, avg_mat, onsets, base_len, targ_len,
        )
        del raw_deep, raw_inj

        for m in _OSC_METHODS:
            sc = score_injection(
                null_by_method[m],
                rec_inj[m],
                y_deep_band,
                y_null_pert_band,
                s_idx,
                pos_head_unpert,
                all_rr,
                n_cortex,
                structures[name],
                targ_idx,
                tau_pow=null_by_method[m]["tau_pow"],
            )
            records.append(
                {
                    "structure": name,
                    "method": m,
                    "moment_nam": BENCHMARK_MOMENT_NAM,
                    "null_db_mean": float(np.mean(null_by_method[m]["db"][:, n_ctx_labels + s_idx])),
                    "inj_db_mean": sc["inj_db_mean"],
                    "single_win_auc_pow": sc["single_win_auc_pow"],
                    "single_win_auc_db": sc["single_win_auc_db"],
                    "fpr_at_p95": float(sc["deep_fpr"][s_idx]),
                    "dle_excess_mm": sc["dle_excess_mm"],
                    "dle_raw_mm": sc["dle_raw_mm"],
                    "peak_in_target": sc["peak_in_target"],
                    "peak_in_cortex": sc["peak_in_cortex"],
                }
            )
        del rec_inj, y_deep_band

    elapsed_s = float(time.perf_counter() - t_start)
    coreg_dir = Path(out_dir) / "coreg"
    json_path = coreg_dir / f"sub-{subject}_proc-{stream}_band-{band}_coreg.json"
    payload = {
        **provenance_metadata(),
        "subject": subject,
        "stream": stream,
        "band": band,
        "seed": int(seed),
        "rank": int(rank),
        "snr_rec": float(snr_rec),
        "scale_ctx": float(scale_ctx),
        "perturbation": pert_meta,
        "structures_tested": list(structures_to_test),
        "records": records,
        "elapsed_s": round(elapsed_s, 3),
    }
    _atomic_write_json(json_path, payload)

    return WorkflowResult(
        stage="deep_validation_coreg",
        inputs=(assets["fwd_path"], assets["inv_path"], bem_path, src_path, trans_path),
        outputs=(json_path,),
        settings={
            "subject": subject,
            "stream": stream,
            "band": band,
            "sd_mm": float(sd_mm),
            "structures": list(structures_to_test),
            "elapsed_s": round(elapsed_s, 3),
        },
    )


# ---------------------------------------------------------------------------
# 19. compute_centroid_distances (table8_structure_centroid_distances.tsv)
# ---------------------------------------------------------------------------


def compute_centroid_distances(
    subject_centroids: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Compute pairwise Euclidean centroid distances (mm) across all 136 deep-structure pairs."""
    n_struct = len(VOLUME_LABELS)
    cleaned: list[np.ndarray] = []
    for sub, arr in sorted(subject_centroids.items()):
        coords = np.asarray(arr, dtype=np.float64)
        if coords.shape != (n_struct, 3):
            raise ValueError(f"Subject {sub} centroids shape {coords.shape}, expected ({n_struct}, 3)")
        cleaned.append(coords)

    rows: list[dict[str, Any]] = []
    for i in range(n_struct):
        for j in range(i + 1, n_struct):
            dists = [
                float(np.linalg.norm(coords[i] - coords[j]) * 1000.0)
                for coords in cleaned
                if np.all(np.isfinite(coords[i])) and np.all(np.isfinite(coords[j]))
            ]
            if dists:
                arr_d = np.asarray(dists, dtype=np.float64)
                med = float(np.median(arr_d))
                dmin = float(np.min(arr_d))
                dmax = float(np.max(arr_d))
                diqr = _iqr(arr_d)
            else:
                med = dmin = dmax = diqr = 0.0
            rows.append(
                {
                    "structure_a": VOLUME_LABELS[i],
                    "structure_b": VOLUME_LABELS[j],
                    "n_subjects": len(dists),
                    "centroid_dist_mm_med": med,
                    "centroid_dist_mm_min": dmin,
                    "centroid_dist_mm_max": dmax,
                    "centroid_dist_mm_iqr": diqr,
                }
            )
    rows.sort(key=lambda r: (r["centroid_dist_mm_med"], r["structure_a"], r["structure_b"]))
    return rows


# ---------------------------------------------------------------------------
# 20. evaluate_decision_rule (Frozen Section 3 + D8)
# ---------------------------------------------------------------------------


def evaluate_decision_rule(
    table1_rows: list[dict[str, Any]],
    table2_rows: list[dict[str, Any]],
    table5_coreg_rows: list[dict[str, Any]] | None = None,
    *,
    n_subjects: int = 32,
    rule: Mapping[str, float | int] | None = None,
    pass_label: str = "INTERPRETABLE",
    fail_label: str = "LEAKAGE_CONTROL_ONLY",
) -> list[dict[str, Any]]:
    """Evaluate a Checkpoint 4 decision rule (Criteria 1-5 + D8, D9, D11) at the rule's moment."""
    active_rule = FROZEN_RULE if rule is None else rule
    default_n_subjects = int(n_subjects)  # Frozen counts (16/32, 13/32) are applied directly per Section 3 & D8.

    t1_idx: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in table1_rows:
        key = (str(row["structure"]), str(row["method"]), str(row["stream"]), str(row["band"]))
        t1_idx[key] = row

    t2_idx: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in table2_rows:
        if str(row.get("locus", "centroid")) != "centroid":
            continue
        if abs(float(row["moment_nam"]) - float(active_rule["moment_nam"])) > 1e-6:
            continue
        key = (str(row["structure"]), str(row["method"]), str(row["stream"]), str(row["band"]))
        t2_idx[key] = row

    c5_idx: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    if table5_coreg_rows:
        for row in table5_coreg_rows:
            ctype = str(row.get("control_type", "coreg_fiducial"))
            if ctype != "coreg_fiducial":
                continue
            target = str(row.get("target_structure") or row.get("structure"))
            key = (target, str(row["method"]), str(row["stream"]), str(row["band"]))
            c5_idx[key] = row

    all_combos_set = {
        (s, m, b) for (s, m, _, b) in (*t1_idx.keys(), *t2_idx.keys())
    }
    struct_rank = {name: i for i, name in enumerate(TIERED_STRUCTURES)}
    method_rank = {name: i for i, name in enumerate(_OSC_METHODS)}
    band_rank = {name: i for i, name in enumerate(DEEP_VAL_BANDS)}
    ordered_combos = sorted(
        all_combos_set,
        key=lambda x: (
            struct_rank.get(x[0], 999),
            x[0],
            method_rank.get(x[1], 99),
            band_rank.get(x[2], 99),
        ),
    )

    def _fval(row: dict[str, Any] | None, key: str) -> float | None:
        if row is None or row.get(key) is None:
            return None
        return float(row[key])

    def _ival(row: dict[str, Any] | None, key: str) -> int | None:
        if row is None or row.get(key) is None:
            return None
        return int(row[key])

    def _pass_c1(r2: dict[str, Any] | None) -> bool:
        if r2 is None:
            return False
        auc_c = _fval(r2, "cohort_auc_db")
        sw_med = _fval(r2, "single_win_auc_db_med")
        sw_q25 = _fval(r2, "single_win_auc_db_q25")
        if auc_c is None or sw_med is None or sw_q25 is None:
            return False
        return bool(
            np.isfinite(auc_c)
            and np.isfinite(sw_med)
            and np.isfinite(sw_q25)
            and auc_c >= float(active_rule["c1_cohort_auc"]) - THRESHOLD_ATOL
            and sw_med >= float(active_rule["c1_sw_auc_med"]) - THRESHOLD_ATOL
            and sw_q25 >= float(active_rule["c1_sw_auc_q25"]) - THRESHOLD_ATOL
        )

    def _pass_c2(r1: dict[str, Any] | None) -> bool:
        if r1 is None:
            return False
        gain = _fval(r1, "leakage_gain_med")
        n_valid = _ival(r1, "n_valid_gain")
        if gain is None or n_valid is None:
            return False
        return bool(
            n_valid >= int(active_rule["c2_min_valid_gain"])
            and np.isfinite(gain)
            and gain <= float(active_rule["c2_leakage_gain_med"]) + THRESHOLD_ATOL
        )

    def _pass_c3(r2: dict[str, Any] | None) -> bool:
        if r2 is None:
            return False
        dle = _fval(r2, "dle_excess_mm_med")
        peak_n = _ival(r2, "peak_in_target_n")
        peak_frac = _fval(r2, "peak_in_target_frac")
        if dle is None or peak_n is None or peak_frac is None:
            return False
        return bool(
            np.isfinite(dle)
            and dle <= float(active_rule["c3_dle_mm_med"]) + THRESHOLD_ATOL
            and peak_n >= int(active_rule["c3_min_peak_in_target_n"])
            and peak_frac >= float(active_rule["c3_min_peak_in_target_frac"]) - THRESHOLD_ATOL
        )

    def _pass_c4(r2: dict[str, Any] | None) -> bool:
        if r2 is None:
            return False
        max_in = _fval(r2, "max_incoming_fpr")
        if max_in is None:
            return False
        return bool(np.isfinite(max_in) and max_in <= float(active_rule["c4_max_incoming_fpr"]) + THRESHOLD_ATOL)

    def _pass_c5_stream(rc: dict[str, Any] | None) -> bool:
        if rc is None:
            return False
        auc_c = rc.get("cohort_auc_or_attr_frac")
        if auc_c is None:
            auc_c = rc.get("cohort_auc_db")
        peak_n = rc.get("peak_in_target_n")
        peak_frac = rc.get("peak_in_target_frac")
        if auc_c is None or peak_n is None or peak_frac is None:
            return False
        return bool(
            np.isfinite(float(auc_c))
            and float(auc_c) >= float(active_rule["c5_coreg_cohort_auc"]) - THRESHOLD_ATOL
            and int(peak_n) >= int(active_rule["c5_coreg_min_peak_in_target_n"])
            and float(peak_frac) >= float(active_rule["c5_coreg_min_peak_in_target_frac"]) - THRESHOLD_ATOL
        )

    verdicts: list[dict[str, Any]] = []
    for structure, method, band in ordered_combos:
        r1_d = t1_idx.get((structure, method, "dss", band))
        r1_i = t1_idx.get((structure, method, "ica", band))
        r2_d = t2_idx.get((structure, method, "dss", band))
        r2_i = t2_idx.get((structure, method, "ica", band))
        rc_d = c5_idx.get((structure, method, "dss", band))
        rc_i = c5_idx.get((structure, method, "ica", band))

        failing: list[str] = []
        if not (_pass_c1(r2_d) and _pass_c1(r2_i)):
            failing.append("C1")
        if not (_pass_c2(r1_d) and _pass_c2(r1_i)):
            failing.append("C2")
        if not (_pass_c3(r2_d) and _pass_c3(r2_i)):
            failing.append("C3")
        if not (_pass_c4(r2_d) and _pass_c4(r2_i)):
            failing.append("C4")
        if not (_pass_c5_stream(rc_d) and _pass_c5_stream(rc_i)):
            failing.append("C5")

        c5_auc_d = (
            float(rc_d["cohort_auc_or_attr_frac"])
            if rc_d is not None and rc_d.get("cohort_auc_or_attr_frac") is not None
            else (_fval(rc_d, "cohort_auc_db"))
        )
        c5_auc_i = (
            float(rc_i["cohort_auc_or_attr_frac"])
            if rc_i is not None and rc_i.get("cohort_auc_or_attr_frac") is not None
            else (_fval(rc_i, "cohort_auc_db"))
        )

        row_n_vals = [
            val
            for row in (r1_d, r1_i, r2_d, r2_i, rc_d, rc_i)
            if (val := _ival(row, "n_subjects")) is not None
        ]
        cell_n_subjects = min(row_n_vals) if row_n_vals else default_n_subjects

        verdicts.append(
            {
                "structure": structure,
                "method": method,
                "band": band,
                "n_subjects": cell_n_subjects,
                "c1_cohort_auc_dss": _fval(r2_d, "cohort_auc_db"),
                "c1_cohort_auc_ica": _fval(r2_i, "cohort_auc_db"),
                "c1_sw_auc_med_dss": _fval(r2_d, "single_win_auc_db_med"),
                "c1_sw_auc_med_ica": _fval(r2_i, "single_win_auc_db_med"),
                "c1_sw_auc_q25_dss": _fval(r2_d, "single_win_auc_db_q25"),
                "c1_sw_auc_q25_ica": _fval(r2_i, "single_win_auc_db_q25"),
                "c2_leak_gain_dss": _fval(r1_d, "leakage_gain_med"),
                "c2_leak_gain_ica": _fval(r1_i, "leakage_gain_med"),
                "c3_dle_dss": _fval(r2_d, "dle_excess_mm_med"),
                "c3_dle_ica": _fval(r2_i, "dle_excess_mm_med"),
                "c3_peak_in_n_dss": _ival(r2_d, "peak_in_target_n"),
                "c3_peak_in_n_ica": _ival(r2_i, "peak_in_target_n"),
                "c4_max_in_spill_dss": _fval(r2_d, "max_incoming_fpr"),
                "c4_max_in_spill_ica": _fval(r2_i, "max_incoming_fpr"),
                "c5_coreg_auc_dss": c5_auc_d,
                "c5_coreg_auc_ica": c5_auc_i,
                "c5_coreg_peak_in_n_dss": _ival(rc_d, "peak_in_target_n"),
                "c5_coreg_peak_in_n_ica": _ival(rc_i, "peak_in_target_n"),
                "verdict": pass_label if not failing else fail_label,
                "failing_criteria": ";".join(failing) if failing else "none",
            }
        )
    return verdicts


def passing_criteria1_to_4(table6_rows: Sequence[dict[str, Any]]) -> dict[str, list[str]]:
    """Return structures passing Criteria 1-4 in both streams, keyed by band."""
    c1_to_4 = {"C1", "C2", "C3", "C4"}
    by_band: dict[str, list[str]] = {b: [] for b in DEEP_VAL_BANDS}
    for row in table6_rows:
        raw = str(row.get("failing_criteria", "")).strip()
        tokens = {tok.strip() for tok in raw.split(";") if tok.strip() and tok.strip() != "none"}
        if not (tokens & c1_to_4):
            band = str(row["band"])
            struct = str(row["structure"])
            if band in by_band and struct not in by_band[band]:
                by_band[band].append(struct)
    return by_band


def union_passing_criteria1_to_4(
    frozen_by_band: Mapping[str, Sequence[str]],
    exploratory_by_band: Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    """Return the order-preserving deduplicated union of passing structures per band."""
    merged: dict[str, list[str]] = {b: [] for b in DEEP_VAL_BANDS}
    for band in DEEP_VAL_BANDS:
        seen: set[str] = set()
        for source in (frozen_by_band, exploratory_by_band):
            for struct in source.get(band, ()):
                name = str(struct)
                if name not in seen:
                    seen.add(name)
                    merged[band].append(name)
    return merged


# ---------------------------------------------------------------------------
# Plotting helpers (fig1 - fig5, Agg backend inside every plotting function)
# ---------------------------------------------------------------------------


def _save_fig_pair(fig: Any, report_dir: Path, stem: str) -> tuple[Path, Path]:
    png_path = _atomic_save_figure(fig, report_dir / f"{stem}.png", dpi=200, bbox_inches="tight")
    pdf_path = _atomic_save_figure(fig, report_dir / f"{stem}.pdf", bbox_inches="tight")
    return png_path, pdf_path


def _plot_fig1_cortex_only_null(
    osc_records: list[dict[str, Any]],
    table1_rows: list[dict[str, Any]],
    report_dir: Path,
) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n_bands = len(DEEP_VAL_BANDS)
    min_valid = int(FROZEN_RULE["c2_min_valid_gain"])
    fig, axes = plt.subplots(
        n_bands, 2, figsize=(16.5, max(11, 4.8 * n_bands)), sharey=True, squeeze=False
    )
    y_pos = np.arange(len(TIERED_STRUCTURES))
    t1_map = {
        (r["structure"], r["method"], r["stream"], r["band"]): r for r in table1_rows
    }

    for r_idx, band in enumerate(DEEP_VAL_BANDS):
        for c_idx, method in enumerate(_OSC_METHODS):
            ax = axes[r_idx, c_idx]
            ax.axvline(
                float(FROZEN_RULE["c2_leakage_gain_med"]),
                color="crimson",
                linestyle="--",
                linewidth=1.3,
                label="C2 threshold (0.10)",
            )
            ax.axvline(
                float(EXPLORATORY_RULE["c2_leakage_gain_med"]),
                color="darkorange",
                linestyle=":",
                linewidth=1.3,
                label="Exploratory C2 (0.50)",
            )
            panel_has_not_evaluable = False
            stream_labeled: set[str] = set()
            for s_offset, stream, color in ((-0.16, "dss", "#1f77b4"), (0.16, "ica", "#ff7f0e")):
                sub_recs = [
                    rec for rec in osc_records if rec["stream"] == stream and rec["band"] == band
                ]
                for y_idx, struct_name in enumerate(TIERED_STRUCTURES):
                    v_idx = VOLUME_LABELS.index(struct_name)
                    gains = [
                        float(rec["null"][method]["leakage_gain"][v_idx])
                        for rec in sub_recs
                        if np.isfinite(rec["null"][method]["leakage_gain"][v_idx])
                    ]
                    row = t1_map.get((struct_name, method, stream, band))
                    n_valid = int(row["n_valid_gain"]) if row is not None else len(gains)
                    if gains:
                        y_vals = np.full(len(gains), y_idx + s_offset, dtype=np.float64)
                        ax.scatter(
                            gains,
                            y_vals,
                            s=14,
                            alpha=0.55,
                            color=color,
                            label=stream.upper() if stream not in stream_labeled else None,
                        )
                        stream_labeled.add(stream)
                    if n_valid >= min_valid and gains:
                        ax.plot(
                            [float(np.median(gains))],
                            [y_idx + s_offset],
                            marker="D",
                            markersize=4.5,
                            color="black",
                            linestyle="None",
                        )
                    elif row is not None or sub_recs:
                        # P1: draw no solid median diamond when n_valid_gain < 16;
                        # show a hollow marker only when finite gains exist (omit point for n=0).
                        panel_has_not_evaluable = True
                        if gains:
                            ax.plot(
                                [float(np.median(gains))],
                                [y_idx + s_offset],
                                marker="o",
                                markersize=5.5,
                                markerfacecolor="none",
                                markeredgecolor=color,
                                markeredgewidth=1.3,
                                linestyle="None",
                            )
            ax.set_yticks(y_pos)
            ax.set_yticklabels(TIERED_STRUCTURES, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel("Leakage gain $g_S$")
            ax.set_title(f"{band.capitalize()} — {method.upper()}")
            ax.grid(axis="x", alpha=0.3)

            # Right-margin summary annotations (or not-evaluable notice when n_valid_gain < 16)
            for y_idx, struct_name in enumerate(TIERED_STRUCTURES):
                row_dss = t1_map.get((struct_name, method, "dss", band))
                row_ica = t1_map.get((struct_name, method, "ica", band))
                if row_dss is not None:
                    n_dss = int(row_dss["n_valid_gain"])
                    n_ica = int(row_ica["n_valid_gain"]) if row_ica is not None else None
                    if n_dss < min_valid or (n_ica is not None and n_ica < min_valid):
                        ica_part = f", ica={n_ica}" if n_ica is not None else ""
                        ann = f"not evaluable (n < 16: dss={n_dss}{ica_part})"
                        ann_color = "#555555"
                    else:
                        ann = f"{row_dss['null_db_med']:+.2f} dB (fb={row_dss['n_fallback_abs_denom']})"
                        ann_color = "#333333"
                    ax.text(
                        1.02,
                        y_idx,
                        ann,
                        transform=ax.get_yaxis_transform(),
                        va="center",
                        fontsize=6.3,
                        color=ann_color,
                    )
            if r_idx == 0 and c_idx == 0:
                handles, labels_leg = ax.get_legend_handles_labels()
                handles.extend(
                    [
                        Line2D(
                            [0], [0], marker="D", color="black", linestyle="None",
                            markersize=4.5, label="Median (n >= 16)",
                        ),
                        Line2D(
                            [0], [0], marker="o", markerfacecolor="none",
                            markeredgecolor="black", markeredgewidth=1.3,
                            linestyle="None", markersize=5.5,
                            label="not evaluable (n < 16)",
                        ),
                    ]
                )
                ax.legend(handles=handles, loc="lower right", fontsize=7.5)
            elif panel_has_not_evaluable:
                ne_handles = [
                    Line2D(
                        [0], [0], marker="o", markerfacecolor="none",
                        markeredgecolor="#1f77b4", markeredgewidth=1.3,
                        linestyle="None", markersize=5.5,
                        label="DSS: not evaluable (n < 16)",
                    ),
                    Line2D(
                        [0], [0], marker="o", markerfacecolor="none",
                        markeredgecolor="#ff7f0e", markeredgewidth=1.3,
                        linestyle="None", markersize=5.5,
                        label="ICA: not evaluable (n < 16)",
                    ),
                ]
                ax.legend(handles=ne_handles, loc="lower right", fontsize=7.2, framealpha=0.9)

    fig.suptitle("Part (a): Cortex-Only Null Leakage Gain (DSS vs ICA)", fontsize=13)
    fig.subplots_adjust(left=0.16, right=0.79, top=0.92, bottom=0.05, wspace=0.56, hspace=0.26)
    paths = _save_fig_pair(fig, report_dir, "fig1_cortex_only_null")
    plt.close(fig)
    return paths


def _plot_fig2_detection_curves(
    table2_rows: list[dict[str, Any]],
    report_dir: Path,
) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tiers = list(STRUCTURE_TIERS.items())
    n_bands = len(DEEP_VAL_BANDS)
    fig, axes = plt.subplots(
        len(tiers),
        n_bands,
        figsize=(max(13, 4.2 * n_bands), 11),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    centroid_rows = [r for r in table2_rows if r["locus"] == "centroid"]
    moments = list(DEEP_VAL_MOMENTS_NAM)

    for t_idx, (tier_title, tier_structs) in enumerate(tiers):
        for b_idx, band in enumerate(DEEP_VAL_BANDS):
            ax = axes[t_idx, b_idx]
            ax.axvline(BENCHMARK_MOMENT_NAM, color="gray", linestyle=":", linewidth=1.2)
            ax.axhline(float(FROZEN_RULE["c1_cohort_auc"]), color="crimson", linestyle="--", linewidth=1.0)
            ax.axhline(float(FROZEN_RULE["c1_sw_auc_med"]), color="darkorange", linestyle="--", linewidth=0.9)
            ax.axhline(float(FROZEN_RULE["c1_sw_auc_q25"]), color="goldenrod", linestyle=":", linewidth=0.9)

            ratio_labels: list[str] = []
            for method, color in (("sloreta", "#1f77b4"), ("lcmv", "#2ca02c")):
                cohort_med = []
                sw_med = []
                sw_q25 = []
                for mom in moments:
                    sub = [
                        r
                        for r in centroid_rows
                        if r["structure"] in tier_structs
                        and r["method"] == method
                        and r["band"] == band
                        and abs(float(r["moment_nam"]) - mom) < 1e-6
                    ]
                    cohort_med.append(float(np.median([r["cohort_auc_db"] for r in sub])) if sub else np.nan)
                    sw_med.append(float(np.median([r["single_win_auc_db_med"] for r in sub])) if sub else np.nan)
                    sw_q25.append(float(np.median([r["single_win_auc_db_q25"] for r in sub])) if sub else np.nan)
                ax.plot(moments, cohort_med, "-o", color=color, label=f"{method.upper()} cohort AUC")
                ax.plot(moments, sw_med, "--s", color=color, alpha=0.75, label=f"{method.upper()} SW dB med")
                ax.plot(moments, sw_q25, ":^", color=color, alpha=0.6, label=f"{method.upper()} SW dB Q25")

            for mom in moments:
                sub = [
                    r
                    for r in centroid_rows
                    if r["structure"] in tier_structs
                    and r["band"] == band
                    and abs(float(r["moment_nam"]) - mom) < 1e-6
                ]
                med_rho = float(np.median([r["inj_sensor_power_ratio_med"] for r in sub])) if sub else 0.0
                ratio_labels.append(f"{med_rho:.2g}")

            if t_idx == 0:
                ax_top = ax.twiny()
                ax_top.set_xlim(ax.get_xlim())
                ax_top.set_xticks(moments)
                ax_top.set_xticklabels(ratio_labels, fontsize=7.5)
                ax_top.set_xlabel("Median sensor power ratio $\\rho_{\\mathrm{sensor}}$", fontsize=8)

            ax.set_ylim(0.45, 1.02)
            ax.set_xticks(moments)
            ax.set_title(f"{tier_title} — {band.capitalize()}", fontsize=9.5)
            ax.grid(alpha=0.3)
            if b_idx == 0:
                ax.set_ylabel("ROC-AUC")
            if t_idx == len(tiers) - 1:
                ax.set_xlabel("Injected dipole moment (nAm)")
            if t_idx == 0 and b_idx == n_bands - 1:
                ax.legend(loc="lower right", fontsize=7)

    fig.suptitle("Part (b): Detection Sensitivity Curves Across 5–40 nAm (Frozen C1 Thresholds)", fontsize=13)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    paths = _save_fig_pair(fig, report_dir, "fig2_detection_curves")
    plt.close(fig)
    return paths


def _plot_fig3_localisation_and_spillover(
    table2_rows: list[dict[str, Any]],
    spillover_med: dict[tuple[str, str, str, float], np.ndarray],
    report_dir: Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y_pos = np.arange(len(TIERED_STRUCTURES))
    t2_20 = {
        (r["structure"], r["method"], r["stream"], r["band"]): r
        for r in table2_rows
        if r["locus"] == "centroid" and abs(float(r["moment_nam"]) - BENCHMARK_MOMENT_NAM) < 1e-6
    }

    present_bands = [
        b
        for b in DEEP_VAL_BANDS
        if any(k[3] == b for k in t2_20)
        or any(k[2] == b and abs(float(k[3]) - BENCHMARK_MOMENT_NAM) < 1e-6 for k in spillover_med)
    ]
    if not present_bands:
        present_bands = ["beta"]

    order_idx = [VOLUME_LABELS.index(s) for s in TIERED_STRUCTURES]
    c4_thresh = float(FROZEN_RULE["c4_max_incoming_fpr"]) + THRESHOLD_ATOL
    all_paths: list[Path] = []

    for band in present_bands:
        band_title = band.capitalize()
        fig, axes = plt.subplots(2, 3, figsize=(22, 12.5))

        # Col 0, Row 0: Excess DLE (mm) at 20 nAm (DSS bars + ICA markers, both methods)
        ax_dle = axes[0, 0]
        ax_dle.axvline(
            float(FROZEN_RULE["c3_dle_mm_med"]), color="crimson", linestyle="--", label="Frozen C3 (15 mm)"
        )
        ax_dle.axvline(
            float(EXPLORATORY_RULE["c3_dle_mm_med"]),
            color="darkorange",
            linestyle=":",
            label="Exploratory C3 (20 mm)",
        )
        for offset, method, color in ((-0.18, "sloreta", "#1f77b4"), (0.18, "lcmv", "#2ca02c")):
            dss_vals = [
                t2_20[(s, method, "dss", band)]["dle_excess_mm_med"]
                if (s, method, "dss", band) in t2_20
                else 0.0
                for s in TIERED_STRUCTURES
            ]
            ica_vals = [
                t2_20[(s, method, "ica", band)]["dle_excess_mm_med"]
                if (s, method, "ica", band) in t2_20
                else np.nan
                for s in TIERED_STRUCTURES
            ]
            ax_dle.barh(
                y_pos + offset, dss_vals, height=0.34, color=color, alpha=0.78, label=f"{method.upper()} DSS"
            )
            if any(np.isfinite(ica_vals)):
                ax_dle.plot(
                    ica_vals,
                    y_pos + offset,
                    marker="o",
                    markersize=4.5,
                    markerfacecolor="white",
                    markeredgecolor=color,
                    markeredgewidth=1.4,
                    linestyle="None",
                    label=f"{method.upper()} ICA",
                )
        ax_dle.set_yticks(y_pos)
        ax_dle.set_yticklabels(TIERED_STRUCTURES, fontsize=8)
        ax_dle.invert_yaxis()
        ax_dle.set_xlabel("Median excess-power DLE (mm)")
        ax_dle.set_title(f"20 nAm {band_title} (DSS & ICA): Excess-Power DLE", pad=28)
        ax_dle.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=3,
            frameon=False,
            fontsize=7.2,
        )
        ax_dle.grid(axis="x", alpha=0.3)

        # Col 0, Row 1: peak_in_target_n at 20 nAm (DSS bars + ICA markers, both methods)
        ax_pk = axes[1, 0]
        ax_pk.axvline(
            float(FROZEN_RULE["c3_min_peak_in_target_n"]),
            color="crimson",
            linestyle="--",
            label="Frozen C3 (16/32)",
        )
        ax_pk.axvline(
            float(EXPLORATORY_RULE["c3_min_peak_in_target_n"]),
            color="darkorange",
            linestyle=":",
            label="Exploratory C3 (11/32)",
        )
        for offset, method, color in ((-0.18, "sloreta", "#1f77b4"), (0.18, "lcmv", "#2ca02c")):
            dss_vals = [
                t2_20[(s, method, "dss", band)]["peak_in_target_n"]
                if (s, method, "dss", band) in t2_20
                else 0
                for s in TIERED_STRUCTURES
            ]
            ica_vals = [
                t2_20[(s, method, "ica", band)]["peak_in_target_n"]
                if (s, method, "ica", band) in t2_20
                else np.nan
                for s in TIERED_STRUCTURES
            ]
            ax_pk.barh(
                y_pos + offset, dss_vals, height=0.34, color=color, alpha=0.78, label=f"{method.upper()} DSS"
            )
            if any(np.isfinite(ica_vals)):
                ax_pk.plot(
                    ica_vals,
                    y_pos + offset,
                    marker="o",
                    markersize=4.5,
                    markerfacecolor="white",
                    markeredgecolor=color,
                    markeredgewidth=1.4,
                    linestyle="None",
                    label=f"{method.upper()} ICA",
                )
        ax_pk.set_yticks(y_pos)
        ax_pk.set_yticklabels(TIERED_STRUCTURES, fontsize=8)
        ax_pk.invert_yaxis()
        ax_pk.set_xlim(-0.8, 33.0)
        ax_pk.set_xlabel("Peak-in-target count (participants)")
        ax_pk.set_title(f"20 nAm {band_title} (DSS & ICA): Peak Inside Target", pad=28)
        ax_pk.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=3,
            frameon=False,
            fontsize=7.2,
        )
        ax_pk.grid(axis="x", alpha=0.3)

        # Cols 1 & 2: 17x17 spillover heatmaps for DSS (col 1) and ICA (col 2), sLORETA top & LCMV bottom
        for r_idx, method in enumerate(_OSC_METHODS):
            for c_off, stream in enumerate(STREAMS):
                ax_hm = axes[r_idx, 1 + c_off]
                mat = spillover_med.get((method, stream, band, BENCHMARK_MOMENT_NAM))
                if mat is None:
                    mat = np.zeros((len(VOLUME_LABELS), len(VOLUME_LABELS)), dtype=np.float64)
                mat_ord = mat[np.ix_(order_idx, order_idx)]
                im = ax_hm.imshow(mat_ord, vmin=0.0, vmax=1.0, cmap="magma_r", aspect="auto")
                for ii in range(mat_ord.shape[0]):
                    for jj in range(mat_ord.shape[1]):
                        if ii != jj and mat_ord[ii, jj] > c4_thresh:
                            ax_hm.plot(jj, ii, marker="x", markersize=4, color="cyan")
                ax_hm.set_xticks(range(len(TIERED_STRUCTURES)))
                ax_hm.set_xticklabels(TIERED_STRUCTURES, rotation=90, fontsize=6.2)
                ax_hm.set_yticks(range(len(TIERED_STRUCTURES)))
                ax_hm.set_yticklabels(TIERED_STRUCTURES, fontsize=6.2)
                ax_hm.set_xlabel("Measured structure")
                ax_hm.set_ylabel("Injected structure")
                ax_hm.set_title(
                    f"20 nAm {band_title} {stream.upper()} Spillover FPR — {method.upper()} (x > 0.15)",
                    fontsize=9.5,
                )
                fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

        fig.suptitle(
            f"Part (b): Localisation Error & Deep-to-Deep Spillover at 20 nAm — {band_title} (DSS & ICA)",
            fontsize=13,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), h_pad=2.0)
        all_paths.extend(_save_fig_pair(fig, report_dir, f"fig3_{band}_localisation_and_spillover"))
        plt.close(fig)

    return all_paths


def _plot_fig4_gamma_map_evoked(
    table4_rows: list[dict[str, Any]],
    report_dir: Path,
) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    y_pos = np.arange(len(TIERED_STRUCTURES))
    rows_20_p5 = {
        r["structure"]: r
        for r in table4_rows
        if r["hand"] == "right"
        and r["stream"] == "dss"
        and abs(float(r["alpha"]) - 0.5) < 1e-6
        and abs(float(r["moment_nam"]) - BENCHMARK_MOMENT_NAM) < 1e-6
    }

    # Panel A: Null active frac & convergence frac
    ax_a = axes[0]
    null_act = [rows_20_p5[s]["null_active_frac"] if s in rows_20_p5 else 0.0 for s in TIERED_STRUCTURES]
    conv_f = [rows_20_p5[s]["converged_frac"] if s in rows_20_p5 else 0.0 for s in TIERED_STRUCTURES]
    ax_a.barh(y_pos - 0.18, null_act, height=0.34, color="#d62728", alpha=0.8, label="Null active frac")
    ax_a.barh(y_pos + 0.18, conv_f, height=0.34, color="#1f77b4", alpha=0.8, label="Converged frac")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(TIERED_STRUCTURES, fontsize=7.5)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, 1.05)
    ax_a.set_xlabel("Fraction of participants")
    ax_a.set_title("(A) Null Active & Convergence (alpha=0.5)", pad=22)
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=False,
        fontsize=7.5,
    )
    ax_a.grid(axis="x", alpha=0.3)

    # Panel B: Cohort ROC-AUC vs moment by tier at alpha=0.5 and 1.0
    ax_b = axes[1]
    moments = list(DEEP_VAL_MOMENTS_NAM)
    tier_styles = (
        ("#1f77b4", "-o", 1.8, 5.5, 3),
        ("#ff7f0e", "-o", 2.4, 7.0, 3),
        ("#2ca02c", ":^", 1.8, 5.5, 4),
    )
    for (tier_name, tier_structs), (color, ls_p5, lw_p5, ms_p5, z_p5) in zip(
        STRUCTURE_TIERS.items(), tier_styles
    ):
        for alpha_val, ls, lw, ms, zord in (
            (0.5, ls_p5, lw_p5, ms_p5, z_p5),
            (1.0, "--s", 1.6, 5.0, 3),
        ):
            aucs = []
            for mom in moments:
                sub = [
                    r["cohort_auc_energy"]
                    for r in table4_rows
                    if r["hand"] == "right"
                    and r["structure"] in tier_structs
                    and abs(float(r["alpha"]) - alpha_val) < 1e-6
                    and abs(float(r["moment_nam"]) - mom) < 1e-6
                ]
                aucs.append(float(np.median(sub)) if sub else np.nan)
            if any(np.isfinite(aucs)):
                ax_b.plot(
                    moments,
                    aucs,
                    ls,
                    color=color,
                    linewidth=lw,
                    markersize=ms,
                    zorder=zord,
                    label=f"{tier_name.split(':')[0]} a={alpha_val:g}",
                )
    ax_b.set_xticks(moments)
    ax_b.set_ylim(0.45, 1.02)
    ax_b.set_xlabel("Injected moment (nAm)")
    ax_b.set_ylabel("Cohort ROC-AUC (energy)")
    ax_b.set_title("(B) Evoked Detection Curves", pad=12)
    if ax_b.get_legend_handles_labels()[0]:
        ax_b.legend(loc="upper left", fontsize=7.5)
    ax_b.grid(alpha=0.3)

    # Panel C: DLE all (mm) & active_in_target_frac at 20 nAm
    ax_c = axes[2]
    dle_all = [
        rows_20_p5[s]["dle_all_mm_med"]
        if (s in rows_20_p5 and np.isfinite(rows_20_p5[s]["dle_all_mm_med"]))
        else 0.0
        for s in TIERED_STRUCTURES
    ]
    act_targ = [rows_20_p5[s]["active_in_target_frac"] if s in rows_20_p5 else 0.0 for s in TIERED_STRUCTURES]
    ax_c.barh(y_pos, dle_all, height=0.6, color="#9467bd", alpha=0.75)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(TIERED_STRUCTURES, fontsize=7.5)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Median DLE overall (mm)")
    ax_c.set_title("(C) 20 nAm DLE & Active-in-Target (alpha=0.5)", pad=12)
    ax_c.grid(axis="x", alpha=0.3)
    for y_idx, frac in enumerate(act_targ):
        ax_c.text(
            1.02,
            y_idx,
            f"act={frac:.2f}",
            transform=ax_c.get_yaxis_transform(),
            va="center",
            fontsize=6.5,
        )

    fig.suptitle("Part (c): Gamma-MAP Averaged Button-Press Evoked Summary (Descriptive Only)", fontsize=12.5)
    fig.subplots_adjust(left=0.14, right=0.92, top=0.84, bottom=0.12, wspace=0.45)
    paths = _save_fig_pair(fig, report_dir, "fig4_gamma_map_evoked")
    plt.close(fig)
    return paths


def _plot_fig5_literature_controls(
    table2_rows: list[dict[str, Any]],
    table5_rows: list[dict[str, Any]],
    report_dir: Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    present_bands = [
        b for b in DEEP_VAL_BANDS if any(r["band"] == b for r in table5_rows)
    ]
    all_coreg_rows = [r for r in table5_rows if r["control_type"] == "coreg_fiducial"]
    t2_map = {
        (r["structure"], r["method"], r["stream"], r["band"]): r
        for r in table2_rows
        if r["locus"] == "centroid" and abs(float(r["moment_nam"]) - BENCHMARK_MOMENT_NAM) < 1e-6
    }

    band_specs: list[tuple[str | None, str, str]] = (
        [(b, b.capitalize(), f"fig5_{b}_literature_controls") for b in present_bands]
        if present_bands
        else [(None, "All bands", "fig5_literature_controls")]
    )
    all_paths: list[Path] = []

    for band_filter, band_title, stem in band_specs:
        rows_b = (
            [r for r in table5_rows if r["band"] == band_filter]
            if band_filter is not None
            else list(table5_rows)
        )
        fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.8))

        # Panel A: Omitted-structure false attribution (DSS & ICA separately, median over sLORETA & LCMV)
        ax_a = axes[0]
        omit_rows = [r for r in rows_b if r["control_type"] == "omitted_structure"]
        if omit_rows:
            y_pos = np.arange(len(TIERED_STRUCTURES))
            series_a = (
                (-0.30, "Right-VentralDC", "dss", "#1f77b4", None, "Right-VentralDC (DSS)"),
                (-0.10, "Right-VentralDC", "ica", "#6baed6", "///", "Right-VentralDC (ICA)"),
                (0.10, "Right-Cerebellum-White-Matter", "dss", "#ff7f0e", None, "Right-Cb-WM (DSS)"),
                (0.30, "Right-Cerebellum-White-Matter", "ica", "#fdae6b", "///", "Right-Cb-WM (ICA)"),
            )
            for offset, locus, stream, color, hatch, lbl in series_a:
                vals = []
                for s in TIERED_STRUCTURES:
                    sub = [
                        float(r["fpr_at_p95"])
                        for r in omit_rows
                        if r["injected_locus"] == locus
                        and r["stream"] == stream
                        and r["target_structure"] == s
                    ]
                    vals.append(float(np.median(sub)) if sub else 0.0)
                ax_a.barh(
                    y_pos + offset,
                    vals,
                    height=0.19,
                    color=color,
                    alpha=0.85,
                    hatch=hatch,
                    edgecolor="#333333" if hatch else None,
                    linewidth=0.4 if hatch else 0.0,
                    label=lbl,
                )
            ax_a.set_yticks(y_pos)
            ax_a.set_yticklabels(TIERED_STRUCTURES, fontsize=7.2)
            ax_a.invert_yaxis()
            ax_a.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.005),
                ncol=2,
                frameon=False,
                fontsize=6.8,
            )
        else:
            ax_a.text(0.5, 0.5, "No omitted-structure control data", ha="center", va="center")
        ax_a.set_xlabel("Median FPR at p95 (across sLORETA & LCMV)")
        ax_a.set_title(
            f"(A) Omitted-Structure Attribution — {band_title}\n(DSS & ICA; median over sLORETA & LCMV)",
            fontsize=9.5,
            pad=28,
        )
        ax_a.grid(axis="x", alpha=0.3)

        # Panel B: Nearest-cortex vs true deep response (explicit band, stream, and method markers)
        ax_b = axes[1]
        near_rows = [
            r for r in rows_b if r["control_type"] in ("nearest_cortex", "nearest_cortex_true_deep")
        ]
        if near_rows:
            groups = [(t_name, st) for t_name in NEAREST_CORTEX_TARGETS for st in STREAMS]
            x_pos = np.arange(len(groups))
            for offset, ctype, lbl, color in (
                (-0.18, "nearest_cortex", "Nearest cortex", "#d62728"),
                (0.18, "nearest_cortex_true_deep", "True deep", "#2ca02c"),
            ):
                med_vals = []
                for g_idx, (t_name, stream) in enumerate(groups):
                    sub = [
                        float(r["fpr_at_p95"])
                        for r in near_rows
                        if r["control_type"] == ctype
                        and r["target_structure"] == t_name
                        and r["stream"] == stream
                    ]
                    med_vals.append(float(np.median(sub)) if sub else 0.0)
                    for method, mk in (("sloreta", "o"), ("lcmv", "^")):
                        m_sub = [
                            float(r["fpr_at_p95"])
                            for r in near_rows
                            if r["control_type"] == ctype
                            and r["target_structure"] == t_name
                            and r["stream"] == stream
                            and r["method"] == method
                        ]
                        if m_sub:
                            ax_b.plot(
                                [g_idx + offset],
                                [float(np.median(m_sub))],
                                marker=mk,
                                markersize=5.0,
                                markerfacecolor="white",
                                markeredgecolor="black",
                                markeredgewidth=1.0,
                                linestyle="None",
                                zorder=5,
                            )
                ax_b.bar(x_pos + offset, med_vals, width=0.34, color=color, alpha=0.80, label=lbl)
            ax_b.set_xticks(x_pos)
            ax_b.set_xticklabels(
                [f"{t_name}\n({st.upper()})" for t_name, st in groups], fontsize=8.0
            )
            handles_b, _ = ax_b.get_legend_handles_labels()
            handles_b.extend(
                [
                    Line2D(
                        [0], [0], marker="o", markerfacecolor="white", markeredgecolor="black",
                        linestyle="None", markersize=5.0, label="sLORETA",
                    ),
                    Line2D(
                        [0], [0], marker="^", markerfacecolor="white", markeredgecolor="black",
                        linestyle="None", markersize=5.0, label="LCMV",
                    ),
                ]
            )
            ax_b.legend(handles=handles_b, fontsize=7.5, loc="upper left")
        else:
            ax_b.text(0.5, 0.5, "No nearest-cortex control data", ha="center", va="center")
        ax_b.set_ylabel("FPR at p95")
        ax_b.set_title(
            f"(B) Nearest-Cortex vs True Deep — {band_title}\n(DSS & ICA; bars = method median)",
            fontsize=10,
        )
        ax_b.grid(axis="y", alpha=0.3)

        # Panel C: 0 mm baseline vs Meyer fiducial perturbation (SD=3 mm/axis)
        ax_c = axes[2]
        coreg_rows = [r for r in rows_b if r["control_type"] == "coreg_fiducial"]
        ax_c.axhline(
            float(FROZEN_RULE["c5_coreg_cohort_auc"]),
            color="crimson",
            linestyle="--",
            label="Frozen C5 AUC (0.75)",
        )
        ax_c.axhline(
            float(EXPLORATORY_RULE["c5_coreg_cohort_auc"]),
            color="darkorange",
            linestyle=":",
            label="Exploratory C5 AUC (0.65)",
        )
        if coreg_rows:
            labels_c = []
            base_aucs = []
            pert_aucs = []
            for r in coreg_rows[:12]:
                key = (r["target_structure"], r["method"], r["stream"], r["band"])
                labels_c.append(f"{r['target_structure'][:8]}\n{r['method']}/{r['stream']}/{r['band']}")
                pert_aucs.append(float(r["cohort_auc_or_attr_frac"]))
                base_aucs.append(float(t2_map[key]["cohort_auc_db"]) if key in t2_map else 0.0)
            x_c = np.arange(len(labels_c))
            ax_c.bar(x_c - 0.18, base_aucs, width=0.34, color="#1f77b4", alpha=0.8, label="0 mm baseline")
            ax_c.bar(x_c + 0.18, pert_aucs, width=0.34, color="#9467bd", alpha=0.8, label="3 mm/axis fiducial")
            ax_c.set_xticks(x_c)
            ax_c.set_xticklabels(labels_c, fontsize=6.5, rotation=30, ha="right")
            ax_c.legend(fontsize=7.2)
        else:
            msg = (
                "A4 not run: no structure passed criteria 1–4 under either rule"
                if not all_coreg_rows
                else f"A4 not run in {band_filter}: no structure passed criteria 1–4 under either rule"
            )
            ax_c.text(
                0.5,
                0.42,
                msg,
                transform=ax_c.transAxes,
                ha="center",
                va="center",
                fontsize=9.5,
                wrap=True,
                bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"},
            )
            ax_c.legend(fontsize=7.5, loc="upper right")
        ax_c.set_ylim(0.0, 1.05)
        ax_c.set_ylabel("Cohort ROC-AUC")
        ax_c.set_title(f"(C) Meyer Fiducial Co-registration — {band_title}", fontsize=10)
        ax_c.grid(axis="y", alpha=0.3)

        fig.suptitle(
            f"Section 5: Literature Controls — {band_title} (20 nAm, DSS & ICA)",
            fontsize=13,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        all_paths.extend(_save_fig_pair(fig, report_dir, stem))
        plt.close(fig)

    return all_paths


# ---------------------------------------------------------------------------
# 21. aggregate_and_decide
# ---------------------------------------------------------------------------


def _most_common_label(items: Sequence[str]) -> str:
    clean = [str(x) for x in items if x and str(x) != "none"]
    if not clean:
        return "none"
    return Counter(clean).most_common(1)[0][0]


def aggregate_and_decide(
    in_dir: str | Path,
    out_dir: str | Path,
    *,
    project_copy_dir: str | Path | None = None,
    require_full_cohort: bool = True,
) -> WorkflowResult:
    """Pool all subject outputs, write tables 1-8 + figures 1-5, and evaluate the frozen Section 3 rule."""
    in_root = Path(in_dir)
    report_dir = Path(out_dir) / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    meta = provenance_metadata()

    osc_paths = sorted((in_root / "osc").glob("sub-*_proc-*_band-*_osc.json")) if (in_root / "osc").is_dir() else []
    gmap_paths = sorted((in_root / "gmap").glob("sub-*_proc-*_gmap.json")) if (in_root / "gmap").is_dir() else []
    ctrl_paths = sorted((in_root / "ctrl").glob("sub-*_proc-*_band-*_ctrl.json")) if (in_root / "ctrl").is_dir() else []
    coreg_paths = sorted((in_root / "coreg").glob("sub-*_proc-*_band-*_coreg.json")) if (in_root / "coreg").is_dir() else []

    osc_records = [json.loads(p.read_text(encoding="utf-8")) for p in osc_paths]
    gmap_records = [json.loads(p.read_text(encoding="utf-8")) for p in gmap_paths]
    ctrl_records = [json.loads(p.read_text(encoding="utf-8")) for p in ctrl_paths]
    coreg_records = [json.loads(p.read_text(encoding="utf-8")) for p in coreg_paths]

    # Collect per-subject centroids for Table 8
    subject_centroids: dict[str, np.ndarray] = {}
    for rec in osc_records:
        sub = str(rec["subject"])
        if sub not in subject_centroids and "centroids_head_m" in rec:
            subject_centroids[sub] = np.asarray(rec["centroids_head_m"], dtype=np.float64)

    # ------------------------------------------------------------------
    # Table 1: Part (a) cortex-only null
    # ------------------------------------------------------------------
    table1_rows: list[dict[str, Any]] = []
    osc_by_sb: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in osc_records:
        osc_by_sb.setdefault((str(rec["stream"]), str(rec["band"])), []).append(rec)

    for stream in STREAMS:
        for band in DEEP_VAL_BANDS:
            recs = osc_by_sb.get((stream, band), [])
            if not recs:
                continue
            snr_med = float(np.median([float(r["snr_rec"]) for r in recs]))
            n_blocks_med = int(np.median([int(r["n_null_blocks"]) for r in recs]))
            n_trials_sub = int(np.median([int(r["n_null_trials"]) for r in recs]))
            for method in _OSC_METHODS:
                for struct_name in TIERED_STRUCTURES:
                    s_idx = VOLUME_LABELS.index(struct_name)
                    null_dbs = [float(r["null"][method]["null_db_mean"][s_idx]) for r in recs]
                    drivers = [float(r["null"][method]["ctx_driver_db"][s_idx]) for r in recs]
                    gains_all = [float(r["null"][method]["leakage_gain"][s_idx]) for r in recs]
                    fallbacks = [bool(r["null"][method]["used_abs_fallback"][s_idx]) for r in recs]
                    nan_flags = [bool(r["null"][method]["is_nan_denom"][s_idx]) for r in recs]
                    valid_gains = [g for g in gains_all if np.isfinite(g)]
                    n_valid = len(valid_gains)
                    gain_med = float(np.median(valid_gains)) if valid_gains else float("nan")
                    gain_iqr = _iqr(valid_gains) if valid_gains else float("nan")
                    pass_c2 = bool(
                        n_valid >= int(FROZEN_RULE["c2_min_valid_gain"])
                        and np.isfinite(gain_med)
                        and gain_med <= float(FROZEN_RULE["c2_leakage_gain_med"]) + THRESHOLD_ATOL
                    )
                    table1_rows.append(
                        {
                            "structure": struct_name,
                            "method": method,
                            "stream": stream,
                            "band": band,
                            "n_subjects": len(recs),
                            "n_null_blocks": n_blocks_med,
                            "n_null_trials_per_sub": n_trials_sub,
                            "snr_rec_med": snr_med,
                            "null_db_med": float(np.median(null_dbs)),
                            "null_db_iqr": _iqr(null_dbs),
                            "ctx_driver_db_med": float(np.median(drivers)),
                            "leakage_gain_med": gain_med,
                            "leakage_gain_iqr": gain_iqr,
                            "n_valid_gain": n_valid,
                            "n_fallback_abs_denom": int(sum(fallbacks)),
                            "n_nan_denom": int(sum(nan_flags)),
                            "pass_criterion2": pass_c2,
                        }
                    )

    # ------------------------------------------------------------------
    # Table 3 (17x17 spillover matrices) & Table 2 (Part (b) detection)
    # ------------------------------------------------------------------
    spillover_med: dict[tuple[str, str, str, float], np.ndarray] = {}
    spillover_q75: dict[tuple[str, str, str, float], np.ndarray] = {}
    n_deep = len(VOLUME_LABELS)

    for (stream, band), recs in sorted(osc_by_sb.items()):
        for method in _OSC_METHODS:
            for mom in DEEP_VAL_MOMENTS_NAM:
                mats = []
                for r in recs:
                    mat = np.zeros((n_deep, n_deep), dtype=np.float64)
                    found_any = False
                    for inj in r["injections"]:
                        if (
                            inj["locus"] == "centroid"
                            and inj["method"] == method
                            and abs(float(inj["moment_nam"]) - mom) < 1e-6
                        ):
                            i_idx = VOLUME_LABELS.index(inj["structure"])
                            mat[i_idx, :] = np.asarray(inj["deep_fpr"], dtype=np.float64)
                            found_any = True
                    if found_any:
                        mats.append(mat)
                if mats:
                    stacked = np.stack(mats, axis=0)  # (n_sub, 17, 17)
                    spillover_med[(method, stream, band, mom)] = np.median(stacked, axis=0)
                    spillover_q75[(method, stream, band, mom)] = np.percentile(stacked, 75.0, axis=0)

    table2_rows: list[dict[str, Any]] = []
    loci_plan: list[tuple[str, str]] = [(s, "centroid") for s in TIERED_STRUCTURES] + [
        (s, "lateral") for s in CEREBELLAR_LATERAL_STRUCTURES
    ]
    for stream in STREAMS:
        for band in DEEP_VAL_BANDS:
            recs = osc_by_sb.get((stream, band), [])
            if not recs:
                continue
            for method in _OSC_METHODS:
                for struct_name, locus in loci_plan:
                    s_idx = VOLUME_LABELS.index(struct_name)
                    for mom in DEEP_VAL_MOMENTS_NAM:
                        matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
                        for r in recs:
                            for inj in r["injections"]:
                                if (
                                    inj["structure"] == struct_name
                                    and inj["locus"] == locus
                                    and inj["method"] == method
                                    and abs(float(inj["moment_nam"]) - mom) < 1e-6
                                ):
                                    matched.append((r, inj))
                                    break
                        if not matched:
                            continue
                        ratios = [float(inj["inj_sensor_power_ratio"]) for _, inj in matched]
                        snrs = [float(inj["inj_sensor_snr_db"]) for _, inj in matched]
                        pos_db = np.array([float(inj["inj_db_mean"]) for _, inj in matched], dtype=np.float64)
                        neg_db = np.array(
                            [float(r["null"][method]["null_b0_db_mean"][s_idx]) for r, _ in matched],
                            dtype=np.float64,
                        )
                        sw_pow = np.array([float(inj["single_win_auc_pow"]) for _, inj in matched], dtype=np.float64)
                        sw_db = np.array([float(inj["single_win_auc_db"]) for _, inj in matched], dtype=np.float64)
                        dle_ex = np.array([float(inj["dle_excess_mm"]) for _, inj in matched], dtype=np.float64)
                        dle_raw = np.array([float(inj["dle_raw_mm"]) for _, inj in matched], dtype=np.float64)
                        pk_targ = [bool(inj["peak_in_target"]) for _, inj in matched]
                        pk_ctx = [bool(inj["peak_in_cortex"]) for _, inj in matched]
                        ctx_fprs = [float(inj["max_cortex_fpr"]) for _, inj in matched]
                        ctx_rois = [str(inj["worst_cortex_roi"]) for _, inj in matched]

                        sp_mat = spillover_med.get((method, stream, band, mom))
                        if sp_mat is not None:
                            in_col = sp_mat[:, s_idx].copy()
                            in_col[s_idx] = -1.0
                            in_best = int(np.argmax(in_col))
                            max_in_fpr = float(max(in_col[in_best], 0.0))
                            worst_in_src = VOLUME_LABELS[in_best]
                        else:
                            max_in_fpr = float("nan")
                            worst_in_src = "none"

                        if locus == "centroid" and sp_mat is not None:
                            out_row = sp_mat[s_idx, :].copy()
                            out_row[s_idx] = -1.0
                            out_best = int(np.argmax(out_row))
                            max_out_fpr = float(max(out_row[out_best], 0.0))
                            worst_out = VOLUME_LABELS[out_best]
                        else:
                            deep_fpr_stack = np.stack(
                                [np.asarray(inj["deep_fpr"], dtype=np.float64) for _, inj in matched],
                                axis=0,
                            )
                            out_med = np.median(deep_fpr_stack, axis=0)
                            out_med[s_idx] = -1.0
                            out_best = int(np.argmax(out_med))
                            max_out_fpr = float(max(out_med[out_best], 0.0))
                            worst_out = VOLUME_LABELS[out_best]

                        table2_rows.append(
                            {
                                "structure": struct_name,
                                "locus": locus,
                                "method": method,
                                "stream": stream,
                                "band": band,
                                "moment_nam": float(mom),
                                "n_subjects": len(matched),
                                "inj_sensor_power_ratio_med": float(np.median(ratios)),
                                "inj_sensor_power_ratio_iqr": _iqr(ratios),
                                "inj_sensor_snr_db_med": float(np.median(snrs)),
                                "cohort_auc_db": _roc_auc(pos_db, neg_db),
                                "single_win_auc_pow_med": float(np.median(sw_pow)),
                                "single_win_auc_pow_q25": float(np.percentile(sw_pow, 25.0)),
                                "single_win_auc_db_med": float(np.median(sw_db)),
                                "single_win_auc_db_q25": float(np.percentile(sw_db, 25.0)),
                                "dle_excess_mm_med": float(np.median(dle_ex)),
                                "dle_raw_mm_med": float(np.median(dle_raw)),
                                "peak_in_target_frac": float(np.mean(pk_targ)),
                                "peak_in_target_n": int(sum(pk_targ)),
                                "peak_in_cortex_frac": float(np.mean(pk_ctx)),
                                "max_incoming_fpr": max_in_fpr,
                                "worst_incoming_source": worst_in_src,
                                "max_other_deep_fpr": max_out_fpr,
                                "worst_other_deep": worst_out,
                                "max_cortex_fpr": float(np.median(ctx_fprs)),
                                "worst_cortex_roi": _most_common_label(ctx_rois),
                            }
                        )

    # ------------------------------------------------------------------
    # Table 4: Part (c) descriptive Gamma-MAP (descriptive only)
    # ------------------------------------------------------------------
    table4_rows: list[dict[str, Any]] = []
    gmap_by_stream: dict[str, list[dict[str, Any]]] = {}
    for rec in gmap_records:
        gmap_by_stream.setdefault(str(rec["stream"]), []).append(rec)

    for stream in STREAMS:
        recs = gmap_by_stream.get(stream, [])
        if not recs:
            continue
        # Index null & injected calls per (hand, alpha, structure, moment)
        null_calls: dict[tuple[str, float], list[dict[str, Any]]] = {}
        inj_calls: dict[tuple[str, float, str, float], list[dict[str, Any]]] = {}
        for rec in recs:
            for c in rec["calls"]:
                hand = str(c["hand"])
                alpha_v = float(c["alpha"])
                if c["kind"] == "null":
                    null_calls.setdefault((hand, alpha_v), []).append(c)
                else:
                    inj_calls.setdefault(
                        (hand, alpha_v, str(c["structure"]), float(c["moment_nam"])), []
                    ).append(c)

        # Compute 95th percentile null energy thresholds per (hand, alpha)
        tau_gmap: dict[tuple[str, float], np.ndarray] = {}
        for key, nlist in null_calls.items():
            mat = np.array([c["structure_energies"] for c in nlist], dtype=np.float64)
            tau_gmap[key] = np.percentile(mat, 95.0, axis=0)

        # Group available injected keys cleanly
        combos_ha = sorted({(h, a) for (h, a, _, _) in inj_calls.keys()})
        for hand, alpha_v in combos_ha:
            nlist = null_calls.get((hand, alpha_v), [])
            if not nlist:
                continue
            null_e_mat = np.array([c["structure_energies"] for c in nlist], dtype=np.float64)
            null_tot = np.array([max(float(c["total_energy"]), 1e-30) for c in nlist], dtype=np.float64)
            tau_vec = tau_gmap[(hand, alpha_v)]

            avail_structs = [
                s for s in TIERED_STRUCTURES if any((hand, alpha_v, s, m) in inj_calls for m in DEEP_VAL_MOMENTS_NAM)
            ]
            for mom in DEEP_VAL_MOMENTS_NAM:
                # Precompute exceedance matrix over available injected structures
                exceed: dict[str, np.ndarray] = {}
                for s_src in avail_structs:
                    clist = inj_calls.get((hand, alpha_v, s_src, mom), [])
                    if clist:
                        emat = np.array([c["structure_energies"] for c in clist], dtype=np.float64)
                        exceed[s_src] = np.mean(emat > tau_vec[None, :], axis=0)

                for struct_name in avail_structs:
                    clist = inj_calls.get((hand, alpha_v, struct_name, mom), [])
                    if not clist:
                        continue
                    s_idx = VOLUME_LABELS.index(struct_name)
                    inj_e = np.array([float(c["structure_energies"][s_idx]) for c in clist], dtype=np.float64)
                    null_e = null_e_mat[:, s_idx]
                    null_share = null_e / null_tot
                    dle_all_vals = [float(c["dle_all_mm"]) for c in clist if c.get("dle_all_mm") is not None and np.isfinite(c["dle_all_mm"])]
                    dle_vol_vals = [float(c["dle_vol_mm"]) for c in clist if c.get("dle_vol_mm") is not None and np.isfinite(c["dle_vol_mm"])]

                    # Incoming active frac across other injected structures
                    best_in_val = 0.0
                    best_in_src = "none"
                    for s_src, ex_vec in exceed.items():
                        if s_src == struct_name:
                            continue
                        val = float(ex_vec[s_idx])
                        if val > best_in_val or best_in_src == "none":
                            best_in_val = val
                            best_in_src = s_src

                    # Outgoing active frac across all 16 other modelled structures
                    out_vec = exceed[struct_name].copy()
                    out_vec[s_idx] = -1.0
                    out_best_idx = int(np.argmax(out_vec))
                    best_out_val = float(max(out_vec[out_best_idx], 0.0))
                    best_out_name = VOLUME_LABELS[out_best_idx]

                    table4_rows.append(
                        {
                            "structure": struct_name,
                            "hand": hand,
                            "stream": stream,
                            "alpha": float(alpha_v),
                            "moment_nam": float(mom),
                            "converged_frac": float(np.mean([bool(c["converged"]) for c in clist])),
                            "n_iter_med": float(np.median([int(c["n_iterations"]) for c in clist])),
                            "null_active_frac": float(np.mean(null_e > 0.0)),
                            "null_energy_share_med": float(np.median(null_share)),
                            "cohort_auc_energy": _roc_auc(inj_e, null_e),
                            "dle_all_mm_med": float(np.median(dle_all_vals)) if dle_all_vals else float("nan"),
                            "dle_vol_mm_med": float(np.median(dle_vol_vals)) if dle_vol_vals else float("nan"),
                            "active_in_target_frac": float(np.mean([bool(c["active_in_target"]) for c in clist])),
                            "max_incoming_active_frac": best_in_val,
                            "worst_incoming_source": best_in_src,
                            "max_other_deep_active_frac": best_out_val,
                            "worst_other_deep": best_out_name,
                        }
                    )

    # ------------------------------------------------------------------
    # Table 5: Literature controls (Sections 5.1, 5.2, 5.3)
    # ------------------------------------------------------------------
    table5_rows: list[dict[str, Any]] = []

    # 5.1 Omitted structures
    omit_buckets: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for rec in ctrl_records:
        for item in rec.get("omitted_controls", []):
            key = (str(item["injected_locus"]), str(item["method"]), str(rec["stream"]), str(rec["band"]))
            omit_buckets.setdefault(key, []).append(item)
    for (locus, method, stream, band), items in sorted(omit_buckets.items()):
        dle_med = float(np.median([float(x["dle_excess_mm"]) for x in items]))
        for target_name in TIERED_STRUCTURES:
            attr_frac = float(np.mean([x["peak_deep_structure"] == target_name for x in items]))
            fpr_med = float(np.median([float(x["fpr_by_structure"][target_name]) for x in items]))
            pk_n = int(sum(x["global_peak_structure"] == target_name for x in items))
            table5_rows.append(
                {
                    "control_type": "omitted_structure",
                    "injected_locus": locus,
                    "method": method,
                    "stream": stream,
                    "band": band,
                    "moment_nam": BENCHMARK_MOMENT_NAM,
                    "n_subjects": len(items),
                    "fiducial_sd_mm": 0.0,
                    "mean_disp_mm": 0.0,
                    "target_structure": target_name,
                    "cohort_auc_or_attr_frac": attr_frac,
                    "fpr_at_p95": fpr_med,
                    "dle_mm_med": dle_med,
                    "peak_in_target_frac": float(pk_n / len(items)),
                    "peak_in_target_n": pk_n,
                }
            )

    # 5.2 Nearest-cortex confusion
    near_buckets: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = {}
    for rec in ctrl_records:
        for item in rec.get("nearest_cortex_controls", []):
            key = (
                str(item["control_type"]),
                str(item["injected_locus"]),
                str(item["target_structure"]),
                str(item["method"]),
                str(rec["stream"]),
                str(rec["band"]),
            )
            near_buckets.setdefault(key, []).append(item)
    for (ctype, locus, target_name, method, stream, band), items in sorted(near_buckets.items()):
        pos = np.array([float(x["inj_db_mean"]) for x in items], dtype=np.float64)
        neg = np.array([float(x["null_b0_db_mean"]) for x in items], dtype=np.float64)
        pk = [bool(x["peak_in_target"]) for x in items]
        table5_rows.append(
            {
                "control_type": ctype,
                "injected_locus": locus,
                "method": method,
                "stream": stream,
                "band": band,
                "moment_nam": BENCHMARK_MOMENT_NAM,
                "n_subjects": len(items),
                "fiducial_sd_mm": 0.0,
                "mean_disp_mm": 0.0,
                "target_structure": target_name,
                "cohort_auc_or_attr_frac": _roc_auc(pos, neg),
                "fpr_at_p95": float(np.median([float(x["fpr_at_p95"]) for x in items])),
                "dle_mm_med": float(np.median([float(x["dle_excess_mm"]) for x in items])),
                "peak_in_target_frac": float(np.mean(pk)),
                "peak_in_target_n": int(sum(pk)),
            }
        )

    # 5.3 Meyer fiducial co-registration controls
    coreg_buckets: dict[tuple[str, str, str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for rec in coreg_records:
        for item in rec.get("records", []):
            key = (str(item["structure"]), str(item["method"]), str(rec["stream"]), str(rec["band"]))
            coreg_buckets.setdefault(key, []).append((rec, item))
    table5_coreg_rows: list[dict[str, Any]] = []
    for (struct_name, method, stream, band), pairs in sorted(coreg_buckets.items()):
        pos = np.array([float(item["inj_db_mean"]) for _, item in pairs], dtype=np.float64)
        neg = np.array([float(item["null_db_mean"]) for _, item in pairs], dtype=np.float64)
        pk = [bool(item["peak_in_target"]) for _, item in pairs]
        sd_val = float(np.median([float(rec["perturbation"]["sd_mm"]) for rec, _ in pairs]))
        disp_med = float(np.median([float(rec["perturbation"]["mean_disp_mm"]) for rec, _ in pairs]))
        row_c = {
            "control_type": "coreg_fiducial",
            "injected_locus": struct_name,
            "method": method,
            "stream": stream,
            "band": band,
            "moment_nam": BENCHMARK_MOMENT_NAM,
            "n_subjects": len(pairs),
            "fiducial_sd_mm": sd_val,
            "mean_disp_mm": disp_med,
            "target_structure": struct_name,
            "cohort_auc_or_attr_frac": _roc_auc(pos, neg),
            "fpr_at_p95": float(np.median([float(item["fpr_at_p95"]) for _, item in pairs])),
            "dle_mm_med": float(np.median([float(item["dle_excess_mm"]) for _, item in pairs])),
            "peak_in_target_frac": float(np.mean(pk)),
            "peak_in_target_n": int(sum(pk)),
        }
        table5_rows.append(row_c)
        table5_coreg_rows.append(row_c)

    # ------------------------------------------------------------------
    # Table 6: Frozen Section 3 decision verdict
    # ------------------------------------------------------------------
    if require_full_cohort:
        expected_subjects = set(ALL_SUBJECTS)
        missing_entries: list[str] = []
        for stream in STREAMS:
            for band in DEEP_VAL_BANDS:
                present = {str(r["subject"]) for r in osc_by_sb.get((stream, band), [])}
                missing = sorted(expected_subjects - present)
                if missing:
                    missing_entries.append(
                        f"osc({stream}, {band}): missing {len(missing)}/{len(ALL_SUBJECTS)} "
                        f"[{', '.join(missing)}]"
                    )
        if coreg_records:
            for (struct_name, method, stream, band), pairs in sorted(coreg_buckets.items()):
                present = {str(rec["subject"]) for rec, _ in pairs}
                missing = sorted(expected_subjects - present)
                if missing:
                    missing_entries.append(
                        f"coreg({struct_name}, {method}, {stream}, {band}): "
                        f"missing {len(missing)}/{len(ALL_SUBJECTS)} [{', '.join(missing)}]"
                    )
        if missing_entries:
            raise ValueError(
                "Incomplete cohort for Table 6 decision verdict "
                f"(require_full_cohort=True; expected all {len(ALL_SUBJECTS)} participants): "
                + "; ".join(missing_entries)
            )

    n_subjects_obs = max((len(v) for v in osc_by_sb.values()), default=32)
    table6_rows = evaluate_decision_rule(
        table1_rows, table2_rows, table5_coreg_rows, n_subjects=n_subjects_obs, rule=FROZEN_RULE,
    )
    table6b_rows = evaluate_decision_rule(
        table1_rows,
        table2_rows,
        table5_coreg_rows,
        n_subjects=n_subjects_obs,
        rule=EXPLORATORY_RULE,
        pass_label="EXPLORATORY_PASS",
        fail_label="EXPLORATORY_FAIL",
    )

    # ------------------------------------------------------------------
    # Table 7: Provenance and job execution audit
    # ------------------------------------------------------------------
    slurm_audit_path = in_root / "slurm_jobs.json"
    slurm_audit: dict[str, dict[str, Any]] = {}
    if slurm_audit_path.is_file():
        slurm_audit = json.loads(slurm_audit_path.read_text(encoding="utf-8"))

    table7_rows: list[dict[str, Any]] = []
    for arr_name, expected_n, recs in (
        ("A1_cp4-osc", 128, osc_records),
        ("A2_cp4-gmap", 64, gmap_records),
        ("A3_cp4-ctrl", 16, ctrl_records),
        ("A4_cp4-coreg", 128, coreg_records),
    ):
        elapsed = [float(r.get("elapsed_s", 0.0)) for r in recs]
        audit = slurm_audit.get(arr_name, {})
        commits = [str(r.get("git_commit") or "") for r in recs if r.get("git_commit")]
        mnes = [str(r.get("mne_version") or "") for r in recs if r.get("mne_version")]
        n_ok = int(audit.get("completed_ok", len(recs)))
        n_tot = int(audit.get("n_tasks", len(recs) if recs else expected_n))
        table7_rows.append(
            {
                "array_name": arr_name,
                "job_id": str(audit.get("job_id", "local")),
                "n_tasks": n_tot,
                "completed_ok": n_ok,
                "failed": int(audit.get("failed", max(0, n_tot - n_ok) if recs else 0)),
                "elapsed_med_s": float(np.median(elapsed)) if elapsed else 0.0,
                "elapsed_max_s": float(np.max(elapsed)) if elapsed else 0.0,
                "maxrss_max_gib": float(audit.get("maxrss_max_gib", 0.0)),
                "core_hours": float(audit.get("core_hours", sum(elapsed) * 4.0 / 3600.0)),
                "git_commit": _most_common_label(commits) if commits else str(meta.get("git_commit") or "unknown"),
                "mne_version": _most_common_label(mnes) if mnes else str(meta.get("mne_version") or mne.__version__),
                "account": str(audit.get("account", "rrg-kjerbi_cpu")),
            }
        )

    # ------------------------------------------------------------------
    # Table 8: Pairwise structure centroid distances across cohort grids
    # ------------------------------------------------------------------
    table8_rows = compute_centroid_distances(subject_centroids) if subject_centroids else []

    # ------------------------------------------------------------------
    # Write all tables atomically (TSV + machine-readable JSON + Table 3 HDF5)
    # ------------------------------------------------------------------
    outputs: list[Path] = []
    table_specs = (
        ("table1_cortex_only_null", table1_rows, TABLE1_COLUMNS),
        ("table2_injected_detection", table2_rows, TABLE2_COLUMNS),
        ("table4_gamma_map_evoked", table4_rows, TABLE4_COLUMNS),
        ("table5_literature_controls", table5_rows, TABLE5_COLUMNS),
        ("table6_decision_verdict", table6_rows, TABLE6_COLUMNS),
        ("table7_provenance_and_jobs", table7_rows, TABLE7_COLUMNS),
        ("table8_structure_centroid_distances", table8_rows, TABLE8_COLUMNS),
    )
    for stem, rows, cols in table_specs:
        outputs.append(_atomic_write_tsv(report_dir / f"{stem}.tsv", rows, cols))
        outputs.append(
            _atomic_write_json(
                report_dir / f"{stem}.json",
                {
                    **meta,
                    "frozen_rule": FROZEN_RULE,
                    "columns": list(cols),
                    "n_rows": len(rows),
                    "rows": rows,
                },
            )
        )

    outputs.append(
        _atomic_write_tsv(report_dir / "table6b_exploratory_verdict.tsv", table6b_rows, TABLE6_COLUMNS)
    )
    outputs.append(
        _atomic_write_json(
            report_dir / "table6b_exploratory_verdict.json",
            {
                **meta,
                "rule_name": "exploratory",
                "exploratory_rule": EXPLORATORY_RULE,
                "columns": list(TABLE6_COLUMNS),
                "n_rows": len(table6b_rows),
                "rows": table6b_rows,
            },
        )
    )

    # Table 3: HDF5 spillover matrices
    t3_path = report_dir / "table3_spillover_matrices.h5"

    def _write_table3(handle: h5py.File) -> None:
        handle.attrs.update({**provenance_metadata(hdf5=True)})
        handle.create_dataset("structures", data=np.array(VOLUME_LABELS, dtype="S"))
        for (method, stream, band, mom), med_mat in sorted(spillover_med.items()):
            mom_key = f"{mom:g}"
            grp = handle.require_group(f"{method}/{stream}/{band}/{mom_key}")
            grp.create_dataset("fpr_median", data=med_mat)
            grp.create_dataset("fpr_q75", data=spillover_q75[(method, stream, band, mom)])

    _atomic_write_hdf5(t3_path, _write_table3)
    outputs.append(t3_path)

    # ------------------------------------------------------------------
    # Render figures 1-5 (PNG + PDF, atomic writes)
    # ------------------------------------------------------------------
    outputs.extend(_plot_fig1_cortex_only_null(osc_records, table1_rows, report_dir))
    outputs.extend(_plot_fig2_detection_curves(table2_rows, report_dir))
    outputs.extend(_plot_fig3_localisation_and_spillover(table2_rows, spillover_med, report_dir))
    outputs.extend(_plot_fig4_gamma_map_evoked(table4_rows, report_dir))
    outputs.extend(_plot_fig5_literature_controls(table2_rows, table5_rows, report_dir))

    # Write passing_criteria1_to_4.json (frozen) and passing_criteria1_to_4_exploratory.json (exploratory)
    # so `meg deep-validation coreg` can auto-discover passing structures.
    passing_frozen = passing_criteria1_to_4(table6_rows)
    passing_frozen_all = sorted({s for vals in passing_frozen.values() for s in vals})
    passing_path = _atomic_write_json(
        report_dir / "passing_criteria1_to_4.json",
        {
            **meta,
            "rule": "frozen",
            "by_band": passing_frozen,
            "structures": passing_frozen_all,
        },
    )
    outputs.append(passing_path)

    passing_exploratory = passing_criteria1_to_4(table6b_rows)
    passing_exploratory_all = sorted({s for vals in passing_exploratory.values() for s in vals})
    passing_exploratory_path = _atomic_write_json(
        report_dir / "passing_criteria1_to_4_exploratory.json",
        {
            **meta,
            "rule": "exploratory",
            "by_band": passing_exploratory,
            "structures": passing_exploratory_all,
        },
    )
    outputs.append(passing_exploratory_path)

    manifest_path = _atomic_write_json(
        report_dir / "manifest.json",
        {
            **meta,
            "frozen_rule": FROZEN_RULE,
            "exploratory_rule": EXPLORATORY_RULE,
            "input_counts": {
                "osc": len(osc_paths),
                "gmap": len(gmap_paths),
                "ctrl": len(ctrl_paths),
                "coreg": len(coreg_paths),
            },
            "interpretable_cells": [
                {
                    "structure": r["structure"],
                    "method": r["method"],
                    "band": r["band"],
                }
                for r in table6_rows
                if r["verdict"] == "INTERPRETABLE"
            ],
            "exploratory_pass_cells": [
                {
                    "structure": r["structure"],
                    "method": r["method"],
                    "band": r["band"],
                }
                for r in table6b_rows
                if r["verdict"] == "EXPLORATORY_PASS"
            ],
            "passing_criteria1_to_4_union": union_passing_criteria1_to_4(
                passing_frozen, passing_exploratory
            ),
            "outputs": [p.name for p in outputs],
        },
    )
    outputs.append(manifest_path)

    if project_copy_dir is not None:
        dst_dir = Path(project_copy_dir)
        for src_file in outputs:
            _atomic_copy_file(src_file, dst_dir / src_file.name)

    return WorkflowResult(
        stage="deep_validation_aggregate",
        inputs=tuple([*osc_paths, *gmap_paths, *ctrl_paths, *coreg_paths]),
        outputs=tuple(outputs),
        settings={
            "in_dir": str(in_root),
            "report_dir": str(report_dir),
            "project_copy_dir": str(project_copy_dir) if project_copy_dir is not None else None,
            "n_osc": len(osc_paths),
            "n_gmap": len(gmap_paths),
            "n_ctrl": len(ctrl_paths),
            "n_coreg": len(coreg_paths),
        },
    )
