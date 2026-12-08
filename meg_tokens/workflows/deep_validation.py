"""Deep-source validation workflow (sLORETA, band LCMV, descriptive Gamma-MAP).

Implements cortex-only null calibration, deep dipole injection across four
moments, descriptive Gamma-MAP on averaged button-press evokeds, omitted and
nearest-cortex controls, cohort aggregation, decision-rule evaluation, and
publication figures.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import mne
import numpy as np
from scipy import signal
from sklearn.metrics import roc_auc_score

from meg_tokens.core import STREAMS, ProjectConfig, RunSpec, WorkflowResult
from meg_tokens.io import DerivativeLayout, require_file
from meg_tokens.io.atomic import atomic_save_figure, atomic_write_hdf5, atomic_write_json, atomic_write_tsv
from meg_tokens.meg.band_power import BANDS, _filter_kwargs, averaging_matrix, band_passed, half_length, hcp_labels, matrix_power
from meg_tokens.meg.meg_bids import nearest_emptyroom
from meg_tokens.meg.preprocessing import magnetometer_names
from meg_tokens.meg.sources import (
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
    inverse_matrix,
    preprocess_emptyroom,
    provenance_metadata,
    resolution_matrix,
    valid_sample_mask,
)
from meg_tokens.workflows.sources import load_cleaning_map

DEEP_VAL_BANDS: tuple[str, ...] = tuple(BANDS)
DEEP_VAL_CARRIERS_HZ: dict[str, float] = {band: 0.5 * (low + high) for band, (low, high) in BANDS.items()}
DEEP_VAL_MOMENTS_NAM: tuple[float, ...] = (5.0, 10.0, 20.0, 40.0)
BENCHMARK_MOMENT_NAM: float = 20.0
DEFAULT_SEED: int = 20261206
DEFAULT_N_NULL_BLOCKS: int = 5
DEFAULT_N_TRIALS_PER_BLOCK: int = 50
LEAKAGE_GAIN_FLOOR_DB: float = 0.05
GAMMA_MAP_ALPHAS: tuple[float, ...] = (0.5, 1.0)
GAMMA_MAP_DEFAULTS: dict[str, int | float] = {"maxit": 10000, "tol": 1e-6, "update_mode": 1}

FROZEN_RULE: dict[str, float | int] = {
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

EXPLORATORY_RULE: dict[str, float | int] = {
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

THRESHOLD_ATOL: float = 1e-9
CEREBELLAR_LATERAL_STRUCTURES: tuple[str, ...] = ("Right-Cerebellum-Cortex", "Left-Cerebellum-Cortex")
OMITTED_CONTROL_STRUCTURES: tuple[str, ...] = ("Right-VentralDC", "Right-Cerebellum-White-Matter")
NEAREST_CORTEX_TARGETS: tuple[str, ...] = ("Left-Hippocampus", "Left-Amygdala")
ALL_SUBJECTS: tuple[str, ...] = tuple(f"H{i:02d}" for i in range(1, 33))

STRUCTURE_TIERS: dict[str, tuple[str, ...]] = {
    "Tier 1: Cerebellum": ("Right-Cerebellum-Cortex", "Left-Cerebellum-Cortex"),
    "Tier 2: Thalamus & Basal Ganglia": (
        "Left-Thalamus-Proper", "Right-Thalamus-Proper", "Left-Putamen", "Right-Putamen",
        "Left-Caudate", "Right-Caudate", "Left-Pallidum", "Right-Pallidum",
        "Left-Accumbens-area", "Right-Accumbens-area",
    ),
    "Tier 3: Medial Temporal & Brain-Stem": (
        "Left-Hippocampus", "Right-Hippocampus", "Left-Amygdala", "Right-Amygdala", "Brain-Stem",
    ),
}
TIERED_STRUCTURES: tuple[str, ...] = tuple(name for names in STRUCTURE_TIERS.values() for name in names)
OSC_METHODS: tuple[str, ...] = ("sloreta", "lcmv")
_VOLUME_INDEX: dict[str, int] = {name: i for i, name in enumerate(VOLUME_LABELS)}
_GMAP_ITER_RE = re.compile(r"Iteration:\s*(\d+).*?convergence:\s*([0-9.eE+-]+)")


@dataclass
class SubjectRun1Assets:
    """Loaded Fast run 1 forward, inverse, parcellation, empty-room, and band assets."""

    layout: DerivativeLayout
    subjects_dir: Path
    operator: np.ndarray
    rank: int
    fwd_path: Path
    inv_path: Path
    fwd: mne.Forward
    inv: mne.minimum_norm.InverseOperator
    fwd_clean: mne.Forward
    fwd_mag: mne.Forward
    fwd_ctx_mag: mne.Forward
    inv_names: list[str]
    mag_names: list[str]
    k_inv: np.ndarray
    n_cortex: int
    n_vol: int
    sim_info: mne.Info
    anatomy: str
    labels: list[mne.Label]
    structures: dict[str, np.ndarray]
    avg_mat: Any
    er_clean: np.ndarray
    er_meta: dict[str, Any]
    noise_cov_path: Path | None = None
    band_noise_cov: mne.Covariance | None = None
    snr_rec: float | None = None


def child_rng(base_seed: int, *tags: Any) -> np.random.Generator:
    """Derive an independent deterministic Generator from ``base_seed`` and string tags."""
    payload = "|".join([str(int(base_seed)), *(str(t) for t in tags)]).encode("utf-8")
    seed_int = int.from_bytes(hashlib.sha256(payload).digest()[:16], "little")
    return np.random.default_rng(seed_int)


def random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    """Draw a unit vector uniformly on S^2."""
    vec = rng.standard_normal(3)
    return vec / float(np.linalg.norm(vec))


def _roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    p = np.asarray(pos, dtype=np.float64).ravel()
    n = np.asarray(neg, dtype=np.float64).ravel()
    p, n = p[np.isfinite(p)], n[np.isfinite(n)]
    if p.size == 0 or n.size == 0:
        raise ValueError(f"ROC-AUC requires non-empty finite pos ({p.size}) and neg ({n.size}) arrays")
    y_true = np.concatenate([np.ones(p.size, dtype=int), np.zeros(n.size, dtype=int)])
    return float(roc_auc_score(y_true, np.concatenate([p, n])))


def _iqr(values: Sequence[float] | np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    q75, q25 = np.percentile(arr, [75.0, 25.0])
    return float(q75 - q25)


def _decode_str(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, (bytes, np.bytes_)) else str(value)


def _pick_mag_info(info: mne.Info, ch_names: Sequence[str]) -> mne.Info:
    picks = [info["ch_names"].index(name) for name in ch_names]
    sub = mne.pick_info(info, picks, copy=True, verbose=False)
    sub["bads"] = []
    return sub


def _tukey_envelope(length: int, ramp_samples: int) -> np.ndarray:
    ramp = max(0, min(int(ramp_samples), length // 2))
    return signal.windows.tukey(length, alpha=min(1.0, (2.0 * ramp) / float(length))).astype(np.float64)


def _weighted_finite_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    w = weights.reshape((-1,) + (1,) * (values.ndim - 1))
    valid = np.isfinite(values) & (w > 0.0)
    w_valid = np.where(valid, w, 0.0)
    denom = w_valid.sum(axis=0)
    out = np.zeros(values.shape[1:], dtype=np.float64)
    np.divide(np.where(valid, values * w_valid, 0.0).sum(axis=0), denom, out=out, where=denom > 0.0)
    return out


def _vol_to_struct(n_vol: int, structures: Mapping[str, np.ndarray]) -> np.ndarray:
    mapping = np.full(int(n_vol), -1, dtype=int)
    for s_idx, name in enumerate(VOLUME_LABELS):
        mapping[structures[name]] = s_idx
    return mapping


def _passes_c2(gain_med: float | None, n_valid: int | None, rule: Mapping[str, float | int] = FROZEN_RULE) -> bool:
    return bool(
        gain_med is not None
        and n_valid is not None
        and n_valid >= int(rule["c2_min_valid_gain"])
        and np.isfinite(gain_med)
        and gain_med <= float(rule["c2_leakage_gain_med"]) + THRESHOLD_ATOL
    )


def _median_where(
    rows: Sequence[Mapping[str, Any]],
    key: str,
    *,
    predicate: Callable[[Mapping[str, Any]], bool],
) -> float:
    vals = [float(r[key]) for r in rows if predicate(r)]
    return float(np.median(vals)) if vals else float("nan")


def write_hdf5_tree(
    path: str | Path,
    tree: Mapping[str, Any],
    *,
    attrs: Mapping[str, Any] | None = None,
    compress_min_size: int | None = None,
    compression_opts: int = 4,
) -> Path:
    """Atomically write nested dict/array trees and root attributes to an HDF5 file."""
    def _populate(group: h5py.Group, mapping: Mapping[str, Any]) -> None:
        for key, value in mapping.items():
            if isinstance(value, Mapping):
                _populate(group.require_group(key), value)
                continue
            arr = (
                np.asarray(value, dtype="S")
                if isinstance(value, (list, tuple)) and value and isinstance(value[0], str)
                else np.asarray(value)
            )
            if compress_min_size is not None and arr.ndim >= 2 and arr.size > compress_min_size:
                group.create_dataset(key, data=arr, compression="gzip", compression_opts=compression_opts)
            else:
                group.create_dataset(key, data=arr)

    def _write(handle: h5py.File) -> None:
        if attrs:
            for key, val in attrs.items():
                handle.attrs[key] = np.asarray(val, dtype=np.float64) if isinstance(val, list) else val
        _populate(handle, tree)

    return atomic_write_hdf5(path, _write)


def full_brain_target_power(weights: np.ndarray, sig_targ: np.ndarray, *, n_vol: int = 0) -> np.ndarray:
    """Mean target-window power per source via the sensor covariance quadratic form."""
    w = np.ascontiguousarray(weights, dtype=np.float64)
    zr = np.ascontiguousarray(sig_targ.real, dtype=np.float64)
    zi = np.ascontiguousarray(sig_targ.imag, dtype=np.float64)
    cov = (zr @ zr.T + zi @ zi.T) / float(sig_targ.shape[1])
    row_power = np.sum((w @ cov) * w, axis=1)
    if n_vol > 0:
        n_cortex = w.shape[0] - 3 * n_vol
        return np.concatenate([row_power[:n_cortex], row_power[n_cortex:].reshape(n_vol, 3).sum(axis=1)])
    return row_power


def slice_cortical_forward(fwd_clean: mne.Forward, ch_names: Sequence[str] | None = None) -> mne.Forward:
    """Extract the 2-space cortical forward carrying ``M G_ctx`` in ``sol['data']`` and ``_orig_sol``."""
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
    return fwd_ctx


def cortical_task_weights(layout: DerivativeLayout, subject: str, stream: str, band: str) -> tuple[np.ndarray, np.ndarray]:
    """Trial-weighted cortical amplitude weights from ``go [-0.2, 0]`` and ``enter [-0.5, 0]`` s."""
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
            cond_pow = np.asarray(handle["condition_power"][:, band_idx, :360, :][:, :, span], dtype=np.float64)
        return np.sqrt(np.maximum(_weighted_finite_mean(np.nanmean(cond_pow, axis=-1), cond_n), 0.0))

    return _load_window_amp("go", -0.2, 0.0), _load_window_amp("enter", -0.5, 0.0)


def cleaned_emptyroom_data(
    project: ProjectConfig, subject: str, sim_info: mne.Info, operator: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load the nearest empty-room recording, preprocess it identically, and project through ``M``."""
    er_path, hours = nearest_emptyroom(project.bids_root, subject)
    er_raw, er_record = preprocess_emptyroom(er_path)
    er_mag = er_raw.get_data(picks=magnetometer_names(sim_info)).astype(np.float64, copy=False)
    er_clean = np.ascontiguousarray(operator @ er_mag, dtype=np.float64)
    return er_clean, {
        **er_record,
        "hours_from_recording": round(float(hours), 1),
        "sfreq": float(er_raw.info["sfreq"]),
        "n_times": int(er_clean.shape[1]),
    }


def recorded_band_snr(raw_real: mne.io.BaseRaw, er_clean_raw: mne.io.BaseRaw, band: str) -> float:
    """Band-limited excess brain power over cleaned empty-room noise power across magnetometers."""
    cov_real, _ = empirical_band_covariance(raw_real, band, n_jobs=1)
    cov_er, _ = empirical_band_covariance(er_clean_raw, band, n_jobs=1)
    p_er = float(np.trace(cov_er.data))
    if p_er <= 0.0:
        raise ValueError(f"Empty-room {band} covariance trace must be positive (got {p_er})")
    return float(max((float(np.trace(cov_real.data)) - p_er) / p_er, 0.1))


def make_trial_grid(
    sfreq: float, n_valid_total: int, half_len: int, n_trials: int = DEFAULT_N_TRIALS_PER_BLOCK,
) -> tuple[np.ndarray, int, int]:
    """Place ``n_trials`` non-overlapping 1.0 s trials (0.5 s base + 0.5 s target) inside FIR margins."""
    n_req = int(n_trials)
    if n_req < 1:
        raise ValueError(f"n_trials must be >= 1 (got {n_trials})")
    base_len = int(round(0.5 * sfreq))
    targ_len = int(round(0.5 * sfreq))
    trial_len = base_len + targ_len
    margin = int(half_len) + int(round(0.2 * sfreq))
    usable = int(n_valid_total) - 2 * margin
    if usable < n_req * trial_len:
        raise ValueError(
            f"Usable span ({usable} samples) cannot fit {n_req} trials of {trial_len} samples "
            f"(n_valid_total={n_valid_total}, half_len={half_len}, sfreq={sfreq})"
        )
    step = usable // n_req
    return margin + np.arange(n_req, dtype=int) * step, base_len, targ_len


def emptyroom_segment(
    er_clean: np.ndarray,
    n_sim: int,
    *,
    shift: int | None = None,
    block_idx: int = 0,
    n_blocks: int = DEFAULT_N_NULL_BLOCKS,
    crossfade_samples: int = 0,
) -> np.ndarray:
    """Extract an ``(n_ch, n_sim)`` empty-room segment by block index (``shift=None``) or cyclic shift."""
    n_er = int(er_clean.shape[1])
    if int(n_sim) > n_er:
        raise ValueError(f"Requested block length ({n_sim}) exceeds empty-room length ({n_er}).")
    if shift is None:
        if block_idx == 0:
            return er_clean[:, :n_sim]
        if (block_idx + 1) * n_sim <= n_er:
            return er_clean[:, block_idx * n_sim : (block_idx + 1) * n_sim]
        roll_shift = int((block_idx * n_sim) // max(int(n_blocks), 1))
        return np.roll(er_clean[:, :n_sim], roll_shift, axis=1)

    start = int(shift) % n_er
    end = start + int(n_sim)
    if end <= n_er:
        return np.ascontiguousarray(er_clean[:, start:end], dtype=np.float64)
    head_len = end - n_er
    cf = min(int(crossfade_samples), n_er - start, n_er - int(n_sim))
    if cf > 0 and head_len + cf <= n_er:
        theta = np.linspace(0.0, 0.5 * np.pi, cf, dtype=np.float64)
        seam = np.cos(theta)[None, :] * er_clean[:, n_er - cf : n_er] + np.sin(theta)[None, :] * er_clean[:, :cf]
        return np.ascontiguousarray(
            np.concatenate([er_clean[:, start : n_er - cf], seam, er_clean[:, cf : head_len + cf]], axis=1),
            dtype=np.float64,
        )
    return np.ascontiguousarray(np.concatenate([er_clean[:, start:], er_clean[:, :head_len]], axis=1), dtype=np.float64)


def closed_loop_null_shifts(n_er: int, block_idx: int, n_null_blocks: int, r_leak: int) -> tuple[int, list[int]]:
    """Return ``(obs_shift, leak_shifts)`` around the cyclic empty-room ring for one null block."""
    k_ref = max(int(n_null_blocks), DEFAULT_N_NULL_BLOCKS)
    step_r = max(int(n_er) // (1 + int(r_leak)), 1)
    obs_shift = (int(block_idx) * int(n_er)) // k_ref
    return obs_shift, [(obs_shift + (r + 1) * step_r) % int(n_er) for r in range(int(r_leak))]


def closed_loop_injection_leak_shifts(n_er: int, r_leak: int, rng: np.random.Generator) -> list[int]:
    """Return ``r_leak`` cyclic empty-room shifts separated from Block 0 (shift 0) and each other."""
    step_r = max(int(n_er) // (1 + int(r_leak)), 1)
    max_jitter = step_r // 4
    jitter = int(rng.integers(-max_jitter, max_jitter + 1)) if max_jitter > 0 else 0
    return [((r + 1) * step_r + jitter) % int(n_er) for r in range(int(r_leak))]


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
    """Generate one SNR-matched cortex-only null block via ``SourceSimulator.get_stc()`` + ``apply_forward_raw``."""
    if not np.isfinite(snr_rec) or float(snr_rec) <= 0.0:
        raise ValueError(f"snr_rec must be finite and positive (got {snr_rec!r})")
    sim_info = _pick_mag_info(info, list(fwd_ctx_mag["sol"]["row_names"]))
    sfreq = float(sim_info["sfreq"])
    n_sim = int(er_seg.shape[1])

    env = np.zeros(n_sim, dtype=np.float64)
    win_ctx = _tukey_envelope(targ_len, int(round(0.05 * sfreq)))
    for onset in onsets:
        t0 = int(onset) + base_len
        env[t0 : t0 + targ_len] = win_ctx

    filtered = mne.filter.filter_data(
        rng.standard_normal((len(labels), n_sim)), sfreq, **_filter_kwargs(band), n_jobs=1, verbose=False
    )
    std = filtered.std(axis=1, keepdims=True)
    unit_waves = np.divide(filtered, np.where(std > 0.0, std, 1.0))

    sim = mne.simulation.SourceSimulator(fwd_ctx_mag["src"], tstep=1.0 / sfreq, duration=n_sim / sfreq, first_samp=0)
    events = np.array([[0, 0, 1]], dtype=int)
    n_added = 0
    for idx, label in enumerate(labels):
        hemi = 0 if label.hemi == "lh" else 1
        n_vert = int(np.isin(fwd_ctx_mag["src"][hemi]["vertno"], label.vertices).sum())
        wb, wt = float(w_base[idx]), float(w_targ[idx])
        if n_vert == 0 or (wb == 0.0 and wt == 0.0):
            continue
        sim.add_data(label, unit_waves[idx] * (((1.0 - env) * wb + env * wt) / float(n_vert)), events)
        n_added += 1
    if n_added == 0:
        raise ValueError("No cortical labels had both source-space vertices and non-zero weights")

    raw_ctx = mne.apply_forward_raw(fwd_ctx_mag, sim.get_stc(), sim_info, verbose=False)
    y_ctx = raw_ctx.get_data()[:, :n_sim]
    if raw_ctx.n_times != n_sim:
        raw_ctx = mne.io.RawArray(y_ctx, sim_info.copy(), verbose=False)

    er_raw = mne.io.RawArray(er_seg.astype(np.float64, copy=True), sim_info.copy(), verbose=False)
    cov_ctx_sim, _ = empirical_band_covariance(raw_ctx, band, n_jobs=1)
    cov_er_sim, _ = empirical_band_covariance(er_raw, band, n_jobs=1)
    p_ctx, p_er = float(np.trace(cov_ctx_sim.data)), float(np.trace(cov_er_sim.data))
    if p_ctx <= 0.0 or p_er <= 0.0:
        raise ValueError(f"Non-positive simulated band power trace (p_ctx={p_ctx}, p_er={p_er})")

    scale_ctx = float(np.sqrt(float(snr_rec) * p_er / p_ctx))
    return mne.io.RawArray(scale_ctx * y_ctx + er_seg, sim_info.copy(), verbose=False), scale_ctx


def cortical_ctf_weights(
    resmat: np.ndarray,
    src: mne.SourceSpaces,
    labels: Sequence[mne.Label],
    targets: Mapping[str, np.ndarray] | Sequence[Sequence[int]],
    *,
    avg_mat: Any = None,
    return_row_energy: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Normalised cortical CTF energy fractions per target via ``mne.minimum_norm.get_cross_talk``."""
    n_cortex = int(src[0]["nuse"] + src[1]["nuse"])
    n_labels = len(labels)
    if avg_mat is None:
        avg_mat, _ = averaging_matrix(src, list(labels), {})
    ctx_ind = avg_mat[:n_labels, :n_cortex].copy()
    ctx_ind.data = np.ones_like(ctx_ind.data)

    if isinstance(targets, Mapping):
        names = list(VOLUME_LABELS) if all(name in targets for name in VOLUME_LABELS) else list(targets)
        index_groups = [(n_cortex + np.asarray(targets.get(name, ()), dtype=int)).tolist() for name in names]
    else:
        index_groups = [np.asarray(group, dtype=int).tolist() for group in targets]

    weights = np.zeros((len(index_groups), n_labels), dtype=np.float64)
    row_energy = np.zeros(len(index_groups), dtype=np.float64)
    for row_i, idx in enumerate(index_groups):
        if not idx:
            continue
        ctf = mne.minimum_norm.get_cross_talk(resmat, src, idx, mode=None, vector=False, verbose=False)
        raw = np.asarray(ctx_ind @ np.sum(ctf.data[:n_cortex] ** 2, axis=1), dtype=np.float64).ravel()
        total = float(raw.sum())
        row_energy[row_i] = total
        if total > 0.0:
            weights[row_i] = raw / total
    return (weights, row_energy) if return_row_energy else weights


def compute_leakage_gain(
    deep_null_db: np.ndarray,
    ctx_null_db: np.ndarray,
    ctf_weights: np.ndarray,
    floor_db: float = LEAKAGE_GAIN_FLOOR_DB,
) -> dict[str, np.ndarray]:
    """CTF-weighted leakage gain with ``floor_db`` unsigned-shift fallback and NaN handling."""
    deep = np.asarray(deep_null_db, dtype=np.float64)
    ctx = np.asarray(ctx_null_db, dtype=np.float64)
    w = np.asarray(ctf_weights, dtype=np.float64)
    if w.shape != (deep.size, ctx.size):
        raise ValueError(f"ctf_weights shape {w.shape} does not match ({deep.size}, {ctx.size})")

    ctx_safe = np.where(np.isfinite(ctx), ctx, 0.0)
    driver_signed, driver_abs = w @ ctx_safe, w @ np.abs(ctx_safe)
    gain = np.full(deep.size, np.nan, dtype=np.float64)
    used_abs = np.zeros(deep.size, dtype=bool)
    is_nan = np.zeros(deep.size, dtype=bool)
    for s_idx in range(deep.size):
        num = abs(float(deep[s_idx]))
        d_signed, d_abs = abs(float(driver_signed[s_idx])), float(driver_abs[s_idx])
        if d_signed >= floor_db:
            gain[s_idx] = num / d_signed
        elif d_abs >= floor_db:
            used_abs[s_idx] = True
            gain[s_idx] = num / d_abs
        else:
            is_nan[s_idx] = True
    return {"leakage_gain": gain, "ctx_driver_db": driver_signed, "used_abs_fallback": used_abs, "is_nan_denom": is_nan}


def select_deep_dipole(
    fwd: mne.Forward, structures: Mapping[str, np.ndarray], name: str, locus: str = "centroid",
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
        lat = rr[abs_x >= q75]
        sign_x = 1.0 if float(np.mean(lat[:, 0])) >= 0.0 else -1.0
        target = np.array([sign_x * q75, *lat[:, 1:].mean(axis=0)], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported locus {locus!r}; expected 'centroid' or 'lateral'")
    best = int(np.argmin(np.linalg.norm(rr - target, axis=1)))
    return int(where[best]), rr[best].copy()


def simulate_burst_raw(
    sim_info: mne.Info,
    fwd_mag: mne.Forward,
    vert_idx: int,
    moment_nam: float,
    band: str,
    n_times: int,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    rng: np.random.Generator,
    *,
    ori_unit: np.ndarray | None = None,
) -> mne.io.RawArray:
    """Project one narrow-band sine burst through ``M G`` for mixed-volume, volume-only, or cortical vertices."""
    sfreq = float(sim_info["sfreq"])
    f0 = DEEP_VAL_CARRIERS_HZ[band]
    moment_am = float(moment_nam) * 1e-9
    win = _tukey_envelope(targ_len, int(round(0.1 * sfreq)))
    t_win = np.arange(targ_len, dtype=np.float64) / sfreq

    wave = np.zeros(int(n_times), dtype=np.float64)
    for onset in onsets:
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        t0 = int(onset) + base_len
        wave[t0 : t0 + targ_len] = moment_am * win * np.sin(2.0 * np.pi * f0 * t_win + phi)

    src = fwd_mag["src"]
    if ori_unit is None:
        n_lh = int(src[0]["nuse"])
        if int(vert_idx) < n_lh:
            verts = [np.array([int(src[0]["vertno"][int(vert_idx)])], dtype=int), np.array([], dtype=int)]
        else:
            verts = [np.array([], dtype=int), np.array([int(src[1]["vertno"][int(vert_idx) - n_lh])], dtype=int)]
        stc = mne.SourceEstimate(wave[None, :], vertices=verts, tmin=0.0, tstep=1.0 / sfreq)
        return mne.apply_forward_raw(fwd_mag, stc, sim_info, verbose=False)

    ori = np.asarray(ori_unit, dtype=np.float64)
    vec_data = ((ori / float(np.linalg.norm(ori)))[:, None] * wave[None, :])[None, :, :]
    if len(src) == 3:
        vol_vno = int(src[2]["vertno"][int(vert_idx)])
        stc_vec: Any = mne.MixedVectorSourceEstimate(
            vec_data,
            vertices=[np.array([], dtype=int), np.array([], dtype=int), np.array([vol_vno], dtype=int)],
            tmin=0.0,
            tstep=1.0 / sfreq,
        )
    elif len(src) == 1:
        vol_vno = int(src[0]["vertno"][int(vert_idx)])
        stc_vec = mne.VolVectorSourceEstimate(
            vec_data, vertices=[np.array([vol_vno], dtype=int)], tmin=0.0, tstep=1.0 / sfreq
        )
    else:
        raise ValueError(f"Unsupported forward space count {len(src)} for vector burst injection")
    return mne.apply_forward_raw(fwd_mag, stc_vec, sim_info, verbose=False)


def reconstruct_oscillatory(
    sim_raw: mne.io.BaseRaw,
    assets: SubjectRun1Assets,
    band: str,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    *,
    return_lcmv_filters: bool = False,
    return_band_data: bool = False,
) -> dict[str, Any]:
    """Reconstruct sLORETA and refitted band LCMV trial powers, dB shifts, and full-brain maps with one band-pass."""
    band_raw = band_passed(sim_raw, band, n_jobs=1)
    band_all = band_raw.get_data()
    valid_data = band_all[:, valid_sample_mask(sim_raw, band)]
    valid_data = valid_data - valid_data.mean(axis=1, keepdims=True)
    n_valid = int(valid_data.shape[1])
    data_cov = mne.Covariance(valid_data @ valid_data.T / n_valid, band_raw.ch_names, [], [], n_valid, verbose=False)

    analytic_raw = band_raw.apply_hilbert(n_jobs=1, verbose=False)
    sig_inv = analytic_raw.get_data(picks=assets.inv_names)
    base_idx = onsets[:, None] + np.arange(base_len, dtype=int)[None, :]
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    targ_flat = targ_idx.ravel()

    def _summarize(weights: np.ndarray, sig: np.ndarray, n_vol: int) -> dict[str, Any]:
        reg_pow = matrix_power(weights, sig, assets.avg_mat, n_vol=n_vol, dtype=np.float64)
        bp, tp = reg_pow[:, base_idx].mean(axis=2).T, reg_pow[:, targ_idx].mean(axis=2).T
        db = 10.0 * np.log10(np.maximum(tp, 1e-300) / np.maximum(bp, 1e-300))
        return {
            "base_power": bp, "targ_power": tp, "db": db,
            "full_targ_power": full_brain_target_power(weights, sig[:, targ_flat], n_vol=n_vol),
        }

    sl_res = _summarize(assets.k_inv, sig_inv, assets.n_vol)
    filters = beamformer(sim_raw.info, assets.fwd, assets.band_noise_cov, data_cov, assets.operator, assets.rank)
    w_lcmv, imag_ratio = beamformer_matrix(filters)
    lcmv_names = list(filters["ch_names"])
    sig_lcmv = sig_inv if lcmv_names == assets.inv_names else analytic_raw.get_data(picks=lcmv_names)
    lc_res = {**_summarize(w_lcmv, sig_lcmv, 0), "imag_ratio": float(imag_ratio)}
    del analytic_raw, band_raw

    result: dict[str, Any] = {"sloreta": sl_res, "lcmv": lc_res, "n_valid_cov": n_valid}
    if return_lcmv_filters:
        result["lcmv_filters"] = filters
    if return_band_data:
        result["band_data"] = band_all
    return result


def inject_and_reconstruct(
    assets: SubjectRun1Assets,
    y_null_0: np.ndarray,
    raw_sig: mne.io.BaseRaw,
    band: str,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    *,
    return_sig_band: bool = True,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Superimpose a simulated burst on ``y_null_0``, reconstruct it, and optionally return its band-passed field."""
    y_sig_band = band_passed(raw_sig, band, n_jobs=1).get_data(picks=assets.mag_names) if return_sig_band else None
    n_sim = int(y_null_0.shape[1])
    raw_inj = mne.io.RawArray(y_null_0 + raw_sig.get_data()[:, :n_sim], assets.sim_info.copy(), verbose=False)
    return reconstruct_oscillatory(raw_inj, assets, band, onsets, base_len, targ_len), y_sig_band


def score_injection(
    null_rec: dict[str, Any],
    inj_rec: dict[str, Any],
    y_inj_band: np.ndarray,
    y_null_band: np.ndarray,
    target_col: int,
    pos_head: np.ndarray,
    all_rr: np.ndarray,
    n_cortex: int,
    target_vertices: np.ndarray,
    targ_idx: np.ndarray,
    tau_pow: np.ndarray,
    *,
    n_ctx_labels: int,
) -> dict[str, Any]:
    """Score one injected cell: sensor SNR, single-window AUCs, excess/raw DLE, and spillover FPRs."""
    targ_flat = np.asarray(targ_idx, dtype=int).ravel()
    yd = np.asarray(y_inj_band[:, targ_flat], dtype=np.float64)
    yn = np.asarray(y_null_band[:, targ_flat], dtype=np.float64)
    yd_c, yn_c = yd - yd.mean(axis=1, keepdims=True), yn - yn.mean(axis=1, keepdims=True)
    p_inj = float(np.sum(yd_c * yd_c) / yd_c.shape[1])
    p_null = float(np.sum(yn_c * yn_c) / yn_c.shape[1])
    power_ratio = float(p_inj / p_null) if p_null > 0.0 else 0.0
    snr_db = float(10.0 * np.log10(max(power_ratio, 1e-300)))

    null_pow, null_db = np.asarray(null_rec["targ_power"], dtype=np.float64), np.asarray(null_rec["db"], dtype=np.float64)
    inj_pow, inj_db = np.asarray(inj_rec["targ_power"], dtype=np.float64), np.asarray(inj_rec["db"], dtype=np.float64)
    pos, rr = np.asarray(pos_head, dtype=np.float64), np.asarray(all_rr, dtype=np.float64)
    full_inj, full_null = np.asarray(inj_rec["full_targ_power"], dtype=np.float64), np.asarray(null_rec["full_targ_power"], dtype=np.float64)
    v_peak, v_raw = int(np.argmax(full_inj - full_null)), int(np.argmax(full_inj))
    peak_in_target = bool(v_peak in set(np.asarray(target_vertices, dtype=int).tolist()))
    peak_in_cortex = bool(v_peak < int(n_cortex))

    fpr_all = np.mean(inj_pow > np.asarray(tau_pow, dtype=np.float64)[None, :], axis=0)
    ctx_fpr, deep_fpr = fpr_all[:n_ctx_labels].astype(np.float64), fpr_all[n_ctx_labels:].astype(np.float64)
    other_mask = np.ones(int(deep_fpr.size), dtype=bool)
    deep_local = int(target_col) - int(n_ctx_labels)
    if 0 <= deep_local < other_mask.size:
        other_mask[deep_local] = False
    if np.any(other_mask):
        other_idx = np.flatnonzero(other_mask)
        best_other = int(other_idx[int(np.argmax(deep_fpr[other_idx]))])
        max_other_deep_fpr = float(deep_fpr[best_other])
    else:
        best_other, max_other_deep_fpr = -1, 0.0
    best_ctx = int(np.argmax(ctx_fpr)) if ctx_fpr.size > 0 else -1

    return {
        "inj_sensor_power_ratio": power_ratio, "inj_sensor_snr_db": snr_db,
        "single_win_auc_pow": _roc_auc(inj_pow[:, target_col], null_pow[:, target_col]),
        "single_win_auc_db": _roc_auc(inj_db[:, target_col], null_db[:, target_col]),
        "inj_db_mean": float(np.mean(inj_db[:, target_col])),
        "dle_excess_mm": float(1000.0 * np.linalg.norm(rr[v_peak] - pos)),
        "dle_raw_mm": float(1000.0 * np.linalg.norm(rr[v_raw] - pos)),
        "v_peak_excess": v_peak, "v_peak_raw": v_raw, "peak_pos_head_m": rr[v_peak].copy(),
        "peak_in_target": peak_in_target,
        "peak_in_other_deep": bool((not peak_in_cortex) and (not peak_in_target)),
        "peak_in_cortex": peak_in_cortex,
        "ctx_fpr": ctx_fpr, "deep_fpr": deep_fpr,
        "max_other_deep_fpr": max_other_deep_fpr, "worst_other_deep_idx": best_other,
        "max_cortex_fpr": float(ctx_fpr[best_ctx]) if best_ctx >= 0 else 0.0, "worst_cortex_idx": best_ctx,
    }


def load_run1_assets(
    project: ProjectConfig, subject: str, stream: str, band: str | None = None, *, snr_rec: float | None = None,
) -> SubjectRun1Assets:
    """Load Fast run 1 forward, inverse, parcellation, empty room, and optional band covariance/SNR."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    subjects_dir = Path(project.subjects_dir)
    raw_real, operator, rank, _ = load_cleaning_map(layout, RunSpec(subject=subject, run="1", condition="Fast"), stream)

    fwd_path = require_file(layout.forward(subject=subject, run="1", condition="Fast"), purpose=f"{subject} Fast run 1 forward")
    inv_path = require_file(layout.inverse(subject=subject, run="1", condition="Fast", stream=stream), purpose=f"{subject} Fast run 1 {stream} inverse")
    fwd = mne.read_forward_solution(fwd_path, verbose=False)
    inv = mne.minimum_norm.read_inverse_operator(inv_path, verbose=False)
    fwd_clean = cleaned_forward(raw_real.info, fwd, operator)

    inv_names, k_inv, n_cortex, n_vol = inverse_matrix(raw_real.info, inv)
    mag_names = magnetometer_names(raw_real.info)
    sim_info = _pick_mag_info(raw_real.info, mag_names)
    fwd_mag = mne.pick_channels_forward(fwd_clean, mag_names, ordered=True, verbose=False)
    fwd_ctx_mag = slice_cortical_forward(fwd_clean, mag_names)

    anatomy = fwd["src"][0]["subject_his_id"]
    labels = hcp_labels(anatomy, subjects_dir)
    structures = deep_structures(fwd["src"], subjects_dir)
    avg_mat, _ = averaging_matrix(fwd["src"], labels, structures)
    er_clean, er_meta = cleaned_emptyroom_data(project, subject, sim_info, operator)

    noise_cov_path: Path | None = None
    band_noise_cov: mne.Covariance | None = None
    snr_val: float | None = float(snr_rec) if snr_rec is not None else None
    if band is not None:
        noise_cov_path = require_file(layout.band_noise_cov(subject=subject, band=band), purpose=f"{subject} {band} band noise covariance")
        band_noise_cov = mne.read_cov(noise_cov_path, verbose=False)
        if snr_val is None:
            snr_val = recorded_band_snr(raw_real, mne.io.RawArray(er_clean, sim_info.copy(), verbose=False), band)

    return SubjectRun1Assets(
        layout=layout, subjects_dir=subjects_dir, operator=operator, rank=int(rank),
        fwd_path=fwd_path, inv_path=inv_path, fwd=fwd, inv=inv, fwd_clean=fwd_clean,
        fwd_mag=fwd_mag, fwd_ctx_mag=fwd_ctx_mag, inv_names=inv_names, mag_names=mag_names,
        k_inv=k_inv, n_cortex=int(n_cortex), n_vol=int(n_vol), sim_info=sim_info,
        anatomy=anatomy, labels=labels, structures=structures, avg_mat=avg_mat,
        er_clean=er_clean, er_meta=er_meta, noise_cov_path=noise_cov_path,
        band_noise_cov=band_noise_cov, snr_rec=snr_val,
    )


def run_null_blocks(
    assets: SubjectRun1Assets,
    *,
    subject: str,
    stream: str,
    band: str,
    seed: int,
    n_null_blocks: int = DEFAULT_N_NULL_BLOCKS,
    return_lcmv_filters: bool = False,
    cortical_weights: tuple[np.ndarray, np.ndarray] | None = None,
    er_segment_fn: Callable[[np.ndarray, int, int, int], np.ndarray] | None = None,
    block_rng_fn: Callable[[int], np.random.Generator] | None = None,
    on_block: Callable[[int, mne.io.BaseRaw, float, np.ndarray, int, int], Any] | None = None,
) -> dict[str, Any]:
    """Simulate ``n_null_blocks`` 64 s cortex-only null blocks and reconstruct pooled p95 thresholds (or delegate via ``on_block``)."""
    w_base, w_targ = (
        cortical_task_weights(assets.layout, subject, stream, band) if cortical_weights is None else cortical_weights
    )
    sfreq = float(assets.sim_info["sfreq"])
    n_sim = int(round(64.0 * sfreq))
    if int(assets.er_clean.shape[1]) < n_sim:
        raise ValueError(f"Empty-room recording ({assets.er_clean.shape[1]} samples) shorter than 64 s block ({n_sim}).")
    onsets, base_len, targ_len = make_trial_grid(sfreq, n_sim, half_length(sfreq, band), DEFAULT_N_TRIALS_PER_BLOCK)

    base_lists = {m: [] for m in OSC_METHODS}
    targ_lists = {m: [] for m in OSC_METHODS}
    db_lists = {m: [] for m in OSC_METHODS}
    block0_full: dict[str, np.ndarray] = {}
    block0_db_mean: dict[str, np.ndarray] = {}
    scale_blocks = np.empty(int(n_null_blocks), dtype=np.float64)
    block_results: list[Any] = []
    imag_max, y_null_0, y_null_0_band, lcmv_filters_0 = 0.0, None, None, None

    for b in range(int(n_null_blocks)):
        er_seg = (
            emptyroom_segment(assets.er_clean, n_sim, block_idx=b, n_blocks=int(n_null_blocks))
            if er_segment_fn is None
            else er_segment_fn(assets.er_clean, n_sim, b, int(n_null_blocks))
        )
        rng_b = child_rng(seed, subject, stream, band, "null", b) if block_rng_fn is None else block_rng_fn(b)
        raw_b, scale_b = simulate_cortical_null_raw(
            assets.sim_info, assets.fwd_ctx_mag, assets.labels, w_base, w_targ, er_seg,
            float(assets.snr_rec), band, onsets, base_len, targ_len, rng_b,
        )
        scale_blocks[b] = float(scale_b)
        if b == 0:
            y_null_0 = raw_b.get_data()[:, :n_sim].copy()
        if on_block is not None:
            block_results.append(on_block(b, raw_b, float(scale_b), onsets, base_len, targ_len))
            del raw_b
            continue

        rec_b = reconstruct_oscillatory(
            raw_b, assets, band, onsets, base_len, targ_len,
            return_lcmv_filters=(return_lcmv_filters and b == 0), return_band_data=(b == 0),
        )
        imag_max = max(imag_max, float(rec_b["lcmv"]["imag_ratio"]))
        for m in OSC_METHODS:
            base_lists[m].append(rec_b[m]["base_power"])
            targ_lists[m].append(rec_b[m]["targ_power"])
            db_lists[m].append(rec_b[m]["db"])
        if b == 0:
            y_null_0_band, lcmv_filters_0 = rec_b["band_data"], rec_b.get("lcmv_filters")
            for m in OSC_METHODS:
                block0_full[m], block0_db_mean[m] = rec_b[m]["full_targ_power"], rec_b[m]["db"].mean(axis=0)
        del raw_b, rec_b

    out: dict[str, Any] = {
        "n_sim": n_sim, "onsets": onsets, "base_len": base_len, "targ_len": targ_len,
        "y_null_0": y_null_0, "w_base": w_base, "w_targ": w_targ,
        "scale_ctx_0": float(scale_blocks[0]), "scale_ctx_blocks": scale_blocks,
    }
    if on_block is not None:
        out["block_results"] = block_results
        return out

    out["y_null_0_band"] = y_null_0_band
    out["lcmv_imag_ratio_max"] = imag_max
    out["lcmv_filters_0"] = lcmv_filters_0
    out["null_pooled"] = {
        m: {
            "base_power": np.vstack(base_lists[m]),
            "targ_power": (tp := np.vstack(targ_lists[m])),
            "db": np.vstack(db_lists[m]),
            "full_targ_power": block0_full[m],
            "tau_pow": np.percentile(tp, 95.0, axis=0),
            "block0_db_mean": block0_db_mean[m],
        }
        for m in OSC_METHODS
    }
    return out


def run_oscillatory_subject_band(
    project: ProjectConfig, *, subject: str, stream: str, band: str, out_dir: str | Path, seed: int = DEFAULT_SEED,
) -> WorkflowResult:
    """Run cortex-only null blocks and 76 deep-injection cells for one ``(subject, stream, band)``."""
    t_start = time.perf_counter()
    assets = load_run1_assets(project, subject, stream, band=band)
    null_res = run_null_blocks(assets, subject=subject, stream=stream, band=band, seed=seed, return_lcmv_filters=True)
    onsets, base_len, targ_len = null_res["onsets"], null_res["base_len"], null_res["targ_len"]
    n_sim, n_trials = int(null_res["n_sim"]), int(onsets.size)
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    y_null_0, y_null_0_band, null_pooled = null_res["y_null_0"], null_res["y_null_0_band"], null_res["null_pooled"]

    all_rr = np.asarray(assets.fwd["source_rr"], dtype=np.float64)
    centroids_head_m = np.array(
        [all_rr[assets.n_cortex + assets.structures[name]].mean(axis=0) for name in VOLUME_LABELS], dtype=np.float64
    )
    ctf_w: dict[str, np.ndarray] = {}
    for m, estimator, src_ref in (("sloreta", assets.inv, assets.inv["src"]), ("lcmv", null_res["lcmv_filters_0"], assets.fwd["src"])):
        resmat = resolution_matrix(assets.sim_info, estimator, assets.fwd, assets.operator)
        ctf_w[m] = cortical_ctf_weights(resmat, src_ref, assets.labels, assets.structures, avg_mat=assets.avg_mat)
        del resmat
    del null_res["lcmv_filters_0"]

    n_ctx_labels = len(assets.labels)
    label_names = [label.name for label in assets.labels]
    null_summary_json = {}
    for m in OSC_METHODS:
        db_mean = null_pooled[m]["db"].mean(axis=0)
        lg = compute_leakage_gain(db_mean[n_ctx_labels:], db_mean[:n_ctx_labels], ctf_w[m])
        null_summary_json[m] = {
            "null_db_mean": db_mean[n_ctx_labels:].tolist(),
            "null_b0_db_mean": null_pooled[m]["block0_db_mean"][n_ctx_labels:].tolist(),
            "ctx_driver_db": lg["ctx_driver_db"].tolist(),
            "leakage_gain": lg["leakage_gain"].tolist(),
            "used_abs_fallback": lg["used_abs_fallback"].tolist(),
            "is_nan_denom": lg["is_nan_denom"].tolist(),
            "tau_pow": null_pooled[m]["tau_pow"][n_ctx_labels:].tolist(),
        }

    cells = [(n, "centroid") for n in TIERED_STRUCTURES] + [(n, "lateral") for n in CEREBELLAR_LATERAL_STRUCTURES]
    injection_records: list[dict[str, Any]] = []
    for name, locus in cells:
        s_idx = _VOLUME_INDEX[name]
        vert_in_vol, pos_head = select_deep_dipole(assets.fwd, assets.structures, name, locus=locus)
        ori_unit = random_unit_vector(child_rng(seed, subject, stream, band, name, locus, "ori"))
        target_verts = assets.n_cortex + assets.structures[name]
        for moment_nam in DEEP_VAL_MOMENTS_NAM:
            raw_deep = simulate_burst_raw(
                assets.sim_info, assets.fwd_mag, vert_in_vol, moment_nam, band, n_sim,
                onsets, base_len, targ_len, child_rng(seed, subject, stream, band, name, locus, float(moment_nam)),
                ori_unit=ori_unit,
            )
            rec_inj, y_deep_band = inject_and_reconstruct(assets, y_null_0, raw_deep, band, onsets, base_len, targ_len)
            del raw_deep
            for m in OSC_METHODS:
                sc = score_injection(
                    null_pooled[m], rec_inj[m], y_deep_band, y_null_0_band, n_ctx_labels + s_idx,
                    pos_head, all_rr, assets.n_cortex, target_verts, targ_idx, null_pooled[m]["tau_pow"],
                    n_ctx_labels=n_ctx_labels,
                )
                injection_records.append({
                    "structure": name, "locus": locus, "method": m, "moment_nam": float(moment_nam),
                    "vert_in_vol": int(vert_in_vol), "pos_head_m": pos_head.tolist(), "ori_unit": ori_unit.tolist(),
                    **{k: sc[k] for k in (
                        "inj_sensor_power_ratio", "inj_sensor_snr_db", "inj_db_mean",
                        "single_win_auc_pow", "single_win_auc_db", "dle_excess_mm", "dle_raw_mm",
                        "peak_in_target", "peak_in_other_deep", "peak_in_cortex",
                        "max_other_deep_fpr", "max_cortex_fpr",
                    )},
                    "deep_fpr": sc["deep_fpr"].tolist(),
                    "worst_other_deep": VOLUME_LABELS[sc["worst_other_deep_idx"]] if sc["worst_other_deep_idx"] >= 0 else "none",
                    "worst_cortex_roi": label_names[sc["worst_cortex_idx"]] if sc["worst_cortex_idx"] >= 0 else "none",
                })
            del rec_inj, y_deep_band

    elapsed_s = round(float(time.perf_counter() - t_start), 3)
    json_path = Path(out_dir) / "osc" / f"sub-{subject}_proc-{stream}_band-{band}_osc.json"
    atomic_write_json(json_path, {
        **provenance_metadata(),
        "subject": subject, "stream": stream, "band": band, "seed": int(seed), "rank": assets.rank,
        "sfreq": float(assets.sim_info["sfreq"]), "n_sim": n_sim, "n_null_blocks": DEFAULT_N_NULL_BLOCKS,
        "n_trials_per_block": n_trials, "n_null_trials": DEFAULT_N_NULL_BLOCKS * n_trials,
        "snr_rec": float(assets.snr_rec), "emptyroom": assets.er_meta, "structures": list(VOLUME_LABELS),
        "centroids_head_m": centroids_head_m.tolist(), "null": null_summary_json,
        "injections": injection_records, "elapsed_s": elapsed_s,
    })
    return WorkflowResult(
        stage="deep_validation_osc", inputs=(assets.fwd_path, assets.inv_path, assets.noise_cov_path),
        outputs=(json_path,), settings={"subject": subject, "stream": stream, "band": band, "elapsed_s": elapsed_s},
    )


def _real_button_press_sensor_rms(
    layout: DerivativeLayout, subject: str, stream: str, ch_names: Sequence[str], hand: str, tmin: float, tmax: float,
) -> float:
    primary = layout.evoked_sensors(subject=subject, run="1", condition="Fast", stream=stream, lock="enter")
    candidates = [primary] if primary.is_file() else []
    if primary.parent.is_dir():
        candidates.extend(
            p for p in sorted(primary.parent.glob(f"sub-{subject}_*_proc-{stream}_desc-*enter_ave.fif")) if p not in candidates
        )
    if not candidates:
        raise FileNotFoundError(f"No sensor evoked files (*enter_ave.fif) found for {subject} {stream} in {primary.parent}")

    suffix = f"-{hand}"
    for path in candidates:
        matched = [
            ev.copy().pick(list(ch_names)).crop(tmin=tmin, tmax=tmax)
            for ev in mne.read_evokeds(path, verbose=False)
            if ev.comment.endswith(suffix)
        ]
        if matched:
            avg = mne.combine_evoked(matched, weights="nave")
            return float(np.sqrt(np.mean(avg.data * avg.data)))
    raise ValueError(f"No {hand}-hand enter-lock sensor evokeds found for {subject} {stream}")


def simulate_button_press_evoked(
    layout: DerivativeLayout,
    subject: str,
    stream: str,
    fwd_ctx_mag: mne.Forward,
    labels: list[mne.Label],
    er_clean: np.ndarray,
    sim_info: mne.Info,
    hand: str,
) -> tuple[mne.EvokedArray, int]:
    """Simulate a trial-averaged cortical button-press evoked response ([-0.2, +0.3] s) + empty-room noise."""
    if hand not in ("right", "left"):
        raise ValueError(f"hand must be 'right' or 'left', got {hand!r}")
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

    ctx_erp = _weighted_finite_mean(erp_sub, weights)
    active_labels, scaled_rows = [], []
    for idx, label in enumerate(labels):
        hemi = 0 if label.hemi == "lh" else 1
        n_vert = int(np.isin(fwd_ctx_mag["src"][hemi]["vertno"], label.vertices).sum())
        if n_vert > 0:
            active_labels.append(label)
            scaled_rows.append(ctx_erp[idx] / float(n_vert))
    if not active_labels:
        raise ValueError("No active cortical labels available for button-press evoked simulation")

    sfreq, n_win = float(sim_info["sfreq"]), int(t_win.size)
    stc_ctx = mne.simulation.simulate_stc(
        fwd_ctx_mag["src"], active_labels, np.vstack(scaled_rows), tmin=float(t_win[0]), tstep=1.0 / sfreq
    )
    ctx_data = mne.simulation.simulate_evoked(fwd_ctx_mag, stc_ctx, sim_info, cov=None, verbose=False).data[:, :n_win].astype(np.float64, copy=True)

    n_seg = min(100, int(er_clean.shape[1]) // n_win)
    if n_seg < 1:
        raise ValueError(f"Empty-room recording ({er_clean.shape[1]} samples) shorter than window ({n_win})")
    er_avg = er_clean[:, : n_seg * n_win].reshape(er_clean.shape[0], n_seg, n_win).mean(axis=1)

    real_rms = _real_button_press_sensor_rms(layout, subject, stream, sim_info["ch_names"], hand, float(t_win[0]), float(t_win[-1]))
    rms_ctx = float(np.sqrt(np.mean(ctx_data * ctx_data)))
    if rms_ctx <= 0.0:
        raise ValueError(f"Simulated cortical evoked RMS must be positive (got {rms_ctx})")
    rms_er = float(np.sqrt(np.mean(er_avg * er_avg)))
    scale = float(np.sqrt(max(real_rms * real_rms - rms_er * rms_er, 0.01 * real_rms * real_rms)) / rms_ctx)
    ev_null = mne.EvokedArray(scale * ctx_data + er_avg, sim_info.copy(), tmin=float(t_win[0]), nave=int(n_seg), comment=f"null-{hand}", verbose=False)
    return ev_null, int(n_seg)


def run_gamma_map_evoked(
    evoked: mne.EvokedArray,
    fwd_clean: mne.Forward,
    cov_scaled: mne.Covariance,
    rank: int,
    alpha: float,
    structures: Mapping[str, np.ndarray],
    all_rr: np.ndarray,
    n_cortex: int,
    *,
    target_struct_idx: int | None = None,
    pos_head: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run one Gamma-MAP call with ``mne.utils.catch_logging`` and score active deep energies."""
    t0 = time.perf_counter()
    with mne.utils.catch_logging("INFO") as log:
        stc = mne.inverse_sparse.gamma_map(
            evoked, fwd_clean, cov_scaled, alpha=float(alpha), loose=LOOSE, depth=DEPTH,
            xyz_same_gamma=True, maxit=int(GAMMA_MAP_DEFAULTS["maxit"]), tol=float(GAMMA_MAP_DEFAULTS["tol"]),
            update_mode=int(GAMMA_MAP_DEFAULTS["update_mode"]), pca=True, rank={"mag": int(rank)},
            pick_ori=None, return_residual=False, return_as_dipoles=False, verbose="INFO",
        )
        log_text = log.getvalue()
    elapsed_s = round(float(time.perf_counter() - t0), 3)

    matches = _GMAP_ITER_RE.findall(log_text)
    n_iterations = int(matches[-1][0]) if matches else 0
    final_err = float(matches[-1][1]) if matches else float("nan")
    converged = bool(
        "convergence reached" in log_text.lower()
        or (np.isfinite(final_err) and final_err <= float(GAMMA_MAP_DEFAULTS["tol"]) and n_iterations > 0)
    )

    data = np.asarray(stc.data, dtype=np.float64)
    vert_energy = np.sum(data * data, axis=tuple(range(1, data.ndim)))
    lh_v, rh_v, vol_v = stc.vertices[0], stc.vertices[1], stc.vertices[2]
    n_act_ctx, n_act_vol = int(len(lh_v) + len(rh_v)), int(len(vol_v))

    src = fwd_clean["src"]
    lh_map = {int(v): i for i, v in enumerate(src[0]["vertno"])}
    rh_map = {int(v): int(src[0]["nuse"]) + i for i, v in enumerate(src[1]["vertno"])}
    vol_map = {int(v): i for i, v in enumerate(src[2]["vertno"])}
    vol_to_struct = _vol_to_struct(int(src[2]["nuse"]), structures)

    struct_energies = np.zeros(len(VOLUME_LABELS), dtype=np.float64)
    for k, vno in enumerate(vol_v):
        u = vol_map.get(int(vno), -1)
        if u >= 0 and vol_to_struct[u] >= 0:
            struct_energies[int(vol_to_struct[u])] += float(vert_energy[n_act_ctx + k])

    dle_all_mm: float | None = None
    dle_vol_mm: float | None = None
    active_in_target: bool | None = None
    if pos_head is not None and target_struct_idx is not None:
        pos = np.asarray(pos_head, dtype=np.float64)
        active_global = (
            [lh_map[int(v)] for v in lh_v]
            + [rh_map[int(v)] for v in rh_v]
            + [int(n_cortex) + vol_map[int(v)] for v in vol_v]
        )
        dle_all_mm = (
            float(1000.0 * np.linalg.norm(all_rr[active_global[int(np.argmax(vert_energy))]] - pos))
            if active_global
            else float("nan")
        )
        if n_act_vol > 0:
            best_vol = int(n_cortex) + vol_map[int(vol_v[int(np.argmax(vert_energy[n_act_ctx:]))])]
            dle_vol_mm = float(1000.0 * np.linalg.norm(all_rr[best_vol] - pos))
        else:
            dle_vol_mm = float("nan")
        active_in_target = bool(struct_energies[int(target_struct_idx)] > 0.0)

    return {
        "converged": converged, "n_iterations": n_iterations, "elapsed_s": elapsed_s,
        "total_energy": float(np.sum(vert_energy)), "structure_energies": struct_energies.tolist(),
        "dle_all_mm": dle_all_mm, "dle_vol_mm": dle_vol_mm, "active_in_target": active_in_target,
    }


def _simulate_deep_evoked_transient(
    sim_info: mne.Info, fwd_mag: mne.Forward, vert_in_vol: int, ori_unit: np.ndarray, moment_nam: float, times: np.ndarray,
) -> mne.EvokedArray:
    sigma = 0.050 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    pulse = (float(moment_nam) * 1e-9) * np.exp(-0.5 * (times / sigma) ** 2)
    vol_vno = int(fwd_mag["src"][2]["vertno"][int(vert_in_vol)])
    stc_deep = mne.MixedVectorSourceEstimate(
        (ori_unit[:, None] * pulse[None, :])[None, :, :],
        vertices=[np.array([], dtype=int), np.array([], dtype=int), np.array([vol_vno], dtype=int)],
        tmin=float(times[0]), tstep=1.0 / float(sim_info["sfreq"]),
    )
    return mne.simulation.simulate_evoked(fwd_mag, stc_deep, sim_info, cov=None, verbose=False)


def run_gamma_map_subject(
    project: ProjectConfig, *, subject: str, stream: str, out_dir: str | Path, seed: int = DEFAULT_SEED,
) -> WorkflowResult:
    """Run all 83 descriptive Gamma-MAP calls for one ``(subject, stream)``."""
    t_start = time.perf_counter()
    assets = load_run1_assets(project, subject, stream, band=None)
    cov_path = require_file(assets.layout.source_models(subject=subject)["cov"], purpose=f"{subject} broadband empty-room noise covariance")
    cov_clean_base = cleaned_noise(assets.sim_info, mne.read_cov(cov_path, verbose=False), assets.operator)
    all_rr = np.asarray(assets.fwd["source_rr"], dtype=np.float64)

    ev_null_by_hand: dict[str, mne.EvokedArray] = {}
    cov_by_hand: dict[str, mne.Covariance] = {}
    for hand in ("right", "left"):
        ev_null, n_seg = simulate_button_press_evoked(
            assets.layout, subject, stream, assets.fwd_ctx_mag, assets.labels, assets.er_clean, assets.sim_info, hand
        )
        cov_scaled = cov_clean_base.copy()
        cov_scaled["data"] = cov_scaled["data"] / float(n_seg)
        ev_null_by_hand[hand], cov_by_hand[hand] = ev_null, cov_scaled

    call_plan: list[tuple[float, str, str | None, float]] = [
        (0.5, "right", None, 0.0),
        *((0.5, "right", name, mom) for name in TIERED_STRUCTURES for mom in DEEP_VAL_MOMENTS_NAM),
        (0.5, "left", None, 0.0),
        *((0.5, "left", "Left-Cerebellum-Cortex", mom) for mom in DEEP_VAL_MOMENTS_NAM),
        (1.0, "right", None, 0.0),
        *((1.0, "right", "Right-Cerebellum-Cortex", mom) for mom in DEEP_VAL_MOMENTS_NAM),
        *((1.0, "right", "Left-Cerebellum-Cortex", mom) for mom in DEEP_VAL_MOMENTS_NAM),
    ]

    ori_cache: dict[tuple[str, str], np.ndarray] = {}
    dipole_cache: dict[str, tuple[int, np.ndarray]] = {}
    calls: list[dict[str, Any]] = []
    for alpha, hand, struct_name, moment_nam in call_plan:
        ev_null, cov_scaled = ev_null_by_hand[hand], cov_by_hand[hand]
        if struct_name is None:
            res = run_gamma_map_evoked(ev_null, assets.fwd_clean, cov_scaled, assets.rank, alpha, assets.structures, all_rr, assets.n_cortex)
            calls.append({"kind": "null", "hand": hand, "alpha": float(alpha), "structure": "null", "moment_nam": 0.0, **res})
            continue
        if struct_name not in dipole_cache:
            dipole_cache[struct_name] = select_deep_dipole(assets.fwd, assets.structures, struct_name, locus="centroid")
        vert_in_vol, pos_head = dipole_cache[struct_name]
        ori_key = (hand, struct_name)
        if ori_key not in ori_cache:
            ori_cache[ori_key] = random_unit_vector(child_rng(seed, subject, stream, "gmap_ori", hand, struct_name))
        ori_unit = ori_cache[ori_key]
        ev_deep = _simulate_deep_evoked_transient(assets.sim_info, assets.fwd_mag, vert_in_vol, ori_unit, moment_nam, ev_null.times)
        ev_inj = mne.EvokedArray(
            ev_null.data + ev_deep.data[:, : ev_null.data.shape[1]], assets.sim_info.copy(),
            tmin=float(ev_null.times[0]), nave=int(ev_null.nave), comment=f"{hand}-{struct_name}-{moment_nam:g}nAm", verbose=False,
        )
        res = run_gamma_map_evoked(
            ev_inj, assets.fwd_clean, cov_scaled, assets.rank, alpha, assets.structures, all_rr, assets.n_cortex,
            target_struct_idx=_VOLUME_INDEX[struct_name], pos_head=pos_head,
        )
        calls.append({
            "kind": "injected", "hand": hand, "alpha": float(alpha), "structure": struct_name,
            "moment_nam": float(moment_nam), "vert_in_vol": int(vert_in_vol),
            "pos_head_m": pos_head.tolist(), "ori_unit": ori_unit.tolist(), **res,
        })

    elapsed_s = round(float(time.perf_counter() - t_start), 3)
    json_path = Path(out_dir) / "gmap" / f"sub-{subject}_proc-{stream}_gmap.json"
    atomic_write_json(json_path, {
        **provenance_metadata(), "descriptive_only": True, "subject": subject, "stream": stream,
        "seed": int(seed), "rank": assets.rank, "gamma_map_defaults": dict(GAMMA_MAP_DEFAULTS),
        "alphas": list(GAMMA_MAP_ALPHAS), "structures": list(VOLUME_LABELS),
        "n_calls": len(calls), "calls": calls, "elapsed_s": elapsed_s,
    })
    return WorkflowResult(
        stage="deep_validation_gmap", inputs=(assets.fwd_path, cov_path), outputs=(json_path,),
        settings={"subject": subject, "stream": stream, "n_calls": len(calls), "elapsed_s": elapsed_s},
    )


def build_omitted_structure_forward(
    sim_info: mne.Info,
    vol_src: mne.SourceSpaces,
    bem: mne.bem.ConductorModel,
    trans: str | Path | mne.transforms.Transform,
    operator: np.ndarray,
) -> tuple[mne.Forward, int, np.ndarray]:
    """Build a cleaned volume forward at ``MINDIST_MM`` and select its centroid vertex."""
    fwd_omit = mne.make_forward_solution(
        sim_info, trans=trans, src=vol_src, bem=bem, meg=True, eeg=False, mindist=MINDIST_MM, verbose=False,
    )
    fwd_omit_clean = cleaned_forward(sim_info, fwd_omit, operator)
    rr = np.asarray(fwd_omit_clean["source_rr"], dtype=np.float64)
    best_idx = int(np.argmin(np.linalg.norm(rr - rr.mean(axis=0), axis=1)))
    return fwd_omit_clean, best_idx, rr[best_idx].copy()


def run_omitted_and_nearest_controls(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    seed: int = DEFAULT_SEED,
    assets: SubjectRun1Assets | None = None,
    bem: mne.bem.ConductorModel | None = None,
    trans: str | Path | mne.transforms.Transform | None = None,
    omitted_sources: Mapping[str, mne.SourceSpaces] | None = None,
    cortical_weights: tuple[np.ndarray, np.ndarray] | None = None,
    n_null_blocks: int = DEFAULT_N_NULL_BLOCKS,
) -> WorkflowResult:
    """Run omitted-structure and nearest-cortex confusion controls at ``BENCHMARK_MOMENT_NAM``."""
    t_start = time.perf_counter()
    run_assets = load_run1_assets(project, subject, stream, band=band) if assets is None else assets
    inputs: list[Path] = [run_assets.fwd_path, run_assets.inv_path]
    if bem is None:
        bem_path = require_file(run_assets.layout.source_models(subject=subject)["bem"], purpose=f"{subject} BEM solution")
        bem = mne.read_bem_solution(bem_path, verbose=False)
        inputs.append(bem_path)
    if trans is None:
        trans_path = require_file(run_assets.layout.trans(subject=subject, run="1", condition="Fast"), purpose=f"{subject} Fast run 1 transform")
        trans = str(trans_path)
        inputs.append(trans_path)

    null_res = run_null_blocks(
        run_assets, subject=subject, stream=stream, band=band, seed=seed,
        n_null_blocks=n_null_blocks, cortical_weights=cortical_weights,
    )
    onsets, base_len, targ_len = null_res["onsets"], null_res["base_len"], null_res["targ_len"]
    n_sim = int(null_res["n_sim"])
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    y_null_0, y_null_0_band, null_pooled = null_res["y_null_0"], null_res["y_null_0_band"], null_res["null_pooled"]

    all_rr = np.asarray(run_assets.fwd["source_rr"], dtype=np.float64)
    n_ctx_labels = len(run_assets.labels)
    vol_to_struct = _vol_to_struct(run_assets.n_vol, run_assets.structures)

    def _struct_at(vol_idx: int) -> str:
        s_id = int(vol_to_struct[vol_idx])
        return VOLUME_LABELS[s_id] if s_id >= 0 else "unassigned"

    omitted_records: list[dict[str, Any]] = []
    for omitted_name in OMITTED_CONTROL_STRUCTURES:
        vol_src = (
            omitted_sources[omitted_name]
            if omitted_sources is not None
            else mne.setup_volume_source_space(
                run_assets.anatomy, pos=5.0, mri="aseg.mgz", bem=bem, volume_label=omitted_name,
                subjects_dir=run_assets.subjects_dir, single_volume=True, add_interpolator=False, verbose=False,
            )
        )
        fwd_omit_clean, vert_idx, pos_omit = build_omitted_structure_forward(
            run_assets.sim_info, vol_src, bem, trans, run_assets.operator
        )
        ori_unit = random_unit_vector(child_rng(seed, subject, stream, band, "omitted_ori", omitted_name))
        raw_omit = simulate_burst_raw(
            run_assets.sim_info, fwd_omit_clean, vert_idx, BENCHMARK_MOMENT_NAM, band, n_sim,
            onsets, base_len, targ_len, child_rng(seed, subject, stream, band, "omitted_wave", omitted_name),
            ori_unit=ori_unit,
        )
        rec_inj, _ = inject_and_reconstruct(run_assets, y_null_0, raw_omit, band, onsets, base_len, targ_len, return_sig_band=False)
        del raw_omit

        for m in OSC_METHODS:
            tau = null_pooled[m]["tau_pow"]
            fpr_deep = np.mean(rec_inj[m]["targ_power"][:, n_ctx_labels:] > tau[None, n_ctx_labels:], axis=0)
            excess = rec_inj[m]["full_targ_power"] - null_pooled[m]["full_targ_power"]
            v_peak = int(np.argmax(excess))
            peak_in_cortex = bool(v_peak < run_assets.n_cortex)
            omitted_records.append({
                "control_type": "omitted_structure", "injected_locus": omitted_name, "method": m,
                "moment_nam": BENCHMARK_MOMENT_NAM, "pos_head_m": pos_omit.tolist(), "ori_unit": ori_unit.tolist(),
                "dle_excess_mm": float(1000.0 * np.linalg.norm(all_rr[v_peak] - pos_omit)),
                "peak_in_cortex": peak_in_cortex,
                "global_peak_structure": "cortex" if peak_in_cortex else _struct_at(v_peak - run_assets.n_cortex),
                "peak_deep_structure": _struct_at(int(np.argmax(excess[run_assets.n_cortex :]))),
                "fpr_by_structure": {VOLUME_LABELS[i]: float(fpr_deep[i]) for i in range(len(VOLUME_LABELS))},
            })
        del rec_inj

    nearest_records: list[dict[str, Any]] = []
    for target_name in NEAREST_CORTEX_TARGETS:
        s_idx = _VOLUME_INDEX[target_name]
        vert_in_vol, pos_deep = select_deep_dipole(run_assets.fwd, run_assets.structures, target_name, locus="centroid")
        v_ctx_near = int(np.argmin(np.linalg.norm(all_rr[: run_assets.n_cortex] - pos_deep[None, :], axis=1)))
        pos_ctx_near = all_rr[v_ctx_near].copy()
        target_verts = run_assets.n_cortex + run_assets.structures[target_name]

        raw_ctx_near = simulate_burst_raw(
            run_assets.sim_info, run_assets.fwd_ctx_mag, v_ctx_near, BENCHMARK_MOMENT_NAM, band, n_sim,
            onsets, base_len, targ_len, child_rng(seed, subject, stream, band, "nearest_ctx_wave", target_name),
        )
        rec_near, y_ctx_near_band = inject_and_reconstruct(run_assets, y_null_0, raw_ctx_near, band, onsets, base_len, targ_len)
        del raw_ctx_near

        ori_deep = random_unit_vector(child_rng(seed, subject, stream, band, target_name, "centroid", "ori"))
        raw_true = simulate_burst_raw(
            run_assets.sim_info, run_assets.fwd_mag, vert_in_vol, BENCHMARK_MOMENT_NAM, band, n_sim,
            onsets, base_len, targ_len, child_rng(seed, subject, stream, band, target_name, "centroid", BENCHMARK_MOMENT_NAM),
            ori_unit=ori_deep,
        )
        rec_true, y_true_band = inject_and_reconstruct(run_assets, y_null_0, raw_true, band, onsets, base_len, targ_len)
        del raw_true

        for m in OSC_METHODS:
            for ctype, locus_lbl, rec_m, y_band, pos_ref in (
                ("nearest_cortex", f"nearest_cortex_to_{target_name}", rec_near[m], y_ctx_near_band, pos_ctx_near),
                ("nearest_cortex_true_deep", target_name, rec_true[m], y_true_band, pos_deep),
            ):
                sc = score_injection(
                    null_pooled[m], rec_m, y_band, y_null_0_band, n_ctx_labels + s_idx, pos_ref, all_rr,
                    run_assets.n_cortex, target_verts, targ_idx, null_pooled[m]["tau_pow"], n_ctx_labels=n_ctx_labels,
                )
                nearest_records.append({
                    "control_type": ctype, "injected_locus": locus_lbl, "target_structure": target_name,
                    "method": m, "moment_nam": BENCHMARK_MOMENT_NAM, "inj_db_mean": sc["inj_db_mean"],
                    "null_b0_db_mean": float(null_pooled[m]["block0_db_mean"][n_ctx_labels + s_idx]),
                    "single_win_auc_pow": sc["single_win_auc_pow"], "single_win_auc_db": sc["single_win_auc_db"],
                    "fpr_at_p95": float(sc["deep_fpr"][s_idx]), "dle_excess_mm": sc["dle_excess_mm"],
                    "peak_in_target": sc["peak_in_target"], "peak_in_cortex": sc["peak_in_cortex"],
                })
        del rec_near, rec_true, y_ctx_near_band, y_true_band

    elapsed_s = round(float(time.perf_counter() - t_start), 3)
    json_path = Path(out_dir) / "ctrl" / f"sub-{subject}_proc-{stream}_band-{band}_ctrl.json"
    atomic_write_json(json_path, {
        **provenance_metadata(), "subject": subject, "stream": stream, "band": band, "seed": int(seed),
        "rank": run_assets.rank, "snr_rec": float(run_assets.snr_rec), "structures": list(VOLUME_LABELS),
        "omitted_controls": omitted_records, "nearest_cortex_controls": nearest_records, "elapsed_s": elapsed_s,
    })
    return WorkflowResult(
        stage="deep_validation_ctrl", inputs=tuple(inputs), outputs=(json_path,),
        settings={"subject": subject, "stream": stream, "band": band, "elapsed_s": elapsed_s},
    )


def compute_centroid_distances(subject_centroids: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    """Pairwise Euclidean centroid distances (mm) across all 136 deep-structure pairs."""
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
                float(np.linalg.norm(c[i] - c[j]) * 1000.0)
                for c in cleaned
                if np.all(np.isfinite(c[i])) and np.all(np.isfinite(c[j]))
            ]
            if dists:
                arr_d = np.asarray(dists, dtype=np.float64)
                med, dmin, dmax, diqr = float(np.median(arr_d)), float(np.min(arr_d)), float(np.max(arr_d)), _iqr(arr_d)
            else:
                med = dmin = dmax = diqr = float("nan")
            rows.append({
                "structure_a": VOLUME_LABELS[i], "structure_b": VOLUME_LABELS[j], "n_subjects": len(dists),
                "centroid_dist_mm_med": med, "centroid_dist_mm_min": dmin,
                "centroid_dist_mm_max": dmax, "centroid_dist_mm_iqr": diqr,
            })
    rows.sort(key=lambda r: (r["centroid_dist_mm_med"], r["structure_a"], r["structure_b"]))
    return rows


def evaluate_decision_rule(
    table1_rows: list[dict[str, Any]],
    table2_rows: list[dict[str, Any]],
    *,
    n_subjects: int = 32,
    rule: Mapping[str, float | int] | None = None,
    pass_label: str = "INTERPRETABLE",
    fail_label: str = "LEAKAGE_CONTROL_ONLY",
) -> list[dict[str, Any]]:
    """Evaluate Criteria 1-4 across both streams at ``BENCHMARK_MOMENT_NAM`` (C5 not run)."""
    active_rule = FROZEN_RULE if rule is None else rule
    t1_idx = {(str(r["structure"]), str(r["method"]), str(r["stream"]), str(r["band"])): r for r in table1_rows}
    t2_idx = {
        (str(r["structure"]), str(r["method"]), str(r["stream"]), str(r["band"])): r
        for r in table2_rows
        if str(r.get("locus", "centroid")) == "centroid"
        and abs(float(r["moment_nam"]) - BENCHMARK_MOMENT_NAM) <= 1e-6
    }

    struct_rank = {name: i for i, name in enumerate(TIERED_STRUCTURES)}
    method_rank = {name: i for i, name in enumerate(OSC_METHODS)}
    band_rank = {name: i for i, name in enumerate(DEEP_VAL_BANDS)}
    ordered_combos = sorted(
        {(s, m, b) for (s, m, _, b) in (*t1_idx, *t2_idx)},
        key=lambda x: (struct_rank.get(x[0], 999), x[0], method_rank.get(x[1], 99), band_rank.get(x[2], 99)),
    )

    def _fval(row: dict[str, Any] | None, key: str) -> float | None:
        return None if row is None or row.get(key) is None else float(row[key])

    def _ival(row: dict[str, Any] | None, key: str) -> int | None:
        return None if row is None or row.get(key) is None else int(row[key])

    def _pass_c1(r2: dict[str, Any] | None) -> bool:
        vals = (_fval(r2, "cohort_auc_db"), _fval(r2, "single_win_auc_db_med"), _fval(r2, "single_win_auc_db_q25"))
        if any(v is None or not np.isfinite(v) for v in vals):
            return False
        auc_c, sw_med, sw_q25 = vals
        return bool(
            auc_c >= float(active_rule["c1_cohort_auc"]) - THRESHOLD_ATOL
            and sw_med >= float(active_rule["c1_sw_auc_med"]) - THRESHOLD_ATOL
            and sw_q25 >= float(active_rule["c1_sw_auc_q25"]) - THRESHOLD_ATOL
        )

    def _pass_c3(r2: dict[str, Any] | None) -> bool:
        dle, pk_n, pk_f = _fval(r2, "dle_excess_mm_med"), _ival(r2, "peak_in_target_n"), _fval(r2, "peak_in_target_frac")
        return bool(
            dle is not None and pk_n is not None and pk_f is not None and np.isfinite(dle)
            and dle <= float(active_rule["c3_dle_mm_med"]) + THRESHOLD_ATOL
            and pk_n >= int(active_rule["c3_min_peak_in_target_n"])
            and pk_f >= float(active_rule["c3_min_peak_in_target_frac"]) - THRESHOLD_ATOL
        )

    def _pass_c4(r2: dict[str, Any] | None) -> bool:
        max_in = _fval(r2, "max_incoming_fpr")
        return bool(max_in is not None and np.isfinite(max_in) and max_in <= float(active_rule["c4_max_incoming_fpr"]) + THRESHOLD_ATOL)

    verdicts: list[dict[str, Any]] = []
    for structure, method, band in ordered_combos:
        r1_d, r1_i = t1_idx.get((structure, method, "dss", band)), t1_idx.get((structure, method, "ica", band))
        r2_d, r2_i = t2_idx.get((structure, method, "dss", band)), t2_idx.get((structure, method, "ica", band))
        failing = [
            code for code, passed in (
                ("C1", _pass_c1(r2_d) and _pass_c1(r2_i)),
                ("C2", _passes_c2(_fval(r1_d, "leakage_gain_med"), _ival(r1_d, "n_valid_gain"), active_rule)
                 and _passes_c2(_fval(r1_i, "leakage_gain_med"), _ival(r1_i, "n_valid_gain"), active_rule)),
                ("C3", _pass_c3(r2_d) and _pass_c3(r2_i)),
                ("C4", _pass_c4(r2_d) and _pass_c4(r2_i)),
            ) if not passed
        ]
        n_vals = [v for row in (r1_d, r1_i, r2_d, r2_i) if (v := _ival(row, "n_subjects")) is not None]
        verdicts.append({
            "structure": structure, "method": method, "band": band,
            "n_subjects": min(n_vals) if n_vals else int(n_subjects),
            "c1_cohort_auc_dss": _fval(r2_d, "cohort_auc_db"), "c1_cohort_auc_ica": _fval(r2_i, "cohort_auc_db"),
            "c1_sw_auc_med_dss": _fval(r2_d, "single_win_auc_db_med"), "c1_sw_auc_med_ica": _fval(r2_i, "single_win_auc_db_med"),
            "c1_sw_auc_q25_dss": _fval(r2_d, "single_win_auc_db_q25"), "c1_sw_auc_q25_ica": _fval(r2_i, "single_win_auc_db_q25"),
            "c2_leak_gain_dss": _fval(r1_d, "leakage_gain_med"), "c2_leak_gain_ica": _fval(r1_i, "leakage_gain_med"),
            "c3_dle_dss": _fval(r2_d, "dle_excess_mm_med"), "c3_dle_ica": _fval(r2_i, "dle_excess_mm_med"),
            "c3_peak_in_n_dss": _ival(r2_d, "peak_in_target_n"), "c3_peak_in_n_ica": _ival(r2_i, "peak_in_target_n"),
            "c4_max_in_spill_dss": _fval(r2_d, "max_incoming_fpr"), "c4_max_in_spill_ica": _fval(r2_i, "max_incoming_fpr"),
            "c5_coreg": "not run",
            "verdict": pass_label if not failing else fail_label,
            "failing_criteria": ";".join(failing) if failing else "none",
        })
    return verdicts


def _mpl_pyplot() -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    return plt, Line2D


def _style_structure_barh_ax(
    ax: Any, *, xlabel: str, title: str, y_fontsize: float = 8.0,
    title_fontsize: float | None = None, title_pad: float | None = None,
) -> None:
    ax.set_yticks(np.arange(len(TIERED_STRUCTURES)))
    ax.set_yticklabels(TIERED_STRUCTURES, fontsize=y_fontsize)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    kw = {k: v for k, v in (("fontsize", title_fontsize), ("pad", title_pad)) if v is not None}
    ax.set_title(title, **kw)
    ax.grid(axis="x", alpha=0.3)


def _top_legend(ax: Any, *, ncol: int, fontsize: float) -> None:
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=ncol, frameon=False, fontsize=fontsize)


def _line_handle(line2d: Any, marker: str, label: str, **kwargs: Any) -> Any:
    return line2d([0], [0], marker=marker, linestyle="None", label=label, **kwargs)


def _plot_fig3_metric_panel(
    ax: Any, t2_20: Mapping[tuple[str, str, str, str], Mapping[str, Any]], band: str, key: str, *,
    frozen_val: float, frozen_label: str, expl_val: float, expl_label: str,
    xlabel: str, title: str, xlim: tuple[float, float] | None = None,
) -> None:
    y_pos = np.arange(len(TIERED_STRUCTURES))
    ax.axvline(frozen_val, color="crimson", linestyle="--", label=frozen_label)
    ax.axvline(expl_val, color="darkorange", linestyle=":", label=expl_label)
    for offset, method, color in ((-0.18, "sloreta", "#1f77b4"), (0.18, "lcmv", "#2ca02c")):
        dss_vals = [float(t2_20[(s, method, "dss", band)][key]) if (s, method, "dss", band) in t2_20 else np.nan for s in TIERED_STRUCTURES]
        ica_vals = [float(t2_20[(s, method, "ica", band)][key]) if (s, method, "ica", band) in t2_20 else np.nan for s in TIERED_STRUCTURES]
        ax.barh(y_pos + offset, dss_vals, height=0.34, color=color, alpha=0.78, label=f"{method.upper()} DSS")
        if any(np.isfinite(ica_vals)):
            ax.plot(
                ica_vals, y_pos + offset, marker="o", markersize=4.5, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=1.4, linestyle="None", label=f"{method.upper()} ICA",
            )
    _style_structure_barh_ax(ax, xlabel=xlabel, title=title, title_pad=38)
    if xlim is not None:
        ax.set_xlim(*xlim)
    _top_legend(ax, ncol=3, fontsize=7.2)


def build_validation_figures(
    osc_records: list[dict[str, Any]],
    table1_rows: list[dict[str, Any]],
    table2_rows: list[dict[str, Any]],
    spillover_med: dict[tuple[str, str, str, float], np.ndarray],
    table4_rows: list[dict[str, Any]],
    table5_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build figures 1-5 and return ``{stem: Figure}`` for saving or inspection."""
    plt, line2d = _mpl_pyplot()
    figs: dict[str, Any] = {}
    y_pos = np.arange(len(TIERED_STRUCTURES))
    min_valid = int(FROZEN_RULE["c2_min_valid_gain"])

    n_bands = len(DEEP_VAL_BANDS)
    fig1, axes1 = plt.subplots(n_bands, 2, figsize=(16.5, max(11, 4.8 * n_bands)), sharey=True, squeeze=False)
    t1_map = {(r["structure"], r["method"], r["stream"], r["band"]): r for r in table1_rows}
    for r_idx, band in enumerate(DEEP_VAL_BANDS):
        for c_idx, method in enumerate(OSC_METHODS):
            ax = axes1[r_idx, c_idx]
            ax.axvline(float(FROZEN_RULE["c2_leakage_gain_med"]), color="crimson", linestyle="--", linewidth=1.3, label=f"C2 threshold ({FROZEN_RULE['c2_leakage_gain_med']:.2f})")
            ax.axvline(float(EXPLORATORY_RULE["c2_leakage_gain_med"]), color="darkorange", linestyle=":", linewidth=1.3, label=f"Exploratory C2 ({EXPLORATORY_RULE['c2_leakage_gain_med']:.2f})")
            panel_has_not_evaluable, stream_labeled = False, set()
            for s_offset, stream, color in ((-0.16, "dss", "#1f77b4"), (0.16, "ica", "#ff7f0e")):
                sub_recs = [rec for rec in osc_records if rec["stream"] == stream and rec["band"] == band]
                for y_idx, struct_name in enumerate(TIERED_STRUCTURES):
                    v_idx = _VOLUME_INDEX[struct_name]
                    gains = [float(rec["null"][method]["leakage_gain"][v_idx]) for rec in sub_recs if np.isfinite(rec["null"][method]["leakage_gain"][v_idx])]
                    row = t1_map.get((struct_name, method, stream, band))
                    n_valid = int(row["n_valid_gain"]) if row is not None else len(gains)
                    if gains:
                        ax.scatter(gains, np.full(len(gains), y_idx + s_offset), s=14, alpha=0.55, color=color, label=stream.upper() if stream not in stream_labeled else None)
                        stream_labeled.add(stream)
                    if n_valid >= min_valid and gains:
                        ax.plot([float(np.median(gains))], [y_idx + s_offset], marker="D", markersize=4.5, color="black", linestyle="None")
                    elif row is not None or sub_recs:
                        panel_has_not_evaluable = True
                        if gains:
                            ax.plot([float(np.median(gains))], [y_idx + s_offset], marker="o", markersize=5.5, markerfacecolor="none", markeredgecolor=color, markeredgewidth=1.3, linestyle="None")
            _style_structure_barh_ax(ax, xlabel="Leakage gain $g_S$", title=f"{band.capitalize()} — {method.upper()}")
            for y_idx, struct_name in enumerate(TIERED_STRUCTURES):
                row_dss, row_ica = t1_map.get((struct_name, method, "dss", band)), t1_map.get((struct_name, method, "ica", band))
                if row_dss is not None:
                    n_dss, n_ica = int(row_dss["n_valid_gain"]), (int(row_ica["n_valid_gain"]) if row_ica is not None else None)
                    if n_dss < min_valid or (n_ica is not None and n_ica < min_valid):
                        ann, ann_color = f"not evaluable (n < {min_valid}: dss={n_dss}{f', ica={n_ica}' if n_ica is not None else ''})", "#555555"
                    else:
                        ann, ann_color = f"{row_dss['null_db_med']:+.2f} dB (fb={row_dss['n_fallback_abs_denom']})", "#333333"
                    ax.text(1.02, y_idx, ann, transform=ax.get_yaxis_transform(), va="center", fontsize=6.3, color=ann_color)
            if r_idx == 0 and c_idx == 0:
                handles, _ = ax.get_legend_handles_labels()
                handles.extend([
                    _line_handle(line2d, "D", f"Median (n >= {min_valid})", color="black", markersize=4.5),
                    _line_handle(line2d, "o", f"not evaluable (n < {min_valid})", markerfacecolor="none", markeredgecolor="black", markeredgewidth=1.3, markersize=5.5),
                ])
                ax.legend(handles=handles, loc="lower right", fontsize=7.5)
            elif panel_has_not_evaluable:
                ax.legend(
                    handles=[_line_handle(line2d, "o", f"{lbl}: not evaluable (n < {min_valid})", markerfacecolor="none", markeredgecolor=col, markeredgewidth=1.3, markersize=5.5) for lbl, col in (("DSS", "#1f77b4"), ("ICA", "#ff7f0e"))],
                    loc="lower right", fontsize=7.2, framealpha=0.9,
                )
    fig1.suptitle("Part (a): Cortex-Only Null Leakage Gain (DSS vs ICA)", fontsize=13)
    fig1.subplots_adjust(left=0.16, right=0.79, top=0.92, bottom=0.05, wspace=0.56, hspace=0.26)
    figs["fig1_cortex_only_null"] = fig1

    tiers = list(STRUCTURE_TIERS.items())
    moments = list(DEEP_VAL_MOMENTS_NAM)
    fig2, axes2 = plt.subplots(len(tiers), n_bands, figsize=(max(13, 4.2 * n_bands), 11), sharex=True, sharey=True, squeeze=False)
    centroid_rows = [r for r in table2_rows if r["locus"] == "centroid"]
    for t_idx, (tier_title, tier_structs) in enumerate(tiers):
        for b_idx, band in enumerate(DEEP_VAL_BANDS):
            ax = axes2[t_idx, b_idx]
            ax.axvline(BENCHMARK_MOMENT_NAM, color="gray", linestyle=":", linewidth=1.2)
            ax.axhline(float(FROZEN_RULE["c1_cohort_auc"]), color="crimson", linestyle="--", linewidth=1.0)
            ax.axhline(float(FROZEN_RULE["c1_sw_auc_med"]), color="darkorange", linestyle="--", linewidth=0.9)
            ax.axhline(float(FROZEN_RULE["c1_sw_auc_q25"]), color="goldenrod", linestyle=":", linewidth=0.9)
            for method, color in (("sloreta", "#1f77b4"), ("lcmv", "#2ca02c")):
                cohort_med = [_median_where(centroid_rows, "cohort_auc_db", predicate=lambda r, m=mom, mt=method: r["structure"] in tier_structs and r["method"] == mt and r["band"] == band and abs(float(r["moment_nam"]) - m) < 1e-6) for mom in moments]
                sw_med = [_median_where(centroid_rows, "single_win_auc_db_med", predicate=lambda r, m=mom, mt=method: r["structure"] in tier_structs and r["method"] == mt and r["band"] == band and abs(float(r["moment_nam"]) - m) < 1e-6) for mom in moments]
                sw_q25 = [_median_where(centroid_rows, "single_win_auc_db_q25", predicate=lambda r, m=mom, mt=method: r["structure"] in tier_structs and r["method"] == mt and r["band"] == band and abs(float(r["moment_nam"]) - m) < 1e-6) for mom in moments]
                ax.plot(moments, cohort_med, "-o", color=color, label=f"{method.upper()} cohort AUC")
                ax.plot(moments, sw_med, "--s", color=color, alpha=0.75, label=f"{method.upper()} SW dB med")
                ax.plot(moments, sw_q25, ":^", color=color, alpha=0.6, label=f"{method.upper()} SW dB Q25")
            if t_idx == 0:
                ratio_labels = [
                    f"{med:.2g}" if np.isfinite(med := _median_where(centroid_rows, "inj_sensor_power_ratio_med", predicate=lambda r, m=mom: r["structure"] in tier_structs and r["band"] == band and abs(float(r["moment_nam"]) - m) < 1e-6)) else "NaN"
                    for mom in moments
                ]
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
    fig2.suptitle(f"Part (b): Detection Sensitivity Curves Across {int(moments[0])}–{int(moments[-1])} nAm (Frozen C1 Thresholds)", fontsize=13)
    fig2.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    figs["fig2_detection_curves"] = fig2

    t2_20 = {(r["structure"], r["method"], r["stream"], r["band"]): r for r in centroid_rows if abs(float(r["moment_nam"]) - BENCHMARK_MOMENT_NAM) < 1e-6}
    present_bands3 = [
        b for b in DEEP_VAL_BANDS
        if any(k[3] == b for k in t2_20) or any(k[2] == b and abs(float(k[3]) - BENCHMARK_MOMENT_NAM) < 1e-6 for k in spillover_med)
    ] or ["beta"]
    order_idx = [_VOLUME_INDEX[s] for s in TIERED_STRUCTURES]
    c4_thresh = float(FROZEN_RULE["c4_max_incoming_fpr"]) + THRESHOLD_ATOL
    n_all = len(ALL_SUBJECTS)
    for band in present_bands3:
        band_title = band.capitalize()
        fig3, axes3 = plt.subplots(2, 3, figsize=(22, 12.5))
        _plot_fig3_metric_panel(
            axes3[0, 0], t2_20, band, "dle_excess_mm_med",
            frozen_val=float(FROZEN_RULE["c3_dle_mm_med"]), frozen_label=f"Frozen C3 ({FROZEN_RULE['c3_dle_mm_med']:g} mm)",
            expl_val=float(EXPLORATORY_RULE["c3_dle_mm_med"]), expl_label=f"Exploratory C3 ({EXPLORATORY_RULE['c3_dle_mm_med']:g} mm)",
            xlabel="Median excess-power DLE (mm)", title=f"{BENCHMARK_MOMENT_NAM:g} nAm {band_title} (DSS & ICA): Excess-Power DLE",
        )
        _plot_fig3_metric_panel(
            axes3[1, 0], t2_20, band, "peak_in_target_n",
            frozen_val=float(FROZEN_RULE["c3_min_peak_in_target_n"]), frozen_label=f"Frozen C3 ({int(FROZEN_RULE['c3_min_peak_in_target_n'])}/{n_all})",
            expl_val=float(EXPLORATORY_RULE["c3_min_peak_in_target_n"]), expl_label=f"Exploratory C3 ({int(EXPLORATORY_RULE['c3_min_peak_in_target_n'])}/{n_all})",
            xlabel="Peak-in-target count (participants)", title=f"{BENCHMARK_MOMENT_NAM:g} nAm {band_title} (DSS & ICA): Peak Inside Target",
            xlim=(-0.8, 33.0),
        )
        for r_idx, method in enumerate(OSC_METHODS):
            for c_off, stream in enumerate(STREAMS):
                ax_hm = axes3[r_idx, 1 + c_off]
                mat = spillover_med.get((method, stream, band, BENCHMARK_MOMENT_NAM))
                if mat is None:
                    mat = np.full((len(VOLUME_LABELS), len(VOLUME_LABELS)), np.nan, dtype=np.float64)
                mat_ord = mat[np.ix_(order_idx, order_idx)]
                im = ax_hm.imshow(mat_ord, vmin=0.0, vmax=1.0, cmap="magma_r", aspect="auto")
                for ii in range(mat_ord.shape[0]):
                    for jj in range(mat_ord.shape[1]):
                        if ii != jj and np.isfinite(mat_ord[ii, jj]) and mat_ord[ii, jj] > c4_thresh:
                            ax_hm.plot(jj, ii, marker="x", markersize=4, color="cyan")
                ax_hm.set_xticks(range(len(TIERED_STRUCTURES)))
                ax_hm.set_xticklabels(TIERED_STRUCTURES, rotation=90, fontsize=6.2)
                ax_hm.set_yticks(range(len(TIERED_STRUCTURES)))
                ax_hm.set_yticklabels(TIERED_STRUCTURES, fontsize=6.2)
                ax_hm.set_xlabel("Measured structure")
                ax_hm.set_ylabel("Injected structure")
                ax_hm.set_title(
                    f"{BENCHMARK_MOMENT_NAM:g} nAm {band_title} {stream.upper()} Spillover FPR — "
                    f"{method.upper()} (x > {FROZEN_RULE['c4_max_incoming_fpr']:.2f})",
                    fontsize=9.5,
                )
                fig3.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
        fig3.suptitle(f"Part (b): Localisation Error & Deep-to-Deep Spillover at {BENCHMARK_MOMENT_NAM:g} nAm — {band_title} (DSS & ICA)", fontsize=13)
        fig3.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), h_pad=2.0)
        figs[f"fig3_{band}_localisation_and_spillover"] = fig3

    fig4, axes4 = plt.subplots(1, 3, figsize=(16, 6))
    rows_20_p5 = {
        r["structure"]: r for r in table4_rows
        if r["hand"] == "right" and r["stream"] == "dss" and abs(float(r["alpha"]) - 0.5) < 1e-6 and abs(float(r["moment_nam"]) - BENCHMARK_MOMENT_NAM) < 1e-6
    }
    ax4a = axes4[0]
    ax4a.barh(y_pos - 0.18, [rows_20_p5[s]["null_active_frac"] if s in rows_20_p5 else np.nan for s in TIERED_STRUCTURES], height=0.34, color="#d62728", alpha=0.8, label="Null active frac")
    ax4a.barh(y_pos + 0.18, [rows_20_p5[s]["converged_frac"] if s in rows_20_p5 else np.nan for s in TIERED_STRUCTURES], height=0.34, color="#1f77b4", alpha=0.8, label="Converged frac")
    _style_structure_barh_ax(ax4a, xlabel="Fraction of participants", title="(A) Null Active & Convergence (alpha=0.5)", y_fontsize=7.5, title_pad=22)
    ax4a.set_xlim(0.0, 1.05)
    _top_legend(ax4a, ncol=2, fontsize=7.5)

    ax4b = axes4[1]
    tier_styles = (("#1f77b4", "-o", 1.8, 5.5, 3), ("#ff7f0e", "-o", 2.4, 7.0, 3), ("#2ca02c", ":^", 1.8, 5.5, 4))
    for (tier_name, tier_structs), (color, ls_p5, lw_p5, ms_p5, z_p5) in zip(STRUCTURE_TIERS.items(), tier_styles):
        for alpha_val, ls, lw, ms, zord in ((0.5, ls_p5, lw_p5, ms_p5, z_p5), (1.0, "--s", 1.6, 5.0, 3)):
            aucs = [
                _median_where(table4_rows, "cohort_auc_energy", predicate=lambda r, m=mom, a=alpha_val, ts=tier_structs: r["hand"] == "right" and r["structure"] in ts and abs(float(r["alpha"]) - a) < 1e-6 and abs(float(r["moment_nam"]) - m) < 1e-6)
                for mom in moments
            ]
            if any(np.isfinite(aucs)):
                ax4b.plot(moments, aucs, ls, color=color, linewidth=lw, markersize=ms, zorder=zord, label=f"{tier_name.split(':')[0]} a={alpha_val:g}")
    ax4b.set_xticks(moments)
    ax4b.set_ylim(0.45, 1.02)
    ax4b.set_xlabel("Injected moment (nAm)")
    ax4b.set_ylabel("Cohort ROC-AUC (energy)")
    ax4b.set_title("(B) Evoked Detection Curves", pad=12)
    if ax4b.get_legend_handles_labels()[0]:
        ax4b.legend(loc="upper left", fontsize=7.5)
    ax4b.grid(alpha=0.3)

    ax4c = axes4[2]
    dle_all = [rows_20_p5[s]["dle_all_mm_med"] if (s in rows_20_p5 and np.isfinite(rows_20_p5[s]["dle_all_mm_med"])) else np.nan for s in TIERED_STRUCTURES]
    act_targ = [rows_20_p5[s]["active_in_target_frac"] if s in rows_20_p5 else np.nan for s in TIERED_STRUCTURES]
    ax4c.barh(y_pos, dle_all, height=0.6, color="#9467bd", alpha=0.75)
    _style_structure_barh_ax(ax4c, xlabel="Median DLE overall (mm)", title=f"(C) {BENCHMARK_MOMENT_NAM:g} nAm DLE & Active-in-Target (alpha=0.5)", y_fontsize=7.5, title_pad=12)
    for y_idx, frac in enumerate(act_targ):
        ax4c.text(1.02, y_idx, f"act={frac:.2f}" if np.isfinite(frac) else "act=n/a", transform=ax4c.get_yaxis_transform(), va="center", fontsize=6.5)
    fig4.suptitle("Part (c): Gamma-MAP Averaged Button-Press Evoked Summary (Descriptive Only)", fontsize=12.5)
    fig4.subplots_adjust(left=0.14, right=0.92, top=0.84, bottom=0.12, wspace=0.45)
    figs["fig4_gamma_map_evoked"] = fig4

    series_a = (
        (-0.30, "Right-VentralDC", "dss", "#1f77b4", None, "Right-VentralDC (DSS)"),
        (-0.10, "Right-VentralDC", "ica", "#6baed6", "///", "Right-VentralDC (ICA)"),
        (0.10, "Right-Cerebellum-White-Matter", "dss", "#ff7f0e", None, "Right-Cb-WM (DSS)"),
        (0.30, "Right-Cerebellum-White-Matter", "ica", "#fdae6b", "///", "Right-Cb-WM (ICA)"),
    )
    groups_5b = [(t_name, st) for t_name in NEAREST_CORTEX_TARGETS for st in STREAMS]
    x_pos_5b = np.arange(len(groups_5b))
    for band in [b for b in DEEP_VAL_BANDS if any(r["band"] == b for r in table5_rows)]:
        band_title = band.capitalize()
        rows_b = [r for r in table5_rows if r["band"] == band]
        fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(13.5, 6.8))

        omit_rows = [r for r in rows_b if r["control_type"] == "omitted_structure"]
        for offset, locus, stream, color, hatch, lbl in series_a:
            vals = [
                _median_where(omit_rows, "fpr_at_p95", predicate=lambda r, lo=locus, st=stream, s=struct: r["injected_locus"] == lo and r["stream"] == st and r["target_structure"] == s)
                for struct in TIERED_STRUCTURES
            ]
            ax5a.barh(y_pos + offset, vals, height=0.19, color=color, alpha=0.85, hatch=hatch, edgecolor="#333333" if hatch else None, linewidth=0.4 if hatch else 0.0, label=lbl)
        _style_structure_barh_ax(ax5a, xlabel="Median FPR at p95 (across sLORETA & LCMV)", title=f"(A) Omitted-Structure Attribution — {band_title}\n(DSS & ICA; median over sLORETA & LCMV)", y_fontsize=7.2, title_fontsize=9.5, title_pad=28)
        _top_legend(ax5a, ncol=2, fontsize=6.8)

        near_rows = [r for r in rows_b if r["control_type"] in ("nearest_cortex", "nearest_cortex_true_deep")]
        for offset, ctype, lbl, color in ((-0.18, "nearest_cortex", "Nearest cortex", "#d62728"), (0.18, "nearest_cortex_true_deep", "True deep", "#2ca02c")):
            med_vals = []
            for g_idx, (t_name, stream) in enumerate(groups_5b):
                med_vals.append(_median_where(near_rows, "fpr_at_p95", predicate=lambda r, ct=ctype, tn=t_name, st=stream: r["control_type"] == ct and r["target_structure"] == tn and r["stream"] == st))
                for method, mk in (("sloreta", "o"), ("lcmv", "^")):
                    m_med = _median_where(near_rows, "fpr_at_p95", predicate=lambda r, ct=ctype, tn=t_name, st=stream, mt=method: r["control_type"] == ct and r["target_structure"] == tn and r["stream"] == st and r["method"] == mt)
                    if np.isfinite(m_med):
                        ax5b.plot([g_idx + offset], [m_med], marker=mk, markersize=5.0, markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.0, linestyle="None", zorder=5)
            ax5b.bar(x_pos_5b + offset, med_vals, width=0.34, color=color, alpha=0.80, label=lbl)
        ax5b.set_xticks(x_pos_5b)
        ax5b.set_xticklabels([f"{t_name}\n({st.upper()})" for t_name, st in groups_5b], fontsize=8.0)
        handles_b, _ = ax5b.get_legend_handles_labels()
        handles_b.extend([
            _line_handle(line2d, "o", "sLORETA", markerfacecolor="white", markeredgecolor="black", markersize=5.0),
            _line_handle(line2d, "^", "LCMV", markerfacecolor="white", markeredgecolor="black", markersize=5.0),
        ])
        ax5b.legend(handles=handles_b, fontsize=7.5, loc="upper left")
        ax5b.set_ylabel("FPR at p95")
        ax5b.set_title(f"(B) Nearest-Cortex vs True Deep — {band_title}\n(DSS & ICA; bars = method median)", fontsize=10)
        ax5b.grid(axis="y", alpha=0.3)

        fig5.suptitle(f"Literature Controls — {band_title} ({BENCHMARK_MOMENT_NAM:g} nAm, DSS & ICA)", fontsize=13)
        fig5.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        figs[f"fig5_{band}_literature_controls"] = fig5

    return figs


def _most_common_label(items: Sequence[str]) -> str:
    clean = [str(x) for x in items if x and str(x) != "none"]
    return Counter(clean).most_common(1)[0][0] if clean else "none"


def _build_table1(osc_by_sb: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for stream in STREAMS:
        for band in DEEP_VAL_BANDS:
            recs = osc_by_sb.get((stream, band), [])
            if not recs:
                continue
            snr_med = float(np.median([float(r["snr_rec"]) for r in recs]))
            n_blocks_med = int(np.median([int(r["n_null_blocks"]) for r in recs]))
            n_trials_sub = int(np.median([int(r["n_null_trials"]) for r in recs]))
            for method in OSC_METHODS:
                for struct_name in TIERED_STRUCTURES:
                    s_idx = _VOLUME_INDEX[struct_name]
                    null_dbs = [float(r["null"][method]["null_db_mean"][s_idx]) for r in recs]
                    drivers = [float(r["null"][method]["ctx_driver_db"][s_idx]) for r in recs]
                    gains_all = [float(r["null"][method]["leakage_gain"][s_idx]) for r in recs]
                    fallbacks = [bool(r["null"][method]["used_abs_fallback"][s_idx]) for r in recs]
                    nan_flags = [bool(r["null"][method]["is_nan_denom"][s_idx]) for r in recs]
                    valid_gains = [g for g in gains_all if np.isfinite(g)]
                    n_valid = len(valid_gains)
                    gain_med = float(np.median(valid_gains)) if valid_gains else float("nan")
                    gain_iqr = _iqr(valid_gains) if valid_gains else float("nan")
                    rows.append({
                        "structure": struct_name, "method": method, "stream": stream, "band": band,
                        "n_subjects": len(recs), "n_null_blocks": n_blocks_med, "n_null_trials_per_sub": n_trials_sub,
                        "snr_rec_med": snr_med, "null_db_med": float(np.median(null_dbs)), "null_db_iqr": _iqr(null_dbs),
                        "ctx_driver_db_med": float(np.median(drivers)), "leakage_gain_med": gain_med,
                        "leakage_gain_iqr": gain_iqr, "n_valid_gain": n_valid,
                        "n_fallback_abs_denom": int(sum(fallbacks)), "n_nan_denom": int(sum(nan_flags)),
                        "pass_criterion2": _passes_c2(gain_med, n_valid),
                    })
    return rows


def _build_spillover_and_table2(
    osc_by_sb: dict[tuple[str, str], list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str, float], np.ndarray], dict[tuple[str, str, str, float], np.ndarray]]:
    spillover_med: dict[tuple[str, str, str, float], np.ndarray] = {}
    spillover_q75: dict[tuple[str, str, str, float], np.ndarray] = {}
    n_deep = len(VOLUME_LABELS)

    inj_index: dict[tuple[str, str, str, str, str, float], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for (stream, band), recs in sorted(osc_by_sb.items()):
        mats_by_mm: dict[tuple[str, float], list[np.ndarray]] = {}
        for r in recs:
            seen_in_rec: set[tuple[str, str, str, float]] = set()
            rec_mats: dict[tuple[str, float], np.ndarray] = {}
            for inj in r["injections"]:
                struct, locus, method = str(inj["structure"]), str(inj["locus"]), str(inj["method"])
                mom = next((m for m in DEEP_VAL_MOMENTS_NAM if abs(float(inj["moment_nam"]) - m) < 1e-6), None)
                if mom is None:
                    continue
                if locus == "centroid":
                    mat = rec_mats.setdefault((method, mom), np.zeros((n_deep, n_deep), dtype=np.float64))
                    mat[_VOLUME_INDEX[struct], :] = np.asarray(inj["deep_fpr"], dtype=np.float64)
                rk = (struct, locus, method, mom)
                if rk not in seen_in_rec:
                    seen_in_rec.add(rk)
                    inj_index.setdefault((stream, band, method, struct, locus, mom), []).append((r, inj))
            for mm_key, mat in rec_mats.items():
                mats_by_mm.setdefault(mm_key, []).append(mat)
        for (method, mom), mats in mats_by_mm.items():
            stacked = np.stack(mats, axis=0)
            spillover_med[(method, stream, band, mom)] = np.median(stacked, axis=0)
            spillover_q75[(method, stream, band, mom)] = np.percentile(stacked, 75.0, axis=0)

    table2_rows: list[dict[str, Any]] = []
    loci_plan = [(s, "centroid") for s in TIERED_STRUCTURES] + [(s, "lateral") for s in CEREBELLAR_LATERAL_STRUCTURES]
    for stream in STREAMS:
        for band in DEEP_VAL_BANDS:
            if not osc_by_sb.get((stream, band)):
                continue
            for method in OSC_METHODS:
                for struct_name, locus in loci_plan:
                    s_idx = _VOLUME_INDEX[struct_name]
                    for mom in DEEP_VAL_MOMENTS_NAM:
                        matched = inj_index.get((stream, band, method, struct_name, locus, mom))
                        if not matched:
                            continue
                        ratios = [float(inj["inj_sensor_power_ratio"]) for _, inj in matched]
                        snrs = [float(inj["inj_sensor_snr_db"]) for _, inj in matched]
                        pos_db = np.array([float(inj["inj_db_mean"]) for _, inj in matched], dtype=np.float64)
                        neg_db = np.array([float(r["null"][method]["null_b0_db_mean"][s_idx]) for r, _ in matched], dtype=np.float64)
                        sw_pow = np.array([float(inj["single_win_auc_pow"]) for _, inj in matched], dtype=np.float64)
                        sw_db = np.array([float(inj["single_win_auc_db"]) for _, inj in matched], dtype=np.float64)
                        dle_ex = np.array([float(inj["dle_excess_mm"]) for _, inj in matched], dtype=np.float64)
                        dle_raw = np.array([float(inj["dle_raw_mm"]) for _, inj in matched], dtype=np.float64)
                        pk_targ = [bool(inj["peak_in_target"]) for _, inj in matched]
                        pk_ctx = [bool(inj["peak_in_cortex"]) for _, inj in matched]

                        sp_mat = spillover_med.get((method, stream, band, mom))
                        if sp_mat is not None:
                            in_col = sp_mat[:, s_idx].copy()
                            in_col[s_idx] = -1.0
                            in_best = int(np.argmax(in_col))
                            max_in_fpr, worst_in_src = float(max(in_col[in_best], 0.0)), VOLUME_LABELS[in_best]
                        else:
                            max_in_fpr, worst_in_src = float("nan"), "none"

                        out_vec = (
                            sp_mat[s_idx, :].copy()
                            if (locus == "centroid" and sp_mat is not None)
                            else np.median(np.stack([np.asarray(inj["deep_fpr"], dtype=np.float64) for _, inj in matched], axis=0), axis=0)
                        )
                        out_vec[s_idx] = -1.0
                        out_best = int(np.argmax(out_vec))
                        table2_rows.append({
                            "structure": struct_name, "locus": locus, "method": method, "stream": stream,
                            "band": band, "moment_nam": float(mom), "n_subjects": len(matched),
                            "inj_sensor_power_ratio_med": float(np.median(ratios)), "inj_sensor_power_ratio_iqr": _iqr(ratios),
                            "inj_sensor_snr_db_med": float(np.median(snrs)), "cohort_auc_db": _roc_auc(pos_db, neg_db),
                            "single_win_auc_pow_med": float(np.median(sw_pow)), "single_win_auc_pow_q25": float(np.percentile(sw_pow, 25.0)),
                            "single_win_auc_db_med": float(np.median(sw_db)), "single_win_auc_db_q25": float(np.percentile(sw_db, 25.0)),
                            "dle_excess_mm_med": float(np.median(dle_ex)), "dle_raw_mm_med": float(np.median(dle_raw)),
                            "peak_in_target_frac": float(np.mean(pk_targ)), "peak_in_target_n": int(sum(pk_targ)),
                            "peak_in_cortex_frac": float(np.mean(pk_ctx)),
                            "max_incoming_fpr": max_in_fpr, "worst_incoming_source": worst_in_src,
                            "max_other_deep_fpr": float(max(out_vec[out_best], 0.0)), "worst_other_deep": VOLUME_LABELS[out_best],
                            "max_cortex_fpr": float(np.median([float(inj["max_cortex_fpr"]) for _, inj in matched])),
                            "worst_cortex_roi": _most_common_label([str(inj["worst_cortex_roi"]) for _, inj in matched]),
                        })
    return table2_rows, spillover_med, spillover_q75


def _build_table4(gmap_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by_stream: dict[str, list[dict[str, Any]]] = {}
    for rec in gmap_records:
        by_stream.setdefault(str(rec["stream"]), []).append(rec)

    for stream in STREAMS:
        recs = by_stream.get(stream, [])
        if not recs:
            continue
        null_calls: dict[tuple[str, float], list[dict[str, Any]]] = {}
        inj_calls: dict[tuple[str, float, str, float], list[dict[str, Any]]] = {}
        for rec in recs:
            for c in rec["calls"]:
                hand, alpha_v = str(c["hand"]), float(c["alpha"])
                if c["kind"] == "null":
                    null_calls.setdefault((hand, alpha_v), []).append(c)
                else:
                    inj_calls.setdefault((hand, alpha_v, str(c["structure"]), float(c["moment_nam"])), []).append(c)

        tau_gmap = {
            key: np.percentile(np.array([c["structure_energies"] for c in nlist], dtype=np.float64), 95.0, axis=0)
            for key, nlist in null_calls.items()
        }
        for hand, alpha_v in sorted({(h, a) for (h, a, _, _) in inj_calls}):
            nlist = null_calls.get((hand, alpha_v), [])
            if not nlist:
                continue
            null_e_mat = np.array([c["structure_energies"] for c in nlist], dtype=np.float64)
            null_tot = np.array([max(float(c["total_energy"]), 1e-30) for c in nlist], dtype=np.float64)
            tau_vec = tau_gmap[(hand, alpha_v)]
            avail = [s for s in TIERED_STRUCTURES if any((hand, alpha_v, s, m) in inj_calls for m in DEEP_VAL_MOMENTS_NAM)]
            for mom in DEEP_VAL_MOMENTS_NAM:
                exceed = {
                    s_src: np.mean(np.array([c["structure_energies"] for c in clist], dtype=np.float64) > tau_vec[None, :], axis=0)
                    for s_src in avail
                    if (clist := inj_calls.get((hand, alpha_v, s_src, mom), []))
                }
                for struct_name in avail:
                    clist = inj_calls.get((hand, alpha_v, struct_name, mom), [])
                    if not clist:
                        continue
                    s_idx = _VOLUME_INDEX[struct_name]
                    inj_e = np.array([float(c["structure_energies"][s_idx]) for c in clist], dtype=np.float64)
                    null_e = null_e_mat[:, s_idx]
                    dle_all = [float(c["dle_all_mm"]) for c in clist if c.get("dle_all_mm") is not None and np.isfinite(c["dle_all_mm"])]
                    dle_vol = [float(c["dle_vol_mm"]) for c in clist if c.get("dle_vol_mm") is not None and np.isfinite(c["dle_vol_mm"])]
                    best_in_val, best_in_src = 0.0, "none"
                    for s_src, ex_vec in exceed.items():
                        if s_src != struct_name and (float(ex_vec[s_idx]) > best_in_val or best_in_src == "none"):
                            best_in_val, best_in_src = float(ex_vec[s_idx]), s_src
                    out_vec = exceed[struct_name].copy()
                    out_vec[s_idx] = -1.0
                    out_best = int(np.argmax(out_vec))
                    rows.append({
                        "structure": struct_name, "hand": hand, "stream": stream, "alpha": float(alpha_v),
                        "moment_nam": float(mom), "converged_frac": float(np.mean([bool(c["converged"]) for c in clist])),
                        "n_iter_med": float(np.median([int(c["n_iterations"]) for c in clist])),
                        "null_active_frac": float(np.mean(null_e > 0.0)), "null_energy_share_med": float(np.median(null_e / null_tot)),
                        "cohort_auc_energy": _roc_auc(inj_e, null_e),
                        "dle_all_mm_med": float(np.median(dle_all)) if dle_all else float("nan"),
                        "dle_vol_mm_med": float(np.median(dle_vol)) if dle_vol else float("nan"),
                        "active_in_target_frac": float(np.mean([bool(c["active_in_target"]) for c in clist])),
                        "max_incoming_active_frac": best_in_val, "worst_incoming_source": best_in_src,
                        "max_other_deep_active_frac": float(max(out_vec[out_best], 0.0)), "worst_other_deep": VOLUME_LABELS[out_best],
                    })
    return rows


def _build_table5(ctrl_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    omit_buckets: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    near_buckets: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = {}
    for rec in ctrl_records:
        for item in rec.get("omitted_controls", []):
            omit_buckets.setdefault((str(item["injected_locus"]), str(item["method"]), str(rec["stream"]), str(rec["band"])), []).append(item)
        for item in rec.get("nearest_cortex_controls", []):
            near_buckets.setdefault((
                str(item["control_type"]), str(item["injected_locus"]), str(item["target_structure"]),
                str(item["method"]), str(rec["stream"]), str(rec["band"]),
            ), []).append(item)

    for (locus, method, stream, band), items in sorted(omit_buckets.items()):
        dle_med = float(np.median([float(x["dle_excess_mm"]) for x in items]))
        for target_name in TIERED_STRUCTURES:
            pk_n = int(sum(x["global_peak_structure"] == target_name for x in items))
            rows.append({
                "control_type": "omitted_structure", "injected_locus": locus, "method": method, "stream": stream,
                "band": band, "moment_nam": BENCHMARK_MOMENT_NAM, "n_subjects": len(items),
                "target_structure": target_name,
                "cohort_auc_or_attr_frac": float(np.mean([x["peak_deep_structure"] == target_name for x in items])),
                "fpr_at_p95": float(np.median([float(x["fpr_by_structure"][target_name]) for x in items])),
                "dle_mm_med": dle_med, "peak_in_target_frac": float(pk_n / len(items)), "peak_in_target_n": pk_n,
            })

    for (ctype, locus, target_name, method, stream, band), items in sorted(near_buckets.items()):
        pos = np.array([float(x["inj_db_mean"]) for x in items], dtype=np.float64)
        neg = np.array([float(x["null_b0_db_mean"]) for x in items], dtype=np.float64)
        pk = [bool(x["peak_in_target"]) for x in items]
        rows.append({
            "control_type": ctype, "injected_locus": locus, "method": method, "stream": stream,
            "band": band, "moment_nam": BENCHMARK_MOMENT_NAM, "n_subjects": len(items),
            "target_structure": target_name, "cohort_auc_or_attr_frac": _roc_auc(pos, neg),
            "fpr_at_p95": float(np.median([float(x["fpr_at_p95"]) for x in items])),
            "dle_mm_med": float(np.median([float(x["dle_excess_mm"]) for x in items])),
            "peak_in_target_frac": float(np.mean(pk)), "peak_in_target_n": int(sum(pk)),
        })
    return rows


def build_validation_tables(
    osc_records: list[dict[str, Any]],
    gmap_records: list[dict[str, Any]],
    ctrl_records: list[dict[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[tuple[str, str, str, float], np.ndarray],
    dict[tuple[str, str, str, float], np.ndarray],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Build cohort Tables 1, 2, 3 (spillover median/Q75), 4, and 5 from loaded subject records."""
    osc_by_sb: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in osc_records:
        osc_by_sb.setdefault((str(rec["stream"]), str(rec["band"])), []).append(rec)
    table1_rows = _build_table1(osc_by_sb)
    table2_rows, spillover_med, spillover_q75 = _build_spillover_and_table2(osc_by_sb)
    return table1_rows, table2_rows, spillover_med, spillover_q75, _build_table4(gmap_records), _build_table5(ctrl_records)


def aggregate_and_decide(in_dir: str | Path, out_dir: str | Path) -> WorkflowResult:
    """Pool subject outputs, write TSV tables 1-6b & 8 + Table 3 HDF5 + figures 1-5, and evaluate Criteria 1-4."""
    in_root = Path(in_dir)
    report_dir = Path(out_dir) / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    osc_paths = sorted((in_root / "osc").glob("sub-*_proc-*_band-*_osc.json")) if (in_root / "osc").is_dir() else []
    gmap_paths = sorted((in_root / "gmap").glob("sub-*_proc-*_gmap.json")) if (in_root / "gmap").is_dir() else []
    ctrl_paths = sorted((in_root / "ctrl").glob("sub-*_proc-*_band-*_ctrl.json")) if (in_root / "ctrl").is_dir() else []
    osc_records = [json.loads(p.read_text(encoding="utf-8")) for p in osc_paths]
    gmap_records = [json.loads(p.read_text(encoding="utf-8")) for p in gmap_paths]
    ctrl_records = [json.loads(p.read_text(encoding="utf-8")) for p in ctrl_paths]

    osc_by_sb: dict[tuple[str, str], list[dict[str, Any]]] = {}
    subject_centroids: dict[str, np.ndarray] = {}
    for rec in osc_records:
        osc_by_sb.setdefault((str(rec["stream"]), str(rec["band"])), []).append(rec)
        sub = str(rec["subject"])
        if sub not in subject_centroids and "centroids_head_m" in rec:
            subject_centroids[sub] = np.asarray(rec["centroids_head_m"], dtype=np.float64)

    expected = set(ALL_SUBJECTS)
    missing_entries = [
        f"osc({stream}, {band}): missing {len(missing)}/{len(ALL_SUBJECTS)} [{', '.join(missing)}]"
        for stream in STREAMS
        for band in DEEP_VAL_BANDS
        if (missing := sorted(expected - {str(r["subject"]) for r in osc_by_sb.get((stream, band), [])}))
    ]
    if missing_entries:
        raise ValueError(
            f"Incomplete cohort for Table 6 decision verdict (expected {len(ALL_SUBJECTS)} participants): "
            + "; ".join(missing_entries)
        )

    table1_rows, table2_rows, spillover_med, spillover_q75, table4_rows, table5_rows = build_validation_tables(
        osc_records, gmap_records, ctrl_records
    )
    n_subjects_obs = max((len(v) for v in osc_by_sb.values()), default=len(ALL_SUBJECTS))
    table6_rows = evaluate_decision_rule(table1_rows, table2_rows, n_subjects=n_subjects_obs, rule=FROZEN_RULE)
    table6b_rows = evaluate_decision_rule(
        table1_rows, table2_rows, n_subjects=n_subjects_obs, rule=EXPLORATORY_RULE,
        pass_label="EXPLORATORY_PASS", fail_label="EXPLORATORY_FAIL",
    )
    table8_rows = compute_centroid_distances(subject_centroids) if subject_centroids else []

    outputs: list[Path] = [
        atomic_write_tsv(report_dir / f"{stem}.tsv", rows)
        for stem, rows in (
            ("table1_cortex_only_null", table1_rows),
            ("table2_injected_detection", table2_rows),
            ("table4_gamma_map_evoked", table4_rows),
            ("table5_literature_controls", table5_rows),
            ("table6_decision_verdict", table6_rows),
            ("table6b_exploratory_verdict", table6b_rows),
            ("table8_structure_centroid_distances", table8_rows),
        )
    ]

    t3_tree: dict[str, Any] = {"structures": list(VOLUME_LABELS)}
    for (method, stream, band, mom), med_mat in sorted(spillover_med.items()):
        t3_tree.setdefault(method, {}).setdefault(stream, {}).setdefault(band, {})[f"{mom:g}"] = {
            "fpr_median": med_mat,
            "fpr_q75": spillover_q75[(method, stream, band, mom)],
        }
    outputs.append(write_hdf5_tree(report_dir / "table3_spillover_matrices.h5", t3_tree, attrs=provenance_metadata(hdf5=True)))

    plt, _ = _mpl_pyplot()
    for stem, fig in build_validation_figures(osc_records, table1_rows, table2_rows, spillover_med, table4_rows, table5_rows).items():
        outputs.append(atomic_save_figure(fig, report_dir / f"{stem}.png", dpi=200, bbox_inches="tight"))
        outputs.append(atomic_save_figure(fig, report_dir / f"{stem}.pdf", bbox_inches="tight"))
        plt.close(fig)

    return WorkflowResult(
        stage="deep_validation_aggregate", inputs=tuple([*osc_paths, *gmap_paths, *ctrl_paths]), outputs=tuple(outputs),
        settings={"in_dir": str(in_root), "report_dir": str(report_dir), "n_osc": len(osc_paths), "n_gmap": len(gmap_paths), "n_ctrl": len(ctrl_paths)},
    )
