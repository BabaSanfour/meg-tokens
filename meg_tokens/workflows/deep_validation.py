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
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import mne
import numpy as np
from scipy import signal, stats
from sklearn.metrics import roc_auc_score

from meg_tokens.core import STREAMS, ProjectConfig, RunSpec, WorkflowResult
from meg_tokens.io import DerivativeLayout, require_file
from meg_tokens.io.atomic import atomic_save_figure, atomic_write_json, atomic_write_tsv, write_hdf5_tree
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

DEEP_VAL_MOMENTS_NAM: tuple[float, ...] = (5.0, 10.0, 20.0, 40.0)
BENCHMARK_MOMENT_NAM: float = 20.0
DEFAULT_SEED: int = 20261206
DEFAULT_N_NULL_BLOCKS: int = 5
DEFAULT_N_TRIALS_PER_BLOCK: int = 50
SIM_BLOCK_SEC: float = 64.0
SNR_FLOOR: float = 0.1
LEAKAGE_GAIN_FLOOR_DB: float = 0.05
GAMMA_MAP_MAXIT: int = 10000
GAMMA_MAP_TOL: float = 1e-6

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
CTRL_SUBJECTS: tuple[str, ...] = ("H01", "H04", "H13", "H26")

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
    raw_info: mne.Info
    sim_info: mne.Info
    anatomy: str
    labels: list[mne.Label]
    structures: dict[str, np.ndarray]
    avg_mat: Any
    er_clean: np.ndarray
    noise_cov_path: Path | None = None
    band_noise_cov: mne.Covariance | None = None
    snr_rec: float | None = None
    snr_rec_raw: float | None = None

    def __post_init__(self) -> None:
        n_sim = int(round(SIM_BLOCK_SEC * float(self.sim_info["sfreq"])))
        if int(self.er_clean.shape[1]) < n_sim:
            raise ValueError(
                f"Empty-room recording ({self.er_clean.shape[1]} samples) shorter than {SIM_BLOCK_SEC:g} s block ({n_sim})."
            )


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
    y_true = np.concatenate([np.ones(p.size, dtype=int), np.zeros(n.size, dtype=int)])
    return float(roc_auc_score(y_true, np.concatenate([p, n])))


def _label_n_verts(src: mne.SourceSpaces, label: mne.Label) -> int:
    return int(np.isin(src[0 if label.hemi == "lh" else 1]["vertno"], label.vertices).sum())


def _weighted_mean(values: np.ndarray, weights: np.ndarray, *, context: str = "") -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    keep = w > 0.0
    if not np.any(keep):
        raise ValueError(f"No conditions with positive trial count{context}")
    vals = np.asarray(values, dtype=np.float64)[keep]
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"Non-finite cortical values in positive-weight conditions{context}")
    return np.average(vals, axis=0, weights=w[keep])


def _vol_to_struct(n_vol: int, structures: Mapping[str, np.ndarray]) -> np.ndarray:
    mapping = np.full(int(n_vol), -1, dtype=int)
    for s_idx, name in enumerate(VOLUME_LABELS):
        mapping[structures[name]] = s_idx
    return mapping


def _passes_c2(gain_med: float, n_valid: int, rule: Mapping[str, float | int] = FROZEN_RULE) -> bool:
    return bool(n_valid >= int(rule["c2_min_valid_gain"]) and gain_med <= float(rule["c2_leakage_gain_med"]) + THRESHOLD_ATOL)


def nearest_centroid_vertex(
    all_rr: np.ndarray, indices: Sequence[int] | np.ndarray | None = None,
) -> tuple[int, np.ndarray]:
    """Return ``(vertex_index, coords)`` for the vertex closest to the Euclidean centroid."""
    idx = np.arange(len(all_rr), dtype=int) if indices is None else np.asarray(indices, dtype=int)
    rr = np.asarray(all_rr[idx], dtype=np.float64)
    best = int(np.argmin(np.linalg.norm(rr - rr.mean(axis=0), axis=1)))
    return int(idx[best]), rr[best].copy()


def _median_where(
    rows: Sequence[Mapping[str, Any]],
    key: str,
    *,
    predicate: Callable[[Mapping[str, Any]], bool],
) -> float:
    vals = [float(r[key]) for r in rows if predicate(r)]
    return float(np.median(vals)) if vals else float("nan")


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


def slice_cortical_forward(fwd_clean: mne.Forward, ch_names: Sequence[str]) -> mne.Forward:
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
    fwd_ctx["_orig_sol"] = fwd_ctx["_orig_sol"][:, :n_cols].copy()
    return mne.pick_channels_forward(fwd_ctx, list(ch_names), ordered=True, verbose=False)


def cortical_task_weights(layout: DerivativeLayout, subject: str, stream: str, band: str) -> tuple[np.ndarray, np.ndarray]:
    """Trial-weighted cortical amplitude weights from ``go [-0.2, 0]`` and ``enter [-0.5, 0]`` s."""
    def _load_window_amp(lock: str, tmin: float, tmax: float) -> np.ndarray:
        path = require_file(
            layout.band_power_means(subject=subject, stream=stream, lock=lock),
            purpose=f"{subject} {stream} {lock} regional power means",
        )
        with h5py.File(path, "r") as handle:
            band_idx = list(handle["bands"].asstr()[:]).index(band)
            times = handle["times"][:]
            span = (times >= tmin - 1e-9) & (times <= tmax + 1e-9)
            cond_n = np.asarray(handle["condition_n"][:], dtype=np.float64)
            cond_pow = np.asarray(handle["condition_power"][:, band_idx, :360, :][:, :, span], dtype=np.float64)
        return np.sqrt(np.maximum(_weighted_mean(cond_pow.mean(axis=-1), cond_n, context=f" in {path}"), 0.0))

    return _load_window_amp("go", -0.2, 0.0), _load_window_amp("enter", -0.5, 0.0)


def cleaned_emptyroom_data(project: ProjectConfig, subject: str, sim_info: mne.Info, operator: np.ndarray) -> np.ndarray:
    """Load the nearest empty-room recording, preprocess it identically, and project through ``M``."""
    er_path, _ = nearest_emptyroom(project.bids_root, subject)
    er_raw, _ = preprocess_emptyroom(er_path)
    er_mag = er_raw.get_data(picks=magnetometer_names(sim_info)).astype(np.float64, copy=False)
    return np.ascontiguousarray(operator @ er_mag, dtype=np.float64)


def recorded_band_snr(raw_real: mne.io.BaseRaw, er_clean_raw: mne.io.BaseRaw, band: str) -> tuple[float, float]:
    """Return ``(snr_floored, snr_raw)``: excess brain power over cleaned empty-room noise on shared good magnetometers."""
    er_good = set(magnetometer_names(er_clean_raw.info))
    good_mags = [ch for ch in magnetometer_names(raw_real.info) if ch in er_good]
    if not good_mags:
        raise ValueError(f"No shared good magnetometers for {band} SNR")
    raw_r = raw_real if raw_real.ch_names == good_mags else raw_real.copy().pick(good_mags)
    raw_e = er_clean_raw if er_clean_raw.ch_names == good_mags else er_clean_raw.copy().pick(good_mags)
    cov_real, _ = empirical_band_covariance(raw_r, band, n_jobs=1)
    cov_er, _ = empirical_band_covariance(raw_e, band, n_jobs=1)
    p_real = float(np.trace(cov_real.data))
    p_er = float(np.trace(cov_er.data))
    if p_er <= 0.0:
        raise ValueError(f"Empty-room {band} covariance trace must be positive (got {p_er})")
    snr_raw = float((p_real - p_er) / p_er)
    return float(max(snr_raw, SNR_FLOOR)), snr_raw


def make_trial_grid(sfreq: float, n_valid_total: int, half_len: int) -> tuple[np.ndarray, int, int]:
    """Place ``DEFAULT_N_TRIALS_PER_BLOCK`` non-overlapping 1.0 s trials inside FIR margins of a ``SIM_BLOCK_SEC`` block."""
    expected_n = int(round(SIM_BLOCK_SEC * float(sfreq)))
    if int(n_valid_total) != expected_n:
        raise ValueError(
            f"Simulation block must be {SIM_BLOCK_SEC:g} s ({expected_n} samples at {sfreq:g} Hz); "
            f"got {n_valid_total} samples."
        )
    base_len = targ_len = int(round(0.5 * sfreq))
    margin = int(half_len) + int(round(0.2 * sfreq))
    step = (int(n_valid_total) - 2 * margin) // DEFAULT_N_TRIALS_PER_BLOCK
    if step < base_len + targ_len:
        raise ValueError(
            f"Block length {n_valid_total} samples with margin {margin} cannot fit "
            f"{DEFAULT_N_TRIALS_PER_BLOCK} non-overlapping {base_len + targ_len}-sample trials."
        )
    return margin + np.arange(DEFAULT_N_TRIALS_PER_BLOCK, dtype=int) * step, base_len, targ_len


def emptyroom_segment(
    er_clean: np.ndarray, n_sim: int, block_idx: int, n_blocks: int = DEFAULT_N_NULL_BLOCKS,
) -> np.ndarray:
    """Extract a Checkpoint 4 ``(n_ch, n_sim)`` empty-room block, cyclically rolling when shorter than ``n_blocks``."""
    if (block_idx + 1) * n_sim <= er_clean.shape[1]:
        return er_clean[:, block_idx * n_sim : (block_idx + 1) * n_sim]
    return np.roll(er_clean[:, :n_sim], int((block_idx * n_sim) // n_blocks), axis=1)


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
    sfreq = float(info["sfreq"])
    n_sim = int(er_seg.shape[1])

    env = np.zeros(n_sim, dtype=np.float64)
    win_ctx = signal.windows.tukey(targ_len, alpha=2.0 * int(round(0.05 * sfreq)) / targ_len).astype(np.float64)
    for onset in onsets:
        t0 = int(onset) + base_len
        env[t0 : t0 + targ_len] = win_ctx

    filtered = mne.filter.filter_data(
        rng.standard_normal((len(labels), n_sim)), sfreq, **_filter_kwargs(band), n_jobs=1, verbose=False
    )
    std = filtered.std(axis=1, keepdims=True)
    unit_waves = np.divide(filtered, np.where(std > 0.0, std, 1.0))

    w_b, w_t = np.asarray(w_base, dtype=np.float64), np.asarray(w_targ, dtype=np.float64)
    pre = 1e-9 / float(max(np.max(np.abs(w_b)), np.max(np.abs(w_t))))

    sim = mne.simulation.SourceSimulator(fwd_ctx_mag["src"], tstep=1.0 / sfreq, duration=n_sim / sfreq, first_samp=0)
    events = np.array([[0, 0, 1]], dtype=int)
    for idx, label in enumerate(labels):
        n_vert = _label_n_verts(fwd_ctx_mag["src"], label)
        wb, wt = float(w_b[idx]), float(w_t[idx])
        if n_vert == 0 or (wb == 0.0 and wt == 0.0):
            continue
        sim.add_data(label, unit_waves[idx] * (((1.0 - env) * (wb * pre) + env * (wt * pre)) / float(n_vert)), events)

    raw_ctx = mne.apply_forward_raw(fwd_ctx_mag, sim.get_stc(), info, verbose=False)
    y_ctx = raw_ctx.get_data()[:, :n_sim]
    er_raw = mne.io.RawArray(er_seg.astype(np.float64, copy=True), info.copy(), verbose=False)
    cov_ctx_sim, _ = empirical_band_covariance(raw_ctx, band, n_jobs=1)
    cov_er_sim, _ = empirical_band_covariance(er_raw, band, n_jobs=1)
    scale_sim = float(np.sqrt(float(snr_rec) * float(np.trace(cov_er_sim.data)) / float(np.trace(cov_ctx_sim.data))))
    return mne.io.RawArray(scale_sim * y_ctx + er_seg, info.copy(), verbose=False), scale_sim * pre


def cortical_ctf_weights(
    resmat: np.ndarray,
    src: mne.SourceSpaces,
    labels: Sequence[mne.Label],
    targets: Sequence[Sequence[int]],
    avg_mat: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalised cortical CTF energy fractions and row energies per target via ``mne.minimum_norm.get_cross_talk``."""
    n_cortex = int(src[0]["nuse"] + src[1]["nuse"])
    n_labels = len(labels)
    ctx_ind = avg_mat[:n_labels, :n_cortex].copy()
    ctx_ind.data = np.ones_like(ctx_ind.data)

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
    return weights, row_energy


def resolution_ctf_by_method(
    assets: SubjectRun1Assets,
    lcmv_filters: mne.beamformer.Beamformer,
    target_sets: Mapping[str, Sequence[Sequence[int]]],
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Compute cortical CTF weights and row energies per method (sLORETA, LCMV), freeing each resolution matrix."""
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for method, estimator, src_ref in (("sloreta", assets.inv, assets.inv["src"]), ("lcmv", lcmv_filters, assets.fwd["src"])):
        resmat = resolution_matrix(assets.sim_info, estimator, assets.fwd, assets.operator)
        out[method] = {
            key: cortical_ctf_weights(resmat, src_ref, assets.labels, targets, assets.avg_mat)
            for key, targets in target_sets.items()
        }
        del resmat
    return out


def compute_leakage_gain(
    deep_null_db: np.ndarray,
    ctx_null_db: np.ndarray,
    ctf_weights: np.ndarray,
    floor_db: float = LEAKAGE_GAIN_FLOOR_DB,
) -> dict[str, np.ndarray]:
    """CTF-weighted leakage gain with ``floor_db`` unsigned-shift fallback and NaN propagation."""
    deep = np.asarray(deep_null_db, dtype=np.float64)
    ctx = np.asarray(ctx_null_db, dtype=np.float64)
    w = np.asarray(ctf_weights, dtype=np.float64)

    driver_signed, driver_abs = w @ ctx, w @ np.abs(ctx)
    d_signed = np.abs(driver_signed)
    use_signed = d_signed >= floor_db
    used_abs = (~use_signed) & (driver_abs >= floor_db)
    is_nan = ~(use_signed | used_abs)
    denom = np.where(use_signed, d_signed, driver_abs)
    gain = np.full(deep.size, np.nan, dtype=np.float64)
    np.divide(np.abs(deep), denom, out=gain, where=~is_nan)
    return {"leakage_gain": gain, "ctx_driver_db": driver_signed, "used_abs_fallback": used_abs, "is_nan_denom": is_nan}


def select_deep_dipole(
    fwd: mne.Forward, structures: Mapping[str, np.ndarray], name: str, locus: str = "centroid",
) -> tuple[int, np.ndarray]:
    """Select the volume grid vertex closest to a structure's centroid or lateral cerebellar locus."""
    where = np.asarray(structures[name], dtype=int)
    n_cortex = int(fwd["src"][0]["nuse"] + fwd["src"][1]["nuse"])
    if locus == "centroid":
        global_v, pos = nearest_centroid_vertex(fwd["source_rr"], n_cortex + where)
        return int(global_v - n_cortex), pos
    rr = np.asarray(fwd["source_rr"][n_cortex + where], dtype=np.float64)
    abs_x = np.abs(rr[:, 0])
    q75 = float(np.percentile(abs_x, 75.0))
    lat = rr[abs_x >= q75]
    sign_x = 1.0 if float(np.mean(lat[:, 0])) >= 0.0 else -1.0
    target = np.array([sign_x * q75, *lat[:, 1:].mean(axis=0)], dtype=np.float64)
    best = int(np.argmin(np.linalg.norm(rr - target, axis=1)))
    return int(where[best]), rr[best].copy()


def _volume_vector_stc(
    src: mne.SourceSpaces, vert_idx: int, ori_unit: np.ndarray, wave: np.ndarray, *, tmin: float = 0.0, tstep: float,
) -> mne.MixedVectorSourceEstimate | mne.VolVectorSourceEstimate:
    ori = np.asarray(ori_unit, dtype=np.float64)
    vec_data = ((ori / float(np.linalg.norm(ori)))[:, None] * wave[None, :])[None, :, :]
    vno = np.array([int(src[-1]["vertno"][int(vert_idx)])], dtype=int)
    empty = np.array([], dtype=int)
    cls, verts = (mne.MixedVectorSourceEstimate, [empty, empty, vno]) if len(src) == 3 else (mne.VolVectorSourceEstimate, [vno])
    return cls(vec_data, vertices=verts, tmin=tmin, tstep=tstep)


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
    f0 = 0.5 * sum(BANDS[band])
    moment_am = float(moment_nam) * 1e-9
    win = signal.windows.tukey(targ_len, alpha=min(1.0, 2.0 * int(round(0.1 * sfreq)) / targ_len)).astype(np.float64)
    t_win = np.arange(targ_len, dtype=np.float64) / sfreq

    wave = np.zeros(int(n_times), dtype=np.float64)
    for onset in onsets:
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        t0 = int(onset) + base_len
        wave[t0 : t0 + targ_len] = moment_am * win * np.sin(2.0 * np.pi * f0 * t_win + phi)

    src = fwd_mag["src"]
    if ori_unit is None:
        n_lh = int(src[0]["nuse"])
        hemi = int(int(vert_idx) >= n_lh)
        verts = [np.array([], dtype=int), np.array([], dtype=int)]
        verts[hemi] = np.array([int(src[hemi]["vertno"][int(vert_idx) - hemi * n_lh])], dtype=int)
        stc: Any = mne.SourceEstimate(wave[None, :], vertices=verts, tmin=0.0, tstep=1.0 / sfreq)
    else:
        stc = _volume_vector_stc(src, vert_idx, ori_unit, wave, tmin=0.0, tstep=1.0 / sfreq)
    return mne.apply_forward_raw(fwd_mag, stc, sim_info, verbose=False)


def reconstruct_oscillatory(
    sim_raw: mne.io.BaseRaw,
    assets: SubjectRun1Assets,
    band: str,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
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
    return {"sloreta": sl_res, "lcmv": lc_res, "lcmv_filters": filters, "band_data": band_all}


def inject_and_reconstruct(
    assets: SubjectRun1Assets,
    y_null_0: np.ndarray,
    raw_sig: mne.io.BaseRaw,
    band: str,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """Superimpose a simulated burst on ``y_null_0``, reconstruct it, and return its band-passed field."""
    y_sig_band = band_passed(raw_sig, band, n_jobs=1).get_data(picks=assets.mag_names)
    raw_inj = mne.io.RawArray(y_null_0 + raw_sig.get_data(), assets.sim_info.copy(), verbose=False)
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
    *,
    n_ctx_labels: int,
) -> dict[str, Any]:
    """Score one injected cell: sensor SNR, single-window AUCs, excess/raw DLE, and spillover FPRs."""
    targ_flat = targ_idx.ravel()
    yd, yn = y_inj_band[:, targ_flat], y_null_band[:, targ_flat]
    yd_c, yn_c = yd - yd.mean(axis=1, keepdims=True), yn - yn.mean(axis=1, keepdims=True)
    power_ratio = float(np.sum(yd_c * yd_c) / np.sum(yn_c * yn_c))
    snr_db = float(10.0 * np.log10(max(power_ratio, 1e-300)))

    null_pow, null_db = null_rec["targ_power"], null_rec["db"]
    inj_pow, inj_db = inj_rec["targ_power"], inj_rec["db"]
    v_peak = int(np.argmax(inj_rec["full_targ_power"] - null_rec["full_targ_power"]))
    v_raw = int(np.argmax(inj_rec["full_targ_power"]))
    peak_in_target = bool(v_peak in target_vertices)
    peak_in_cortex = bool(v_peak < int(n_cortex))

    fpr_all = np.mean(inj_pow > null_rec["tau_pow"][None, :], axis=0)
    ctx_fpr, deep_fpr = fpr_all[:n_ctx_labels].astype(np.float64), fpr_all[n_ctx_labels:].astype(np.float64)
    best_ctx = int(np.argmax(ctx_fpr))

    return {
        "inj_sensor_power_ratio": power_ratio, "inj_sensor_snr_db": snr_db,
        "single_win_auc_pow": _roc_auc(inj_pow[:, target_col], null_pow[:, target_col]),
        "single_win_auc_db": _roc_auc(inj_db[:, target_col], null_db[:, target_col]),
        "inj_db_mean": float(np.mean(inj_db[:, target_col])),
        "dle_excess_mm": float(1000.0 * np.linalg.norm(all_rr[v_peak] - pos_head)),
        "dle_raw_mm": float(1000.0 * np.linalg.norm(all_rr[v_raw] - pos_head)),
        "v_peak_excess": v_peak,
        "peak_in_target": peak_in_target, "peak_in_cortex": peak_in_cortex,
        "ctx_fpr": ctx_fpr, "deep_fpr": deep_fpr,
        "max_cortex_fpr": float(ctx_fpr[best_ctx]), "worst_cortex_idx": best_ctx,
    }


def load_run1_assets(
    project: ProjectConfig,
    subject: str,
    stream: str,
    band: str | None = None,
    *,
    snr_rec: float | None = None,
    snr_rec_raw: float | None = None,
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
    sim_info = mne.pick_info(raw_real.info, [raw_real.info["ch_names"].index(n) for n in mag_names], copy=True, verbose=False)
    sim_info["bads"] = []
    fwd_mag = mne.pick_channels_forward(fwd_clean, mag_names, ordered=True, verbose=False)
    fwd_ctx_mag = slice_cortical_forward(fwd_clean, mag_names)

    anatomy = fwd["src"][0]["subject_his_id"]
    labels = hcp_labels(anatomy, subjects_dir)
    structures = deep_structures(fwd["src"], subjects_dir)
    avg_mat, _ = averaging_matrix(fwd["src"], labels, structures)
    er_clean = cleaned_emptyroom_data(project, subject, sim_info, operator)

    noise_cov_path: Path | None = None
    band_noise_cov: mne.Covariance | None = None
    snr_val: float | None = float(snr_rec) if snr_rec is not None else None
    snr_raw_val: float | None = float(snr_rec_raw) if snr_rec_raw is not None else None
    if band is not None:
        noise_cov_path = require_file(layout.band_noise_cov(subject=subject, band=band), purpose=f"{subject} {band} band noise covariance")
        band_noise_cov = mne.read_cov(noise_cov_path, verbose=False)
        if snr_val is None:
            snr_val, snr_raw_val = recorded_band_snr(raw_real, mne.io.RawArray(er_clean, sim_info.copy(), verbose=False), band)

    return SubjectRun1Assets(
        layout=layout, subjects_dir=subjects_dir, operator=operator, rank=int(rank),
        fwd_path=fwd_path, inv_path=inv_path, fwd=fwd, inv=inv, fwd_clean=fwd_clean,
        fwd_mag=fwd_mag, fwd_ctx_mag=fwd_ctx_mag, inv_names=inv_names, mag_names=mag_names,
        k_inv=k_inv, n_cortex=int(n_cortex), n_vol=int(n_vol), raw_info=raw_real.info.copy(),
        sim_info=sim_info, anatomy=anatomy, labels=labels, structures=structures, avg_mat=avg_mat,
        er_clean=er_clean, noise_cov_path=noise_cov_path, band_noise_cov=band_noise_cov,
        snr_rec=snr_val, snr_rec_raw=snr_raw_val,
    )


def load_band_assets(
    project: ProjectConfig, subject: str, stream: str, band: str, *, cp4_dir: str | Path | None = None,
) -> SubjectRun1Assets:
    """Load run-1 assets with optional CP4 SNR reuse and positive-SNR validation."""
    snr_val: float | None = None
    snr_raw_val: float | None = None
    if cp4_dir is not None:
        osc_json = require_file(
            Path(cp4_dir) / "osc" / f"sub-{subject}_proc-{stream}_band-{band}_osc.json",
            purpose=f"Checkpoint 4 oscillatory JSON for SNR lookup ({subject} {stream} {band})",
        )
        payload = json.loads(osc_json.read_text(encoding="utf-8"))
        raw_snr = payload.get("snr_rec")
        try:
            snr_val = float(raw_snr)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid snr_rec ({raw_snr!r}) in {osc_json}") from exc
        if not np.isfinite(snr_val) or snr_val <= 0.0:
            raise ValueError(f"Invalid snr_rec ({raw_snr!r}) in {osc_json}")
        if (raw_unfloored := payload.get("snr_rec_raw")) is not None:
            try:
                snr_raw_val = float(raw_unfloored)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid snr_rec_raw ({raw_unfloored!r}) in {osc_json}") from exc
            if not np.isfinite(snr_raw_val):
                raise ValueError(f"Invalid snr_rec_raw ({raw_unfloored!r}) in {osc_json}")
    return load_run1_assets(project, subject, stream, band=band, snr_rec=snr_val, snr_rec_raw=snr_raw_val)


def run_null_blocks(
    assets: SubjectRun1Assets,
    *,
    subject: str,
    stream: str,
    band: str,
    seed: int,
    er_segment_fn: Callable[[int], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Simulate ``DEFAULT_N_NULL_BLOCKS`` ``SIM_BLOCK_SEC``-s cortex-only null blocks and reconstruct pooled p95 thresholds."""
    w_base, w_targ = cortical_task_weights(assets.layout, subject, stream, band)
    sfreq = float(assets.sim_info["sfreq"])
    n_sim = int(round(SIM_BLOCK_SEC * sfreq))
    onsets, base_len, targ_len = make_trial_grid(sfreq, n_sim, half_length(sfreq, band))

    pooled = {m: {k: [] for k in ("base_power", "targ_power", "db")} for m in OSC_METHODS}
    block0_full: dict[str, np.ndarray] = {}
    imag_max, y_null_0, y_null_0_band, lcmv_filters_0 = 0.0, None, None, None

    for b in range(DEFAULT_N_NULL_BLOCKS):
        er_seg = emptyroom_segment(assets.er_clean, n_sim, b) if er_segment_fn is None else er_segment_fn(b)
        raw_b, _ = simulate_cortical_null_raw(
            assets.sim_info, assets.fwd_ctx_mag, assets.labels, w_base, w_targ, er_seg,
            float(assets.snr_rec), band, onsets, base_len, targ_len, child_rng(seed, subject, stream, band, "null", b),
        )
        rec_b = reconstruct_oscillatory(raw_b, assets, band, onsets, base_len, targ_len)
        imag_max = max(imag_max, float(rec_b["lcmv"]["imag_ratio"]))
        for m in OSC_METHODS:
            for k in ("base_power", "targ_power", "db"):
                pooled[m][k].append(rec_b[m][k])
        if b == 0:
            y_null_0 = raw_b.get_data()[:, :n_sim].copy()
            y_null_0_band, lcmv_filters_0 = rec_b["band_data"], rec_b["lcmv_filters"]
            for m in OSC_METHODS:
                block0_full[m] = rec_b[m]["full_targ_power"]
        del raw_b, rec_b

    return {
        "n_sim": n_sim, "onsets": onsets, "base_len": base_len, "targ_len": targ_len,
        "y_null_0": y_null_0, "y_null_0_band": y_null_0_band,
        "lcmv_imag_ratio_max": imag_max, "lcmv_filters_0": lcmv_filters_0,
        "null_pooled": {
            m: {
                "base_power": np.vstack(pooled[m]["base_power"]),
                "targ_power": (tp := np.vstack(pooled[m]["targ_power"])),
                "db": (db := np.vstack(pooled[m]["db"])),
                "full_targ_power": block0_full[m],
                "tau_pow": np.percentile(tp, 95.0, axis=0),
                "block0_db_mean": db[: len(onsets)].mean(axis=0),
            }
            for m in OSC_METHODS
        },
    }


def run_oscillatory_subject_band(
    project: ProjectConfig, *, subject: str, stream: str, band: str, out_dir: str | Path,
) -> WorkflowResult:
    """Run cortex-only null blocks and 76 deep-injection cells for one ``(subject, stream, band)``."""
    assets = load_run1_assets(project, subject, stream, band=band)
    null_res = run_null_blocks(assets, subject=subject, stream=stream, band=band, seed=DEFAULT_SEED)
    onsets, base_len, targ_len = null_res["onsets"], null_res["base_len"], null_res["targ_len"]
    n_sim, n_trials = int(null_res["n_sim"]), int(onsets.size)
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    y_null_0, y_null_0_band, null_pooled = null_res["y_null_0"], null_res["y_null_0_band"], null_res["null_pooled"]

    all_rr = np.asarray(assets.fwd["source_rr"], dtype=np.float64)
    centroids_head_m = np.array(
        [all_rr[assets.n_cortex + assets.structures[name]].mean(axis=0) for name in VOLUME_LABELS], dtype=np.float64
    )
    deep_groups = [assets.n_cortex + assets.structures[name] for name in VOLUME_LABELS]
    ctf_w = {
        m: res["deep"][0]
        for m, res in resolution_ctf_by_method(assets, null_res.pop("lcmv_filters_0"), {"deep": deep_groups}).items()
    }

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
        }

    cells = [(n, "centroid") for n in TIERED_STRUCTURES] + [(n, "lateral") for n in CEREBELLAR_LATERAL_STRUCTURES]
    injection_records: list[dict[str, Any]] = []
    for name, locus in cells:
        s_idx = _VOLUME_INDEX[name]
        vert_in_vol, pos_head = select_deep_dipole(assets.fwd, assets.structures, name, locus=locus)
        ori_unit = random_unit_vector(child_rng(DEFAULT_SEED, subject, stream, band, name, locus, "ori"))
        target_verts = assets.n_cortex + assets.structures[name]
        for moment_nam in DEEP_VAL_MOMENTS_NAM:
            raw_deep = simulate_burst_raw(
                assets.sim_info, assets.fwd_mag, vert_in_vol, moment_nam, band, n_sim,
                onsets, base_len, targ_len, child_rng(DEFAULT_SEED, subject, stream, band, name, locus, float(moment_nam)),
                ori_unit=ori_unit,
            )
            rec_inj, y_deep_band = inject_and_reconstruct(assets, y_null_0, raw_deep, band, onsets, base_len, targ_len)
            del raw_deep
            for m in OSC_METHODS:
                sc = score_injection(
                    null_pooled[m], rec_inj[m], y_deep_band, y_null_0_band, n_ctx_labels + s_idx,
                    pos_head, all_rr, assets.n_cortex, target_verts, targ_idx, n_ctx_labels=n_ctx_labels,
                )
                injection_records.append({
                    "structure": name, "locus": locus, "method": m, "moment_nam": float(moment_nam),
                    **{k: sc[k] for k in (
                        "inj_sensor_power_ratio", "inj_sensor_snr_db", "inj_db_mean",
                        "single_win_auc_pow", "single_win_auc_db", "dle_excess_mm", "dle_raw_mm",
                        "peak_in_target", "peak_in_cortex", "max_cortex_fpr",
                    )},
                    "deep_fpr": sc["deep_fpr"].tolist(),
                    "worst_cortex_roi": label_names[sc["worst_cortex_idx"]],
                })
            del rec_inj, y_deep_band

    json_path = Path(out_dir) / "osc" / f"sub-{subject}_proc-{stream}_band-{band}_osc.json"
    atomic_write_json(json_path, {
        **provenance_metadata(),
        "subject": subject, "stream": stream, "band": band,
        "n_null_blocks": DEFAULT_N_NULL_BLOCKS, "n_null_trials": DEFAULT_N_NULL_BLOCKS * n_trials,
        "snr_rec": float(assets.snr_rec),
        "snr_rec_raw": None if assets.snr_rec_raw is None else float(assets.snr_rec_raw),
        "centroids_head_m": centroids_head_m.tolist(),
        "null": null_summary_json, "injections": injection_records,
    })
    return WorkflowResult(
        stage="deep_validation_osc", inputs=(assets.fwd_path, assets.inv_path, assets.noise_cov_path),
        outputs=(json_path,), settings={"subject": subject, "stream": stream, "band": band},
    )


def _real_button_press_sensor_rms(
    layout: DerivativeLayout, subject: str, stream: str, ch_names: Sequence[str], hand: str, tmin: float, tmax: float,
) -> float:
    path = require_file(
        layout.evoked_sensors(subject=subject, run="1", condition="Fast", stream=stream, lock="enter"),
        purpose=f"{subject} {stream} Fast run 1 enter-lock sensor evokeds",
    )
    matched = [
        ev.copy().pick(list(ch_names)).crop(tmin=tmin, tmax=tmax)
        for ev in mne.read_evokeds(path, verbose=False)
        if ev.comment.endswith(f"-{hand}")
    ]
    if not matched:
        raise ValueError(f"No {hand}-hand enter-lock sensor evokeds found in {path}")
    avg = mne.combine_evoked(matched, weights="nave")
    return float(np.sqrt(np.mean(avg.data * avg.data)))


def simulate_button_press_evoked(
    layout: DerivativeLayout,
    subject: str,
    stream: str,
    fwd_ctx_mag: mne.Forward,
    labels: list[mne.Label],
    er_clean: np.ndarray,
    sim_info: mne.Info,
    hand: str,
) -> tuple[mne.EvokedArray, int, bool]:
    """Simulate a trial-averaged cortical button-press evoked response ([-0.2, +0.3] s) + empty-room noise."""
    erp_path = require_file(
        layout.evoked(subject=subject, stream=stream, lock="enter", space="HCPMMP1"),
        purpose=f"{subject} {stream} enter HCP-MMP1 ERP",
    )
    with h5py.File(erp_path, "r") as handle:
        conditions = list(handle["conditions"].asstr()[:])
        n_trials = np.asarray(handle["n_trials"][:], dtype=np.float64)
        times = np.asarray(handle["times"][:], dtype=np.float64)
        t_mask = (times >= -0.2 - 1e-6) & (times <= 0.3 + 1e-6)
        t_win = times[t_mask]
        cond_idx = [i for i, c in enumerate(conditions) if c.endswith(f"-{hand}")]
        erp_sub = np.asarray(handle["erp"][cond_idx, :360, :][:, :, t_mask], dtype=np.float64)
        weights = n_trials[cond_idx]

    ctx_erp = _weighted_mean(erp_sub, weights, context=f" in {erp_path}")
    ctx_erp = ctx_erp * (1e-9 / float(np.max(np.abs(ctx_erp))))
    active_labels, scaled_rows = [], []
    for idx, label in enumerate(labels):
        n_vert = _label_n_verts(fwd_ctx_mag["src"], label)
        if n_vert > 0:
            active_labels.append(label)
            scaled_rows.append(ctx_erp[idx] / float(n_vert))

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
    rms_er = float(np.sqrt(np.mean(er_avg * er_avg)))
    excess_var = real_rms * real_rms - rms_er * rms_er
    floor_var = 0.01 * real_rms * real_rms
    floor_hit = bool(excess_var < floor_var)
    scale = float(np.sqrt(max(excess_var, floor_var)) / rms_ctx)
    ev_null = mne.EvokedArray(scale * ctx_data + er_avg, sim_info.copy(), tmin=float(t_win[0]), nave=int(n_seg), comment=f"null-{hand}", verbose=False)
    return ev_null, int(n_seg), floor_hit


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
    """Run one Gamma-MAP call with logging and warning capture and score active deep energies."""
    with warnings.catch_warnings(record=True) as caught, mne.utils.catch_logging("INFO") as log:
        warnings.simplefilter("always")
        stc = mne.inverse_sparse.gamma_map(
            evoked, fwd_clean, cov_scaled, alpha=float(alpha), loose=LOOSE, depth=DEPTH,
            xyz_same_gamma=True, maxit=GAMMA_MAP_MAXIT, tol=GAMMA_MAP_TOL, pca=True,
            rank={"mag": int(rank)}, pick_ori=None, return_residual=False,
            return_as_dipoles=False, verbose="INFO",
        )
        log_text = log.getvalue()

    matches = _GMAP_ITER_RE.findall(log_text)
    converged = "convergence reached" in log_text.lower()
    n_iterations = (int(matches[-1][0]) + 1 if matches else 0) if converged else GAMMA_MAP_MAXIT
    final_err = float(matches[-1][1]) if matches else float("nan")

    data = np.asarray(stc.data, dtype=np.float64)
    vert_energy = np.sum(data * data, axis=tuple(range(1, data.ndim)))
    lh_v, rh_v, vol_v = stc.vertices[0], stc.vertices[1], stc.vertices[2]
    n_act_ctx, n_act_vol = int(len(lh_v) + len(rh_v)), int(len(vol_v))

    src = fwd_clean["src"]
    lh_idx = np.searchsorted(src[0]["vertno"], lh_v)
    rh_idx = int(src[0]["nuse"]) + np.searchsorted(src[1]["vertno"], rh_v)
    vol_idx = np.searchsorted(src[2]["vertno"], vol_v)
    vol_to_struct = _vol_to_struct(int(src[2]["nuse"]), structures)

    struct_energies = np.zeros(len(VOLUME_LABELS), dtype=np.float64)
    for k, u in enumerate(vol_idx):
        if vol_to_struct[u] >= 0:
            struct_energies[int(vol_to_struct[u])] += float(vert_energy[n_act_ctx + k])

    dle_all_mm: float | None = None
    dle_vol_mm: float | None = None
    active_in_target: bool | None = None
    if pos_head is not None and target_struct_idx is not None:
        pos = np.asarray(pos_head, dtype=np.float64)
        active_global = np.concatenate([lh_idx, rh_idx, int(n_cortex) + vol_idx])
        dle_all_mm = (
            float(1000.0 * np.linalg.norm(all_rr[active_global[int(np.argmax(vert_energy))]] - pos))
            if active_global.size
            else float("nan")
        )
        dle_vol_mm = (
            float(1000.0 * np.linalg.norm(all_rr[int(n_cortex) + vol_idx[int(np.argmax(vert_energy[n_act_ctx:]))]] - pos))
            if n_act_vol > 0
            else float("nan")
        )
        active_in_target = bool(struct_energies[int(target_struct_idx)] > 0.0)

    return {
        "converged": converged, "n_iterations": n_iterations,
        "final_convergence_err": final_err, "warnings_captured": len(caught),
        "total_energy": float(np.sum(vert_energy)), "structure_energies": struct_energies.tolist(),
        "dle_all_mm": dle_all_mm, "dle_vol_mm": dle_vol_mm, "active_in_target": active_in_target,
    }


def run_gamma_map_subject(
    project: ProjectConfig, *, subject: str, stream: str, out_dir: str | Path,
) -> WorkflowResult:
    """Run all 83 descriptive Gamma-MAP calls for one ``(subject, stream)``."""
    assets = load_run1_assets(project, subject, stream, band=None)
    cov_path = require_file(assets.layout.source_models(subject=subject)["cov"], purpose=f"{subject} broadband empty-room noise covariance")
    cov_clean_base = cleaned_noise(assets.sim_info, mne.read_cov(cov_path, verbose=False), assets.operator)
    all_rr = np.asarray(assets.fwd["source_rr"], dtype=np.float64)

    ev_null_by_hand: dict[str, mne.EvokedArray] = {}
    cov_by_hand: dict[str, mne.Covariance] = {}
    evoked_floor_hits = 0
    for hand in ("right", "left"):
        ev_null, n_seg, floor_hit = simulate_button_press_evoked(
            assets.layout, subject, stream, assets.fwd_ctx_mag, assets.labels, assets.er_clean, assets.sim_info, hand
        )
        evoked_floor_hits += int(floor_hit)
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
    dipoles = {s: select_deep_dipole(assets.fwd, assets.structures, s) for s in TIERED_STRUCTURES}
    oris = {
        (h, s): random_unit_vector(child_rng(DEFAULT_SEED, subject, stream, "gmap_ori", h, s))
        for _, h, s, _ in call_plan if s is not None
    }
    sigma = 0.050 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    calls: list[dict[str, Any]] = []
    for alpha, hand, struct_name, moment_nam in call_plan:
        ev_null, cov_scaled = ev_null_by_hand[hand], cov_by_hand[hand]
        if struct_name is None:
            res = run_gamma_map_evoked(ev_null, assets.fwd_clean, cov_scaled, assets.rank, alpha, assets.structures, all_rr, assets.n_cortex)
            calls.append({"kind": "null", "hand": hand, "alpha": float(alpha), "structure": "null", "moment_nam": 0.0, **res})
            continue
        vert_in_vol, pos_head = dipoles[struct_name]
        pulse = (float(moment_nam) * 1e-9) * np.exp(-0.5 * (ev_null.times / sigma) ** 2)
        stc_deep = _volume_vector_stc(
            assets.fwd_mag["src"], vert_in_vol, oris[(hand, struct_name)], pulse,
            tmin=float(ev_null.times[0]), tstep=1.0 / float(assets.sim_info["sfreq"]),
        )
        ev_deep = mne.simulation.simulate_evoked(assets.fwd_mag, stc_deep, assets.sim_info, cov=None, verbose=False)
        ev_inj = mne.EvokedArray(
            ev_null.data + ev_deep.data[:, : ev_null.data.shape[1]], assets.sim_info.copy(),
            tmin=float(ev_null.times[0]), nave=int(ev_null.nave), comment=f"{hand}-{struct_name}-{moment_nam:g}nAm", verbose=False,
        )
        res = run_gamma_map_evoked(
            ev_inj, assets.fwd_clean, cov_scaled, assets.rank, alpha, assets.structures, all_rr, assets.n_cortex,
            target_struct_idx=_VOLUME_INDEX[struct_name], pos_head=pos_head,
        )
        calls.append({"kind": "injected", "hand": hand, "alpha": float(alpha), "structure": struct_name, "moment_nam": float(moment_nam), **res})

    json_path = Path(out_dir) / "gmap" / f"sub-{subject}_proc-{stream}_gmap.json"
    atomic_write_json(json_path, {
        **provenance_metadata(), "subject": subject, "stream": stream,
        "n_iterations_base": 1, "evoked_floor_hits": evoked_floor_hits, "calls": calls,
    })
    return WorkflowResult(
        stage="deep_validation_gmap", inputs=(assets.fwd_path, cov_path), outputs=(json_path,),
        settings={"subject": subject, "stream": stream, "n_calls": len(calls)},
    )


def run_omitted_and_nearest_controls(
    project: ProjectConfig, *, subject: str, stream: str, band: str, out_dir: str | Path,
) -> WorkflowResult:
    """Run omitted-structure and nearest-cortex confusion controls at ``BENCHMARK_MOMENT_NAM``."""
    run_assets = load_run1_assets(project, subject, stream, band=band)
    bem_path = require_file(run_assets.layout.source_models(subject=subject)["bem"], purpose=f"{subject} BEM solution")
    trans_path = require_file(run_assets.layout.trans(subject=subject, run="1", condition="Fast"), purpose=f"{subject} Fast run 1 transform")
    bem = mne.read_bem_solution(bem_path, verbose=False)
    trans = mne.read_trans(trans_path, verbose=False)

    null_res = run_null_blocks(run_assets, subject=subject, stream=stream, band=band, seed=DEFAULT_SEED)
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
        vol_src = mne.setup_volume_source_space(
            run_assets.anatomy, pos=5.0, mri="aseg.mgz", bem=bem, volume_label=omitted_name,
            subjects_dir=run_assets.subjects_dir, single_volume=True, add_interpolator=False, verbose=False,
        )
        fwd_omit = mne.make_forward_solution(
            run_assets.raw_info, trans=trans, src=vol_src, bem=bem, meg=True, eeg=False, mindist=MINDIST_MM, verbose=False,
        )
        fwd_omit = mne.pick_channels_forward(fwd_omit, run_assets.mag_names, ordered=True, verbose=False)
        fwd_omit_clean = cleaned_forward(run_assets.sim_info, fwd_omit, run_assets.operator)
        vert_idx, pos_omit = nearest_centroid_vertex(fwd_omit_clean["source_rr"])
        ori_unit = random_unit_vector(child_rng(DEFAULT_SEED, subject, stream, band, "omitted_ori", omitted_name))
        raw_omit = simulate_burst_raw(
            run_assets.sim_info, fwd_omit_clean, vert_idx, BENCHMARK_MOMENT_NAM, band, n_sim,
            onsets, base_len, targ_len, child_rng(DEFAULT_SEED, subject, stream, band, "omitted_wave", omitted_name),
            ori_unit=ori_unit,
        )
        rec_inj, _ = inject_and_reconstruct(run_assets, y_null_0, raw_omit, band, onsets, base_len, targ_len)
        del raw_omit

        for m in OSC_METHODS:
            tau = null_pooled[m]["tau_pow"]
            fpr_deep = np.mean(rec_inj[m]["targ_power"][:, n_ctx_labels:] > tau[None, n_ctx_labels:], axis=0)
            excess = rec_inj[m]["full_targ_power"] - null_pooled[m]["full_targ_power"]
            v_peak = int(np.argmax(excess))
            omitted_records.append({
                "injected_locus": omitted_name, "method": m,
                "dle_excess_mm": float(1000.0 * np.linalg.norm(all_rr[v_peak] - pos_omit)),
                "global_peak_structure": "cortex" if v_peak < run_assets.n_cortex else _struct_at(v_peak - run_assets.n_cortex),
                "peak_deep_structure": _struct_at(int(np.argmax(excess[run_assets.n_cortex :]))),
                "fpr_by_structure": {VOLUME_LABELS[i]: float(fpr_deep[i]) for i in range(len(VOLUME_LABELS))},
            })
        del rec_inj

    nearest_records: list[dict[str, Any]] = []
    for target_name in NEAREST_CORTEX_TARGETS:
        s_idx = _VOLUME_INDEX[target_name]
        vert_in_vol, pos_deep = select_deep_dipole(run_assets.fwd, run_assets.structures, target_name)
        v_ctx_near = int(np.argmin(np.linalg.norm(all_rr[: run_assets.n_cortex] - pos_deep[None, :], axis=1)))
        pos_ctx_near = all_rr[v_ctx_near].copy()
        target_verts = run_assets.n_cortex + run_assets.structures[target_name]

        raw_ctx_near = simulate_burst_raw(
            run_assets.sim_info, run_assets.fwd_ctx_mag, v_ctx_near, BENCHMARK_MOMENT_NAM, band, n_sim,
            onsets, base_len, targ_len, child_rng(DEFAULT_SEED, subject, stream, band, "nearest_ctx_wave", target_name),
        )
        rec_near, y_ctx_near_band = inject_and_reconstruct(run_assets, y_null_0, raw_ctx_near, band, onsets, base_len, targ_len)
        del raw_ctx_near

        ori_deep = random_unit_vector(child_rng(DEFAULT_SEED, subject, stream, band, target_name, "centroid", "ori"))
        raw_true = simulate_burst_raw(
            run_assets.sim_info, run_assets.fwd_mag, vert_in_vol, BENCHMARK_MOMENT_NAM, band, n_sim,
            onsets, base_len, targ_len, child_rng(DEFAULT_SEED, subject, stream, band, target_name, "centroid", BENCHMARK_MOMENT_NAM),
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
                    run_assets.n_cortex, target_verts, targ_idx, n_ctx_labels=n_ctx_labels,
                )
                nearest_records.append({
                    "control_type": ctype, "injected_locus": locus_lbl, "target_structure": target_name,
                    "method": m, "inj_db_mean": sc["inj_db_mean"],
                    "null_b0_db_mean": float(null_pooled[m]["block0_db_mean"][n_ctx_labels + s_idx]),
                    "fpr_at_p95": float(sc["deep_fpr"][s_idx]), "dle_excess_mm": sc["dle_excess_mm"],
                    "peak_in_target": sc["peak_in_target"],
                })
        del rec_near, rec_true, y_ctx_near_band, y_true_band

    json_path = Path(out_dir) / "ctrl" / f"sub-{subject}_proc-{stream}_band-{band}_ctrl.json"
    atomic_write_json(json_path, {
        **provenance_metadata(), "subject": subject, "stream": stream, "band": band,
        "omitted_controls": omitted_records, "nearest_cortex_controls": nearest_records,
    })
    return WorkflowResult(
        stage="deep_validation_ctrl", inputs=(run_assets.fwd_path, run_assets.inv_path, bem_path, trans_path),
        outputs=(json_path,), settings={"subject": subject, "stream": stream, "band": band},
    )


def compute_centroid_distances(subject_centroids: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    """Pairwise Euclidean centroid distances (mm) across all 136 deep-structure pairs."""
    n_struct = len(VOLUME_LABELS)
    stack = np.stack([np.asarray(arr, dtype=np.float64) for _, arr in sorted(subject_centroids.items())], axis=0)
    rows: list[dict[str, Any]] = []
    for i in range(n_struct):
        for j in range(i + 1, n_struct):
            d = np.linalg.norm(stack[:, i] - stack[:, j], axis=1) * 1000.0
            rows.append({
                "structure_a": VOLUME_LABELS[i], "structure_b": VOLUME_LABELS[j], "n_subjects": int(d.size),
                "centroid_dist_mm_med": float(np.median(d)), "centroid_dist_mm_min": float(np.min(d)),
                "centroid_dist_mm_max": float(np.max(d)), "centroid_dist_mm_iqr": float(stats.iqr(d)),
            })
    rows.sort(key=lambda r: (r["centroid_dist_mm_med"], r["structure_a"], r["structure_b"]))
    return rows


def evaluate_decision_rule(
    table1_rows: list[dict[str, Any]],
    table2_rows: list[dict[str, Any]],
    *,
    rule: Mapping[str, float | int] = FROZEN_RULE,
    pass_label: str = "PASSES_C1_C4_C5_NOT_RUN",
    fail_label: str = "LEAKAGE_CONTROL_ONLY",
) -> list[dict[str, Any]]:
    """Evaluate Criteria 1-4 across both streams at ``BENCHMARK_MOMENT_NAM`` (C5 not run)."""
    t1_idx = {(r["structure"], r["method"], r["stream"], r["band"]): r for r in table1_rows}
    t2_idx = {
        (r["structure"], r["method"], r["stream"], r["band"]): r
        for r in table2_rows
        if r["locus"] == "centroid" and abs(float(r["moment_nam"]) - BENCHMARK_MOMENT_NAM) <= 1e-6
    }
    ordered_combos = sorted(
        {(s, m, b) for (s, m, _, b) in (*t1_idx, *t2_idx)},
        key=lambda x: (TIERED_STRUCTURES.index(x[0]), OSC_METHODS.index(x[1]), tuple(BANDS).index(x[2])),
    )
    metric_cols = (
        ("c1_cohort_auc", "cohort_auc_db", float, False),
        ("c1_sw_auc_med", "single_win_auc_db_med", float, False),
        ("c1_sw_auc_q25", "single_win_auc_db_q25", float, False),
        ("c2_leak_gain", "leakage_gain_med", float, True),
        ("c3_dle", "dle_excess_mm_med", float, False),
        ("c3_peak_in_n", "peak_in_target_n", int, False),
        ("c4_max_in_spill", "max_incoming_fpr", float, False),
    )
    verdicts: list[dict[str, Any]] = []
    for structure, method, band in ordered_combos:
        r1_d, r1_i = t1_idx[(structure, method, "dss", band)], t1_idx[(structure, method, "ica", band)]
        r2_d, r2_i = t2_idx[(structure, method, "dss", band)], t2_idx[(structure, method, "ica", band)]
        c1_ok = all(
            float(r["cohort_auc_db"]) >= float(rule["c1_cohort_auc"]) - THRESHOLD_ATOL
            and float(r["single_win_auc_db_med"]) >= float(rule["c1_sw_auc_med"]) - THRESHOLD_ATOL
            and float(r["single_win_auc_db_q25"]) >= float(rule["c1_sw_auc_q25"]) - THRESHOLD_ATOL
            for r in (r2_d, r2_i)
        )
        c2_ok = all(_passes_c2(float(r["leakage_gain_med"]), int(r["n_valid_gain"]), rule) for r in (r1_d, r1_i))
        c3_ok = all(
            float(r["dle_excess_mm_med"]) <= float(rule["c3_dle_mm_med"]) + THRESHOLD_ATOL
            and int(r["peak_in_target_n"]) >= int(rule["c3_min_peak_in_target_n"])
            and float(r["peak_in_target_frac"]) >= float(rule["c3_min_peak_in_target_frac"]) - THRESHOLD_ATOL
            for r in (r2_d, r2_i)
        )
        c4_ok = all(float(r["max_incoming_fpr"]) <= float(rule["c4_max_incoming_fpr"]) + THRESHOLD_ATOL for r in (r2_d, r2_i))
        failing = [code for code, passed in (("C1", c1_ok), ("C2", c2_ok), ("C3", c3_ok), ("C4", c4_ok)) if not passed]
        verdicts.append({
            "structure": structure, "method": method, "band": band,
            "n_subjects": min(int(r["n_subjects"]) for r in (r1_d, r1_i, r2_d, r2_i)),
            **{
                f"{col}_{st}": cast((r1_d if is_t1 else r2_d)[src] if st == "dss" else (r1_i if is_t1 else r2_i)[src])
                for col, src, cast, is_t1 in metric_cols for st in STREAMS
            },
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


def _auc_ylim(values: Sequence[float]) -> tuple[float, float]:
    finite = [float(v) for v in values if np.isfinite(v)]
    if not finite:
        return (0.0, 1.02)
    low = max(0.0, min(0.45, float(np.floor((min(finite) - 0.02) / 0.05) * 0.05)))
    return (low, 1.02)


def _plot_fig3_metric_panel(
    ax: Any, t2_20: Mapping[tuple[str, str, str, str], Mapping[str, Any]], band: str, key: str, *,
    frozen_val: float, frozen_label: str, expl_val: float, expl_label: str,
    xlabel: str, title: str, xlim: tuple[float, float] | None = None,
) -> None:
    y_pos = np.arange(len(TIERED_STRUCTURES))
    ax.axvline(frozen_val, color="crimson", linestyle="--", label=frozen_label)
    ax.axvline(expl_val, color="darkorange", linestyle=":", label=expl_label)
    for offset, method, color in ((-0.18, "sloreta", "#1f77b4"), (0.18, "lcmv", "#2ca02c")):
        dss_vals = [float(t2_20[(s, method, "dss", band)][key]) for s in TIERED_STRUCTURES]
        ica_vals = [float(t2_20[(s, method, "ica", band)][key]) for s in TIERED_STRUCTURES]
        ax.barh(y_pos + offset, dss_vals, height=0.34, color=color, alpha=0.78, label=f"{method.upper()} DSS")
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

    n_bands = len(BANDS)
    fig1, axes1 = plt.subplots(n_bands, 2, figsize=(16.5, max(11, 4.8 * n_bands)), sharey=True, squeeze=False)
    t1_map = {(r["structure"], r["method"], r["stream"], r["band"]): r for r in table1_rows}
    for r_idx, band in enumerate(BANDS):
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
                    n_valid = int(t1_map[(struct_name, method, stream, band)]["n_valid_gain"])
                    if gains:
                        ax.scatter(gains, np.full(len(gains), y_idx + s_offset), s=14, alpha=0.55, color=color, label=stream.upper() if stream not in stream_labeled else None)
                        stream_labeled.add(stream)
                    if n_valid >= min_valid and gains:
                        ax.plot([float(np.median(gains))], [y_idx + s_offset], marker="D", markersize=4.5, color="black", linestyle="None")
                    else:
                        panel_has_not_evaluable = True
                        if gains:
                            ax.plot([float(np.median(gains))], [y_idx + s_offset], marker="o", markersize=5.5, markerfacecolor="none", markeredgecolor=color, markeredgewidth=1.3, linestyle="None")
            _style_structure_barh_ax(ax, xlabel="Leakage gain $g_S$", title=f"{band.capitalize()} — {method.upper()}")
            for y_idx, struct_name in enumerate(TIERED_STRUCTURES):
                row_dss, row_ica = t1_map[(struct_name, method, "dss", band)], t1_map[(struct_name, method, "ica", band)]
                n_dss, n_ica = int(row_dss["n_valid_gain"]), int(row_ica["n_valid_gain"])
                if n_dss < min_valid or n_ica < min_valid:
                    ann, ann_color = f"not evaluable (n < {min_valid}: dss={n_dss}, ica={n_ica})", "#555555"
                else:
                    ann, ann_color = f"DSS {row_dss['null_db_med']:+.2f} dB (fb={row_dss['n_fallback_abs_denom']})", "#333333"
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
    fig1.suptitle(
        "Cortex-Only Null Leakage Gain (DSS & ICA; right margin shows DSS median null shift and abs-denom fallbacks)",
        fontsize=12.5,
    )
    fig1.subplots_adjust(left=0.16, right=0.79, top=0.92, bottom=0.05, wspace=0.56, hspace=0.26)
    figs["fig1_cortex_only_null"] = fig1

    tiers = list(STRUCTURE_TIERS.items())
    moments = list(DEEP_VAL_MOMENTS_NAM)
    fig2, axes2 = plt.subplots(len(tiers), n_bands, figsize=(max(13, 4.2 * n_bands), 11), sharex=True, sharey=True, squeeze=False)
    centroid_rows = [r for r in table2_rows if r["locus"] == "centroid"]
    fig2_series = (
        ("cohort_auc_db", "-o", None, "cohort AUC"),
        ("single_win_auc_db_med", "--s", 0.75, "SW dB med"),
        ("single_win_auc_db_q25", ":^", 0.6, "SW dB Q25"),
    )
    fig2_vals: list[float] = []
    for t_idx, (tier_title, tier_structs) in enumerate(tiers):
        for b_idx, band in enumerate(BANDS):
            ax = axes2[t_idx, b_idx]
            ax.axvline(BENCHMARK_MOMENT_NAM, color="gray", linestyle=":", linewidth=1.2)
            ax.axhline(float(FROZEN_RULE["c1_cohort_auc"]), color="crimson", linestyle="--", linewidth=1.0)
            ax.axhline(float(FROZEN_RULE["c1_sw_auc_med"]), color="darkorange", linestyle="--", linewidth=0.9)
            ax.axhline(float(FROZEN_RULE["c1_sw_auc_q25"]), color="goldenrod", linestyle=":", linewidth=0.9)
            for method, color in (("sloreta", "#1f77b4"), ("lcmv", "#2ca02c")):
                for key, fmt, alpha_v, lbl in fig2_series:
                    vals = [_median_where(centroid_rows, key, predicate=lambda r, m=mom, mt=method: r["structure"] in tier_structs and r["method"] == mt and r["band"] == band and abs(float(r["moment_nam"]) - m) < 1e-6) for mom in moments]
                    fig2_vals.extend(vals)
                    kw = {"alpha": alpha_v} if alpha_v is not None else {}
                    ax.plot(moments, vals, fmt, color=color, label=f"{method.upper()} {lbl}", **kw)
            if t_idx == 0:
                ratio_labels = [
                    f"{_median_where(centroid_rows, 'inj_sensor_power_ratio_med', predicate=lambda r, m=mom: r['structure'] in tier_structs and r['band'] == band and abs(float(r['moment_nam']) - m) < 1e-6):.2g}"
                    for mom in moments
                ]
                ax_top = ax.twiny()
                ax_top.set_xlim(ax.get_xlim())
                ax_top.set_xticks(moments)
                ax_top.set_xticklabels(ratio_labels, fontsize=7.5)
                ax_top.set_xlabel("Median sensor power ratio $\\rho_{\\mathrm{sensor}}$", fontsize=8)
            ax.set_xticks(moments)
            ax.set_title(f"{tier_title} — {band.capitalize()}", fontsize=9.5)
            ax.grid(alpha=0.3)
            if b_idx == 0:
                ax.set_ylabel("ROC-AUC")
            if t_idx == len(tiers) - 1:
                ax.set_xlabel("Injected dipole moment (nAm)")
            if t_idx == 0 and b_idx == n_bands - 1:
                ax.legend(loc="lower right", fontsize=6.8, title="Tier med (DSS & ICA)", title_fontsize=7.0)
    axes2[0, 0].set_ylim(*_auc_ylim(fig2_vals))
    fig2.suptitle(
        f"Detection Sensitivity Across {int(moments[0])}–{int(moments[-1])} nAm\n"
        "Curves show tier medians pooled over DSS & ICA; reference lines show per-structure, per-stream frozen C1 thresholds "
        f"({FROZEN_RULE['c1_cohort_auc']:.2f}, {FROZEN_RULE['c1_sw_auc_med']:.2f}, {FROZEN_RULE['c1_sw_auc_q25']:.2f})",
        fontsize=12,
    )
    fig2.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    figs["fig2_detection_curves"] = fig2

    t2_20 = {(r["structure"], r["method"], r["stream"], r["band"]): r for r in centroid_rows if abs(float(r["moment_nam"]) - BENCHMARK_MOMENT_NAM) < 1e-6}
    order_idx = [_VOLUME_INDEX[s] for s in TIERED_STRUCTURES]
    c4_thresh = float(FROZEN_RULE["c4_max_incoming_fpr"]) + THRESHOLD_ATOL
    n_all = len(ALL_SUBJECTS)
    for band in BANDS:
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
                mat_ord = spillover_med[(method, stream, band, BENCHMARK_MOMENT_NAM)][np.ix_(order_idx, order_idx)]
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
                    f"{BENCHMARK_MOMENT_NAM:g} nAm {band_title} {stream.upper()} Spillover FPR — "
                    f"{method.upper()} (x > {FROZEN_RULE['c4_max_incoming_fpr']:.2f})",
                    fontsize=9.5,
                )
                fig3.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
        fig3.suptitle(f"Localisation Error & Deep-to-Deep Spillover at {BENCHMARK_MOMENT_NAM:g} nAm — {band_title} (DSS & ICA)", fontsize=13)
        fig3.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), h_pad=2.0)
        figs[f"fig3_{band}_localisation_and_spillover"] = fig3

    fig4, axes4 = plt.subplots(1, 3, figsize=(16, 6))
    rows_20_p5 = {
        r["structure"]: r for r in table4_rows
        if r["hand"] == "right" and r["stream"] == "dss" and abs(float(r["alpha"]) - 0.5) < 1e-6 and abs(float(r["moment_nam"]) - BENCHMARK_MOMENT_NAM) < 1e-6
    }
    ax4a = axes4[0]
    ax4a.barh(y_pos - 0.18, [rows_20_p5[s]["null_active_frac"] for s in TIERED_STRUCTURES], height=0.34, color="#d62728", alpha=0.8, label="Null active frac")
    ax4a.barh(y_pos + 0.18, [rows_20_p5[s]["converged_frac"] for s in TIERED_STRUCTURES], height=0.34, color="#1f77b4", alpha=0.8, label=f"Converged frac ({BENCHMARK_MOMENT_NAM:g} nAm)")
    _style_structure_barh_ax(ax4a, xlabel="Fraction of participants", title="(A) Null Active & Convergence (DSS, alpha=0.5)", y_fontsize=7.5, title_fontsize=10.0, title_pad=24)
    ax4a.set_xlim(0.0, 1.05)
    _top_legend(ax4a, ncol=2, fontsize=7.0)

    ax4b = axes4[1]
    tier_styles = (("#1f77b4", "-o", 1.8, 5.5, 3), ("#ff7f0e", "-o", 2.4, 7.0, 3), ("#2ca02c", ":^", 1.8, 5.5, 4))
    fig4b_vals: list[float] = []
    for (tier_name, tier_structs), (color, ls_p5, lw_p5, ms_p5, z_p5) in zip(STRUCTURE_TIERS.items(), tier_styles):
        for alpha_val, ls, lw, ms, zord in ((0.5, ls_p5, lw_p5, ms_p5, z_p5), (1.0, "--s", 1.6, 5.0, 3)):
            aucs = [
                _median_where(table4_rows, "cohort_auc_energy", predicate=lambda r, m=mom, a=alpha_val, ts=tier_structs: r["hand"] == "right" and r["structure"] in ts and abs(float(r["alpha"]) - a) < 1e-6 and abs(float(r["moment_nam"]) - m) < 1e-6)
                for mom in moments
            ]
            if any(np.isfinite(aucs)):
                fig4b_vals.extend(aucs)
                ax4b.plot(moments, aucs, ls, color=color, linewidth=lw, markersize=ms, zorder=zord, label=f"{tier_name.split(':')[0]} a={alpha_val:g}")
    ax4b.set_xticks(moments)
    ax4b.set_ylim(*_auc_ylim(fig4b_vals))
    ax4b.set_xlabel("Injected moment (nAm)")
    ax4b.set_ylabel("Cohort ROC-AUC (energy)")
    ax4b.set_title("(B) Evoked Detection (DSS & ICA tier med)", fontsize=10.0, pad=12)
    ax4b.legend(loc="upper left", fontsize=7.5)
    ax4b.grid(alpha=0.3)

    ax4c = axes4[2]
    ax4c.barh(y_pos, [rows_20_p5[s]["dle_all_mm_med"] for s in TIERED_STRUCTURES], height=0.6, color="#9467bd", alpha=0.75)
    _style_structure_barh_ax(ax4c, xlabel="Median DLE overall (mm)", title=f"(C) {BENCHMARK_MOMENT_NAM:g} nAm DLE & Active-in-Target\n(DSS, alpha=0.5)", y_fontsize=7.5, title_fontsize=10.0, title_pad=10)
    for y_idx, s in enumerate(TIERED_STRUCTURES):
        ax4c.text(1.02, y_idx, f"act={rows_20_p5[s]['active_in_target_frac']:.2f}", transform=ax4c.get_yaxis_transform(), va="center", fontsize=6.5)
    fig4.suptitle("Gamma-MAP Averaged Button-Press Evoked Summary (Right Hand, Descriptive Only)", fontsize=12.5)
    fig4.subplots_adjust(left=0.14, right=0.92, top=0.84, bottom=0.12, wspace=0.45)
    figs["fig4_gamma_map_evoked"] = fig4

    series_colors = (("#1f77b4", "#6baed6"), ("#ff7f0e", "#fdae6b"))
    series_a = [
        (-0.30 + 0.20 * (2 * i + j), locus, st, series_colors[i][j], "///" if j else None, f"{locus.replace('Cerebellum-White-Matter', 'Cb-WM')} ({st.upper()})")
        for i, locus in enumerate(OMITTED_CONTROL_STRUCTURES) for j, st in enumerate(STREAMS)
    ]
    groups_5b = [(t_name, st) for t_name in NEAREST_CORTEX_TARGETS for st in STREAMS]
    x_pos_5b = np.arange(len(groups_5b))
    for band in BANDS:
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


def _build_table1(osc_by_sb: dict[tuple[str, str], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (stream, band), recs in sorted(osc_by_sb.items(), key=lambda kv: (STREAMS.index(kv[0][0]), tuple(BANDS).index(kv[0][1]))):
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
                gain_iqr = float(stats.iqr(valid_gains)) if valid_gains else float("nan")
                rows.append({
                    "structure": struct_name, "method": method, "stream": stream, "band": band,
                    "n_subjects": len(recs), "n_null_blocks": n_blocks_med, "n_null_trials_per_sub": n_trials_sub,
                    "snr_rec_med": snr_med, "null_db_med": float(np.median(null_dbs)), "null_db_iqr": float(stats.iqr(null_dbs)),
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
            rec_mats: dict[tuple[str, float], np.ndarray] = {}
            for inj in r["injections"]:
                struct, locus, method, mom = inj["structure"], inj["locus"], inj["method"], float(inj["moment_nam"])
                if locus == "centroid":
                    mat = rec_mats.setdefault((method, mom), np.zeros((n_deep, n_deep), dtype=np.float64))
                    mat[_VOLUME_INDEX[struct], :] = np.asarray(inj["deep_fpr"], dtype=np.float64)
                inj_index.setdefault((stream, band, method, struct, locus, mom), []).append((r, inj))
            for mm_key, mat in rec_mats.items():
                mats_by_mm.setdefault(mm_key, []).append(mat)
        for (method, mom), mats in mats_by_mm.items():
            stacked = np.stack(mats, axis=0)
            spillover_med[(method, stream, band, mom)] = np.median(stacked, axis=0)
            spillover_q75[(method, stream, band, mom)] = np.percentile(stacked, 75.0, axis=0)

    table2_rows: list[dict[str, Any]] = []
    loci_plan = [(s, "centroid") for s in TIERED_STRUCTURES] + [(s, "lateral") for s in CEREBELLAR_LATERAL_STRUCTURES]
    loci_order = {pair: i for i, pair in enumerate(loci_plan)}
    band_order = {b: i for i, b in enumerate(BANDS)}
    ordered_keys = sorted(
        inj_index,
        key=lambda k: (STREAMS.index(k[0]), band_order[k[1]], OSC_METHODS.index(k[2]), loci_order[(k[3], k[4])], k[5]),
    )
    for stream, band, method, struct_name, locus, mom in ordered_keys:
        matched = inj_index[(stream, band, method, struct_name, locus, mom)]
        s_idx = _VOLUME_INDEX[struct_name]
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

        sp_mat = spillover_med[(method, stream, band, mom)]
        in_col = sp_mat[:, s_idx].copy()
        in_col[s_idx] = -1.0
        in_best = int(np.argmax(in_col))
        out_vec = (
            sp_mat[s_idx, :].copy()
            if locus == "centroid"
            else np.median(np.stack([np.asarray(inj["deep_fpr"], dtype=np.float64) for _, inj in matched], axis=0), axis=0)
        )
        out_vec[s_idx] = -1.0
        out_best = int(np.argmax(out_vec))
        table2_rows.append({
            "structure": struct_name, "locus": locus, "method": method, "stream": stream,
            "band": band, "moment_nam": float(mom), "n_subjects": len(matched),
            "inj_sensor_power_ratio_med": float(np.median(ratios)), "inj_sensor_power_ratio_iqr": float(stats.iqr(ratios)),
            "inj_sensor_snr_db_med": float(np.median(snrs)), "cohort_auc_db": _roc_auc(pos_db, neg_db),
            "single_win_auc_pow_med": float(np.median(sw_pow)), "single_win_auc_pow_q25": float(np.percentile(sw_pow, 25.0)),
            "single_win_auc_db_med": float(np.median(sw_db)), "single_win_auc_db_q25": float(np.percentile(sw_db, 25.0)),
            "dle_excess_mm_med": float(np.median(dle_ex)), "dle_raw_mm_med": float(np.median(dle_raw)),
            "peak_in_target_frac": float(np.mean(pk_targ)), "peak_in_target_n": int(sum(pk_targ)),
            "peak_in_cortex_frac": float(np.mean(pk_ctx)),
            "max_incoming_fpr": float(max(in_col[in_best], 0.0)), "worst_incoming_source": VOLUME_LABELS[in_best],
            "max_other_deep_fpr": float(max(out_vec[out_best], 0.0)), "worst_other_deep": VOLUME_LABELS[out_best],
            "max_cortex_fpr": float(np.median([float(inj["max_cortex_fpr"]) for _, inj in matched])),
            "worst_cortex_roi": Counter(inj["worst_cortex_roi"] for _, inj in matched).most_common(1)[0][0],
        })
    return table2_rows, spillover_med, spillover_q75


def _build_table4(gmap_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by_stream: dict[str, list[dict[str, Any]]] = {}
    for rec in gmap_records:
        by_stream.setdefault(rec["stream"], []).append(rec)

    for stream in sorted(by_stream, key=STREAMS.index):
        null_calls: dict[tuple[str, float], list[dict[str, Any]]] = {}
        inj_calls: dict[tuple[str, float, str, float], list[tuple[dict[str, Any], int]]] = {}
        for rec in by_stream[stream]:
            iter_offset = 0 if rec.get("n_iterations_base") == 1 else 1
            for c in rec["calls"]:
                hand, alpha_v = c["hand"], float(c["alpha"])
                if c["kind"] == "null":
                    null_calls.setdefault((hand, alpha_v), []).append(c)
                else:
                    n_iter = GAMMA_MAP_MAXIT if not c["converged"] else int(c["n_iterations"]) + iter_offset
                    inj_calls.setdefault((hand, alpha_v, c["structure"], float(c["moment_nam"])), []).append((c, n_iter))

        for hand, alpha_v in sorted({(h, a) for (h, a, _, _) in inj_calls}):
            nlist = null_calls[(hand, alpha_v)]
            null_e_mat = np.array([c["structure_energies"] for c in nlist], dtype=np.float64)
            null_tot = np.array([max(float(c["total_energy"]), 1e-30) for c in nlist], dtype=np.float64)
            tau_vec = np.percentile(null_e_mat, 95.0, axis=0)
            for mom in sorted({m for (h, a, _, m) in inj_calls if h == hand and a == alpha_v}):
                structs = [s for s in TIERED_STRUCTURES if (hand, alpha_v, s, mom) in inj_calls]
                exceed = {
                    s_src: np.mean(
                        np.array([c["structure_energies"] for c, _ in inj_calls[(hand, alpha_v, s_src, mom)]], dtype=np.float64)
                        > tau_vec[None, :],
                        axis=0,
                    )
                    for s_src in structs
                }
                for struct_name in structs:
                    clist = inj_calls[(hand, alpha_v, struct_name, mom)]
                    s_idx = _VOLUME_INDEX[struct_name]
                    calls_only = [c for c, _ in clist]
                    inj_e = np.array([float(c["structure_energies"][s_idx]) for c in calls_only], dtype=np.float64)
                    null_e = null_e_mat[:, s_idx]
                    dle_all = [float(c["dle_all_mm"]) for c in calls_only if np.isfinite(c["dle_all_mm"])]
                    dle_vol = [float(c["dle_vol_mm"]) for c in calls_only if np.isfinite(c["dle_vol_mm"])]
                    incoming = [(float(ex_vec[s_idx]), s_src) for s_src, ex_vec in exceed.items() if s_src != struct_name]
                    best_in_val, best_in_src = max(incoming, key=lambda x: x[0]) if incoming else (float("nan"), float("nan"))
                    out_vec = exceed[struct_name].copy()
                    out_vec[s_idx] = -1.0
                    out_best = int(np.argmax(out_vec))
                    rows.append({
                        "structure": struct_name, "hand": hand, "stream": stream, "alpha": float(alpha_v),
                        "moment_nam": float(mom), "converged_frac": float(np.mean([bool(c["converged"]) for c in calls_only])),
                        "n_iter_med": float(np.median([n_iter for _, n_iter in clist])),
                        "null_active_frac": float(np.mean(null_e > 0.0)), "null_energy_share_med": float(np.median(null_e / null_tot)),
                        "cohort_auc_energy": _roc_auc(inj_e, null_e),
                        "dle_all_mm_med": float(np.median(dle_all)) if dle_all else float("nan"),
                        "dle_vol_mm_med": float(np.median(dle_vol)) if dle_vol else float("nan"),
                        "active_in_target_frac": float(np.mean([bool(c["active_in_target"]) for c in calls_only])),
                        "max_incoming_active_frac": best_in_val, "worst_incoming_source": best_in_src,
                        "max_other_deep_active_frac": float(max(out_vec[out_best], 0.0)), "worst_other_deep": VOLUME_LABELS[out_best],
                    })
    return rows


def _build_table5(ctrl_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    omit_buckets: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    near_buckets: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = {}
    for rec in ctrl_records:
        for item in rec["omitted_controls"]:
            omit_buckets.setdefault((item["injected_locus"], item["method"], rec["stream"], rec["band"]), []).append(item)
        for item in rec["nearest_cortex_controls"]:
            near_buckets.setdefault((
                item["control_type"], item["injected_locus"], item["target_structure"],
                item["method"], rec["stream"], rec["band"],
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


def aggregate_and_decide(in_dir: str | Path, out_dir: str | Path) -> WorkflowResult:
    """Pool subject outputs, write TSV tables 1-6b & 8 + Table 3 HDF5 + figures 1-5, and evaluate Criteria 1-4."""
    in_root, report_dir = Path(in_dir), Path(out_dir) / "report"

    osc_paths = sorted((in_root / "osc").glob("sub-*_proc-*_band-*_osc.json"))
    gmap_paths = sorted((in_root / "gmap").glob("sub-*_proc-*_gmap.json"))
    ctrl_paths = sorted((in_root / "ctrl").glob("sub-*_proc-*_band-*_ctrl.json"))
    osc_records = [json.loads(p.read_text(encoding="utf-8")) for p in osc_paths]
    gmap_records = [json.loads(p.read_text(encoding="utf-8")) for p in gmap_paths]
    ctrl_records = [json.loads(p.read_text(encoding="utf-8")) for p in ctrl_paths]

    missing_entries: list[str] = []
    for stage, recs, expected_subs, bands in (
        ("osc", osc_records, ALL_SUBJECTS, tuple(BANDS)),
        ("gmap", gmap_records, ALL_SUBJECTS, (None,)),
        ("ctrl", ctrl_records, CTRL_SUBJECTS, tuple(BANDS)),
    ):
        seen = {(r["stream"], r.get("band"), r["subject"]) for r in recs}
        for stream in STREAMS:
            for band in bands:
                if missing := [s for s in expected_subs if (stream, band, s) not in seen]:
                    label = f"{stage}({stream})" if band is None else f"{stage}({stream}, {band})"
                    missing_entries.append(f"{label}: missing {len(missing)}/{len(expected_subs)} [{', '.join(missing)}]")
    if missing_entries:
        raise ValueError("Incomplete deep-validation cohort: " + "; ".join(missing_entries))

    subject_centroids: dict[str, np.ndarray] = {}
    osc_by_sb: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in osc_records:
        subject_centroids.setdefault(rec["subject"], np.asarray(rec["centroids_head_m"], dtype=np.float64))
        osc_by_sb.setdefault((rec["stream"], rec["band"]), []).append(rec)

    table1_rows = _build_table1(osc_by_sb)
    table2_rows, spillover_med, spillover_q75 = _build_spillover_and_table2(osc_by_sb)
    table4_rows, table5_rows = _build_table4(gmap_records), _build_table5(ctrl_records)
    table6_rows = evaluate_decision_rule(table1_rows, table2_rows, rule=FROZEN_RULE)
    table6b_rows = evaluate_decision_rule(
        table1_rows, table2_rows, rule=EXPLORATORY_RULE,
        pass_label="EXPLORATORY_PASS", fail_label="EXPLORATORY_FAIL",
    )
    table8_rows = compute_centroid_distances(subject_centroids)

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
