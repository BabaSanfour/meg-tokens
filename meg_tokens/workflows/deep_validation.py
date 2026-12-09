"""Deep-source validation workflow (sLORETA, band LCMV, Gamma-MAP).

Implements cortex-only null calibration, deep dipole injection across four
moments, Gamma-MAP on averaged button-press evokeds, omitted and nearest-cortex
controls, cohort aggregation, decision-rule evaluation, and publication figures.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import h5py
import mne
import numpy as np
import pandas as pd
from coco_pipe.utils import resolve_n_jobs, run_task_batch
from scipy import signal, stats
from scipy.spatial import KDTree
from scipy.spatial.distance import pdist
from sklearn.metrics import roc_auc_score

from meg_tokens.core import STREAMS, ProjectConfig, RunSpec, WorkflowResult
from meg_tokens.io import DerivativeLayout, require_file
from meg_tokens.io.atomic import (
    atomic_save_figure,
    atomic_write_json,
    atomic_write_tsv,
    write_hdf5_tree,
)
from meg_tokens.meg.band_power import (
    BANDS,
    TRANSITIONS,
    averaging_matrix,
    band_passed,
    half_length,
    hcp_labels,
    matrix_power,
)
from meg_tokens.meg.meg_bids import nearest_emptyroom
from meg_tokens.meg.preprocessing import magnetometer_names
from meg_tokens.meg.sources import (
    DEPTH,
    LOOSE,
    MINDIST_MM,
    VOLUME_LABELS,
    VOLUME_SPACING_MM,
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
    volume_structure_map,
)
from meg_tokens.workflows.deep_constants import (
    ASEG_FILE,
    BENCHMARK_MOMENT_NAM,
    BURST_TUKEY_RAMP_SEC,
    CEREBELLUM_STRUCTURES,
    CTRL_SUBJECTS,
    CTX_BASE_LOCK,
    CTX_BASE_WINDOW,
    CTX_TARG_LOCK,
    CTX_TARG_WINDOW,
    CTX_TUKEY_RAMP_SEC,
    DEFAULT_N_NULL_BLOCKS,
    DEFAULT_N_TRIALS_PER_BLOCK,
    DEFAULT_OSC_SEED,
    EVOKED_FWHM_SEC,
    EVOKED_HANDS,
    EVOKED_MAX_SEGMENTS,
    EVOKED_TMAX,
    EVOKED_TMIN,
    EVOKED_VAR_FLOOR_FRAC,
    FIG_DPI,
    GAMMA_MAP_ALPHAS,
    GAMMA_MAP_MAXIT,
    GAMMA_MAP_TOL,
    GMAP_TOTAL_ENERGY_FLOOR,
    LATERAL_X_QUANTILE,
    LEAKAGE_GAIN_FLOOR_DB,
    LENIENT_RULE,
    M_TO_MM,
    MOMENT_MATCH_ATOL,
    N_HCP_PARCELS,
    NAM_TO_AM,
    NEAREST_CORTEX_TARGETS,
    NULL_POWER_QUANTILE,
    OMITTED_CONTROL_STRUCTURES,
    OSC_METHODS,
    OSC_MOMENTS_NAM,
    REF_CONDITION,
    REF_RUN,
    SIM_BLOCK_SEC,
    SNR_FLOOR,
    STRICT_RULE,
    STRUCTURE_GROUPS,
    SW_AUC_Q25,
    TARGET_STRUCTURES,
    THRESHOLD_ATOL,
    TIME_MATCH_ATOL,
    TRIAL_HALF_SEC,
    TRIAL_MARGIN_EXTRA_SEC,
    cohort_subjects,
    passes_criterion2,
    power_to_db,
    require_complete_cohort,
)
from meg_tokens.workflows.sources import load_cleaning_map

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
                f"Empty-room recording ({self.er_clean.shape[1]} samples) shorter than "
                f"{SIM_BLOCK_SEC:g} s block ({n_sim})."
            )


def child_rng(base_seed: int, *tags: Any) -> np.random.Generator:
    """Derive an independent deterministic Generator from ``base_seed`` and string tags."""
    payload = "|".join([str(int(base_seed)), *(str(t) for t in tags)]).encode("utf-8")
    seed_int = int.from_bytes(hashlib.sha256(payload).digest()[:16], "little")
    return np.random.default_rng(seed_int)


def nearest_centroid_vertex(
    all_rr: np.ndarray,
    indices: Sequence[int] | np.ndarray | None = None,
) -> tuple[int, np.ndarray]:
    """Return ``(vertex_index, coords)`` for the vertex closest to the Euclidean centroid."""
    idx = (
        np.arange(len(all_rr), dtype=int)
        if indices is None
        else np.asarray(indices, dtype=int)
    )
    rr = np.asarray(all_rr[idx], dtype=np.float64)
    _, best = KDTree(rr).query(rr.mean(axis=0))
    best_i = int(best)
    return int(idx[best_i]), rr[best_i].copy()


def full_brain_target_power(
    weights: np.ndarray,
    sig_targ: np.ndarray,
    *,
    n_vol: int = 0,
) -> np.ndarray:
    """Mean target-window power per source via the sensor covariance quadratic form."""
    w = np.ascontiguousarray(weights, dtype=np.float64)
    zr = np.ascontiguousarray(sig_targ.real, dtype=np.float64)
    zi = np.ascontiguousarray(sig_targ.imag, dtype=np.float64)
    cov = (zr @ zr.T + zi @ zi.T) / float(sig_targ.shape[1])
    row_power = np.sum((w @ cov) * w, axis=1)
    if n_vol > 0:
        n_cortex = w.shape[0] - 3 * n_vol
        vol_power = row_power[n_cortex:].reshape(n_vol, 3).sum(axis=1)
        return np.concatenate([row_power[:n_cortex], vol_power])
    return row_power


def slice_cortical_forward(fwd_clean: mne.Forward, ch_names: Sequence[str]) -> mne.Forward:
    """Extract the 2-space cortical forward carrying ``M G_ctx`` in both gain arrays."""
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


def cortical_task_weights(
    layout: DerivativeLayout,
    subject: str,
    stream: str,
    band: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Trial-weighted cortical amplitude weights from baseline and target windows."""
    def _load_window_amp(lock: str, tmin: float, tmax: float) -> np.ndarray:
        path = require_file(
            layout.band_power_means(subject=subject, stream=stream, lock=lock),
            purpose=f"{subject} {stream} {lock} regional power means",
        )
        with h5py.File(path, "r") as handle:
            band_idx = list(handle["bands"].asstr()[:]).index(band)
            times = handle["times"][:]
            span = (times >= tmin - THRESHOLD_ATOL) & (times <= tmax + THRESHOLD_ATOL)
            cond_n = np.asarray(handle["condition_n"][:], dtype=np.float64)
            cond_pow = np.asarray(
                handle["condition_power"][:, band_idx, :N_HCP_PARCELS, :][:, :, span],
                dtype=np.float64,
            )
        keep = cond_n > 0.0
        if not np.any(keep):
            raise ValueError(f"No conditions with positive trial count in {path}")
        vals = cond_pow.mean(axis=-1)[keep]
        if not np.all(np.isfinite(vals)):
            raise ValueError(
                f"Non-finite cortical values in positive-weight conditions in {path}"
            )
        return np.sqrt(np.maximum(np.average(vals, axis=0, weights=cond_n[keep]), 0.0))

    base_amp = _load_window_amp(CTX_BASE_LOCK, *CTX_BASE_WINDOW)
    targ_amp = _load_window_amp(CTX_TARG_LOCK, *CTX_TARG_WINDOW)
    return base_amp, targ_amp


def cleaned_emptyroom_data(
    project: ProjectConfig,
    subject: str,
    sim_info: mne.Info,
    operator: np.ndarray,
) -> np.ndarray:
    """Load the nearest empty-room recording, preprocess it, and project through ``M``."""
    er_path, _ = nearest_emptyroom(project.bids_root, subject)
    er_raw, _ = preprocess_emptyroom(er_path)
    er_mag = er_raw.get_data(picks=magnetometer_names(sim_info)).astype(np.float64, copy=False)
    return np.ascontiguousarray(operator @ er_mag, dtype=np.float64)


def recorded_band_snr(
    raw_real: mne.io.BaseRaw,
    er_clean_raw: mne.io.BaseRaw,
    band: str,
) -> tuple[float, float]:
    """Return ``(snr_floored, snr_raw)`` on shared good magnetometers."""
    er_good = set(magnetometer_names(er_clean_raw.info))
    good_mags = [ch for ch in magnetometer_names(raw_real.info) if ch in er_good]
    if not good_mags:
        raise ValueError(f"No shared good magnetometers for {band} SNR")
    raw_r = raw_real if raw_real.ch_names == good_mags else raw_real.copy().pick(good_mags)
    raw_e = (
        er_clean_raw
        if er_clean_raw.ch_names == good_mags
        else er_clean_raw.copy().pick(good_mags)
    )
    cov_real, _ = empirical_band_covariance(raw_r, band, n_jobs=1)
    cov_er, _ = empirical_band_covariance(raw_e, band, n_jobs=1)
    p_real = float(np.trace(cov_real.data))
    p_er = float(np.trace(cov_er.data))
    if not np.isfinite(p_er) or p_er <= 0.0:
        raise ValueError(f"Empty-room {band} covariance trace must be positive (got {p_er})")
    if not np.isfinite(p_real):
        raise ValueError(f"Recording {band} covariance trace must be finite (got {p_real})")
    snr_raw = float((p_real - p_er) / p_er)
    return float(max(snr_raw, SNR_FLOOR)), snr_raw


def make_trial_grid(
    sfreq: float,
    n_valid_total: int,
    half_len: int,
) -> tuple[np.ndarray, int, int]:
    """Place non-overlapping 1.0 s trials inside FIR margins of a ``SIM_BLOCK_SEC`` block."""
    expected_n = int(round(SIM_BLOCK_SEC * float(sfreq)))
    if int(n_valid_total) != expected_n:
        raise ValueError(
            f"Simulation block must be {SIM_BLOCK_SEC:g} s ({expected_n} samples at "
            f"{sfreq:g} Hz); got {n_valid_total} samples."
        )
    base_len = int(round(TRIAL_HALF_SEC * sfreq))
    targ_len = base_len
    margin = int(half_len) + int(round(TRIAL_MARGIN_EXTRA_SEC * sfreq))
    step = (int(n_valid_total) - 2 * margin) // DEFAULT_N_TRIALS_PER_BLOCK
    if step < base_len + targ_len:
        raise ValueError(
            f"Block length {n_valid_total} samples with margin {margin} cannot fit "
            f"{DEFAULT_N_TRIALS_PER_BLOCK} non-overlapping {base_len + targ_len}-sample trials."
        )
    onsets = margin + np.arange(DEFAULT_N_TRIALS_PER_BLOCK, dtype=int) * step
    return onsets, base_len, targ_len


def emptyroom_segment(
    er_clean: np.ndarray,
    n_sim: int,
    block_idx: int,
    n_blocks: int = DEFAULT_N_NULL_BLOCKS,
) -> tuple[np.ndarray, bool]:
    """Extract an ``(n_ch, n_sim)`` empty-room block and report whether cyclic rolling occurred."""
    if (block_idx + 1) * n_sim <= er_clean.shape[1]:
        return er_clean[:, block_idx * n_sim : (block_idx + 1) * n_sim], False
    shift = int((block_idx * n_sim) // n_blocks)
    return np.roll(er_clean[:, :n_sim], shift, axis=1), True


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
    """Generate one SNR-matched cortex-only null block via MNE forward simulation."""
    sfreq = float(info["sfreq"])
    n_sim = int(er_seg.shape[1])

    env = np.zeros(n_sim, dtype=np.float64)
    tukey_alpha = 2.0 * int(round(CTX_TUKEY_RAMP_SEC * sfreq)) / targ_len
    win_ctx = signal.windows.tukey(targ_len, alpha=tukey_alpha).astype(np.float64)
    for onset in onsets:
        t0 = int(onset) + base_len
        env[t0 : t0 + targ_len] = win_ctx

    l_freq, h_freq = BANDS[band]
    l_trans, h_trans = TRANSITIONS[band]
    filtered = mne.filter.filter_data(
        rng.standard_normal((len(labels), n_sim)),
        sfreq,
        l_freq=l_freq,
        h_freq=h_freq,
        l_trans_bandwidth=l_trans,
        h_trans_bandwidth=h_trans,
        n_jobs=1,
        verbose=False,
    )
    std = filtered.std(axis=1, keepdims=True)
    if np.any(std <= 0.0):
        raise ValueError("Filtered cortical noise contains a zero-variance parcel")
    unit_waves = filtered / std

    w_b = np.asarray(w_base, dtype=np.float64)
    w_t = np.asarray(w_targ, dtype=np.float64)
    pre = NAM_TO_AM / float(max(np.max(np.abs(w_b)), np.max(np.abs(w_t))))

    sim = mne.simulation.SourceSimulator(
        fwd_ctx_mag["src"],
        tstep=1.0 / sfreq,
        duration=n_sim / sfreq,
        first_samp=0,
    )
    events = np.array([[0, 0, 1]], dtype=int)
    for idx, label in enumerate(labels):
        src_hemi = fwd_ctx_mag["src"][0 if label.hemi == "lh" else 1]
        n_vert = int(np.isin(src_hemi["vertno"], label.vertices).sum())
        if n_vert == 0:
            raise ValueError(f"Cortical label '{label.name}' has 0 vertices in source space")
        wb = float(w_b[idx])
        wt = float(w_t[idx])
        if wb == 0.0 and wt == 0.0:
            continue
        envelope = ((1.0 - env) * (wb * pre) + env * (wt * pre)) / float(n_vert)
        sim.add_data(label, unit_waves[idx] * envelope, events)

    raw_ctx = mne.apply_forward_raw(fwd_ctx_mag, sim.get_stc(), info, verbose=False)
    y_ctx = raw_ctx.get_data()[:, :n_sim]
    er_raw = mne.io.RawArray(er_seg.astype(np.float64, copy=True), info.copy(), verbose=False)
    cov_ctx_sim, _ = empirical_band_covariance(raw_ctx, band, n_jobs=1)
    cov_er_sim, _ = empirical_band_covariance(er_raw, band, n_jobs=1)
    tr_er = float(np.trace(cov_er_sim.data))
    tr_ctx = float(np.trace(cov_ctx_sim.data))
    scale_sim = float(np.sqrt(float(snr_rec) * tr_er / tr_ctx))
    raw_null = mne.io.RawArray(scale_sim * y_ctx + er_seg, info.copy(), verbose=False)
    return raw_null, scale_sim * pre


def cortical_ctf_weights(
    resmat: np.ndarray,
    src: mne.SourceSpaces,
    labels: Sequence[mne.Label],
    targets: Sequence[Sequence[int]],
    avg_mat: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalised cortical CTF energy fractions and row energies per target via MNE."""
    n_cortex = int(src[0]["nuse"] + src[1]["nuse"])
    n_labels = len(labels)
    ctx_ind = avg_mat[:n_labels, :n_cortex].copy()
    ctx_ind.data = np.ones_like(ctx_ind.data)

    index_groups = [np.asarray(group, dtype=int).tolist() for group in targets]
    weights = np.zeros((len(index_groups), n_labels), dtype=np.float64)
    row_energy = np.zeros(len(index_groups), dtype=np.float64)
    for row_i, idx in enumerate(index_groups):
        if not idx:
            raise ValueError(f"Empty target vertex group at index {row_i}")
        ctf = mne.minimum_norm.get_cross_talk(
            resmat, src, idx, mode=None, vector=False, verbose=False,
        )
        raw = np.asarray(
            ctx_ind @ np.sum(ctf.data[:n_cortex] ** 2, axis=1),
            dtype=np.float64,
        ).ravel()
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
    """Compute cortical CTF weights and row energies per method, freeing resolution matrices."""
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    specs = (
        ("sloreta", assets.inv, assets.inv["src"]),
        ("lcmv", lcmv_filters, assets.fwd["src"]),
    )
    for method, estimator, src_ref in specs:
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

    driver_signed = w @ ctx
    driver_abs = w @ np.abs(ctx)
    d_signed = np.abs(driver_signed)
    use_signed = d_signed >= floor_db
    used_abs = (~use_signed) & (driver_abs >= floor_db)
    is_nan = ~(use_signed | used_abs)
    denom = np.where(use_signed, d_signed, driver_abs)
    gain = np.full(deep.size, np.nan, dtype=np.float64)
    np.divide(np.abs(deep), denom, out=gain, where=~is_nan)
    return {
        "leakage_gain": gain,
        "ctx_driver_db": driver_signed,
        "used_abs_fallback": used_abs,
        "is_nan_denom": is_nan,
    }


def select_deep_dipole(
    fwd: mne.Forward,
    structures: Mapping[str, np.ndarray],
    name: str,
    locus: str = "centroid",
) -> tuple[int, np.ndarray]:
    """Select the volume grid vertex closest to a structure's centroid or lateral locus."""
    where = np.asarray(structures[name], dtype=int)
    n_cortex = int(fwd["src"][0]["nuse"] + fwd["src"][1]["nuse"])
    if locus == "centroid":
        global_v, pos = nearest_centroid_vertex(fwd["source_rr"], n_cortex + where)
        return int(global_v - n_cortex), pos
    rr = np.asarray(fwd["source_rr"][n_cortex + where], dtype=np.float64)
    abs_x = np.abs(rr[:, 0])
    q75 = float(np.percentile(abs_x, LATERAL_X_QUANTILE))
    lat = rr[abs_x >= q75]
    sign_x = 1.0 if float(np.mean(lat[:, 0])) >= 0.0 else -1.0
    target = np.array([sign_x * q75, *lat[:, 1:].mean(axis=0)], dtype=np.float64)
    _, best = KDTree(rr).query(target)
    best_i = int(best)
    return int(where[best_i]), rr[best_i].copy()


def _volume_vector_stc(
    src: mne.SourceSpaces,
    vert_idx: int,
    ori_unit: np.ndarray,
    wave: np.ndarray,
    *,
    tmin: float = 0.0,
    tstep: float,
) -> mne.MixedVectorSourceEstimate | mne.VolVectorSourceEstimate:
    ori = np.asarray(ori_unit, dtype=np.float64)
    vec_data = ((ori / float(np.linalg.norm(ori)))[:, None] * wave[None, :])[None, :, :]
    vno = np.array([int(src[-1]["vertno"][int(vert_idx)])], dtype=int)
    empty = np.array([], dtype=int)
    if len(src) == 3:
        return mne.MixedVectorSourceEstimate(
            vec_data, vertices=[empty, empty, vno], tmin=tmin, tstep=tstep,
        )
    return mne.VolVectorSourceEstimate(vec_data, vertices=[vno], tmin=tmin, tstep=tstep)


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
    """Project one narrow-band sine burst through ``M G`` for volume or cortical vertices."""
    sfreq = float(sim_info["sfreq"])
    f0 = 0.5 * sum(BANDS[band])
    moment_am = float(moment_nam) * NAM_TO_AM
    tukey_alpha = min(1.0, 2.0 * int(round(BURST_TUKEY_RAMP_SEC * sfreq)) / targ_len)
    win = signal.windows.tukey(targ_len, alpha=tukey_alpha).astype(np.float64)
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
        verts[hemi] = np.array(
            [int(src[hemi]["vertno"][int(vert_idx) - hemi * n_lh])],
            dtype=int,
        )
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
    """Reconstruct sLORETA and refitted band LCMV trial powers, dB shifts, and full maps."""
    data_cov, _ = empirical_band_covariance(sim_raw, band, n_jobs=1)
    band_raw = band_passed(sim_raw, band, n_jobs=1)
    band_all = band_raw.get_data()

    analytic_raw = band_raw.apply_hilbert(n_jobs=1, verbose=False)
    sig_inv = analytic_raw.get_data(picks=assets.inv_names)
    base_idx = onsets[:, None] + np.arange(base_len, dtype=int)[None, :]
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    targ_flat = targ_idx.ravel()

    def _summarize(weights: np.ndarray, sig: np.ndarray, n_vol: int) -> dict[str, Any]:
        reg_pow = matrix_power(weights, sig, assets.avg_mat, n_vol=n_vol, dtype=np.float64)
        bp = reg_pow[:, base_idx].mean(axis=2).T
        tp = reg_pow[:, targ_idx].mean(axis=2).T
        db = power_to_db(tp, bp)
        return {
            "base_power": bp,
            "targ_power": tp,
            "db": db,
            "full_targ_power": full_brain_target_power(weights, sig[:, targ_flat], n_vol=n_vol),
        }

    sl_res = _summarize(assets.k_inv, sig_inv, assets.n_vol)
    filters = beamformer(
        sim_raw.info,
        assets.fwd,
        assets.band_noise_cov,
        data_cov,
        assets.operator,
        assets.rank,
    )
    w_lcmv, imag_ratio = beamformer_matrix(filters)
    lcmv_names = list(filters["ch_names"])
    if lcmv_names == assets.inv_names:
        sig_lcmv = sig_inv
    else:
        sig_lcmv = analytic_raw.get_data(picks=lcmv_names)
    lc_res = {**_summarize(w_lcmv, sig_lcmv, 0), "imag_ratio": float(imag_ratio)}
    return {
        "sloreta": sl_res,
        "lcmv": lc_res,
        "lcmv_filters": filters,
        "band_data": band_all,
    }


def inject_and_reconstruct(
    assets: SubjectRun1Assets,
    y_null_0: np.ndarray,
    raw_sig: mne.io.BaseRaw,
    band: str,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """Superimpose a simulated burst on ``y_null_0``, reconstruct it, and return its band field."""
    y_sig_band = band_passed(raw_sig, band, n_jobs=1).get_data(picks=assets.mag_names)
    raw_inj = mne.io.RawArray(
        y_null_0 + raw_sig.get_data(),
        assets.sim_info.copy(),
        verbose=False,
    )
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
    """Score one injected cell: sensor SNR, single-window AUC, excess DLE, and spillover FPRs."""
    targ_flat = targ_idx.ravel()
    yd = y_inj_band[:, targ_flat]
    yn = y_null_band[:, targ_flat]
    yd_c = yd - yd.mean(axis=1, keepdims=True)
    yn_c = yn - yn.mean(axis=1, keepdims=True)
    power_ratio = float(np.sum(yd_c * yd_c) / np.sum(yn_c * yn_c))
    snr_db = float(power_to_db(power_ratio, 1.0))

    null_db = null_rec["db"]
    inj_pow = inj_rec["targ_power"]
    inj_db = inj_rec["db"]
    v_peak = int(np.argmax(inj_rec["full_targ_power"] - null_rec["full_targ_power"]))
    peak_in_target = bool(v_peak in target_vertices)
    peak_in_cortex = bool(v_peak < int(n_cortex))

    fpr_all = np.mean(inj_pow > null_rec["tau_pow"][None, :], axis=0)
    ctx_fpr = fpr_all[:n_ctx_labels].astype(np.float64)
    deep_fpr = fpr_all[n_ctx_labels:].astype(np.float64)
    best_ctx = int(np.argmax(ctx_fpr))

    pos_db = inj_db[:, target_col]
    neg_db = null_db[:, target_col]
    y_auc = np.concatenate([
        np.ones(pos_db.size, dtype=int),
        np.zeros(neg_db.size, dtype=int),
    ])
    auc_db = float(roc_auc_score(y_auc, np.concatenate([pos_db, neg_db])))
    dle_mm = float(M_TO_MM * np.linalg.norm(all_rr[v_peak] - pos_head))
    return {
        "inj_sensor_power_ratio": power_ratio,
        "inj_sensor_snr_db": snr_db,
        "single_win_auc_db": auc_db,
        "inj_db_mean": float(np.mean(pos_db)),
        "dle_excess_mm": dle_mm,
        "v_peak_excess": v_peak,
        "peak_in_target": peak_in_target,
        "peak_in_cortex": peak_in_cortex,
        "ctx_fpr": ctx_fpr,
        "deep_fpr": deep_fpr,
        "max_cortex_fpr": float(ctx_fpr[best_ctx]),
        "worst_cortex_idx": best_ctx,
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
    """Load Fast run 1 forward, inverse, parcellation, empty room, and optional band assets."""
    layout = DerivativeLayout(project.bids_root, task=project.task)
    subjects_dir = Path(project.subjects_dir)
    run_spec = RunSpec(subject=subject, run=REF_RUN, condition=REF_CONDITION)
    raw_real, operator, rank, _ = load_cleaning_map(layout, run_spec, stream)

    fwd_path = require_file(
        layout.forward(subject=subject, run=REF_RUN, condition=REF_CONDITION),
        purpose=f"{subject} {REF_CONDITION} run {REF_RUN} forward",
    )
    inv_path = require_file(
        layout.inverse(subject=subject, run=REF_RUN, condition=REF_CONDITION, stream=stream),
        purpose=f"{subject} {REF_CONDITION} run {REF_RUN} {stream} inverse",
    )
    fwd = mne.read_forward_solution(fwd_path, verbose=False)
    inv = mne.minimum_norm.read_inverse_operator(inv_path, verbose=False)
    fwd_clean = cleaned_forward(raw_real.info, fwd, operator)

    inv_names, k_inv, n_cortex, n_vol = inverse_matrix(raw_real.info, inv)
    mag_names = magnetometer_names(raw_real.info)
    mag_idx = [raw_real.info["ch_names"].index(n) for n in mag_names]
    sim_info = mne.pick_info(raw_real.info, mag_idx, copy=True, verbose=False)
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
    snr_val = float(snr_rec) if snr_rec is not None else None
    snr_raw_val = float(snr_rec_raw) if snr_rec_raw is not None else None
    if band is not None:
        noise_cov_path = require_file(
            layout.band_noise_cov(subject=subject, band=band),
            purpose=f"{subject} {band} band noise covariance",
        )
        band_noise_cov = mne.read_cov(noise_cov_path, verbose=False)
        if snr_val is None:
            er_raw = mne.io.RawArray(er_clean, sim_info.copy(), verbose=False)
            snr_val, snr_raw_val = recorded_band_snr(raw_real, er_raw, band)

    return SubjectRun1Assets(
        layout=layout,
        subjects_dir=subjects_dir,
        operator=operator,
        rank=int(rank),
        fwd_path=fwd_path,
        inv_path=inv_path,
        fwd=fwd,
        inv=inv,
        fwd_clean=fwd_clean,
        fwd_mag=fwd_mag,
        fwd_ctx_mag=fwd_ctx_mag,
        inv_names=inv_names,
        mag_names=mag_names,
        k_inv=k_inv,
        n_cortex=int(n_cortex),
        n_vol=int(n_vol),
        raw_info=raw_real.info.copy(),
        sim_info=sim_info,
        anatomy=anatomy,
        labels=labels,
        structures=structures,
        avg_mat=avg_mat,
        er_clean=er_clean,
        noise_cov_path=noise_cov_path,
        band_noise_cov=band_noise_cov,
        snr_rec=snr_val,
        snr_rec_raw=snr_raw_val,
    )


def load_band_assets(
    project: ProjectConfig,
    subject: str,
    stream: str,
    band: str,
    *,
    osc_dir: str | Path | None = None,
) -> SubjectRun1Assets:
    """Load run-1 assets with optional oscillatory JSON SNR reuse and validation."""
    snr_values: dict[str, float | None] = {"snr_rec": None, "snr_rec_raw": None}
    if osc_dir is not None:
        osc_json = require_file(
            Path(osc_dir) / "osc" / f"sub-{subject}_proc-{stream}_band-{band}_osc.json",
            purpose=f"oscillatory JSON for SNR lookup ({subject} {stream} {band})",
        )
        payload = json.loads(osc_json.read_text(encoding="utf-8"))
        for key, require_positive in (("snr_rec", True), ("snr_rec_raw", False)):
            raw_val = payload.get(key)
            if raw_val is None:
                if require_positive:
                    raise ValueError(f"Invalid {key} ({raw_val!r}) in {osc_json}")
                continue
            if isinstance(raw_val, bool):
                raise ValueError(f"Invalid {key} ({raw_val!r}) in {osc_json}")
            try:
                parsed = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid {key} ({raw_val!r}) in {osc_json}") from exc
            if not np.isfinite(parsed) or (require_positive and parsed <= 0.0):
                raise ValueError(f"Invalid {key} ({raw_val!r}) in {osc_json}")
            snr_values[key] = parsed
    return load_run1_assets(
        project,
        subject,
        stream,
        band=band,
        snr_rec=snr_values["snr_rec"],
        snr_rec_raw=snr_values["snr_rec_raw"],
    )


def _null_block_task(
    task: tuple[int, np.ndarray, bool, np.random.Generator],
    *,
    assets: SubjectRun1Assets,
    w_base: np.ndarray,
    w_targ: np.ndarray,
    band: str,
    n_sim: int,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
) -> dict[str, Any]:
    block_idx, er_seg, rolled, block_rng = task
    raw_b, _ = simulate_cortical_null_raw(
        assets.sim_info,
        assets.fwd_ctx_mag,
        assets.labels,
        w_base,
        w_targ,
        er_seg,
        float(assets.snr_rec),
        band,
        onsets,
        base_len,
        targ_len,
        block_rng,
    )
    rec_b = reconstruct_oscillatory(raw_b, assets, band, onsets, base_len, targ_len)
    out: dict[str, Any] = {
        "imag_ratio": float(rec_b["lcmv"]["imag_ratio"]),
        "er_rolled": bool(rolled),
        "methods": {
            method: {
                key: rec_b[method][key]
                for key in ("base_power", "targ_power", "db")
            }
            for method in OSC_METHODS
        },
    }
    if block_idx == 0:
        out["y_null_0"] = raw_b.get_data()[:, :n_sim].copy()
        out["y_null_0_band"] = rec_b["band_data"]
        out["lcmv_filters_0"] = rec_b["lcmv_filters"]
        out["block0_full"] = {
            method: rec_b[method]["full_targ_power"]
            for method in OSC_METHODS
        }
    return out


def run_null_blocks(
    assets: SubjectRun1Assets,
    *,
    subject: str,
    stream: str,
    band: str,
    seed: int,
    er_segment_fn: Callable[[int], np.ndarray] | None = None,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Simulate cortex-only null blocks and reconstruct pooled p95 thresholds."""
    max_workers = resolve_n_jobs(n_jobs)
    w_base, w_targ = cortical_task_weights(assets.layout, subject, stream, band)
    sfreq = float(assets.sim_info["sfreq"])
    n_sim = int(round(SIM_BLOCK_SEC * sfreq))
    onsets, base_len, targ_len = make_trial_grid(sfreq, n_sim, half_length(sfreq, band))

    tasks = []
    for block_idx in range(DEFAULT_N_NULL_BLOCKS):
        if er_segment_fn is None:
            er_seg, rolled = emptyroom_segment(assets.er_clean, n_sim, block_idx)
        else:
            er_seg = er_segment_fn(block_idx)
            rolled = False
        block_rng = child_rng(seed, subject, stream, band, "null", block_idx)
        tasks.append((block_idx, er_seg, rolled, block_rng))

    worker = partial(
        _null_block_task,
        assets=assets,
        w_base=w_base,
        w_targ=w_targ,
        band=band,
        n_sim=n_sim,
        onsets=onsets,
        base_len=base_len,
        targ_len=targ_len,
    )
    block_results = run_task_batch(tasks, worker, max_workers)

    pooled: dict[str, dict[str, list[np.ndarray]]] = {
        method: {key: [] for key in ("base_power", "targ_power", "db")}
        for method in OSC_METHODS
    }
    imag_max = 0.0
    er_rolled = False
    for res in block_results:
        imag_max = max(imag_max, float(res["imag_ratio"]))
        er_rolled = er_rolled or bool(res["er_rolled"])
        for method in OSC_METHODS:
            for key in ("base_power", "targ_power", "db"):
                pooled[method][key].append(res["methods"][method][key])

    block0 = block_results[0]
    block0_full = block0["block0_full"]
    null_pooled: dict[str, dict[str, np.ndarray]] = {}
    for method in OSC_METHODS:
        bp = np.vstack(pooled[method]["base_power"])
        tp = np.vstack(pooled[method]["targ_power"])
        db = np.vstack(pooled[method]["db"])
        null_pooled[method] = {
            "base_power": bp,
            "targ_power": tp,
            "db": db,
            "full_targ_power": block0_full[method],
            "tau_pow": np.percentile(tp, NULL_POWER_QUANTILE, axis=0),
            "block0_db_mean": db[: len(onsets)].mean(axis=0),
        }
    return {
        "n_sim": n_sim,
        "onsets": onsets,
        "base_len": base_len,
        "targ_len": targ_len,
        "y_null_0": block0["y_null_0"],
        "y_null_0_band": block0["y_null_0_band"],
        "lcmv_imag_ratio_max": imag_max,
        "lcmv_filters_0": block0["lcmv_filters_0"],
        "er_rolled": er_rolled,
        "null_pooled": null_pooled,
    }


def _osc_injection_task(
    task: tuple[str, str, int, int, np.ndarray, np.ndarray, float, np.random.Generator],
    *,
    assets: SubjectRun1Assets,
    y_null_0: np.ndarray,
    y_null_0_band: np.ndarray,
    null_pooled: Mapping[str, dict[str, Any]],
    all_rr: np.ndarray,
    targ_idx: np.ndarray,
    n_ctx_labels: int,
    label_names: Sequence[str],
    band: str,
    n_sim: int,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
) -> list[dict[str, Any]]:
    name, locus, s_idx, vert_in_vol, pos_head, ori_unit, moment_nam, wave_rng = task
    target_verts = assets.n_cortex + assets.structures[name]
    raw_deep = simulate_burst_raw(
        assets.sim_info,
        assets.fwd_mag,
        vert_in_vol,
        moment_nam,
        band,
        n_sim,
        onsets,
        base_len,
        targ_len,
        wave_rng,
        ori_unit=ori_unit,
    )
    rec_inj, y_deep_band = inject_and_reconstruct(
        assets, y_null_0, raw_deep, band, onsets, base_len, targ_len,
    )
    del raw_deep
    rows: list[dict[str, Any]] = []
    for method in OSC_METHODS:
        sc = score_injection(
            null_pooled[method],
            rec_inj[method],
            y_deep_band,
            y_null_0_band,
            n_ctx_labels + s_idx,
            pos_head,
            all_rr,
            assets.n_cortex,
            target_verts,
            targ_idx,
            n_ctx_labels=n_ctx_labels,
        )
        rows.append({
            "structure": name,
            "locus": locus,
            "method": method,
            "moment_nam": float(moment_nam),
            "inj_sensor_power_ratio": sc["inj_sensor_power_ratio"],
            "inj_sensor_snr_db": sc["inj_sensor_snr_db"],
            "inj_db_mean": sc["inj_db_mean"],
            "single_win_auc_db": sc["single_win_auc_db"],
            "dle_excess_mm": sc["dle_excess_mm"],
            "peak_in_target": sc["peak_in_target"],
            "max_cortex_fpr": sc["max_cortex_fpr"],
            "deep_fpr": sc["deep_fpr"].tolist(),
            "worst_cortex_roi": label_names[sc["worst_cortex_idx"]],
        })
    return rows


def run_oscillatory_subject_band(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Run cortex-only null blocks and 76 deep-injection cells for one subject and band."""
    max_workers = resolve_n_jobs(n_jobs)
    assets = load_run1_assets(project, subject, stream, band=band)
    null_res = run_null_blocks(
        assets,
        subject=subject,
        stream=stream,
        band=band,
        seed=DEFAULT_OSC_SEED,
        n_jobs=max_workers,
    )
    onsets = null_res["onsets"]
    base_len = null_res["base_len"]
    targ_len = null_res["targ_len"]
    n_sim = int(null_res["n_sim"])
    n_trials = int(onsets.size)
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    y_null_0 = null_res["y_null_0"]
    y_null_0_band = null_res["y_null_0_band"]
    null_pooled = null_res["null_pooled"]

    all_rr = np.asarray(assets.fwd["source_rr"], dtype=np.float64)
    centroids_head_m = np.array(
        [
            all_rr[assets.n_cortex + assets.structures[name]].mean(axis=0)
            for name in VOLUME_LABELS
        ],
        dtype=np.float64,
    )
    deep_groups = [assets.n_cortex + assets.structures[name] for name in VOLUME_LABELS]
    ctf_by_method = resolution_ctf_by_method(
        assets, null_res.pop("lcmv_filters_0"), {"deep": deep_groups},
    )
    ctf_w = {method: res["deep"][0] for method, res in ctf_by_method.items()}

    n_ctx_labels = len(assets.labels)
    label_names = [label.name for label in assets.labels]
    null_summary_json: dict[str, dict[str, Any]] = {}
    for method in OSC_METHODS:
        db_mean = null_pooled[method]["db"].mean(axis=0)
        lg = compute_leakage_gain(db_mean[n_ctx_labels:], db_mean[:n_ctx_labels], ctf_w[method])
        null_summary_json[method] = {
            "null_db_mean": db_mean[n_ctx_labels:].tolist(),
            "null_b0_db_mean": null_pooled[method]["block0_db_mean"][n_ctx_labels:].tolist(),
            "ctx_driver_db": lg["ctx_driver_db"].tolist(),
            "leakage_gain": lg["leakage_gain"].tolist(),
            "used_abs_fallback": lg["used_abs_fallback"].tolist(),
            "is_nan_denom": lg["is_nan_denom"].tolist(),
        }

    cells = [(name, "centroid") for name in TARGET_STRUCTURES] + [
        (name, "lateral") for name in CEREBELLUM_STRUCTURES
    ]
    tasks = []
    for name, locus in cells:
        s_idx = _VOLUME_INDEX[name]
        vert_in_vol, pos_head = select_deep_dipole(
            assets.fwd, assets.structures, name, locus=locus,
        )
        ori_rng = child_rng(DEFAULT_OSC_SEED, subject, stream, band, name, locus, "ori")
        ori_unit = np.asarray(
            stats.uniform_direction(3).rvs(random_state=ori_rng),
            dtype=np.float64,
        )
        for moment_nam in OSC_MOMENTS_NAM:
            wave_rng = child_rng(
                DEFAULT_OSC_SEED, subject, stream, band, name, locus, float(moment_nam),
            )
            tasks.append(
                (name, locus, s_idx, vert_in_vol, pos_head, ori_unit, float(moment_nam), wave_rng)
            )

    worker = partial(
        _osc_injection_task,
        assets=assets,
        y_null_0=y_null_0,
        y_null_0_band=y_null_0_band,
        null_pooled=null_pooled,
        all_rr=all_rr,
        targ_idx=targ_idx,
        n_ctx_labels=n_ctx_labels,
        label_names=label_names,
        band=band,
        n_sim=n_sim,
        onsets=onsets,
        base_len=base_len,
        targ_len=targ_len,
    )
    nested_rows = run_task_batch(tasks, worker, max_workers)
    injection_records = [row for chunk in nested_rows for row in chunk]

    json_path = Path(out_dir) / "osc" / f"sub-{subject}_proc-{stream}_band-{band}_osc.json"
    atomic_write_json(
        json_path,
        {
            **provenance_metadata(),
            "subject": subject,
            "stream": stream,
            "band": band,
            "n_null_blocks": DEFAULT_N_NULL_BLOCKS,
            "n_null_trials": DEFAULT_N_NULL_BLOCKS * n_trials,
            "er_rolled": bool(null_res["er_rolled"]),
            "snr_rec": float(assets.snr_rec),
            "snr_rec_raw": None if assets.snr_rec_raw is None else float(assets.snr_rec_raw),
            "centroids_head_m": centroids_head_m.tolist(),
            "null": null_summary_json,
            "injections": injection_records,
        },
    )
    return WorkflowResult(
        stage="deep_validation_osc",
        inputs=(assets.fwd_path, assets.inv_path, assets.noise_cov_path),
        outputs=(json_path,),
        settings={"subject": subject, "stream": stream, "band": band},
    )


def _real_button_press_sensor_rms(
    layout: DerivativeLayout,
    subject: str,
    stream: str,
    ch_names: Sequence[str],
    hand: str,
    tmin: float,
    tmax: float,
) -> float:
    path = require_file(
        layout.evoked_sensors(
            subject=subject,
            run=REF_RUN,
            condition=REF_CONDITION,
            stream=stream,
            lock=CTX_TARG_LOCK,
        ),
        purpose=f"{subject} {stream} {REF_CONDITION} run {REF_RUN} sensor evokeds",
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
    """Simulate a trial-averaged cortical button-press evoked response plus empty-room noise."""
    erp_path = require_file(
        layout.evoked(subject=subject, stream=stream, lock=CTX_TARG_LOCK, space="HCPMMP1"),
        purpose=f"{subject} {stream} enter HCP-MMP1 ERP",
    )
    with h5py.File(erp_path, "r") as handle:
        conditions = list(handle["conditions"].asstr()[:])
        n_trials = np.asarray(handle["n_trials"][:], dtype=np.float64)
        times = np.asarray(handle["times"][:], dtype=np.float64)
        t_mask = (times >= EVOKED_TMIN - TIME_MATCH_ATOL) & (
            times <= EVOKED_TMAX + TIME_MATCH_ATOL
        )
        t_win = times[t_mask]
        cond_idx = [i for i, c in enumerate(conditions) if c.endswith(f"-{hand}")]
        erp_sub = np.asarray(
            handle["erp"][cond_idx, :N_HCP_PARCELS, :][:, :, t_mask],
            dtype=np.float64,
        )
        weights = n_trials[cond_idx]

    keep = weights > 0.0
    if not np.any(keep):
        raise ValueError(f"No conditions with positive trial count in {erp_path}")
    erp_keep = erp_sub[keep]
    if not np.all(np.isfinite(erp_keep)):
        raise ValueError(f"Non-finite cortical values in positive-weight conditions in {erp_path}")
    ctx_erp = np.average(erp_keep, axis=0, weights=weights[keep])
    ctx_erp = ctx_erp * (NAM_TO_AM / float(np.max(np.abs(ctx_erp))))
    active_labels = []
    scaled_rows = []
    for idx, label in enumerate(labels):
        src_hemi = fwd_ctx_mag["src"][0 if label.hemi == "lh" else 1]
        n_vert = int(np.isin(src_hemi["vertno"], label.vertices).sum())
        if n_vert == 0:
            raise ValueError(f"Cortical label '{label.name}' has 0 vertices in source space")
        active_labels.append(label)
        scaled_rows.append(ctx_erp[idx] / float(n_vert))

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

    n_seg = min(EVOKED_MAX_SEGMENTS, int(er_clean.shape[1]) // n_win)
    if n_seg < 1:
        raise ValueError(
            f"Empty-room recording ({er_clean.shape[1]} samples) shorter than window ({n_win})"
        )
    er_avg = er_clean[:, : n_seg * n_win].reshape(er_clean.shape[0], n_seg, n_win).mean(axis=1)

    real_rms = _real_button_press_sensor_rms(
        layout,
        subject,
        stream,
        sim_info["ch_names"],
        hand,
        float(t_win[0]),
        float(t_win[-1]),
    )
    rms_ctx = float(np.sqrt(np.mean(ctx_data * ctx_data)))
    rms_er = float(np.sqrt(np.mean(er_avg * er_avg)))
    excess_var = real_rms * real_rms - rms_er * rms_er
    floor_var = EVOKED_VAR_FLOOR_FRAC * real_rms * real_rms
    floor_hit = bool(excess_var < floor_var)
    scale = float(np.sqrt(max(excess_var, floor_var)) / rms_ctx)
    ev_null = mne.EvokedArray(
        scale * ctx_data + er_avg,
        sim_info.copy(),
        tmin=float(t_win[0]),
        nave=int(n_seg),
        comment=f"null-{hand}",
        verbose=False,
    )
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
            evoked,
            fwd_clean,
            cov_scaled,
            alpha=float(alpha),
            loose=LOOSE,
            depth=DEPTH,
            xyz_same_gamma=True,
            maxit=GAMMA_MAP_MAXIT,
            tol=GAMMA_MAP_TOL,
            pca=True,
            rank={"mag": int(rank)},
            pick_ori=None,
            return_residual=False,
            return_as_dipoles=False,
            verbose="INFO",
        )
        log_text = log.getvalue()

    matches = _GMAP_ITER_RE.findall(log_text)
    if not matches:
        raise ValueError("Gamma-MAP log did not contain any iteration/convergence lines")
    converged = "convergence reached" in log_text.lower()
    n_iterations = int(matches[-1][0]) + 1 if converged else GAMMA_MAP_MAXIT
    convergence_error = float(matches[-1][1])

    data = np.asarray(stc.data, dtype=np.float64)
    vert_energy = np.sum(data * data, axis=tuple(range(1, data.ndim)))
    lh_v = stc.vertices[0]
    rh_v = stc.vertices[1]
    vol_v = stc.vertices[2]
    n_act_ctx = int(len(lh_v) + len(rh_v))
    n_act_vol = int(len(vol_v))

    src = fwd_clean["src"]
    lh_idx = np.searchsorted(src[0]["vertno"], lh_v)
    rh_idx = int(src[0]["nuse"]) + np.searchsorted(src[1]["vertno"], rh_v)
    vol_idx = np.searchsorted(src[2]["vertno"], vol_v)
    vol_to_struct = volume_structure_map(int(src[2]["nuse"]), structures, names=VOLUME_LABELS)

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
        if active_global.size:
            peak_all = active_global[int(np.argmax(vert_energy))]
            dle_all_mm = float(M_TO_MM * np.linalg.norm(all_rr[peak_all] - pos))
        else:
            dle_all_mm = float("nan")
        if n_act_vol > 0:
            peak_vol = int(n_cortex) + vol_idx[int(np.argmax(vert_energy[n_act_ctx:]))]
            dle_vol_mm = float(M_TO_MM * np.linalg.norm(all_rr[peak_vol] - pos))
        else:
            dle_vol_mm = float("nan")
        active_in_target = bool(struct_energies[int(target_struct_idx)] > 0.0)

    return {
        "converged": converged,
        "n_iterations": n_iterations,
        "convergence_error": convergence_error,
        "warnings_captured": len(caught),
        "total_energy": float(np.sum(vert_energy)),
        "structure_energies": struct_energies.tolist(),
        "dle_all_mm": dle_all_mm,
        "dle_vol_mm": dle_vol_mm,
        "active_in_target": active_in_target,
    }


def _gamma_map_call_task(
    task: tuple[float, str, str | None, float],
    *,
    assets: SubjectRun1Assets,
    ev_null_by_hand: Mapping[str, mne.EvokedArray],
    cov_by_hand: Mapping[str, mne.Covariance],
    dipoles: Mapping[str, tuple[int, np.ndarray]],
    oris: Mapping[tuple[str, str], np.ndarray],
    all_rr: np.ndarray,
    sigma: float,
) -> dict[str, Any]:
    alpha, hand, struct_name, moment_nam = task
    ev_null = ev_null_by_hand[hand]
    cov_scaled = cov_by_hand[hand]
    if struct_name is None:
        res = run_gamma_map_evoked(
            ev_null,
            assets.fwd_clean,
            cov_scaled,
            assets.rank,
            alpha,
            assets.structures,
            all_rr,
            assets.n_cortex,
        )
        return {
            "kind": "null",
            "hand": hand,
            "alpha": float(alpha),
            "structure": "null",
            "moment_nam": 0.0,
            **res,
        }
    vert_in_vol, pos_head = dipoles[struct_name]
    pulse = (float(moment_nam) * NAM_TO_AM) * np.exp(-0.5 * (ev_null.times / sigma) ** 2)
    stc_deep = _volume_vector_stc(
        assets.fwd_mag["src"],
        vert_in_vol,
        oris[(hand, struct_name)],
        pulse,
        tmin=float(ev_null.times[0]),
        tstep=1.0 / float(assets.sim_info["sfreq"]),
    )
    ev_deep = mne.simulation.simulate_evoked(
        assets.fwd_mag, stc_deep, assets.sim_info, cov=None, verbose=False,
    )
    ev_inj = mne.EvokedArray(
        ev_null.data + ev_deep.data[:, : ev_null.data.shape[1]],
        assets.sim_info.copy(),
        tmin=float(ev_null.times[0]),
        nave=int(ev_null.nave),
        comment=f"{hand}-{struct_name}-{moment_nam:g}nAm",
        verbose=False,
    )
    res = run_gamma_map_evoked(
        ev_inj,
        assets.fwd_clean,
        cov_scaled,
        assets.rank,
        alpha,
        assets.structures,
        all_rr,
        assets.n_cortex,
        target_struct_idx=_VOLUME_INDEX[struct_name],
        pos_head=pos_head,
    )
    return {
        "kind": "injected",
        "hand": hand,
        "alpha": float(alpha),
        "structure": struct_name,
        "moment_nam": float(moment_nam),
        **res,
    }


def run_gamma_map_subject(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    out_dir: str | Path,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Run all 83 Gamma-MAP calls for one ``(subject, stream)``."""
    max_workers = resolve_n_jobs(n_jobs)
    assets = load_run1_assets(project, subject, stream, band=None)
    cov_path = require_file(
        assets.layout.source_models(subject=subject)["cov"],
        purpose=f"{subject} broadband empty-room noise covariance",
    )
    cov_raw = mne.read_cov(cov_path, verbose=False)
    cov_clean_base = cleaned_noise(assets.sim_info, cov_raw, assets.operator)
    all_rr = np.asarray(assets.fwd["source_rr"], dtype=np.float64)

    ev_null_by_hand: dict[str, mne.EvokedArray] = {}
    cov_by_hand: dict[str, mne.Covariance] = {}
    evoked_floor_hits = 0
    for hand in EVOKED_HANDS:
        ev_null, n_seg, floor_hit = simulate_button_press_evoked(
            assets.layout,
            subject,
            stream,
            assets.fwd_ctx_mag,
            assets.labels,
            assets.er_clean,
            assets.sim_info,
            hand,
        )
        evoked_floor_hits += int(floor_hit)
        cov_scaled = cov_clean_base.copy()
        cov_scaled["data"] = cov_scaled["data"] / float(n_seg)
        ev_null_by_hand[hand] = ev_null
        cov_by_hand[hand] = cov_scaled

    alpha_low = GAMMA_MAP_ALPHAS[0]
    alpha_high = GAMMA_MAP_ALPHAS[1]
    right_cb = CEREBELLUM_STRUCTURES[0]
    left_cb = CEREBELLUM_STRUCTURES[1]
    call_plan: list[tuple[float, str, str | None, float]] = [
        (alpha_low, "right", None, 0.0),
        *((alpha_low, "right", name, mom) for name in TARGET_STRUCTURES for mom in OSC_MOMENTS_NAM),
        (alpha_low, "left", None, 0.0),
        *((alpha_low, "left", left_cb, mom) for mom in OSC_MOMENTS_NAM),
        (alpha_high, "right", None, 0.0),
        *((alpha_high, "right", right_cb, mom) for mom in OSC_MOMENTS_NAM),
        *((alpha_high, "right", left_cb, mom) for mom in OSC_MOMENTS_NAM),
    ]
    dipoles = {s: select_deep_dipole(assets.fwd, assets.structures, s) for s in TARGET_STRUCTURES}
    oris = {
        (hand, struct): np.asarray(
            stats.uniform_direction(3).rvs(
                random_state=child_rng(DEFAULT_OSC_SEED, subject, stream, "gmap_ori", hand, struct)
            ),
            dtype=np.float64,
        )
        for _, hand, struct, _ in call_plan
        if struct is not None
    }
    sigma = EVOKED_FWHM_SEC / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    worker = partial(
        _gamma_map_call_task,
        assets=assets,
        ev_null_by_hand=ev_null_by_hand,
        cov_by_hand=cov_by_hand,
        dipoles=dipoles,
        oris=oris,
        all_rr=all_rr,
        sigma=sigma,
    )
    calls = run_task_batch(call_plan, worker, max_workers)

    json_path = Path(out_dir) / "gmap" / f"sub-{subject}_proc-{stream}_gmap.json"
    atomic_write_json(
        json_path,
        {
            **provenance_metadata(),
            "subject": subject,
            "stream": stream,
            "evoked_floor_hits": evoked_floor_hits,
            "calls": calls,
        },
    )
    return WorkflowResult(
        stage="deep_validation_gmap",
        inputs=(assets.fwd_path, cov_path),
        outputs=(json_path,),
        settings={"subject": subject, "stream": stream, "n_calls": len(calls)},
    )


def _omitted_control_task(
    task: tuple[str, np.random.Generator, np.random.Generator],
    *,
    run_assets: SubjectRun1Assets,
    bem: mne.bem.ConductorModel,
    trans: mne.Transform,
    band: str,
    n_sim: int,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    y_null_0: np.ndarray,
    null_pooled: Mapping[str, dict[str, Any]],
    all_rr: np.ndarray,
    n_ctx_labels: int,
    vol_to_struct: np.ndarray,
) -> list[dict[str, Any]]:
    omitted_name, ori_rng, wave_rng = task
    vol_src = mne.setup_volume_source_space(
        run_assets.anatomy,
        pos=VOLUME_SPACING_MM,
        mri=ASEG_FILE,
        bem=bem,
        volume_label=omitted_name,
        subjects_dir=run_assets.subjects_dir,
        single_volume=True,
        add_interpolator=False,
        verbose=False,
    )
    fwd_omit = mne.make_forward_solution(
        run_assets.raw_info,
        trans=trans,
        src=vol_src,
        bem=bem,
        meg=True,
        eeg=False,
        mindist=MINDIST_MM,
        verbose=False,
    )
    fwd_omit = mne.pick_channels_forward(
        fwd_omit, run_assets.mag_names, ordered=True, verbose=False,
    )
    fwd_omit_clean = cleaned_forward(run_assets.sim_info, fwd_omit, run_assets.operator)
    vert_idx, pos_omit = nearest_centroid_vertex(fwd_omit_clean["source_rr"])
    ori_unit = np.asarray(
        stats.uniform_direction(3).rvs(random_state=ori_rng),
        dtype=np.float64,
    )
    raw_omit = simulate_burst_raw(
        run_assets.sim_info,
        fwd_omit_clean,
        vert_idx,
        BENCHMARK_MOMENT_NAM,
        band,
        n_sim,
        onsets,
        base_len,
        targ_len,
        wave_rng,
        ori_unit=ori_unit,
    )
    rec_inj, _ = inject_and_reconstruct(
        run_assets, y_null_0, raw_omit, band, onsets, base_len, targ_len,
    )
    del raw_omit

    def _struct_at(vol_idx: int) -> str:
        s_id = int(vol_to_struct[vol_idx])
        return VOLUME_LABELS[s_id] if s_id >= 0 else "unassigned"

    rows: list[dict[str, Any]] = []
    for method in OSC_METHODS:
        tau = null_pooled[method]["tau_pow"]
        fpr_deep = np.mean(
            rec_inj[method]["targ_power"][:, n_ctx_labels:] > tau[None, n_ctx_labels:],
            axis=0,
        )
        excess = rec_inj[method]["full_targ_power"] - null_pooled[method]["full_targ_power"]
        v_peak = int(np.argmax(excess))
        if v_peak < run_assets.n_cortex:
            global_peak = "cortex"
        else:
            global_peak = _struct_at(v_peak - run_assets.n_cortex)
        peak_deep = _struct_at(int(np.argmax(excess[run_assets.n_cortex :])))
        rows.append({
            "injected_locus": omitted_name,
            "method": method,
            "dle_excess_mm": float(M_TO_MM * np.linalg.norm(all_rr[v_peak] - pos_omit)),
            "global_peak_structure": global_peak,
            "peak_deep_structure": peak_deep,
            "fpr_by_structure": {
                VOLUME_LABELS[i]: float(fpr_deep[i]) for i in range(len(VOLUME_LABELS))
            },
        })
    return rows


def _nearest_control_task(
    task: tuple[
        str,
        int,
        int,
        np.ndarray,
        int,
        np.ndarray,
        np.random.Generator,
        np.random.Generator,
        np.random.Generator,
    ],
    *,
    run_assets: SubjectRun1Assets,
    band: str,
    n_sim: int,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    targ_idx: np.ndarray,
    y_null_0: np.ndarray,
    y_null_0_band: np.ndarray,
    null_pooled: Mapping[str, dict[str, Any]],
    all_rr: np.ndarray,
    n_ctx_labels: int,
) -> list[dict[str, Any]]:
    (
        target_name,
        s_idx,
        vert_in_vol,
        pos_deep,
        v_ctx_near,
        pos_ctx_near,
        near_wave_rng,
        ori_rng,
        true_wave_rng,
    ) = task
    target_verts = run_assets.n_cortex + run_assets.structures[target_name]
    raw_ctx_near = simulate_burst_raw(
        run_assets.sim_info,
        run_assets.fwd_ctx_mag,
        v_ctx_near,
        BENCHMARK_MOMENT_NAM,
        band,
        n_sim,
        onsets,
        base_len,
        targ_len,
        near_wave_rng,
    )
    rec_near, y_ctx_near_band = inject_and_reconstruct(
        run_assets, y_null_0, raw_ctx_near, band, onsets, base_len, targ_len,
    )
    del raw_ctx_near

    ori_deep = np.asarray(
        stats.uniform_direction(3).rvs(random_state=ori_rng),
        dtype=np.float64,
    )
    raw_true = simulate_burst_raw(
        run_assets.sim_info,
        run_assets.fwd_mag,
        vert_in_vol,
        BENCHMARK_MOMENT_NAM,
        band,
        n_sim,
        onsets,
        base_len,
        targ_len,
        true_wave_rng,
        ori_unit=ori_deep,
    )
    rec_true, y_true_band = inject_and_reconstruct(
        run_assets, y_null_0, raw_true, band, onsets, base_len, targ_len,
    )
    del raw_true

    rows: list[dict[str, Any]] = []
    for method in OSC_METHODS:
        pair_specs = (
            (
                "nearest_cortex",
                f"nearest_cortex_to_{target_name}",
                rec_near[method],
                y_ctx_near_band,
                pos_ctx_near,
            ),
            (
                "nearest_cortex_true_deep",
                target_name,
                rec_true[method],
                y_true_band,
                pos_deep,
            ),
        )
        for ctype, locus_lbl, rec_m, y_band, pos_ref in pair_specs:
            sc = score_injection(
                null_pooled[method],
                rec_m,
                y_band,
                y_null_0_band,
                n_ctx_labels + s_idx,
                pos_ref,
                all_rr,
                run_assets.n_cortex,
                target_verts,
                targ_idx,
                n_ctx_labels=n_ctx_labels,
            )
            rows.append({
                "control_type": ctype,
                "injected_locus": locus_lbl,
                "target_structure": target_name,
                "method": method,
                "inj_db_mean": sc["inj_db_mean"],
                "null_b0_db_mean": float(
                    null_pooled[method]["block0_db_mean"][n_ctx_labels + s_idx]
                ),
                "fpr_at_p95": float(sc["deep_fpr"][s_idx]),
                "dle_excess_mm": sc["dle_excess_mm"],
                "peak_in_target": sc["peak_in_target"],
            })
    return rows


def run_omitted_and_nearest_controls(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Run omitted-structure and nearest-cortex confusion controls at 20 nAm."""
    max_workers = resolve_n_jobs(n_jobs)
    run_assets = load_run1_assets(project, subject, stream, band=band)
    bem_path = require_file(
        run_assets.layout.source_models(subject=subject)["bem"],
        purpose=f"{subject} BEM solution",
    )
    trans_path = require_file(
        run_assets.layout.trans(subject=subject, run=REF_RUN, condition=REF_CONDITION),
        purpose=f"{subject} {REF_CONDITION} run {REF_RUN} transform",
    )
    bem = mne.read_bem_solution(bem_path, verbose=False)
    trans = mne.read_trans(trans_path, verbose=False)

    null_res = run_null_blocks(
        run_assets,
        subject=subject,
        stream=stream,
        band=band,
        seed=DEFAULT_OSC_SEED,
        n_jobs=max_workers,
    )
    onsets = null_res["onsets"]
    base_len = null_res["base_len"]
    targ_len = null_res["targ_len"]
    n_sim = int(null_res["n_sim"])
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    y_null_0 = null_res["y_null_0"]
    y_null_0_band = null_res["y_null_0_band"]
    null_pooled = null_res["null_pooled"]

    all_rr = np.asarray(run_assets.fwd["source_rr"], dtype=np.float64)
    n_ctx_labels = len(run_assets.labels)
    vol_to_struct = volume_structure_map(
        run_assets.n_vol,
        run_assets.structures,
        names=VOLUME_LABELS,
    )

    omit_tasks = [
        (
            omitted_name,
            child_rng(DEFAULT_OSC_SEED, subject, stream, band, "omitted_ori", omitted_name),
            child_rng(DEFAULT_OSC_SEED, subject, stream, band, "omitted_wave", omitted_name),
        )
        for omitted_name in OMITTED_CONTROL_STRUCTURES
    ]
    omit_worker = partial(
        _omitted_control_task,
        run_assets=run_assets,
        bem=bem,
        trans=trans,
        band=band,
        n_sim=n_sim,
        onsets=onsets,
        base_len=base_len,
        targ_len=targ_len,
        y_null_0=y_null_0,
        null_pooled=null_pooled,
        all_rr=all_rr,
        n_ctx_labels=n_ctx_labels,
        vol_to_struct=vol_to_struct,
    )
    omit_nested = run_task_batch(omit_tasks, omit_worker, max_workers)
    omitted_records = [row for chunk in omit_nested for row in chunk]

    ctx_tree = KDTree(all_rr[: run_assets.n_cortex])
    near_tasks = []
    for target_name in NEAREST_CORTEX_TARGETS:
        s_idx = _VOLUME_INDEX[target_name]
        vert_in_vol, pos_deep = select_deep_dipole(
            run_assets.fwd, run_assets.structures, target_name,
        )
        _, v_ctx_near_raw = ctx_tree.query(pos_deep)
        v_ctx_near = int(v_ctx_near_raw)
        pos_ctx_near = all_rr[v_ctx_near].copy()
        near_wave_rng = child_rng(
            DEFAULT_OSC_SEED, subject, stream, band, "nearest_ctx_wave", target_name,
        )
        ori_rng = child_rng(
            DEFAULT_OSC_SEED, subject, stream, band, target_name, "centroid", "ori",
        )
        true_wave_rng = child_rng(
            DEFAULT_OSC_SEED,
            subject,
            stream,
            band,
            target_name,
            "centroid",
            BENCHMARK_MOMENT_NAM,
        )
        near_tasks.append((
            target_name,
            s_idx,
            vert_in_vol,
            pos_deep,
            v_ctx_near,
            pos_ctx_near,
            near_wave_rng,
            ori_rng,
            true_wave_rng,
        ))
    near_worker = partial(
        _nearest_control_task,
        run_assets=run_assets,
        band=band,
        n_sim=n_sim,
        onsets=onsets,
        base_len=base_len,
        targ_len=targ_len,
        targ_idx=targ_idx,
        y_null_0=y_null_0,
        y_null_0_band=y_null_0_band,
        null_pooled=null_pooled,
        all_rr=all_rr,
        n_ctx_labels=n_ctx_labels,
    )
    near_nested = run_task_batch(near_tasks, near_worker, max_workers)
    nearest_records = [row for chunk in near_nested for row in chunk]

    json_path = Path(out_dir) / "ctrl" / f"sub-{subject}_proc-{stream}_band-{band}_ctrl.json"
    snr_raw = None if run_assets.snr_rec_raw is None else float(run_assets.snr_rec_raw)
    atomic_write_json(
        json_path,
        {
            **provenance_metadata(),
            "subject": subject,
            "stream": stream,
            "band": band,
            "er_rolled": bool(null_res["er_rolled"]),
            "snr_rec": float(run_assets.snr_rec),
            "snr_rec_raw": snr_raw,
            "omitted_controls": omitted_records,
            "nearest_cortex_controls": nearest_records,
        },
    )
    return WorkflowResult(
        stage="deep_validation_ctrl",
        inputs=(run_assets.fwd_path, run_assets.inv_path, bem_path, trans_path),
        outputs=(json_path,),
        settings={"subject": subject, "stream": stream, "band": band},
    )


def compute_centroid_distances(
    subject_centroids: Mapping[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Pairwise Euclidean centroid distances (mm) across all 136 deep-structure pairs."""
    n_struct = len(VOLUME_LABELS)
    pair_i, pair_j = np.triu_indices(n_struct, k=1)
    dists_mm = np.vstack([
        pdist(np.asarray(arr, dtype=np.float64)) * M_TO_MM
        for _, arr in sorted(subject_centroids.items())
    ])
    meds = np.median(dists_mm, axis=0)
    mins = np.min(dists_mm, axis=0)
    maxs = np.max(dists_mm, axis=0)
    iqrs = stats.iqr(dists_mm, axis=0)
    n_sub = int(dists_mm.shape[0])
    rows = [
        {
            "structure_a": VOLUME_LABELS[int(i)],
            "structure_b": VOLUME_LABELS[int(j)],
            "n_subjects": n_sub,
            "centroid_dist_mm_med": float(meds[k]),
            "centroid_dist_mm_min": float(mins[k]),
            "centroid_dist_mm_max": float(maxs[k]),
            "centroid_dist_mm_iqr": float(iqrs[k]),
        }
        for k, (i, j) in enumerate(zip(pair_i, pair_j))
    ]
    rows.sort(key=lambda r: (r["centroid_dist_mm_med"], r["structure_a"], r["structure_b"]))
    return rows


def evaluate_decision_rule(
    table1_rows: list[dict[str, Any]],
    table2_rows: list[dict[str, Any]],
    *,
    rule: Mapping[str, float | int] = STRICT_RULE,
    pass_label: str = "PASSES_C1_C4",
    fail_label: str = "LEAKAGE_CONTROL_ONLY",
) -> list[dict[str, Any]]:
    """Evaluate Criteria 1-4 across both streams at ``BENCHMARK_MOMENT_NAM``."""
    t1_idx = {(r["structure"], r["method"], r["stream"], r["band"]): r for r in table1_rows}
    t2_idx = {
        (r["structure"], r["method"], r["stream"], r["band"]): r
        for r in table2_rows
        if r["locus"] == "centroid"
        and abs(float(r["moment_nam"]) - BENCHMARK_MOMENT_NAM) <= MOMENT_MATCH_ATOL
    }
    ordered_combos = sorted(
        {(s, m, b) for (s, m, _, b) in (*t1_idx, *t2_idx)},
        key=lambda x: (
            TARGET_STRUCTURES.index(x[0]),
            OSC_METHODS.index(x[1]),
            tuple(BANDS).index(x[2]),
        ),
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
        r1_d = t1_idx[(structure, method, "dss", band)]
        r1_i = t1_idx[(structure, method, "ica", band)]
        r2_d = t2_idx[(structure, method, "dss", band)]
        r2_i = t2_idx[(structure, method, "ica", band)]
        c1_ok = all(
            float(r["cohort_auc_db"]) >= float(rule["c1_cohort_auc"]) - THRESHOLD_ATOL
            and float(r["single_win_auc_db_med"]) >= float(rule["c1_sw_auc_med"]) - THRESHOLD_ATOL
            and float(r["single_win_auc_db_q25"]) >= float(rule["c1_sw_auc_q25"]) - THRESHOLD_ATOL
            for r in (r2_d, r2_i)
        )
        c2_ok = all(
            passes_criterion2(float(r["leakage_gain_med"]), int(r["n_valid_gain"]), rule)
            for r in (r1_d, r1_i)
        )
        c3_ok = all(
            float(r["dle_excess_mm_med"]) <= float(rule["c3_dle_mm_med"]) + THRESHOLD_ATOL
            and int(r["peak_in_target_n"]) >= int(rule["c3_min_peak_in_target_n"])
            and float(r["peak_in_target_frac"])
            >= float(rule["c3_min_peak_in_target_frac"]) - THRESHOLD_ATOL
            for r in (r2_d, r2_i)
        )
        c4_ok = all(
            float(r["max_incoming_fpr"]) <= float(rule["c4_max_incoming_fpr"]) + THRESHOLD_ATOL
            for r in (r2_d, r2_i)
        )
        failing = [
            code
            for code, passed in (("C1", c1_ok), ("C2", c2_ok), ("C3", c3_ok), ("C4", c4_ok))
            if not passed
        ]
        metrics: dict[str, Any] = {}
        for col, src, cast, is_t1 in metric_cols:
            for st in STREAMS:
                src_row = (r1_d if is_t1 else r2_d) if st == "dss" else (r1_i if is_t1 else r2_i)
                metrics[f"{col}_{st}"] = cast(src_row[src])
        verdicts.append({
            "structure": structure,
            "method": method,
            "band": band,
            "n_subjects": min(int(r["n_subjects"]) for r in (r1_d, r1_i, r2_d, r2_i)),
            **metrics,
            "verdict": pass_label if not failing else fail_label,
            "failing_criteria": ";".join(failing) if failing else "none",
        })
    return verdicts


def _style_structure_barh_ax(
    ax: Any,
    *,
    xlabel: str,
    title: str,
    y_fontsize: float = 8.0,
    title_fontsize: float | None = None,
    title_pad: float | None = None,
) -> None:
    ax.set_yticks(np.arange(len(TARGET_STRUCTURES)))
    ax.set_yticklabels(TARGET_STRUCTURES, fontsize=y_fontsize)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    kw = {k: v for k, v in (("fontsize", title_fontsize), ("pad", title_pad)) if v is not None}
    ax.set_title(title, **kw)
    ax.grid(axis="x", alpha=0.3)


def _auc_ylim(values: Sequence[float]) -> tuple[float, float]:
    finite = [float(v) for v in values if np.isfinite(v)]
    if not finite:
        return (0.0, 1.02)
    low = max(0.0, min(0.45, float(np.floor((min(finite) - 0.02) / 0.05) * 0.05)))
    return (low, 1.02)


def _plot_fig3_metric_panel(
    ax: Any,
    t2_20: Mapping[tuple[str, str, str, str], Mapping[str, Any]],
    band: str,
    key: str,
    *,
    strict_val: float,
    strict_label: str,
    lenient_val: float,
    lenient_label: str,
    xlabel: str,
    title: str,
    xlim: tuple[float, float] | None = None,
) -> None:
    y_pos = np.arange(len(TARGET_STRUCTURES))
    ax.axvline(strict_val, color="crimson", linestyle="--", label=strict_label)
    ax.axvline(lenient_val, color="darkorange", linestyle=":", label=lenient_label)
    for offset, method, color in ((-0.18, "sloreta", "#1f77b4"), (0.18, "lcmv", "#2ca02c")):
        dss_vals = [float(t2_20[(s, method, "dss", band)][key]) for s in TARGET_STRUCTURES]
        ica_vals = [float(t2_20[(s, method, "ica", band)][key]) for s in TARGET_STRUCTURES]
        ax.barh(
            y_pos + offset,
            dss_vals,
            height=0.34,
            color=color,
            alpha=0.78,
            label=f"{method.upper()} DSS",
        )
        ax.plot(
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
    _style_structure_barh_ax(ax, xlabel=xlabel, title=title, title_pad=38)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=False,
        fontsize=7.2,
    )


def build_validation_figures(
    osc_records: list[dict[str, Any]],
    table1_rows: list[dict[str, Any]],
    table2_rows: list[dict[str, Any]],
    spillover_med: dict[tuple[str, str, str, float], np.ndarray],
    table4_rows: list[dict[str, Any]],
    table5_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build figures 1-5 and return ``{stem: Figure}`` for saving or inspection."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    figs: dict[str, Any] = {}
    y_pos = np.arange(len(TARGET_STRUCTURES))
    min_valid = int(STRICT_RULE["c2_min_valid_gain"])

    n_bands = len(BANDS)
    fig1, axes1 = plt.subplots(
        n_bands,
        2,
        figsize=(16.5, max(11, 4.8 * n_bands)),
        sharey=True,
        squeeze=False,
    )
    t1_map = {(r["structure"], r["method"], r["stream"], r["band"]): r for r in table1_rows}
    for r_idx, band in enumerate(BANDS):
        for c_idx, method in enumerate(OSC_METHODS):
            ax = axes1[r_idx, c_idx]
            ax.axvline(
                float(STRICT_RULE["c2_leakage_gain_med"]),
                color="crimson",
                linestyle="--",
                linewidth=1.3,
                label=f"Strict C2 ({STRICT_RULE['c2_leakage_gain_med']:.2f})",
            )
            ax.axvline(
                float(LENIENT_RULE["c2_leakage_gain_med"]),
                color="darkorange",
                linestyle=":",
                linewidth=1.3,
                label=f"Lenient C2 ({LENIENT_RULE['c2_leakage_gain_med']:.2f})",
            )
            panel_has_not_evaluable = False
            stream_labeled: set[str] = set()
            for s_offset, stream, color in ((-0.16, "dss", "#1f77b4"), (0.16, "ica", "#ff7f0e")):
                sub_recs = [
                    rec for rec in osc_records if rec["stream"] == stream and rec["band"] == band
                ]
                for y_idx, struct_name in enumerate(TARGET_STRUCTURES):
                    v_idx = _VOLUME_INDEX[struct_name]
                    gains = [
                        float(rec["null"][method]["leakage_gain"][v_idx])
                        for rec in sub_recs
                        if np.isfinite(rec["null"][method]["leakage_gain"][v_idx])
                    ]
                    n_valid = int(t1_map[(struct_name, method, stream, band)]["n_valid_gain"])
                    if gains:
                        lbl = stream.upper() if stream not in stream_labeled else None
                        ax.scatter(
                            gains,
                            np.full(len(gains), y_idx + s_offset),
                            s=14,
                            alpha=0.55,
                            color=color,
                            label=lbl,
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
                    else:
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
            _style_structure_barh_ax(
                ax,
                xlabel="Leakage gain $g_S$",
                title=f"{band.capitalize()} — {method.upper()}",
            )
            for y_idx, struct_name in enumerate(TARGET_STRUCTURES):
                row_dss = t1_map[(struct_name, method, "dss", band)]
                row_ica = t1_map[(struct_name, method, "ica", band)]
                n_dss = int(row_dss["n_valid_gain"])
                n_ica = int(row_ica["n_valid_gain"])
                if n_dss < min_valid or n_ica < min_valid:
                    ann = f"not evaluable (n < {min_valid}: dss={n_dss}, ica={n_ica})"
                    ann_color = "#555555"
                else:
                    ann = (
                        f"DSS {row_dss['null_db_med']:+.2f} dB "
                        f"(fb={row_dss['n_fallback_abs_denom']})"
                    )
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
                handles, _ = ax.get_legend_handles_labels()
                handles.extend([
                    Line2D(
                        [0],
                        [0],
                        marker="D",
                        linestyle="None",
                        label=f"Median (n >= {min_valid})",
                        color="black",
                        markersize=4.5,
                    ),
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        linestyle="None",
                        label=f"not evaluable (n < {min_valid})",
                        markerfacecolor="none",
                        markeredgecolor="black",
                        markeredgewidth=1.3,
                        markersize=5.5,
                    ),
                ])
                ax.legend(handles=handles, loc="lower right", fontsize=7.5)
            elif panel_has_not_evaluable:
                handles_ne = [
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        linestyle="None",
                        label=f"{lbl}: not evaluable (n < {min_valid})",
                        markerfacecolor="none",
                        markeredgecolor=col,
                        markeredgewidth=1.3,
                        markersize=5.5,
                    )
                    for lbl, col in (("DSS", "#1f77b4"), ("ICA", "#ff7f0e"))
                ]
                ax.legend(handles=handles_ne, loc="lower right", fontsize=7.2, framealpha=0.9)
    fig1.suptitle(
        "Cortex-Only Null Leakage Gain "
        "(DSS & ICA; right margin shows DSS median null shift and abs-denom fallbacks)",
        fontsize=12.5,
    )
    fig1.subplots_adjust(left=0.16, right=0.79, top=0.92, bottom=0.05, wspace=0.56, hspace=0.26)
    figs["fig1_cortex_only_null"] = fig1

    groups = list(STRUCTURE_GROUPS.items())
    moments = list(OSC_MOMENTS_NAM)
    fig2, axes2 = plt.subplots(
        len(groups),
        n_bands,
        figsize=(max(13, 4.2 * n_bands), 11),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    centroid_rows = [r for r in table2_rows if r["locus"] == "centroid"]
    c_df = pd.DataFrame(centroid_rows)
    fig2_series = (
        ("cohort_auc_db", "-o", None, "cohort AUC"),
        ("single_win_auc_db_med", "--s", 0.75, "SW dB med"),
        ("single_win_auc_db_q25", ":^", 0.6, "SW dB Q25"),
    )
    fig2_keys = [k for k, *_ in fig2_series]
    fig2_vals: list[float] = []
    for g_idx, (group_title, group_structs) in enumerate(groups):
        for b_idx, band in enumerate(BANDS):
            ax = axes2[g_idx, b_idx]
            ax.axvline(BENCHMARK_MOMENT_NAM, color="gray", linestyle=":", linewidth=1.2)
            ax.axhline(
                float(STRICT_RULE["c1_cohort_auc"]),
                color="crimson",
                linestyle="--",
                linewidth=1.0,
            )
            ax.axhline(
                float(STRICT_RULE["c1_sw_auc_med"]),
                color="darkorange",
                linestyle="--",
                linewidth=0.9,
            )
            ax.axhline(
                float(STRICT_RULE["c1_sw_auc_q25"]),
                color="goldenrod",
                linestyle=":",
                linewidth=0.9,
            )
            group_df = (
                c_df[c_df["structure"].isin(group_structs) & (c_df["band"] == band)]
                if not c_df.empty
                else c_df
            )
            for method, color in (("sloreta", "#1f77b4"), ("lcmv", "#2ca02c")):
                m_df = group_df[group_df["method"] == method] if not group_df.empty else group_df
                m_med = m_df.groupby("moment_nam")[fig2_keys].median() if not m_df.empty else None
                for key, fmt, alpha_v, lbl in fig2_series:
                    vals = [
                        float(m_med.loc[mom, key])
                        if (m_med is not None and mom in m_med.index)
                        else float("nan")
                        for mom in moments
                    ]
                    fig2_vals.extend(vals)
                    kw = {"alpha": alpha_v} if alpha_v is not None else {}
                    ax.plot(moments, vals, fmt, color=color, label=f"{method.upper()} {lbl}", **kw)
            if g_idx == 0:
                r_med = (
                    group_df.groupby("moment_nam")["inj_sensor_power_ratio_med"].median()
                    if not group_df.empty
                    else pd.Series(dtype=float)
                )
                ratio_labels = [
                    f"{float(r_med.get(mom, float('nan'))):.2g}" for mom in moments
                ]
                ax_top = ax.twiny()
                ax_top.set_xlim(ax.get_xlim())
                ax_top.set_xticks(moments)
                ax_top.set_xticklabels(ratio_labels, fontsize=7.5)
                ax_top.set_xlabel(
                    "Median sensor power ratio $\\rho_{\\mathrm{sensor}}$",
                    fontsize=8,
                )
            ax.set_xticks(moments)
            ax.set_title(f"{group_title} — {band.capitalize()}", fontsize=9.5)
            ax.grid(alpha=0.3)
            if b_idx == 0:
                ax.set_ylabel("ROC-AUC")
            if g_idx == len(groups) - 1:
                ax.set_xlabel("Injected dipole moment (nAm)")
            if g_idx == 0 and b_idx == n_bands - 1:
                ax.legend(
                    loc="lower right",
                    fontsize=6.8,
                    title="Group med (DSS & ICA)",
                    title_fontsize=7.0,
                )
    axes2[0, 0].set_ylim(*_auc_ylim(fig2_vals))
    fig2.suptitle(
        f"Detection Sensitivity Across {int(moments[0])}–{int(moments[-1])} nAm\n"
        "Curves show group medians pooled over DSS & ICA; "
        "reference lines show per-structure, per-stream strict C1 thresholds "
        f"({STRICT_RULE['c1_cohort_auc']:.2f}, {STRICT_RULE['c1_sw_auc_med']:.2f}, "
        f"{STRICT_RULE['c1_sw_auc_q25']:.2f})",
        fontsize=12,
    )
    fig2.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    figs["fig2_detection_curves"] = fig2

    t2_20 = {
        (r["structure"], r["method"], r["stream"], r["band"]): r
        for r in centroid_rows
        if abs(float(r["moment_nam"]) - BENCHMARK_MOMENT_NAM) < MOMENT_MATCH_ATOL
    }
    order_idx = [_VOLUME_INDEX[s] for s in TARGET_STRUCTURES]
    c4_thresh = float(STRICT_RULE["c4_max_incoming_fpr"]) + THRESHOLD_ATOL
    n_all = len({r["subject"] for r in osc_records})
    for band in BANDS:
        band_title = band.capitalize()
        fig3, axes3 = plt.subplots(2, 3, figsize=(22, 12.5))
        _plot_fig3_metric_panel(
            axes3[0, 0],
            t2_20,
            band,
            "dle_excess_mm_med",
            strict_val=float(STRICT_RULE["c3_dle_mm_med"]),
            strict_label=f"Strict C3 ({STRICT_RULE['c3_dle_mm_med']:g} mm)",
            lenient_val=float(LENIENT_RULE["c3_dle_mm_med"]),
            lenient_label=f"Lenient C3 ({LENIENT_RULE['c3_dle_mm_med']:g} mm)",
            xlabel="Median excess-power DLE (mm)",
            title=f"{BENCHMARK_MOMENT_NAM:g} nAm {band_title} (DSS & ICA): Excess-Power DLE",
        )
        _plot_fig3_metric_panel(
            axes3[1, 0],
            t2_20,
            band,
            "peak_in_target_n",
            strict_val=float(STRICT_RULE["c3_min_peak_in_target_n"]),
            strict_label=f"Strict C3 ({int(STRICT_RULE['c3_min_peak_in_target_n'])}/{n_all})",
            lenient_val=float(LENIENT_RULE["c3_min_peak_in_target_n"]),
            lenient_label=(
                f"Lenient C3 ({int(LENIENT_RULE['c3_min_peak_in_target_n'])}/{n_all})"
            ),
            xlabel="Peak-in-target count (participants)",
            title=f"{BENCHMARK_MOMENT_NAM:g} nAm {band_title} (DSS & ICA): Peak Inside Target",
            xlim=(-0.8, 33.0),
        )
        for r_idx, method in enumerate(OSC_METHODS):
            for c_off, stream in enumerate(STREAMS):
                ax_hm = axes3[r_idx, 1 + c_off]
                sp_key = (method, stream, band, BENCHMARK_MOMENT_NAM)
                mat_ord = spillover_med[sp_key][np.ix_(order_idx, order_idx)]
                im = ax_hm.imshow(mat_ord, vmin=0.0, vmax=1.0, cmap="magma_r", aspect="auto")
                for ii in range(mat_ord.shape[0]):
                    for jj in range(mat_ord.shape[1]):
                        if ii != jj and mat_ord[ii, jj] > c4_thresh:
                            ax_hm.plot(jj, ii, marker="x", markersize=4, color="cyan")
                ax_hm.set_xticks(range(len(TARGET_STRUCTURES)))
                ax_hm.set_xticklabels(TARGET_STRUCTURES, rotation=90, fontsize=6.2)
                ax_hm.set_yticks(range(len(TARGET_STRUCTURES)))
                ax_hm.set_yticklabels(TARGET_STRUCTURES, fontsize=6.2)
                ax_hm.set_xlabel("Measured structure")
                ax_hm.set_ylabel("Injected structure")
                ax_hm.set_title(
                    f"{BENCHMARK_MOMENT_NAM:g} nAm {band_title} {stream.upper()} Spillover FPR — "
                    f"{method.upper()} (x > {STRICT_RULE['c4_max_incoming_fpr']:.2f})",
                    fontsize=9.5,
                )
                fig3.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)
        fig3.suptitle(
            f"Localisation Error & Deep-to-Deep Spillover at {BENCHMARK_MOMENT_NAM:g} nAm "
            f"— {band_title} (DSS & ICA)",
            fontsize=13,
        )
        fig3.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), h_pad=2.0)
        figs[f"fig3_{band}_localisation_and_spillover"] = fig3

    fig4, axes4 = plt.subplots(1, 3, figsize=(16, 6))
    rows_20_p5 = {
        r["structure"]: r
        for r in table4_rows
        if r["hand"] == "right"
        and r["stream"] == "dss"
        and abs(float(r["alpha"]) - GAMMA_MAP_ALPHAS[0]) < MOMENT_MATCH_ATOL
        and abs(float(r["moment_nam"]) - BENCHMARK_MOMENT_NAM) < MOMENT_MATCH_ATOL
    }
    ax4a = axes4[0]
    ax4a.barh(
        y_pos - 0.18,
        [rows_20_p5[s]["null_active_frac"] for s in TARGET_STRUCTURES],
        height=0.34,
        color="#d62728",
        alpha=0.8,
        label="Null active frac",
    )
    ax4a.barh(
        y_pos + 0.18,
        [rows_20_p5[s]["converged_frac"] for s in TARGET_STRUCTURES],
        height=0.34,
        color="#1f77b4",
        alpha=0.8,
        label=f"Converged frac ({BENCHMARK_MOMENT_NAM:g} nAm)",
    )
    _style_structure_barh_ax(
        ax4a,
        xlabel="Fraction of participants",
        title="(A) Null Active & Convergence (DSS, alpha=0.5)",
        y_fontsize=7.5,
        title_fontsize=10.0,
        title_pad=24,
    )
    ax4a.set_xlim(0.0, 1.05)
    ax4a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=False,
        fontsize=7.0,
    )

    ax4b = axes4[1]
    t4_df = pd.DataFrame(table4_rows)
    t4_right = t4_df[t4_df["hand"] == "right"] if not t4_df.empty else t4_df
    group_styles = (
        ("#1f77b4", "-o", 1.8, 5.5, 3),
        ("#ff7f0e", "-o", 2.4, 7.0, 3),
        ("#2ca02c", ":^", 1.8, 5.5, 4),
    )
    fig4b_vals: list[float] = []
    for (group_name, group_structs), (color, ls_p5, lw_p5, ms_p5, z_p5) in zip(
        STRUCTURE_GROUPS.items(), group_styles
    ):
        for alpha_val, ls, lw, ms, zord in (
            (GAMMA_MAP_ALPHAS[0], ls_p5, lw_p5, ms_p5, z_p5),
            (GAMMA_MAP_ALPHAS[1], "--s", 1.6, 5.0, 3),
        ):
            sub4 = (
                t4_right[
                    t4_right["structure"].isin(group_structs)
                    & np.isclose(t4_right["alpha"], alpha_val, atol=MOMENT_MATCH_ATOL)
                ]
                if not t4_right.empty
                else t4_right
            )
            med4 = (
                sub4.groupby("moment_nam")["cohort_auc_energy"].median()
                if not sub4.empty
                else pd.Series(dtype=float)
            )
            aucs = [float(med4.get(mom, float("nan"))) for mom in moments]
            if any(np.isfinite(aucs)):
                fig4b_vals.extend(aucs)
                ax4b.plot(
                    moments,
                    aucs,
                    ls,
                    color=color,
                    linewidth=lw,
                    markersize=ms,
                    zorder=zord,
                    label=f"{group_name} a={alpha_val:g}",
                )
    ax4b.set_xticks(moments)
    ax4b.set_ylim(*_auc_ylim(fig4b_vals))
    ax4b.set_xlabel("Injected moment (nAm)")
    ax4b.set_ylabel("Cohort ROC-AUC (energy)")
    ax4b.set_title("(B) Evoked Detection (DSS & ICA group med)", fontsize=10.0, pad=12)
    ax4b.legend(loc="upper left", fontsize=7.5)
    ax4b.grid(alpha=0.3)

    ax4c = axes4[2]
    ax4c.barh(
        y_pos,
        [rows_20_p5[s]["dle_all_mm_med"] for s in TARGET_STRUCTURES],
        height=0.6,
        color="#9467bd",
        alpha=0.75,
    )
    _style_structure_barh_ax(
        ax4c,
        xlabel="Median DLE overall (mm)",
        title=f"(C) {BENCHMARK_MOMENT_NAM:g} nAm DLE & Active-in-Target\n(DSS, alpha=0.5)",
        y_fontsize=7.5,
        title_fontsize=10.0,
        title_pad=10,
    )
    for y_idx, s in enumerate(TARGET_STRUCTURES):
        ax4c.text(
            1.02,
            y_idx,
            f"act={rows_20_p5[s]['active_in_target_frac']:.2f}",
            transform=ax4c.get_yaxis_transform(),
            va="center",
            fontsize=6.5,
        )
    fig4.suptitle(
        "Gamma-MAP Averaged Button-Press Evoked Summary (Right Hand)",
        fontsize=12.5,
    )
    fig4.subplots_adjust(left=0.14, right=0.92, top=0.84, bottom=0.12, wspace=0.45)
    figs["fig4_gamma_map_evoked"] = fig4

    t5_df = pd.DataFrame(table5_rows)
    if not t5_df.empty:
        omit_med = (
            t5_df[t5_df["control_type"] == "omitted_structure"]
            .groupby(["band", "injected_locus", "stream", "target_structure"])["fpr_at_p95"]
            .median()
        )
        near_df = t5_df[t5_df["control_type"].isin(["nearest_cortex", "nearest_cortex_true_deep"])]
        near_med = (
            near_df.groupby(["band", "control_type", "target_structure", "stream"])["fpr_at_p95"]
            .median()
        )
        near_m_med = (
            near_df.groupby(["band", "control_type", "target_structure", "stream", "method"])[
                "fpr_at_p95"
            ]
            .median()
        )
    else:
        omit_med = pd.Series(dtype=float)
        near_med = pd.Series(dtype=float)
        near_m_med = pd.Series(dtype=float)

    series_colors = (("#1f77b4", "#6baed6"), ("#ff7f0e", "#fdae6b"))
    series_a = [
        (
            -0.30 + 0.20 * (2 * i + j),
            locus,
            st,
            series_colors[i][j],
            "///" if j else None,
            f"{locus.replace('Cerebellum-White-Matter', 'Cb-WM')} ({st.upper()})",
        )
        for i, locus in enumerate(OMITTED_CONTROL_STRUCTURES)
        for j, st in enumerate(STREAMS)
    ]
    groups_5b = [(t_name, st) for t_name in NEAREST_CORTEX_TARGETS for st in STREAMS]
    x_pos_5b = np.arange(len(groups_5b))
    for band in BANDS:
        band_title = band.capitalize()
        fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(13.5, 6.8))

        for offset, locus, stream, color, hatch, lbl in series_a:
            vals = [
                float(omit_med.get((band, locus, stream, struct), float("nan")))
                for struct in TARGET_STRUCTURES
            ]
            ax5a.barh(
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
        _style_structure_barh_ax(
            ax5a,
            xlabel="Median FPR at p95 (across sLORETA & LCMV)",
            title=(
                f"(A) Omitted-Structure Attribution — {band_title}\n"
                "(DSS & ICA; median over sLORETA & LCMV)"
            ),
            y_fontsize=7.2,
            title_fontsize=9.5,
            title_pad=28,
        )
        ax5a.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=2,
            frameon=False,
            fontsize=6.8,
        )

        for offset, ctype, lbl, color in (
            (-0.18, "nearest_cortex", "Nearest cortex", "#d62728"),
            (0.18, "nearest_cortex_true_deep", "True deep", "#2ca02c"),
        ):
            med_vals = []
            for g_idx, (t_name, stream) in enumerate(groups_5b):
                med_vals.append(
                    float(near_med.get((band, ctype, t_name, stream), float("nan")))
                )
                for method, mk in (("sloreta", "o"), ("lcmv", "^")):
                    m_med = float(
                        near_m_med.get((band, ctype, t_name, stream, method), float("nan"))
                    )
                    ax5b.plot(
                        [g_idx + offset],
                        [m_med],
                        marker=mk,
                        markersize=5.0,
                        markerfacecolor="white",
                        markeredgecolor="black",
                        markeredgewidth=1.0,
                        linestyle="None",
                        zorder=5,
                    )
            ax5b.bar(x_pos_5b + offset, med_vals, width=0.34, color=color, alpha=0.80, label=lbl)
        ax5b.set_xticks(x_pos_5b)
        ax5b.set_xticklabels(
            [f"{t_name}\n({st.upper()})" for t_name, st in groups_5b],
            fontsize=8.0,
        )
        handles_b, _ = ax5b.get_legend_handles_labels()
        handles_b.extend([
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                label="sLORETA",
                markerfacecolor="white",
                markeredgecolor="black",
                markersize=5.0,
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                linestyle="None",
                label="LCMV",
                markerfacecolor="white",
                markeredgecolor="black",
                markersize=5.0,
            ),
        ])
        ax5b.legend(handles=handles_b, fontsize=7.5, loc="upper left")
        ax5b.set_ylabel("FPR at p95")
        ax5b.set_title(
            f"(B) Nearest-Cortex vs True Deep — {band_title}\n(DSS & ICA; bars = method median)",
            fontsize=10,
        )
        ax5b.grid(axis="y", alpha=0.3)

        fig5.suptitle(
            f"Omitted and Nearest-Cortex Controls — {band_title} "
            f"({BENCHMARK_MOMENT_NAM:g} nAm, DSS & ICA)",
            fontsize=13,
        )
        fig5.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        figs[f"fig5_{band}_omitted_and_nearest_controls"] = fig5

    return figs


def _build_table1(
    osc_by_sb: dict[tuple[str, str], list[dict[str, Any]]],
    *,
    rule: Mapping[str, float | int] = STRICT_RULE,
) -> list[dict[str, Any]]:
    records = []
    for (stream, band), recs in osc_by_sb.items():
        for rec in recs:
            for method in OSC_METHODS:
                null_m = rec["null"][method]
                for struct_name in TARGET_STRUCTURES:
                    v_idx = _VOLUME_INDEX[struct_name]
                    raw_gain = float(null_m["leakage_gain"][v_idx])
                    records.append({
                        "stream": stream,
                        "band": band,
                        "method": method,
                        "structure": struct_name,
                        "snr_rec": float(rec["snr_rec"]),
                        "n_null_blocks": int(rec["n_null_blocks"]),
                        "n_null_trials": int(rec["n_null_trials"]),
                        "null_db": float(null_m["null_db_mean"][v_idx]),
                        "ctx_driver_db": float(null_m["ctx_driver_db"][v_idx]),
                        "leakage_gain": raw_gain if np.isfinite(raw_gain) else float("nan"),
                        "used_abs_fallback": bool(null_m["used_abs_fallback"][v_idx]),
                        "is_nan_denom": bool(null_m["is_nan_denom"][v_idx]),
                    })
    if not records:
        return []
    df = pd.DataFrame(records)
    df["stream"] = pd.Categorical(df["stream"], categories=STREAMS, ordered=True)
    df["band"] = pd.Categorical(df["band"], categories=tuple(BANDS), ordered=True)
    df["method"] = pd.Categorical(df["method"], categories=OSC_METHODS, ordered=True)
    df["structure"] = pd.Categorical(df["structure"], categories=TARGET_STRUCTURES, ordered=True)

    rows: list[dict[str, Any]] = []
    for (stream, band, method, struct_name), grp in df.groupby(
        ["stream", "band", "method", "structure"], sort=True, observed=True
    ):
        valid_gains = grp["leakage_gain"].dropna()
        n_valid = int(valid_gains.size)
        gain_med = float(valid_gains.median()) if n_valid else float("nan")
        gain_iqr = float(stats.iqr(valid_gains)) if n_valid else float("nan")
        rows.append({
            "structure": str(struct_name),
            "method": str(method),
            "stream": str(stream),
            "band": str(band),
            "n_subjects": int(len(grp)),
            "n_null_blocks": int(grp["n_null_blocks"].median()),
            "n_null_trials_per_sub": int(grp["n_null_trials"].median()),
            "snr_rec_med": float(grp["snr_rec"].median()),
            "null_db_med": float(grp["null_db"].median()),
            "null_db_iqr": float(stats.iqr(grp["null_db"])),
            "ctx_driver_db_med": float(grp["ctx_driver_db"].median()),
            "leakage_gain_med": gain_med,
            "leakage_gain_iqr": gain_iqr,
            "n_valid_gain": n_valid,
            "n_fallback_abs_denom": int(grp["used_abs_fallback"].sum()),
            "n_nan_denom": int(grp["is_nan_denom"].sum()),
            "pass_criterion2": passes_criterion2(gain_med, n_valid, rule=rule),
        })
    return rows


def _build_spillover_and_table2(
    osc_by_sb: dict[tuple[str, str], list[dict[str, Any]]],
) -> tuple[
    list[dict[str, Any]],
    dict[tuple[str, str, str, float], np.ndarray],
]:
    spillover_med: dict[tuple[str, str, str, float], np.ndarray] = {}
    n_deep = len(VOLUME_LABELS)

    records = [
        {
            "stream": stream,
            "band": band,
            "method": inj["method"],
            "structure": inj["structure"],
            "locus": inj["locus"],
            "moment_nam": float(inj["moment_nam"]),
            "inj_sensor_power_ratio": float(inj["inj_sensor_power_ratio"]),
            "inj_sensor_snr_db": float(inj["inj_sensor_snr_db"]),
            "inj_db_mean": float(inj["inj_db_mean"]),
            "null_b0_db_mean": float(
                r["null"][inj["method"]]["null_b0_db_mean"][_VOLUME_INDEX[inj["structure"]]]
            ),
            "single_win_auc_db": float(inj["single_win_auc_db"]),
            "dle_excess_mm": float(inj["dle_excess_mm"]),
            "peak_in_target": bool(inj["peak_in_target"]),
            "max_cortex_fpr": float(inj["max_cortex_fpr"]),
            "worst_cortex_roi": str(inj["worst_cortex_roi"]),
            "deep_fpr": np.asarray(inj["deep_fpr"], dtype=np.float64),
        }
        for (stream, band), recs in osc_by_sb.items()
        for r in recs
        for inj in r["injections"]
    ]
    if not records:
        return [], spillover_med

    df = pd.DataFrame(records)
    df["stream"] = pd.Categorical(df["stream"], categories=STREAMS, ordered=True)
    df["band"] = pd.Categorical(df["band"], categories=tuple(BANDS), ordered=True)
    df["method"] = pd.Categorical(df["method"], categories=OSC_METHODS, ordered=True)
    df["locus"] = pd.Categorical(df["locus"], categories=("centroid", "lateral"), ordered=True)
    df["structure"] = pd.Categorical(df["structure"], categories=TARGET_STRUCTURES, ordered=True)

    centroid_df = df[df["locus"] == "centroid"]
    for (method, stream, band, mom), grp in centroid_df.groupby(
        ["method", "stream", "band", "moment_nam"], sort=True, observed=True
    ):
        med_mat = np.zeros((n_deep, n_deep), dtype=np.float64)
        for struct_name, s_grp in grp.groupby("structure", observed=True):
            stacked = np.stack(s_grp["deep_fpr"].tolist(), axis=0)
            s_idx = _VOLUME_INDEX[str(struct_name)]
            med_mat[s_idx, :] = np.median(stacked, axis=0)
        key = (str(method), str(stream), str(band), float(mom))
        spillover_med[key] = med_mat

    q25_frac = SW_AUC_Q25 / 100.0
    table2_rows: list[dict[str, Any]] = []
    for (stream, band, method, locus, struct_name, mom), grp in df.groupby(
        ["stream", "band", "method", "locus", "structure", "moment_nam"],
        sort=True,
        observed=True,
    ):
        s_name = str(struct_name)
        m_name = str(method)
        st_name = str(stream)
        b_name = str(band)
        loc_name = str(locus)
        mom_f = float(mom)
        s_idx = _VOLUME_INDEX[s_name]
        pos_db = grp["inj_db_mean"].to_numpy(dtype=np.float64)
        neg_db = grp["null_b0_db_mean"].to_numpy(dtype=np.float64)
        y_true = np.concatenate([
            np.ones(pos_db.size, dtype=int),
            np.zeros(neg_db.size, dtype=int),
        ])
        cohort_auc = float(roc_auc_score(y_true, np.concatenate([pos_db, neg_db])))

        sp_mat = spillover_med[(m_name, st_name, b_name, mom_f)]
        in_col = sp_mat[:, s_idx].copy()
        in_col[s_idx] = -1.0
        in_best = int(np.argmax(in_col))
        if loc_name == "centroid":
            out_vec = sp_mat[s_idx, :].copy()
        else:
            out_vec = np.median(np.stack(grp["deep_fpr"].tolist(), axis=0), axis=0)
        out_vec[s_idx] = -1.0
        out_best = int(np.argmax(out_vec))

        table2_rows.append({
            "structure": s_name,
            "locus": loc_name,
            "method": m_name,
            "stream": st_name,
            "band": b_name,
            "moment_nam": mom_f,
            "n_subjects": int(len(grp)),
            "inj_sensor_power_ratio_med": float(grp["inj_sensor_power_ratio"].median()),
            "inj_sensor_power_ratio_iqr": float(stats.iqr(grp["inj_sensor_power_ratio"])),
            "inj_sensor_snr_db_med": float(grp["inj_sensor_snr_db"].median()),
            "cohort_auc_db": cohort_auc,
            "single_win_auc_db_med": float(grp["single_win_auc_db"].median()),
            "single_win_auc_db_q25": float(grp["single_win_auc_db"].quantile(q25_frac)),
            "dle_excess_mm_med": float(grp["dle_excess_mm"].median()),
            "peak_in_target_frac": float(grp["peak_in_target"].mean()),
            "peak_in_target_n": int(grp["peak_in_target"].sum()),
            "max_incoming_fpr": float(max(in_col[in_best], 0.0)),
            "worst_incoming_source": VOLUME_LABELS[in_best],
            "max_other_deep_fpr": float(max(out_vec[out_best], 0.0)),
            "worst_other_deep": VOLUME_LABELS[out_best],
            "max_cortex_fpr": float(grp["max_cortex_fpr"].median()),
            "worst_cortex_roi": str(grp["worst_cortex_roi"].value_counts().index[0]),
        })
    return table2_rows, spillover_med


def _build_table4(gmap_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    null_records: list[dict[str, Any]] = []
    inj_records: list[dict[str, Any]] = []
    for rec in gmap_records:
        stream = rec["stream"]
        for call in rec["calls"]:
            if call["kind"] == "null":
                null_records.append({
                    "stream": stream,
                    "hand": call["hand"],
                    "alpha": float(call["alpha"]),
                    "total_energy": max(float(call["total_energy"]), GMAP_TOTAL_ENERGY_FLOOR),
                    "structure_energies": np.asarray(call["structure_energies"], dtype=np.float64),
                })
            else:
                dle_all = float(call["dle_all_mm"])
                dle_vol = float(call["dle_vol_mm"])
                inj_records.append({
                    "stream": stream,
                    "hand": call["hand"],
                    "alpha": float(call["alpha"]),
                    "moment_nam": float(call["moment_nam"]),
                    "structure": call["structure"],
                    "converged": bool(call["converged"]),
                    "n_iter": int(call["n_iterations"]),
                    "dle_all_mm": dle_all if np.isfinite(dle_all) else float("nan"),
                    "dle_vol_mm": dle_vol if np.isfinite(dle_vol) else float("nan"),
                    "active_in_target": bool(call["active_in_target"]),
                    "structure_energies": np.asarray(call["structure_energies"], dtype=np.float64),
                })
    if not inj_records:
        return []

    null_df = pd.DataFrame(null_records)
    null_stats: dict[tuple[str, str, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for (stream, hand, alpha_v), n_grp in null_df.groupby(["stream", "hand", "alpha"]):
        null_e_mat = np.stack(n_grp["structure_energies"].tolist(), axis=0)
        null_tot = n_grp["total_energy"].to_numpy(dtype=np.float64)
        tau_vec = np.percentile(null_e_mat, NULL_POWER_QUANTILE, axis=0)
        null_stats[(str(stream), str(hand), float(alpha_v))] = (null_e_mat, null_tot, tau_vec)

    inj_df = pd.DataFrame(inj_records)
    inj_df["stream"] = pd.Categorical(inj_df["stream"], categories=STREAMS, ordered=True)
    inj_df["structure"] = pd.Categorical(
        inj_df["structure"], categories=TARGET_STRUCTURES, ordered=True
    )

    rows: list[dict[str, Any]] = []
    for (stream, hand, alpha_v, mom), block in inj_df.groupby(
        ["stream", "hand", "alpha", "moment_nam"], sort=True, observed=True
    ):
        st_name = str(stream)
        h_name = str(hand)
        a_val = float(alpha_v)
        mom_f = float(mom)
        null_e_mat, null_tot, tau_vec = null_stats[(st_name, h_name, a_val)]
        struct_groups = list(block.groupby("structure", sort=True, observed=True))
        exceed = {
            str(s_src): np.mean(
                np.stack(s_grp["structure_energies"].tolist(), axis=0) > tau_vec[None, :],
                axis=0,
            )
            for s_src, s_grp in struct_groups
        }
        for struct_name, grp in struct_groups:
            s_name = str(struct_name)
            s_idx = _VOLUME_INDEX[s_name]
            inj_e = np.stack(grp["structure_energies"].tolist(), axis=0)[:, s_idx]
            null_e = null_e_mat[:, s_idx]
            y_true = np.concatenate([
                np.ones(inj_e.size, dtype=int),
                np.zeros(null_e.size, dtype=int),
            ])
            cohort_auc = float(roc_auc_score(y_true, np.concatenate([inj_e, null_e])))
            dle_all_v = grp["dle_all_mm"].dropna()
            dle_vol_v = grp["dle_vol_mm"].dropna()
            incoming = [
                (float(ex_vec[s_idx]), s_src)
                for s_src, ex_vec in exceed.items()
                if s_src != s_name
            ]
            if incoming:
                best_in_val, best_in_src = max(incoming, key=lambda x: x[0])
            else:
                best_in_val = float("nan")
                best_in_src = float("nan")
            out_vec = exceed[s_name].copy()
            out_vec[s_idx] = -1.0
            out_best = int(np.argmax(out_vec))
            rows.append({
                "structure": s_name,
                "hand": h_name,
                "stream": st_name,
                "alpha": a_val,
                "moment_nam": mom_f,
                "converged_frac": float(grp["converged"].mean()),
                "n_iter_med": float(grp["n_iter"].median()),
                "null_active_frac": float(np.mean(null_e > 0.0)),
                "null_energy_share_med": float(np.median(null_e / null_tot)),
                "cohort_auc_energy": cohort_auc,
                "dle_all_mm_med": (
                    float(dle_all_v.median()) if not dle_all_v.empty else float("nan")
                ),
                "dle_vol_mm_med": (
                    float(dle_vol_v.median()) if not dle_vol_v.empty else float("nan")
                ),
                "active_in_target_frac": float(grp["active_in_target"].mean()),
                "max_incoming_active_frac": best_in_val,
                "worst_incoming_source": best_in_src,
                "max_other_deep_active_frac": float(max(out_vec[out_best], 0.0)),
                "worst_other_deep": VOLUME_LABELS[out_best],
            })
    return rows


def _build_table5(ctrl_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    omit_records = [
        {
            "injected_locus": item["injected_locus"],
            "method": item["method"],
            "stream": rec["stream"],
            "band": rec["band"],
            "target_structure": target_name,
            "is_peak_deep": item["peak_deep_structure"] == target_name,
            "is_global_peak": item["global_peak_structure"] == target_name,
            "fpr_at_p95": float(item["fpr_by_structure"][target_name]),
            "dle_excess_mm": float(item["dle_excess_mm"]),
        }
        for rec in ctrl_records
        for item in rec["omitted_controls"]
        for target_name in TARGET_STRUCTURES
    ]
    near_records = [
        {
            "control_type": item["control_type"],
            "injected_locus": item["injected_locus"],
            "target_structure": item["target_structure"],
            "method": item["method"],
            "stream": rec["stream"],
            "band": rec["band"],
            "inj_db_mean": float(item["inj_db_mean"]),
            "null_b0_db_mean": float(item["null_b0_db_mean"]),
            "fpr_at_p95": float(item["fpr_at_p95"]),
            "dle_excess_mm": float(item["dle_excess_mm"]),
            "peak_in_target": bool(item["peak_in_target"]),
        }
        for rec in ctrl_records
        for item in rec["nearest_cortex_controls"]
    ]

    rows: list[dict[str, Any]] = []
    if omit_records:
        omit_df = pd.DataFrame(omit_records)
        omit_df["target_structure"] = pd.Categorical(
            omit_df["target_structure"], categories=TARGET_STRUCTURES, ordered=True
        )
        for (locus, method, stream, band, target_name), grp in omit_df.groupby(
            ["injected_locus", "method", "stream", "band", "target_structure"],
            sort=True,
            observed=True,
        ):
            n_sub = int(len(grp))
            pk_n = int(grp["is_global_peak"].sum())
            rows.append({
                "control_type": "omitted_structure",
                "injected_locus": str(locus),
                "method": str(method),
                "stream": str(stream),
                "band": str(band),
                "moment_nam": BENCHMARK_MOMENT_NAM,
                "n_subjects": n_sub,
                "target_structure": str(target_name),
                "cohort_auc_or_attr_frac": float(grp["is_peak_deep"].mean()),
                "fpr_at_p95": float(grp["fpr_at_p95"].median()),
                "dle_mm_med": float(grp["dle_excess_mm"].median()),
                "peak_in_target_frac": float(pk_n / n_sub),
                "peak_in_target_n": pk_n,
            })

    if near_records:
        near_df = pd.DataFrame(near_records)
        for (ctype, locus, target_name, method, stream, band), grp in near_df.groupby(
            ["control_type", "injected_locus", "target_structure", "method", "stream", "band"],
            sort=True,
        ):
            pos = grp["inj_db_mean"].to_numpy(dtype=np.float64)
            neg = grp["null_b0_db_mean"].to_numpy(dtype=np.float64)
            y_true = np.concatenate([
                np.ones(pos.size, dtype=int),
                np.zeros(neg.size, dtype=int),
            ])
            cohort_auc = float(roc_auc_score(y_true, np.concatenate([pos, neg])))
            rows.append({
                "control_type": str(ctype),
                "injected_locus": str(locus),
                "method": str(method),
                "stream": str(stream),
                "band": str(band),
                "moment_nam": BENCHMARK_MOMENT_NAM,
                "n_subjects": int(len(grp)),
                "target_structure": str(target_name),
                "cohort_auc_or_attr_frac": cohort_auc,
                "fpr_at_p95": float(grp["fpr_at_p95"].median()),
                "dle_mm_med": float(grp["dle_excess_mm"].median()),
                "peak_in_target_frac": float(grp["peak_in_target"].mean()),
                "peak_in_target_n": int(grp["peak_in_target"].sum()),
            })
    return rows


def aggregate_and_decide(
    in_dir: str | Path,
    out_dir: str | Path,
    *,
    subjects: Sequence[str] | None = None,
    bids_root: str | Path | None = None,
) -> WorkflowResult:
    """Pool subject outputs, write TSV tables 1-6b & 8 + Table 3 HDF5 + figures 1-5."""
    in_root = Path(in_dir)
    report_dir = Path(out_dir) / "report"
    expected_cohort = cohort_subjects(bids_root=bids_root, subjects=subjects)

    osc_paths = sorted((in_root / "osc").glob("sub-*_proc-*_band-*_osc.json"))
    gmap_paths = sorted((in_root / "gmap").glob("sub-*_proc-*_gmap.json"))
    ctrl_paths = sorted((in_root / "ctrl").glob("sub-*_proc-*_band-*_ctrl.json"))
    osc_records = [json.loads(p.read_text(encoding="utf-8")) for p in osc_paths]
    gmap_records = [json.loads(p.read_text(encoding="utf-8")) for p in gmap_paths]
    ctrl_records = [json.loads(p.read_text(encoding="utf-8")) for p in ctrl_paths]

    for stage, recs, expected_subs, bands in (
        ("osc", osc_records, expected_cohort, tuple(BANDS)),
        ("gmap", gmap_records, expected_cohort, (None,)),
        ("ctrl", ctrl_records, CTRL_SUBJECTS, tuple(BANDS)),
    ):
        seen = {(r["stream"], r.get("band"), r["subject"]) for r in recs}
        require_complete_cohort(seen, expected_subs, STREAMS, bands, stage)

    subject_centroids: dict[str, np.ndarray] = {}
    osc_by_sb: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in osc_records:
        subject_centroids.setdefault(
            rec["subject"],
            np.asarray(rec["centroids_head_m"], dtype=np.float64),
        )
        osc_by_sb.setdefault((rec["stream"], rec["band"]), []).append(rec)

    table1_rows = _build_table1(osc_by_sb, rule=STRICT_RULE)
    table2_rows, spillover_med = _build_spillover_and_table2(osc_by_sb)
    table4_rows = _build_table4(gmap_records)
    table5_rows = _build_table5(ctrl_records)
    table6_rows = evaluate_decision_rule(table1_rows, table2_rows, rule=STRICT_RULE)
    table6b_rows = evaluate_decision_rule(
        table1_rows,
        table2_rows,
        rule=LENIENT_RULE,
        pass_label="LENIENT_PASS",
        fail_label="LENIENT_FAIL",
    )
    table8_rows = compute_centroid_distances(subject_centroids)

    outputs: list[Path] = [
        atomic_write_tsv(report_dir / f"{stem}.tsv", rows)
        for stem, rows in (
            ("table1_cortex_only_null", table1_rows),
            ("table2_injected_detection", table2_rows),
            ("table4_gamma_map_evoked", table4_rows),
            ("table5_omitted_and_nearest_controls", table5_rows),
            ("table6_strict_verdict", table6_rows),
            ("table6b_lenient_verdict", table6b_rows),
            ("table8_structure_centroid_distances", table8_rows),
        )
    ]

    t3_tree: dict[str, Any] = {"structures": list(VOLUME_LABELS)}
    for (method, stream, band, mom), med_mat in sorted(spillover_med.items()):
        t3_tree.setdefault(method, {}).setdefault(stream, {}).setdefault(band, {})[f"{mom:g}"] = {
            "fpr_median": med_mat,
        }
    outputs.append(
        write_hdf5_tree(
            report_dir / "table3_spillover_matrices.h5",
            t3_tree,
            attrs=provenance_metadata(hdf5=True),
        )
    )

    import matplotlib.pyplot as plt

    figs = build_validation_figures(
        osc_records, table1_rows, table2_rows, spillover_med, table4_rows, table5_rows
    )
    for stem, fig in figs.items():
        outputs.append(
            atomic_save_figure(fig, report_dir / f"{stem}.png", dpi=FIG_DPI, bbox_inches="tight")
        )
        outputs.append(atomic_save_figure(fig, report_dir / f"{stem}.pdf", bbox_inches="tight"))
        plt.close(fig)

    return WorkflowResult(
        stage="deep_validation_aggregate",
        inputs=tuple([*osc_paths, *gmap_paths, *ctrl_paths]),
        outputs=tuple(outputs),
        settings={
            "in_dir": str(in_root),
            "report_dir": str(report_dir),
            "n_osc": len(osc_paths),
            "n_gmap": len(gmap_paths),
            "n_ctrl": len(ctrl_paths),
        },
    )
