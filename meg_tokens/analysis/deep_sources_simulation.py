"""Deep-source simulation, reconstruction, and scoring primitives.

Scientific core shared by the deep-source benchmark and leakage-test workflows:
deterministic RNG derivation, run-1 asset loading, cortex-only null generation,
narrowband and evoked dipole injection, sLORETA / band LCMV / Gamma-MAP
reconstruction, leakage/spillover/AUC scoring, and evoked null synthesis.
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
from coco_pipe.dim_reduction import window_mask
from coco_pipe.utils import resolve_n_jobs, run_task_batch
from scipy import signal, stats
from scipy.spatial import KDTree

from meg_tokens.core import ProjectConfig, RunSpec
from meg_tokens.core.constants import (
    BANDS,
    BASELINE_LOCK,
    BURST_TUKEY_RAMP_S,
    CTX_TUKEY_RAMP_S,
    DB_POWER_FLOOR,
    DEEP_BENCHMARK_DERIVATIVE_SUBDIR,
    DEEP_CORTEX_TARGET_WINDOW_S,
    DEEP_EVOKED_MAX_SEGMENTS,
    DEEP_EVOKED_VAR_FLOOR_FRAC,
    DEEP_EVOKED_WINDOW_S,
    DEEP_NULL_BLOCKS,
    DEEP_REF_RUN,
    DEEP_SIM_BLOCK_S,
    DEEP_SNR_FLOOR,
    DEEP_TRIAL_HALF_S,
    DEEP_TRIAL_MARGIN_EXTRA_S,
    DEEP_TRIALS_PER_BLOCK,
    DEEP_VERIFIED_MARKER_GLOB,
    DEFAULT_FIT_LOCK,
    FAST_CONDITION,
    GAMMA_MAP_MAXIT,
    GAMMA_MAP_TOL,
    GO_BASELINE_WINDOW_S,
    LATERAL_X_QUANTILE,
    LEAKAGE_GAIN_FLOOR_DB,
    M_TO_MM,
    NAM_TO_AM,
    NULL_POWER_QUANTILE,
    PARCELLATION,
    SIDE_LABELS,
    SOURCE_METHODS,
    TIME_MATCH_ATOL,
    VOLUME_LABELS,
    WINDOW_TOL_S,
)
from meg_tokens.io import DerivativeLayout, require_file
from meg_tokens.meg.band_power import (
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
    beamformer,
    beamformer_matrix,
    cleaned_forward,
    deep_structures,
    empirical_band_covariance,
    inverse_matrix,
    load_cleaning_map,
    preprocess_emptyroom,
    resolution_matrix,
)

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
    er_band_power: float | None = None

    def __post_init__(self) -> None:
        n_sim = int(round(DEEP_SIM_BLOCK_S * float(self.sim_info["sfreq"])))
        if int(self.er_clean.shape[1]) < n_sim:
            raise ValueError(
                f"Empty-room recording ({self.er_clean.shape[1]} samples) shorter than "
                f"{DEEP_SIM_BLOCK_S:g} s block ({n_sim})."
            )


def default_benchmark_dir(bids_root: str | Path) -> Path:
    """Return the default locked deep-source benchmark directory under ``bids_root``."""
    return Path(bids_root).joinpath(*DEEP_BENCHMARK_DERIVATIVE_SUBDIR)


def require_verified_benchmark_dir(benchmark_dir: str | Path) -> Path:
    """Verify ``benchmark_dir`` exists and contains a ``VERIFIED_*`` marker file."""
    root = Path(benchmark_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Benchmark directory does not exist: {root}")
    if not any(marker.is_file() for marker in root.glob(DEEP_VERIFIED_MARKER_GLOB)):
        raise FileNotFoundError(
            f"Refusing to read unverified benchmark directory (missing "
            f"{DEEP_VERIFIED_MARKER_GLOB} marker): {root}"
        )
    return root


def power_to_db(targ: np.ndarray | float, base: np.ndarray | float) -> np.ndarray | float:
    """Convert target-to-baseline power ratios to decibels using ``DB_POWER_FLOOR``.

    Floors both numerator and denominator at ``DB_POWER_FLOOR`` (``1e-300``) so
    zero-power ratios stay finite (``0 / 1 -> -3000 dB``) rather than becoming
    ``NaN`` as in ``meg_tokens.workflows.state_space``.
    """
    num = np.maximum(targ, DB_POWER_FLOOR)
    den = np.maximum(base, DB_POWER_FLOOR)
    return 10.0 * np.log10(num / den)


def child_rng(base_seed: int, *tags: Any) -> np.random.Generator:
    """Derive an independent deterministic Generator from ``base_seed`` and string tags.

    Retains SHA-256 seed derivation rather than ``numpy.random.SeedSequence`` so
    simulations reproduce Checkpoint 4 realizations bit-for-bit (commit ``ad53a94``).
    """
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


def cortical_task_weights(
    layout: DerivativeLayout,
    subject: str,
    stream: str,
    band: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Trial-weighted cortical amplitude weights from baseline and target windows."""

    def _load_window_amp(lock: str, window_s: tuple[float, float]) -> np.ndarray:
        path = require_file(
            layout.band_power_means(subject=subject, stream=stream, lock=lock),
            purpose=f"{subject} {stream} {lock} regional power means",
        )
        with h5py.File(path, "r") as handle:
            band_idx = list(handle["bands"].asstr()[:]).index(band)
            span = window_mask(handle["times"][:], window_s, tol=WINDOW_TOL_S)
            cortex_mask = ~np.isin(handle["sources"].asstr()[:], VOLUME_LABELS)
            cond_n = np.asarray(handle["condition_n"][:], dtype=np.float64)
            cond_pow = np.asarray(
                handle["condition_power"][:, band_idx, cortex_mask, :],
                dtype=np.float64,
            )[:, :, span]
        keep = cond_n > 0.0
        if not np.any(keep):
            raise ValueError(f"No conditions with positive trial count in {path}")
        vals = cond_pow.mean(axis=-1)[keep]
        if not np.all(np.isfinite(vals)):
            raise ValueError(
                f"Non-finite cortical values in positive-weight conditions in {path}"
            )
        return np.sqrt(np.maximum(np.average(vals, axis=0, weights=cond_n[keep]), 0.0))

    base_amp = _load_window_amp(BASELINE_LOCK, GO_BASELINE_WINDOW_S)
    targ_amp = _load_window_amp(DEFAULT_FIT_LOCK, DEEP_CORTEX_TARGET_WINDOW_S)
    return base_amp, targ_amp


def recorded_band_snr(raw: mne.io.BaseRaw, p_er: float, band: str) -> float:
    """Return floored empirical band SNR on good magnetometers."""
    good_mags = magnetometer_names(raw.info)
    if not good_mags:
        raise ValueError(f"No good magnetometers for {band} SNR")
    raw_r = raw if raw.ch_names == good_mags else raw.copy().pick(good_mags)
    cov_real, _ = empirical_band_covariance(raw_r, band, n_jobs=1)
    p_real = float(np.trace(cov_real.data))
    if not np.isfinite(p_real):
        raise ValueError(f"Recording {band} covariance trace must be finite (got {p_real})")
    return float(max((p_real - p_er) / p_er, DEEP_SNR_FLOOR))


def make_trial_grid(
    sfreq: float,
    n_valid_total: int,
    half_len: int,
) -> tuple[np.ndarray, int, int, np.ndarray]:
    """Place non-overlapping 1.0 s trials inside FIR margins of a ``DEEP_SIM_BLOCK_S`` block."""
    expected_n = int(round(DEEP_SIM_BLOCK_S * float(sfreq)))
    if int(n_valid_total) != expected_n:
        raise ValueError(
            f"Simulation block must be {DEEP_SIM_BLOCK_S:g} s ({expected_n} samples at "
            f"{sfreq:g} Hz); got {n_valid_total} samples."
        )
    base_len = int(round(DEEP_TRIAL_HALF_S * sfreq))
    targ_len = base_len
    margin = int(half_len) + int(round(DEEP_TRIAL_MARGIN_EXTRA_S * sfreq))
    step = (int(n_valid_total) - 2 * margin) // DEEP_TRIALS_PER_BLOCK
    if step < base_len + targ_len:
        raise ValueError(
            f"Block length {n_valid_total} samples with margin {margin} cannot fit "
            f"{DEEP_TRIALS_PER_BLOCK} non-overlapping {base_len + targ_len}-sample trials."
        )
    onsets = margin + np.arange(DEEP_TRIALS_PER_BLOCK, dtype=int) * step
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    return onsets, base_len, targ_len, targ_idx


def volume_vector_stc(
    src: mne.SourceSpaces,
    vert_idx: int,
    ori_unit: np.ndarray,
    wave: np.ndarray,
    *,
    tmin: float = 0.0,
    tstep: float,
) -> mne.MixedVectorSourceEstimate | mne.VolVectorSourceEstimate:
    """Build a single-dipole vector source estimate on a volume or mixed source space."""
    ori = np.asarray(ori_unit, dtype=np.float64)
    vec_data = ((ori / float(np.linalg.norm(ori)))[:, None] * wave[None, :])[None, :, :]
    vno = np.array([int(src[-1]["vertno"][int(vert_idx)])], dtype=int)
    empty = np.array([], dtype=int)
    if len(src) == 3:
        return mne.MixedVectorSourceEstimate(
            vec_data,
            vertices=[empty, empty, vno],
            tmin=tmin,
            tstep=tstep,
        )
    return mne.VolVectorSourceEstimate(vec_data, vertices=[vno], tmin=tmin, tstep=tstep)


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
    tukey_alpha = 2.0 * int(round(CTX_TUKEY_RAMP_S * sfreq)) / targ_len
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
    unit_waves = filtered / filtered.std(axis=1, keepdims=True)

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
    return raw_null, float(scale_sim * pre)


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
    """Project one narrowband sine burst through ``M G`` for volume or cortical vertices."""
    sfreq = float(sim_info["sfreq"])
    f0 = 0.5 * sum(BANDS[band])
    moment_am = float(moment_nam) * NAM_TO_AM
    tukey_alpha = min(1.0, 2.0 * int(round(BURST_TUKEY_RAMP_S * sfreq)) / targ_len)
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
        stc = volume_vector_stc(src, vert_idx, ori_unit, wave, tmin=0.0, tstep=1.0 / sfreq)
    return mne.apply_forward_raw(fwd_mag, stc, sim_info, verbose=False)


def reconstruct_narrowband(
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
        w = np.ascontiguousarray(weights, dtype=np.float64)
        sig_t = sig[:, targ_flat]
        zr = np.ascontiguousarray(sig_t.real, dtype=np.float64)
        zi = np.ascontiguousarray(sig_t.imag, dtype=np.float64)
        cov = (zr @ zr.T + zi @ zi.T) / float(sig_t.shape[1])
        row_power = np.sum((w @ cov) * w, axis=1)
        if n_vol > 0:
            n_ctx = w.shape[0] - 3 * n_vol
            full_pow = np.concatenate(
                [row_power[:n_ctx], row_power[n_ctx:].reshape(n_vol, 3).sum(axis=1)]
            )
        else:
            full_pow = row_power
        return {
            "base_power": bp,
            "targ_power": tp,
            "db": power_to_db(tp, bp),
            "full_targ_power": full_pow,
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
    return reconstruct_narrowband(raw_inj, assets, band, onsets, base_len, targ_len), y_sig_band


def _null_block_task(
    task: tuple[int, np.ndarray, bool, np.random.Generator],
    *,
    assets: SubjectRun1Assets,
    w_base: np.ndarray,
    w_targ: np.ndarray,
    band: str,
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
    rec_b = reconstruct_narrowband(raw_b, assets, band, onsets, base_len, targ_len)
    out: dict[str, Any] = {
        "imag_ratio": float(rec_b["lcmv"]["imag_ratio"]),
        "er_rolled": bool(rolled),
        "methods": {
            method: {key: rec_b[method][key] for key in ("base_power", "targ_power", "db")}
            for method in SOURCE_METHODS
        },
    }
    if block_idx == 0:
        out["y_null_0"] = raw_b.get_data()[:, : er_seg.shape[1]].copy()
        out["y_null_0_band"] = rec_b["band_data"]
        out["lcmv_filters_0"] = rec_b["lcmv_filters"]
        out["block0_full"] = {
            method: rec_b[method]["full_targ_power"] for method in SOURCE_METHODS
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
    n_sim = int(round(DEEP_SIM_BLOCK_S * sfreq))
    onsets, base_len, targ_len, targ_idx = make_trial_grid(
        sfreq,
        n_sim,
        half_length(sfreq, band),
    )

    tasks = []
    for block_idx in range(DEEP_NULL_BLOCKS):
        if er_segment_fn is None:
            if (block_idx + 1) * n_sim <= assets.er_clean.shape[1]:
                er_seg = assets.er_clean[:, block_idx * n_sim : (block_idx + 1) * n_sim]
                rolled = False
            else:
                shift = int((block_idx * n_sim) // DEEP_NULL_BLOCKS)
                er_seg = np.roll(assets.er_clean[:, :n_sim], shift, axis=1)
                rolled = True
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
        onsets=onsets,
        base_len=base_len,
        targ_len=targ_len,
    )
    block_results = run_task_batch(tasks, worker, max_workers)

    pooled: dict[str, dict[str, list[np.ndarray]]] = {
        method: {key: [] for key in ("base_power", "targ_power", "db")}
        for method in SOURCE_METHODS
    }
    imag_max = 0.0
    er_rolled = False
    for res in block_results:
        imag_max = max(imag_max, float(res["imag_ratio"]))
        er_rolled = er_rolled or bool(res["er_rolled"])
        for method in SOURCE_METHODS:
            for key in ("base_power", "targ_power", "db"):
                pooled[method][key].append(res["methods"][method][key])

    block0 = block_results[0]
    block0_full = block0["block0_full"]
    null_pooled: dict[str, dict[str, np.ndarray]] = {}
    for method in SOURCE_METHODS:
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
        "targ_idx": targ_idx,
        "y_null_0": block0["y_null_0"],
        "y_null_0_band": block0["y_null_0_band"],
        "lcmv_imag_ratio_max": imag_max,
        "lcmv_filters_0": block0["lcmv_filters_0"],
        "er_rolled": er_rolled,
        "null_pooled": null_pooled,
    }


def resolution_ctf_by_method(
    assets: SubjectRun1Assets,
    lcmv_filters: mne.beamformer.Beamformer,
    target_sets: Mapping[str, Sequence[Sequence[int]]],
) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Compute normalised cortical CTF weights and row energy per method."""
    n_labels = len(assets.labels)
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    specs = (
        ("sloreta", assets.inv, assets.inv["src"]),
        ("lcmv", lcmv_filters, assets.fwd["src"]),
    )
    for method, estimator, src_ref in specs:
        resmat = resolution_matrix(assets.sim_info, estimator, assets.fwd, assets.operator)
        n_cortex = int(src_ref[0]["nuse"] + src_ref[1]["nuse"])
        ctx_ind = assets.avg_mat[:n_labels, :n_cortex].copy()
        ctx_ind.data = np.ones_like(ctx_ind.data)
        method_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for key, targets in target_sets.items():
            index_groups = [np.asarray(group, dtype=int).tolist() for group in targets]
            weights = np.zeros((len(index_groups), n_labels), dtype=np.float64)
            row_energy = np.zeros(len(index_groups), dtype=np.float64)
            for row_i, idx in enumerate(index_groups):
                ctf = mne.minimum_norm.get_cross_talk(
                    resmat,
                    src_ref,
                    idx,
                    mode=None,
                    vector=False,
                    verbose=False,
                )
                raw = np.asarray(
                    ctx_ind @ np.sum(ctf.data[:n_cortex] ** 2, axis=1),
                    dtype=np.float64,
                ).ravel()
                total = float(raw.sum())
                if total <= 0.0:
                    raise ValueError(
                        f"Zero cortical CTF energy for {method} target '{key}' row {row_i}"
                    )
                weights[row_i] = raw / total
                row_energy[row_i] = total
            method_out[key] = (weights, row_energy)
        out[method] = method_out
        del resmat
    return out


def score_null_leakage_gain(
    null_pooled: Mapping[str, Mapping[str, np.ndarray]],
    ctf_weights: Mapping[str, np.ndarray],
    n_ctx_labels: int,
) -> dict[str, dict[str, Any]]:
    """Score cortex-only null deep shifts and CTF-weighted cortical leakage gains per method."""
    summary: dict[str, dict[str, Any]] = {}
    for method in SOURCE_METHODS:
        db_mean = null_pooled[method]["db"].mean(axis=0)
        deep_db = db_mean[n_ctx_labels:]
        ctx_db = db_mean[:n_ctx_labels]
        driver_signed = ctf_weights[method] @ ctx_db
        driver_abs = ctf_weights[method] @ np.abs(ctx_db)
        d_signed = np.abs(driver_signed)
        use_signed = d_signed >= LEAKAGE_GAIN_FLOOR_DB
        used_abs = (~use_signed) & (driver_abs >= LEAKAGE_GAIN_FLOOR_DB)
        is_nan = ~(use_signed | used_abs)
        gain = np.full(deep_db.size, np.nan, dtype=np.float64)
        np.divide(
            np.abs(deep_db),
            np.where(use_signed, d_signed, driver_abs),
            out=gain,
            where=~is_nan,
        )
        summary[method] = {
            "null_db_mean": deep_db.tolist(),
            "null_b0_db_mean": null_pooled[method]["block0_db_mean"][n_ctx_labels:].tolist(),
            "ctx_driver_db": driver_signed.tolist(),
            "leakage_gain": gain.tolist(),
            "used_abs_fallback": used_abs.tolist(),
            "is_nan_denom": is_nan.tolist(),
        }
    return summary


def score_injection(
    null_rec: Mapping[str, Any],
    inj_rec: Mapping[str, Any],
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
    auc_db = float(
        stats.mannwhitneyu(pos_db, neg_db, nan_policy="raise").statistic
        / (pos_db.size * neg_db.size)
    )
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
    benchmark_dir: str | Path | None = None,
) -> SubjectRun1Assets:
    """Load Fast run 1 forward, inverse, parcellation, empty room, and optional band assets."""
    snr_val: float | None = None
    if benchmark_dir is not None:
        if band is None:
            raise ValueError("benchmark_dir requires band to be specified")
        bench_root = require_verified_benchmark_dir(benchmark_dir)
        snr_json = require_file(
            bench_root / "osc" / f"sub-{subject}_proc-{stream}_band-{band}_osc.json",
            purpose=f"narrowband benchmark JSON for SNR lookup ({subject} {stream} {band})",
        )
        snr_val = float(json.loads(snr_json.read_text(encoding="utf-8"))["snr_rec"])

    layout = DerivativeLayout(project.bids_root, task=project.task)
    subjects_dir = Path(project.subjects_dir)
    run_spec = RunSpec(subject=subject, run=DEEP_REF_RUN, condition=FAST_CONDITION)
    raw_real, operator, rank, _ = load_cleaning_map(layout, run_spec, stream)

    fwd_path = require_file(
        layout.forward(subject=subject, run=DEEP_REF_RUN, condition=FAST_CONDITION),
        purpose=f"{subject} {FAST_CONDITION} run {DEEP_REF_RUN} forward",
    )
    inv_path = require_file(
        layout.inverse(
            subject=subject, run=DEEP_REF_RUN, condition=FAST_CONDITION, stream=stream
        ),
        purpose=f"{subject} {FAST_CONDITION} run {DEEP_REF_RUN} {stream} inverse",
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
    fwd_ctx_mag = fwd_mag.copy()
    n_ctx_cols = 3 * int(n_cortex)
    fwd_ctx_mag["src"] = mne.SourceSpaces(
        [fwd_ctx_mag["src"][0].copy(), fwd_ctx_mag["src"][1].copy()]
    )
    fwd_ctx_mag["nsource"] = int(n_cortex)
    fwd_ctx_mag["source_rr"] = fwd_ctx_mag["source_rr"][:n_cortex].copy()
    fwd_ctx_mag["source_nn"] = fwd_ctx_mag["source_nn"][:n_ctx_cols].copy()
    fwd_ctx_mag["sol"]["data"] = fwd_ctx_mag["sol"]["data"][:, :n_ctx_cols].copy()
    fwd_ctx_mag["sol"]["ncol"] = n_ctx_cols
    fwd_ctx_mag["_orig_sol"] = fwd_ctx_mag["_orig_sol"][:, :n_ctx_cols].copy()

    anatomy = fwd["src"][0]["subject_his_id"]
    labels = hcp_labels(anatomy, subjects_dir)
    structures = deep_structures(fwd["src"], subjects_dir)
    avg_mat, _ = averaging_matrix(fwd["src"], labels, structures)
    er_path, _ = nearest_emptyroom(project.bids_root, subject)
    er_raw_pre, _ = preprocess_emptyroom(er_path)
    er_mag = er_raw_pre.get_data(picks=mag_names).astype(np.float64, copy=False)
    er_clean = np.ascontiguousarray(operator @ er_mag, dtype=np.float64)

    noise_cov_path: Path | None = None
    band_noise_cov: mne.Covariance | None = None
    er_band_power: float | None = None
    if band is not None:
        noise_cov_path = require_file(
            layout.band_noise_cov(subject=subject, band=band),
            purpose=f"{subject} {band} band noise covariance",
        )
        band_noise_cov = mne.read_cov(noise_cov_path, verbose=False)
        er_raw = mne.io.RawArray(er_clean, sim_info.copy(), verbose=False)
        cov_er, _ = empirical_band_covariance(er_raw, band, n_jobs=1)
        er_band_power = float(np.trace(cov_er.data))
        if not np.isfinite(er_band_power) or er_band_power <= 0.0:
            raise ValueError(
                f"Empty-room {band} covariance trace must be positive (got {er_band_power})"
            )
        if snr_val is None:
            snr_val = recorded_band_snr(raw_real, er_band_power, band)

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
        er_band_power=er_band_power,
    )


def run_gamma_map_evoked(
    evoked: mne.EvokedArray,
    fwd_clean: mne.Forward,
    noise_cov: mne.Covariance,
    rank: int,
    alpha: float,
    vol_to_struct: np.ndarray,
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
            noise_cov,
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
    struct_ids = vol_to_struct[vol_idx]
    assigned = struct_ids >= 0
    struct_energies = np.bincount(
        struct_ids[assigned],
        weights=vert_energy[n_act_ctx:][assigned],
        minlength=len(VOLUME_LABELS),
    ).astype(np.float64, copy=False)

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


def simulate_evoked_nulls(
    assets: SubjectRun1Assets,
    subject: str,
    stream: str,
) -> tuple[dict[str, mne.EvokedArray], int, int]:
    """Build RMS-matched cortex-only null evokeds per response hand and return ``n_seg``."""
    erp_path = require_file(
        assets.layout.evoked(
            subject=subject,
            stream=stream,
            lock=DEFAULT_FIT_LOCK,
            space=PARCELLATION,
        ),
        purpose=f"{subject} {stream} {DEFAULT_FIT_LOCK} {PARCELLATION} ERP",
    )
    n_parcels = len(assets.labels)
    with h5py.File(erp_path, "r") as handle:
        conditions = list(handle["conditions"].asstr()[:])
        n_trials = np.asarray(handle["n_trials"][:], dtype=np.float64)
        times = np.asarray(handle["times"][:], dtype=np.float64)
        t_mask = window_mask(times, DEEP_EVOKED_WINDOW_S, tol=TIME_MATCH_ATOL)
        t_win = times[t_mask]
        erp_all = np.asarray(handle["erp"][:, :n_parcels, :], dtype=np.float64)[:, :, t_mask]

    ev_sens_path = require_file(
        assets.layout.evoked_sensors(
            subject=subject,
            run=DEEP_REF_RUN,
            condition=FAST_CONDITION,
            stream=stream,
            lock=DEFAULT_FIT_LOCK,
        ),
        purpose=f"{subject} {stream} {FAST_CONDITION} run {DEEP_REF_RUN} sensor evokeds",
    )
    sens_evokeds = mne.read_evokeds(ev_sens_path, verbose=False)

    label_n_verts: list[int] = []
    for label in assets.labels:
        src_hemi = assets.fwd_ctx_mag["src"][0 if label.hemi == "lh" else 1]
        n_vert = int(np.isin(src_hemi["vertno"], label.vertices).sum())
        if n_vert == 0:
            raise ValueError(f"Cortical label '{label.name}' has 0 vertices in source space")
        label_n_verts.append(n_vert)

    sfreq = float(assets.sim_info["sfreq"])
    n_win = int(t_win.size)
    n_seg = min(DEEP_EVOKED_MAX_SEGMENTS, int(assets.er_clean.shape[1]) // n_win)
    er_avg = (
        assets.er_clean[:, : n_seg * n_win]
        .reshape(assets.er_clean.shape[0], n_seg, n_win)
        .mean(axis=1)
    )
    rms_er = float(np.sqrt(np.mean(er_avg * er_avg)))

    ev_null_by_hand: dict[str, mne.EvokedArray] = {}
    evoked_floor_hits = 0
    for hand in SIDE_LABELS:
        cond_idx = [i for i, c in enumerate(conditions) if c.endswith(f"-{hand}")]
        weights = n_trials[cond_idx]
        keep = weights > 0.0
        if not np.any(keep):
            raise ValueError(f"No conditions with positive trial count in {erp_path}")
        erp_keep = erp_all[cond_idx][keep]
        if not np.all(np.isfinite(erp_keep)):
            raise ValueError(
                f"Non-finite cortical values in positive-weight conditions in {erp_path}"
            )
        ctx_erp = np.average(erp_keep, axis=0, weights=weights[keep])
        ctx_erp = ctx_erp * (NAM_TO_AM / float(np.max(np.abs(ctx_erp))))
        scaled_rows = [ctx_erp[idx] / float(n_v) for idx, n_v in enumerate(label_n_verts)]
        stc_ctx = mne.simulation.simulate_stc(
            assets.fwd_ctx_mag["src"],
            assets.labels,
            np.vstack(scaled_rows),
            tmin=float(t_win[0]),
            tstep=1.0 / sfreq,
        )
        ev_ctx = mne.simulation.simulate_evoked(
            assets.fwd_ctx_mag,
            stc_ctx,
            assets.sim_info,
            cov=None,
            verbose=False,
        )
        ctx_data = ev_ctx.data[:, :n_win].astype(np.float64, copy=True)

        matched = [
            ev.copy()
            .pick(list(assets.sim_info["ch_names"]))
            .crop(tmin=float(t_win[0]), tmax=float(t_win[-1]))
            for ev in sens_evokeds
            if ev.comment.endswith(f"-{hand}")
        ]
        if not matched:
            raise ValueError(
                f"No {hand}-hand {DEFAULT_FIT_LOCK}-lock sensor evokeds found in {ev_sens_path}"
            )
        avg_real = mne.combine_evoked(matched, weights="nave")
        real_rms = float(np.sqrt(np.mean(avg_real.data * avg_real.data)))
        rms_ctx = float(np.sqrt(np.mean(ctx_data * ctx_data)))
        excess_var = real_rms * real_rms - rms_er * rms_er
        floor_var = DEEP_EVOKED_VAR_FLOOR_FRAC * real_rms * real_rms
        evoked_floor_hits += int(excess_var < floor_var)
        scale = float(np.sqrt(max(excess_var, floor_var)) / rms_ctx)
        ev_null_by_hand[hand] = mne.EvokedArray(
            scale * ctx_data + er_avg,
            assets.sim_info.copy(),
            tmin=float(t_win[0]),
            nave=int(n_seg),
            comment=f"null-{hand}",
            verbose=False,
        )
    return ev_null_by_hand, n_seg, evoked_floor_hits
