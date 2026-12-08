"""Closed-loop deep-source validation (V1-V4) and V5 buried/medial cortex controls.

Implements the frozen simulation validation protocol in ``DEEP_ANALYSIS_SPEC.md``
(§3 and §5) while keeping every validation statistic strictly blind (§6):
all numerical arrays are stored silently inside HDF5, and JSON sidecars and
logs record only technical integrity counters (file counts, NaN/Inf, SNR,
wall time, and provenance).
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import mne
import numpy as np

from meg_tokens.core import ProjectConfig, WorkflowResult
from meg_tokens.io import require_file
from meg_tokens.meg.band_power import _filter_kwargs, half_length
from meg_tokens.meg.sources import VOLUME_LABELS, provenance_metadata, resolution_matrix
from meg_tokens.workflows.deep_validation import (
    ALL_SUBJECTS,
    BENCHMARK_MOMENT_NAM,
    DEEP_VAL_BANDS,
    DEFAULT_N_NULL_BLOCKS,
    DEFAULT_N_TRIALS_PER_BLOCK,
    _atomic_write_hdf5,
    _atomic_write_json,
    _child_rng,
    _emptyroom_block_segment,
    _load_subject_run1_assets,
    _OSC_METHODS,
    _random_unit_vector,
    _roc_auc,
    _simulate_single_cortex_vertex_raw,
    cortical_task_weights,
    make_trial_grid,
    reconstruct_oscillatory,
    select_deep_dipole,
    simulate_cortical_null_raw,
    simulate_deep_injection_raw,
)

DEFAULT_CLOSED_LOOP_SEED: int = 20261207
DEFAULT_R_LEAK: int = 5
CLOSED_LOOP_MOMENTS_NAM: tuple[float, ...] = (20.0, 40.0)

MERGED_DEEP_UNITS: dict[str, tuple[str, ...]] = {
    "Left-Striatum-Pallidum": ("Left-Pallidum", "Left-Caudate", "Left-Putamen"),
    "Right-Striatum-Pallidum": ("Right-Pallidum", "Right-Caudate", "Right-Putamen"),
}
DEEP_UNITS: tuple[str, ...] = VOLUME_LABELS + tuple(MERGED_DEEP_UNITS.keys())
_MERGED_MEMBER_INDICES: tuple[tuple[int, ...], ...] = tuple(
    tuple(VOLUME_LABELS.index(member) for member in members)
    for members in MERGED_DEEP_UNITS.values()
)

CLOSED_LOOP_TIERS: dict[str, dict[str, Any]] = {
    "canary": {
        "n_null_blocks": 1,
        "injections": (("Right-Cerebellum-Cortex", 20.0),),
    },
    "tier1d": {
        "n_null_blocks": 5,
        "injections": (
            ("Left-Cerebellum-Cortex", 20.0),
            ("Left-Cerebellum-Cortex", 40.0),
            ("Right-Cerebellum-Cortex", 20.0),
            ("Right-Cerebellum-Cortex", 40.0),
        ),
    },
    "tier2b": {
        "n_null_blocks": 5,
        "injections": (
            ("Left-Cerebellum-Cortex", 20.0),
            ("Left-Cerebellum-Cortex", 40.0),
            ("Right-Cerebellum-Cortex", 20.0),
            ("Right-Cerebellum-Cortex", 40.0),
            ("Left-Striatum-Pallidum", 20.0),
            ("Left-Striatum-Pallidum", 40.0),
            ("Right-Striatum-Pallidum", 20.0),
            ("Right-Striatum-Pallidum", 40.0),
            ("Brain-Stem", 20.0),
            ("Brain-Stem", 40.0),
        ),
    },
    "tier2b_addon": {
        "n_null_blocks": 0,
        "injections": (
            ("Left-Striatum-Pallidum", 20.0),
            ("Left-Striatum-Pallidum", 40.0),
            ("Right-Striatum-Pallidum", 20.0),
            ("Right-Striatum-Pallidum", 40.0),
            ("Brain-Stem", 20.0),
            ("Brain-Stem", 40.0),
        ),
    },
}

# Frozen V5 parcel sets (DEEP_ANALYSIS_SPEC.md §1.2 & §5).
V5_INSULA_CODES: tuple[str, ...] = ("AVI", "AAIC", "MI")
V5_OPERCULAR_LID_CODES: tuple[str, ...] = (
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
V5_MEDIAL_ROI_CODES: tuple[str, ...] = ("8BM", "SCEF", "24dv", "p24pr")
V5_MEDIAL_NEIGHBOUR_CODES: tuple[str, ...] = ("6ma", "24dd", "a24pr", "p32pr")
V5_MEDIAL_ALL_CODES: tuple[str, ...] = V5_MEDIAL_ROI_CODES + V5_MEDIAL_NEIGHBOUR_CODES

# Strict allowlists for blind JSON sidecars (no surplus, FPR, AUC, DLE, or power).
BLIND_CLOSED_LOOP_JSON_KEYS: frozenset[str] = frozenset(
    {
        "subject",
        "stream",
        "band",
        "tier",
        "seed",
        "snr_rec",
        "snr_source",
        "n_null_blocks",
        "r_leak",
        "n_injections",
        "n_recons",
        "n_trials_per_block",
        "n_deep_units",
        "n_sim",
        "n_er_samples",
        "sfreq",
        "rank",
        "n_nan",
        "n_inf",
        "lcmv_imag_ratio_max",
        "wall_s",
        "h5_file",
        "commit",
        "git_commit",
        "git_dirty",
        "mne_version",
    }
)

BLIND_V5_JSON_KEYS: frozenset[str] = frozenset(
    {
        "subject",
        "stream",
        "band",
        "mode",
        "canary",
        "moment_nam",
        "seed",
        "snr_rec",
        "snr_source",
        "rank",
        "sfreq",
        "n_sim",
        "n_trials",
        "n_recons",
        "n_injections",
        "n_nan",
        "n_inf",
        "lcmv_imag_ratio_max",
        "wall_s",
        "h5_file",
        "commit",
        "git_commit",
        "git_dirty",
        "mne_version",
    }
)


def _count_nonfinite(arrays: Sequence[np.ndarray]) -> tuple[int, int]:
    """Count total NaN and Inf elements across floating-point arrays."""
    n_nan = 0
    n_inf = 0
    for arr in arrays:
        a = np.asarray(arr)
        if np.issubdtype(a.dtype, np.floating):
            n_nan += int(np.isnan(a).sum())
            n_inf += int(np.isinf(a).sum())
    return n_nan, n_inf


def _load_assets_with_optional_cp4_snr(
    project: ProjectConfig,
    subject: str,
    stream: str,
    band: str,
    cp4_dir: str | Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Load Run 1 assets, optionally reusing ``snr_rec`` from Checkpoint 4 ``osc/*.json``."""
    snr_from_cp4: float | None = None
    if cp4_dir is not None:
        osc_json = (
            Path(cp4_dir)
            / "osc"
            / f"sub-{subject}_proc-{stream}_band-{band}_osc.json"
        )
        if osc_json.is_file():
            try:
                payload = json.loads(osc_json.read_text(encoding="utf-8"))
                raw_snr = payload.get("snr_rec")
                if raw_snr is not None and np.isfinite(float(raw_snr)) and float(raw_snr) > 0:
                    snr_from_cp4 = float(raw_snr)
            except (OSError, ValueError, TypeError):
                snr_from_cp4 = None

    if snr_from_cp4 is not None:
        assets = _load_subject_run1_assets(project, subject, stream, band=None)
        layout = assets["layout"]
        noise_cov_path = require_file(
            layout.band_noise_cov(subject=subject, band=band),
            purpose=f"{subject} {band} band noise covariance",
        )
        assets["noise_cov_path"] = noise_cov_path
        assets["band_noise_cov"] = mne.read_cov(noise_cov_path, verbose=False)
        assets["snr_rec"] = snr_from_cp4
        return assets, "osc_json"

    assets = _load_subject_run1_assets(project, subject, stream, band=band)
    return assets, "computed"


# ---------------------------------------------------------------------------
# Closed-loop validation (V1-V4)
# ---------------------------------------------------------------------------


def estimate_cortical_weights(
    base_power_ctx: np.ndarray,
    targ_power_ctx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive closed-loop cortical amplitude weights from reconstructed powers.

    Mirrors ``cortical_task_weights``: averages finite per-trial powers per
    cortical parcel, floors at ``0.0``, and takes ``sqrt``. Preserves shared
    base/target amplitude scaling prior to global ``snr_rec`` rescaling.
    """
    base = np.asarray(base_power_ctx, dtype=np.float64)
    targ = np.asarray(targ_power_ctx, dtype=np.float64)
    if base.ndim != 2 or targ.ndim != 2 or base.shape != targ.shape:
        raise ValueError(
            "Expected matching 2D (n_trials, n_ctx) arrays; "
            f"got base={base.shape}, targ={targ.shape}."
        )
    if base.shape[0] == 0 or base.shape[1] == 0:
        raise ValueError(f"Cortical power arrays must be non-empty; got {base.shape}.")

    def _amp(power: np.ndarray) -> np.ndarray:
        valid = np.isfinite(power)
        counts = valid.sum(axis=0)
        mean_pow = np.zeros(power.shape[1], dtype=np.float64)
        np.divide(
            np.where(valid, power, 0.0).sum(axis=0),
            counts,
            out=mean_pow,
            where=counts > 0,
        )
        return np.sqrt(np.maximum(mean_pow, 0.0))

    return _amp(base), _amp(targ)


def extract_deep_unit_metrics(
    base_power: np.ndarray,
    targ_power: np.ndarray,
    n_ctx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-trial base power, target power, and dB for all 19 deep units.

    Units ``0:17`` are canonical ``VOLUME_LABELS``; units ``17:19`` are merged
    ``Left-Striatum-Pallidum`` and ``Right-Striatum-Pallidum`` formed by summing
    member linear powers before converting to dB.
    """
    base_arr = np.asarray(base_power, dtype=np.float64)
    targ_arr = np.asarray(targ_power, dtype=np.float64)
    if base_arr.ndim != 2 or targ_arr.ndim != 2 or base_arr.shape != targ_arr.shape:
        raise ValueError(
            f"Expected matching 2D power arrays; got {base_arr.shape}, {targ_arr.shape}."
        )
    base_17 = base_arr[:, n_ctx:]
    targ_17 = targ_arr[:, n_ctx:]
    if base_17.shape[1] != len(VOLUME_LABELS):
        raise ValueError(
            f"Expected {len(VOLUME_LABELS)} deep columns after n_ctx={n_ctx}; "
            f"got {base_17.shape[1]}."
        )
    merged_base = np.column_stack(
        [base_17[:, list(idx)].sum(axis=1) for idx in _MERGED_MEMBER_INDICES]
    )
    merged_targ = np.column_stack(
        [targ_17[:, list(idx)].sum(axis=1) for idx in _MERGED_MEMBER_INDICES]
    )
    unit_base = np.hstack([base_17, merged_base])
    unit_targ = np.hstack([targ_17, merged_targ])
    unit_db = 10.0 * np.log10(
        np.maximum(unit_targ, 1e-300) / np.maximum(unit_base, 1e-300)
    )
    return unit_base, unit_targ, unit_db


def deep_unit_structures(structures: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Extend the 17 ``VOLUME_LABELS`` index map with merged striatopallidal unions."""
    out: dict[str, np.ndarray] = {
        name: np.asarray(structures[name], dtype=int) for name in VOLUME_LABELS
    }
    for unit_name, members in MERGED_DEEP_UNITS.items():
        out[unit_name] = np.unique(
            np.concatenate([out[member] for member in members])
        ).astype(int)
    return out


def er_segment_at_shift(
    er_clean: np.ndarray,
    n_sim: int,
    shift: int,
    *,
    crossfade_samples: int = 0,
) -> np.ndarray:
    """Extract ``(n_ch, n_sim)`` starting at ``shift % n_er`` across ``er_clean``.

    When the slice wraps past the end of ``er_clean`` and ``crossfade_samples > 0``
    fits inside ``n_er - n_sim``, applies a constant-power cosine/sine crossfade
    at the wrap seam so no broadband step discontinuity rings through FIR filters.
    """
    n_er = int(er_clean.shape[1])
    if n_sim > n_er:
        raise ValueError(f"n_sim ({n_sim}) exceeds empty-room length ({n_er}).")
    start = int(shift) % n_er
    end = start + n_sim
    if end <= n_er:
        return np.ascontiguousarray(er_clean[:, start:end], dtype=np.float64)
    tail_len = n_er - start
    head_len = end - n_er
    cf = min(int(crossfade_samples), tail_len, n_er - n_sim)
    if cf > 0 and head_len + cf <= n_er:
        theta = np.linspace(0.0, 0.5 * np.pi, cf, dtype=np.float64)
        seam = (
            np.cos(theta)[None, :] * er_clean[:, n_er - cf : n_er]
            + np.sin(theta)[None, :] * er_clean[:, :cf]
        )
        parts = [
            er_clean[:, start : n_er - cf],
            seam,
            er_clean[:, cf : head_len + cf],
        ]
        return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.float64)
    return np.ascontiguousarray(
        np.concatenate([er_clean[:, start:], er_clean[:, :head_len]], axis=1),
        dtype=np.float64,
    )


def closed_loop_null_shifts(
    n_er: int,
    block_idx: int,
    n_null_blocks: int,
    r_leak: int,
    *,
    n_sim: int | None = None,
    min_nonwrap_sep: int = 3000,
) -> tuple[int, list[int]]:
    """Return decorrelated ``(obs_shift, leak_shifts)`` for one closed-loop null block.

    Uses contiguous non-wrapping starts in ``[0, n_er - n_sim]`` whenever the
    empty-room slack accommodates at least ``min_nonwrap_sep`` samples between
    the observed segment and each leakage realisation; otherwise falls back to
    evenly spaced cyclic shifts across ``[0, n_er)``.
    """
    k_ref = max(int(n_null_blocks), DEFAULT_N_NULL_BLOCKS)
    n_slots = 1 + int(r_leak)
    if n_sim is not None and (int(n_er) - int(n_sim)) >= n_slots * int(min_nonwrap_sep):
        slack = int(n_er) - int(n_sim)
        band_w = slack // n_slots
        offset = (int(block_idx) * band_w) // k_ref
        obs_shift = offset
        leak_shifts = [offset + (r + 1) * band_w for r in range(int(r_leak))]
        return obs_shift, leak_shifts
    step_r = max(int(n_er) // n_slots, 1)
    obs_shift = (int(block_idx) * int(n_er)) // k_ref
    leak_shifts = [
        (obs_shift + (r + 1) * step_r) % int(n_er) for r in range(int(r_leak))
    ]
    return obs_shift, leak_shifts


def closed_loop_injection_leak_shifts(
    n_er: int,
    r_leak: int,
    rng: np.random.Generator,
    *,
    n_sim: int | None = None,
    min_nonwrap_sep: int = 3000,
) -> list[int]:
    """Return ``r_leak`` empty-room shifts separated from Block 0 (shift 0) and each other."""
    n_slots = 1 + int(r_leak)
    if n_sim is not None and (int(n_er) - int(n_sim)) >= n_slots * int(min_nonwrap_sep):
        slack = int(n_er) - int(n_sim)
        band_w = slack // n_slots
        max_jitter = max(band_w // 4, 0)
        jitter = int(rng.integers(0, max_jitter + 1)) if max_jitter > 0 else 0
        return [(r + 1) * band_w + jitter for r in range(int(r_leak))]
    step_r = max(int(n_er) // n_slots, 1)
    max_jitter = step_r // 4
    jitter = (
        int(rng.integers(-max_jitter, max_jitter + 1)) if max_jitter > 0 else 0
    )
    return [((r + 1) * step_r + jitter) % int(n_er) for r in range(int(r_leak))]


def run_closed_loop_recording(
    raw_obs: mne.io.BaseRaw,
    *,
    band: str,
    sim_info: mne.Info,
    fwd: mne.Forward,
    fwd_ctx_mag: mne.Forward,
    labels: list[mne.Label],
    inv_names: list[str],
    k_inv: np.ndarray,
    n_vol: int,
    band_noise_cov: mne.Covariance,
    operator: np.ndarray,
    rank: int,
    avg_mat: Any,
    er_clean: np.ndarray,
    snr_rec: float,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    leak_er_shifts: Sequence[int],
    leak_rngs: Sequence[np.random.Generator],
) -> dict[str, Any]:
    """Run one 3-step closed-loop validation recording (``1 + R`` reconstructions).

    By construction this function does not accept ground-truth cortical weights:
    step 2 derives ``(w_base_hat, w_targ_hat)`` strictly from step 1's sLORETA
    cortical (``0:n_ctx``) estimates, then step 3 simulates ``R`` cortex-only
    leakage realisations from those estimated envelopes.
    """
    r_leak = len(leak_rngs)
    if len(leak_er_shifts) != r_leak or r_leak < 1:
        raise ValueError(
            f"leak_er_shifts ({len(leak_er_shifts)}) and leak_rngs ({r_leak}) "
            "must have equal length >= 1."
        )
    n_ctx = len(labels)
    n_sim = int(raw_obs.n_times)

    # Step 1: reconstruct validation recording (sLORETA + refitted band LCMV).
    rec_obs = reconstruct_oscillatory(
        raw_obs,
        band,
        inv_names,
        k_inv,
        n_vol,
        fwd,
        band_noise_cov,
        operator,
        rank,
        avg_mat,
        onsets,
        base_len,
        targ_len,
    )
    imag_max = float(rec_obs["lcmv"]["imag_ratio"])

    # Step 2: derive condition envelopes strictly from step 1's sLORETA cortex.
    w_base_hat, w_targ_hat = estimate_cortical_weights(
        rec_obs["sloreta"]["base_power"][:, :n_ctx],
        rec_obs["sloreta"]["targ_power"][:, :n_ctx],
    )

    n_trials = int(len(onsets))
    n_units = len(DEEP_UNITS)
    method_out: dict[str, dict[str, np.ndarray]] = {}
    for m in _OSC_METHODS:
        obs_base, obs_targ, obs_db = extract_deep_unit_metrics(
            rec_obs[m]["base_power"], rec_obs[m]["targ_power"], n_ctx
        )
        method_out[m] = {
            "obs_base_power": obs_base,
            "obs_targ_power": obs_targ,
            "obs_db": obs_db,
            "obs_db_mean": obs_db.mean(axis=0),
            "obs_ctx_db_mean": rec_obs[m]["db"][:, :n_ctx].mean(axis=0),
            "leak_base_power": np.empty((r_leak, n_trials, n_units), dtype=np.float64),
            "leak_targ_power": np.empty((r_leak, n_trials, n_units), dtype=np.float64),
            "leak_db": np.empty((r_leak, n_trials, n_units), dtype=np.float64),
            "leak_db_mean": np.empty((r_leak, n_units), dtype=np.float64),
            "leak_ctx_db_mean": np.empty((r_leak, n_ctx), dtype=np.float64),
        }
    del rec_obs

    # Step 3: simulate R independent closed-loop leakage realisations and invert.
    crossfade = max(int(round(0.05 * float(sim_info["sfreq"]))), 0)
    scale_ctx_leak = np.empty(r_leak, dtype=np.float64)
    for r in range(r_leak):
        er_seg_r = er_segment_at_shift(
            er_clean, n_sim, int(leak_er_shifts[r]), crossfade_samples=crossfade
        )
        raw_leak_r, scale_r = simulate_cortical_null_raw(
            sim_info,
            fwd_ctx_mag,
            labels,
            w_base_hat,
            w_targ_hat,
            er_seg_r,
            snr_rec,
            band,
            onsets,
            base_len,
            targ_len,
            leak_rngs[r],
        )
        scale_ctx_leak[r] = float(scale_r)
        rec_leak_r = reconstruct_oscillatory(
            raw_leak_r,
            band,
            inv_names,
            k_inv,
            n_vol,
            fwd,
            band_noise_cov,
            operator,
            rank,
            avg_mat,
            onsets,
            base_len,
            targ_len,
        )
        imag_max = max(imag_max, float(rec_leak_r["lcmv"]["imag_ratio"]))
        for m in _OSC_METHODS:
            lb, lt, ldb = extract_deep_unit_metrics(
                rec_leak_r[m]["base_power"], rec_leak_r[m]["targ_power"], n_ctx
            )
            method_out[m]["leak_base_power"][r] = lb
            method_out[m]["leak_targ_power"][r] = lt
            method_out[m]["leak_db"][r] = ldb
            method_out[m]["leak_db_mean"][r] = ldb.mean(axis=0)
            method_out[m]["leak_ctx_db_mean"][r] = rec_leak_r[m]["db"][:, :n_ctx].mean(
                axis=0
            )
        del raw_leak_r, rec_leak_r

    for m in _OSC_METHODS:
        leak_means = method_out[m]["leak_db_mean"]
        method_out[m]["surplus_db"] = (
            method_out[m]["obs_db_mean"] - leak_means.mean(axis=0)
        )
        method_out[m]["leak_db_sd"] = (
            leak_means.std(axis=0, ddof=1)
            if r_leak > 1
            else np.zeros(n_units, dtype=np.float64)
        )

    return {
        "w_base_hat": w_base_hat,
        "w_targ_hat": w_targ_hat,
        "scale_ctx_leak": scale_ctx_leak,
        "lcmv_imag_ratio_max": imag_max,
        "methods": method_out,
    }


def run_closed_loop_subject_band(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    tier: str = "tier1d",
    r_leak: int = DEFAULT_R_LEAK,
    seed: int = DEFAULT_CLOSED_LOOP_SEED,
    cp4_dir: str | Path | None = None,
) -> WorkflowResult:
    """Run blind closed-loop validation (V1-V4) for one ``(subject, stream, band)``."""
    if band not in DEEP_VAL_BANDS:
        raise ValueError(f"Unknown band {band!r}; expected one of {DEEP_VAL_BANDS}.")
    if tier not in CLOSED_LOOP_TIERS:
        raise ValueError(
            f"Unknown tier {tier!r}; expected one of {tuple(CLOSED_LOOP_TIERS)}."
        )
    if int(r_leak) < 1:
        raise ValueError(f"r_leak must be >= 1; got {r_leak}.")

    t0 = time.monotonic()
    spec = CLOSED_LOOP_TIERS[tier]
    n_null_blocks = int(spec["n_null_blocks"])
    injections: tuple[tuple[str, float], ...] = spec["injections"]

    assets, snr_source = _load_assets_with_optional_cp4_snr(
        project, subject, stream, band, cp4_dir=cp4_dir
    )
    layout = assets["layout"]
    fwd = assets["fwd"]
    fwd_clean = assets["fwd_clean"]
    fwd_ctx_mag = assets["fwd_ctx_mag"]
    inv_names = assets["inv_names"]
    k_inv = assets["k_inv"]
    n_vol = int(assets["n_vol"])
    sim_info = assets["sim_info"]
    labels = assets["labels"]
    structures = assets["structures"]
    avg_mat = assets["avg_mat"]
    er_clean = assets["er_clean"]
    band_noise_cov = assets["band_noise_cov"]
    operator = assets["operator"]
    rank = int(assets["rank"])
    snr_rec = float(assets["snr_rec"])
    sfreq = float(sim_info["sfreq"])
    del assets["raw_real"], assets["er_clean_raw"]

    w_base_true, w_targ_true = cortical_task_weights(layout, subject, stream, band)
    n_er = int(er_clean.shape[1])
    n_sim = min(int(round(64.0 * sfreq)), n_er)
    hl = half_length(sfreq, band)
    onsets, base_len, targ_len = make_trial_grid(
        sfreq, n_sim, hl, DEFAULT_N_TRIALS_PER_BLOCK
    )
    n_trials = int(len(onsets))
    n_ctx = len(labels)
    n_units = len(DEEP_UNITS)
    r_leak_int = int(r_leak)

    common_kwargs: dict[str, Any] = {
        "band": band,
        "sim_info": sim_info,
        "fwd": fwd,
        "fwd_ctx_mag": fwd_ctx_mag,
        "labels": labels,
        "inv_names": inv_names,
        "k_inv": k_inv,
        "n_vol": n_vol,
        "band_noise_cov": band_noise_cov,
        "operator": operator,
        "rank": rank,
        "avg_mat": avg_mat,
        "er_clean": er_clean,
        "snr_rec": snr_rec,
        "onsets": onsets,
        "base_len": base_len,
        "targ_len": targ_len,
    }

    imag_max = 0.0
    y_null_0: np.ndarray | None = None

    # Null recordings (V1 / V2).
    null_w_base_hat = np.empty((n_null_blocks, n_ctx), dtype=np.float64)
    null_w_targ_hat = np.empty((n_null_blocks, n_ctx), dtype=np.float64)
    null_scale_obs = np.empty(n_null_blocks, dtype=np.float64)
    null_scale_leak = np.empty((n_null_blocks, r_leak_int), dtype=np.float64)
    null_methods = _alloc_closed_loop_store(n_null_blocks, r_leak_int, n_trials, n_units, n_ctx)

    crossfade = max(int(round(0.05 * sfreq)), 0)
    for b in range(n_null_blocks):
        obs_shift, leak_shifts = closed_loop_null_shifts(
            n_er, b, n_null_blocks, r_leak_int, n_sim=n_sim
        )
        er_seg_b = er_segment_at_shift(
            er_clean, n_sim, obs_shift, crossfade_samples=crossfade
        )
        raw_null_b, scale_b = simulate_cortical_null_raw(
            sim_info,
            fwd_ctx_mag,
            labels,
            w_base_true,
            w_targ_true,
            er_seg_b,
            snr_rec,
            band,
            onsets,
            base_len,
            targ_len,
            _child_rng(seed, subject, stream, band, "cl_null_obs", int(b)),
        )
        if b == 0:
            y_null_0 = raw_null_b.get_data()[:, :n_sim].copy()
        null_scale_obs[b] = float(scale_b)
        leak_rngs = [
            _child_rng(seed, subject, stream, band, "cl_null_leak", int(b), int(r))
            for r in range(r_leak_int)
        ]
        res_b = run_closed_loop_recording(
            raw_null_b,
            leak_er_shifts=leak_shifts,
            leak_rngs=leak_rngs,
            **common_kwargs,
        )
        null_w_base_hat[b] = res_b["w_base_hat"]
        null_w_targ_hat[b] = res_b["w_targ_hat"]
        null_scale_leak[b] = res_b["scale_ctx_leak"]
        imag_max = max(imag_max, float(res_b["lcmv_imag_ratio_max"]))
        _store_closed_loop_entry(null_methods, b, res_b["methods"])
        del raw_null_b, res_b

    if y_null_0 is None and injections:
        obs_shift0, _ = closed_loop_null_shifts(
            n_er, 0, DEFAULT_N_NULL_BLOCKS, r_leak_int, n_sim=n_sim
        )
        raw_null_0, _ = simulate_cortical_null_raw(
            sim_info,
            fwd_ctx_mag,
            labels,
            w_base_true,
            w_targ_true,
            er_segment_at_shift(er_clean, n_sim, obs_shift0, crossfade_samples=crossfade),
            snr_rec,
            band,
            onsets,
            base_len,
            targ_len,
            _child_rng(seed, subject, stream, band, "cl_null_obs", 0),
        )
        y_null_0 = raw_null_0.get_data()[:, :n_sim].copy()
        del raw_null_0

    # Injected recordings (V3 / V4).
    n_inj = len(injections)
    unit_structs = deep_unit_structures(structures)
    inj_unit_names: list[str] = []
    inj_unit_indices = np.empty(n_inj, dtype=np.int64)
    inj_moments = np.empty(n_inj, dtype=np.float64)
    inj_verts = np.empty(n_inj, dtype=np.int64)
    inj_pos = np.empty((n_inj, 3), dtype=np.float64)
    inj_ori = np.empty((n_inj, 3), dtype=np.float64)
    inj_w_base_hat = np.empty((n_inj, n_ctx), dtype=np.float64)
    inj_w_targ_hat = np.empty((n_inj, n_ctx), dtype=np.float64)
    inj_scale_leak = np.empty((n_inj, r_leak_int), dtype=np.float64)
    inj_methods = _alloc_closed_loop_store(n_inj, r_leak_int, n_trials, n_units, n_ctx)

    ori_cache: dict[str, np.ndarray] = {}
    dipole_cache: dict[str, tuple[int, np.ndarray]] = {}
    for j, (unit_name, moment_nam) in enumerate(injections):
        if unit_name not in dipole_cache:
            dipole_cache[unit_name] = select_deep_dipole(
                fwd, unit_structs, unit_name, locus="centroid"
            )
            ori_cache[unit_name] = _random_unit_vector(
                _child_rng(seed, subject, stream, band, "cl_inj_ori", unit_name)
            )
        vert_in_vol, pos_head_m = dipole_cache[unit_name]
        ori_unit = ori_cache[unit_name]

        raw_deep, _ = simulate_deep_injection_raw(
            sim_info,
            fwd_clean,
            vert_in_vol,
            ori_unit,
            float(moment_nam),
            band,
            n_sim,
            onsets,
            base_len,
            targ_len,
            _child_rng(
                seed, subject, stream, band, "cl_inj_wave", unit_name, float(moment_nam)
            ),
        )
        assert y_null_0 is not None
        raw_inj = mne.io.RawArray(
            y_null_0 + raw_deep.get_data()[:, :n_sim], sim_info.copy(), verbose=False
        )
        del raw_deep

        leak_shifts = closed_loop_injection_leak_shifts(
            n_er,
            r_leak_int,
            _child_rng(
                seed,
                subject,
                stream,
                band,
                "cl_inj_er_shift",
                unit_name,
                float(moment_nam),
            ),
            n_sim=n_sim,
        )
        leak_rngs = [
            _child_rng(
                seed,
                subject,
                stream,
                band,
                "cl_inj_leak",
                unit_name,
                float(moment_nam),
                int(r),
            )
            for r in range(r_leak_int)
        ]
        res_j = run_closed_loop_recording(
            raw_inj,
            leak_er_shifts=leak_shifts,
            leak_rngs=leak_rngs,
            **common_kwargs,
        )
        inj_unit_names.append(unit_name)
        inj_unit_indices[j] = DEEP_UNITS.index(unit_name)
        inj_moments[j] = float(moment_nam)
        inj_verts[j] = int(vert_in_vol)
        inj_pos[j] = pos_head_m
        inj_ori[j] = ori_unit
        inj_w_base_hat[j] = res_j["w_base_hat"]
        inj_w_targ_hat[j] = res_j["w_targ_hat"]
        inj_scale_leak[j] = res_j["scale_ctx_leak"]
        imag_max = max(imag_max, float(res_j["lcmv_imag_ratio_max"]))
        _store_closed_loop_entry(inj_methods, j, res_j["methods"])
        del raw_inj, res_j

    # Count NaN / Inf across every floating-point dataset written to HDF5.
    all_float_arrays: list[np.ndarray] = [
        w_base_true,
        w_targ_true,
        null_w_base_hat,
        null_w_targ_hat,
        null_scale_obs,
        null_scale_leak,
        inj_moments,
        inj_pos,
        inj_ori,
        inj_w_base_hat,
        inj_w_targ_hat,
        inj_scale_leak,
    ]
    for store in (null_methods, inj_methods):
        for m in _OSC_METHODS:
            all_float_arrays.extend(store[m].values())
    n_nan, n_inf = _count_nonfinite(all_float_arrays)

    wall_s = float(time.monotonic() - t0)
    prov = provenance_metadata(hdf5=True)
    stem = f"sub-{subject}_proc-{stream}_band-{band}_tier-{tier}_closedloop"
    cl_dir = Path(out_dir) / "closed_loop"
    h5_path = cl_dir / f"{stem}.h5"
    json_path = cl_dir / f"{stem}.json"

    blind_meta: dict[str, Any] = {
        "subject": subject,
        "stream": stream,
        "band": band,
        "tier": tier,
        "seed": int(seed),
        "snr_rec": float(snr_rec),
        "snr_source": snr_source,
        "n_null_blocks": n_null_blocks,
        "r_leak": r_leak_int,
        "n_injections": n_inj,
        "n_recons": (n_null_blocks + n_inj) * (1 + r_leak_int),
        "n_trials_per_block": n_trials,
        "n_deep_units": n_units,
        "n_sim": n_sim,
        "n_er_samples": n_er,
        "sfreq": sfreq,
        "rank": rank,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "lcmv_imag_ratio_max": float(imag_max),
        "wall_s": round(wall_s, 3),
        "h5_file": h5_path.name,
        "commit": str(prov.get("git_commit") or ""),
        "git_commit": str(prov.get("git_commit") or ""),
        "git_dirty": bool(prov.get("git_dirty", False)),
        "mne_version": str(prov.get("mne_version") or mne.__version__),
    }
    extra_keys = sorted(set(blind_meta) - BLIND_CLOSED_LOOP_JSON_KEYS)
    if extra_keys:
        raise RuntimeError(f"Non-blind JSON keys detected: {extra_keys}")

    def _write_h5(handle: h5py.File) -> None:
        for key, val in blind_meta.items():
            handle.attrs[key] = val
        handle.create_dataset("deep_units", data=np.asarray(DEEP_UNITS, dtype="S"))
        handle.create_dataset("methods", data=np.asarray(_OSC_METHODS, dtype="S"))
        handle.create_dataset(
            "ctx_labels", data=np.asarray([lbl.name for lbl in labels], dtype="S")
        )
        handle.create_dataset("w_base_true", data=w_base_true)
        handle.create_dataset("w_targ_true", data=w_targ_true)

        g_null = handle.create_group("null")
        g_null.create_dataset("w_base_hat", data=null_w_base_hat)
        g_null.create_dataset("w_targ_hat", data=null_w_targ_hat)
        g_null.create_dataset("scale_ctx_obs", data=null_scale_obs)
        g_null.create_dataset("scale_ctx_leak", data=null_scale_leak)
        for m in _OSC_METHODS:
            gm = g_null.create_group(m)
            for ds_name, arr in null_methods[m].items():
                gm.create_dataset(ds_name, data=arr, compression="gzip", compression_opts=4)

        g_inj = handle.create_group("injections")
        g_inj.create_dataset("unit_names", data=np.asarray(inj_unit_names, dtype="S"))
        g_inj.create_dataset("unit_indices", data=inj_unit_indices)
        g_inj.create_dataset("moments_nam", data=inj_moments)
        g_inj.create_dataset("vert_in_vol", data=inj_verts)
        g_inj.create_dataset("pos_head_m", data=inj_pos)
        g_inj.create_dataset("ori_unit", data=inj_ori)
        g_inj.create_dataset("w_base_hat", data=inj_w_base_hat)
        g_inj.create_dataset("w_targ_hat", data=inj_w_targ_hat)
        g_inj.create_dataset("scale_ctx_leak", data=inj_scale_leak)
        for m in _OSC_METHODS:
            gm = g_inj.create_group(m)
            for ds_name, arr in inj_methods[m].items():
                gm.create_dataset(ds_name, data=arr, compression="gzip", compression_opts=4)

    _atomic_write_hdf5(h5_path, _write_h5)
    _atomic_write_json(json_path, blind_meta)
    return WorkflowResult(
        stage="deep_validation_closed_loop",
        outputs=[json_path, h5_path],
        settings=blind_meta,
    )


def _alloc_closed_loop_store(
    n_rec: int,
    r_leak: int,
    n_trials: int,
    n_units: int,
    n_ctx: int,
) -> dict[str, dict[str, np.ndarray]]:
    return {
        m: {
            "obs_base_power": np.empty((n_rec, n_trials, n_units), dtype=np.float64),
            "obs_targ_power": np.empty((n_rec, n_trials, n_units), dtype=np.float64),
            "obs_db": np.empty((n_rec, n_trials, n_units), dtype=np.float64),
            "obs_db_mean": np.empty((n_rec, n_units), dtype=np.float64),
            "obs_ctx_db_mean": np.empty((n_rec, n_ctx), dtype=np.float64),
            "leak_base_power": np.empty(
                (n_rec, r_leak, n_trials, n_units), dtype=np.float64
            ),
            "leak_targ_power": np.empty(
                (n_rec, r_leak, n_trials, n_units), dtype=np.float64
            ),
            "leak_db": np.empty((n_rec, r_leak, n_trials, n_units), dtype=np.float64),
            "leak_db_mean": np.empty((n_rec, r_leak, n_units), dtype=np.float64),
            "leak_ctx_db_mean": np.empty((n_rec, r_leak, n_ctx), dtype=np.float64),
            "surplus_db": np.empty((n_rec, n_units), dtype=np.float64),
            "leak_db_sd": np.empty((n_rec, n_units), dtype=np.float64),
        }
        for m in _OSC_METHODS
    }


def _store_closed_loop_entry(
    store: dict[str, dict[str, np.ndarray]],
    idx: int,
    entry: dict[str, dict[str, np.ndarray]],
) -> None:
    for m in _OSC_METHODS:
        for key, arr in entry[m].items():
            store[m][key][idx] = arr


# ---------------------------------------------------------------------------
# V5 buried & medial cortex controls
# ---------------------------------------------------------------------------


def hcp_label_name(hemi: str, code: str) -> str:
    """Return canonical HCP-MMP1 MNE label name ``{L,R}_{code}_ROI-{lh,rh}``."""
    if hemi not in ("lh", "rh"):
        raise ValueError(f"hemi must be 'lh' or 'rh'; got {hemi!r}.")
    prefix = "L" if hemi == "lh" else "R"
    return f"{prefix}_{code}_ROI-{hemi}"


def _label_global_vertices(
    src: mne.SourceSpaces,
    label: mne.Label,
) -> np.ndarray:
    """Return global cortical source indices ``0..n_cortex-1`` for one ``mne.Label``."""
    n_left = int(src[0]["nuse"])
    hemi_idx = 0 if label.hemi == "lh" else 1
    offset = 0 if hemi_idx == 0 else n_left
    return (np.flatnonzero(np.isin(src[hemi_idx]["vertno"], label.vertices)) + offset).astype(
        np.int32
    )


def resolve_v5_parcels(labels: Sequence[mne.Label]) -> dict[str, Any]:
    """Resolve exact HCP-MMP1 parcel names and indices for V5 buried/medial controls."""
    name_to_idx = {lbl.name: i for i, lbl in enumerate(labels)}

    def _lookup(names: list[str]) -> np.ndarray:
        missing = [name for name in names if name not in name_to_idx]
        if missing:
            raise KeyError(f"Missing HCP-MMP1 labels for V5 controls: {missing}")
        return np.asarray([name_to_idx[name] for name in names], dtype=np.int32)

    insula_names = [
        hcp_label_name(hemi, code) for code in V5_INSULA_CODES for hemi in ("lh", "rh")
    ]
    opercular_lid_names = [
        hcp_label_name(hemi, code)
        for hemi in ("lh", "rh")
        for code in V5_OPERCULAR_LID_CODES
    ]
    medial_roi_names = [
        hcp_label_name(hemi, code)
        for code in V5_MEDIAL_ROI_CODES
        for hemi in ("lh", "rh")
    ]
    medial_neighbour_names = [
        hcp_label_name(hemi, code)
        for code in V5_MEDIAL_NEIGHBOUR_CODES
        for hemi in ("lh", "rh")
    ]
    medial_all_names = medial_roi_names + medial_neighbour_names

    return {
        "insula_names": insula_names,
        "insula_idx": _lookup(insula_names),
        "opercular_lid_names": opercular_lid_names,
        "opercular_lid_idx": _lookup(opercular_lid_names),
        "medial_roi_names": medial_roi_names,
        "medial_roi_idx": _lookup(medial_roi_names),
        "medial_neighbour_names": medial_neighbour_names,
        "medial_neighbour_idx": _lookup(medial_neighbour_names),
        "medial_all_names": medial_all_names,
        "medial_all_idx": _lookup(medial_all_names),
    }


def select_cortex_parcel_centroid(
    all_rr: np.ndarray,
    parcel_verts: np.ndarray,
) -> tuple[int, np.ndarray]:
    """Select the in-use cortical vertex closest to the parcel's geometric centroid."""
    verts = np.asarray(parcel_verts, dtype=int)
    if verts.size == 0:
        raise ValueError("Cannot select centroid vertex for an empty cortical parcel.")
    rr = np.asarray(all_rr[verts], dtype=np.float64)
    mean_rr = rr.mean(axis=0)
    best = int(np.argmin(np.linalg.norm(rr - mean_rr, axis=1)))
    return int(verts[best]), rr[best].copy()


def select_nearest_opercular_vertex(
    all_rr: np.ndarray,
    pos_ins_m: np.ndarray,
    opercular_parcel_indices: Sequence[int],
    parcel_verts_map: Sequence[np.ndarray],
) -> tuple[int, int, np.ndarray, float]:
    """Select the nearest Euclidean vertex inside the same-hemisphere opercular lid."""
    cand_verts_list: list[np.ndarray] = []
    cand_parcel_list: list[np.ndarray] = []
    for p_idx in opercular_parcel_indices:
        verts = np.asarray(parcel_verts_map[int(p_idx)], dtype=int)
        if verts.size > 0:
            cand_verts_list.append(verts)
            cand_parcel_list.append(np.full(verts.size, int(p_idx), dtype=np.int32))
    if not cand_verts_list:
        raise ValueError("Overlying opercular lid has no in-use cortical vertices.")
    cand_verts = np.concatenate(cand_verts_list)
    cand_parcels = np.concatenate(cand_parcel_list)
    dists_m = np.linalg.norm(
        np.asarray(all_rr[cand_verts], dtype=np.float64) - np.asarray(pos_ins_m)[None, :],
        axis=1,
    )
    best = int(np.argmin(dists_m))
    v_op = int(cand_verts[best])
    return (
        v_op,
        int(cand_parcels[best]),
        np.asarray(all_rr[v_op], dtype=np.float64).copy(),
        float(1000.0 * dists_m[best]),
    )


def cortical_parcel_ctf_matrix(
    resmat: np.ndarray,
    src: mne.SourceSpaces,
    labels: Sequence[mne.Label],
    target_parcel_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cortical CTF energy fractions for target parcels across all 360 parcels.

    Handles both vector-row sLORETA ``(3 * n_total, 3 * n_total)`` and scalar-row
    LCMV ``(n_total, 3 * n_total)`` resolution matrices without subset
    re-normalisation, returning ``(ctf_ctx360, row_energy)``.
    """
    n_left = int(src[0]["nuse"])
    n_right = int(src[1]["nuse"])
    n_cortex = n_left + n_right
    n_vol = int(src[2]["nuse"]) if len(src) > 2 else 0
    n_total = n_cortex + n_vol

    res = np.asarray(resmat, dtype=np.float64)
    if res.shape[1] == 3 * n_total:
        ctx_cols = 2 + 3 * np.arange(n_cortex, dtype=int)
    elif res.shape[1] == n_total:
        ctx_cols = np.arange(n_cortex, dtype=int)
    else:
        raise ValueError(
            f"Unexpected resmat columns {res.shape[1]}; expected {n_total} or {3 * n_total}."
        )

    if res.shape[0] == 3 * n_total:
        vector_rows = True
    elif res.shape[0] == n_total:
        vector_rows = False
    else:
        raise ValueError(
            f"Unexpected resmat rows {res.shape[0]}; expected {n_total} or {3 * n_total}."
        )

    parcel_verts = [_label_global_vertices(src, lbl) for lbl in labels]
    n_labels = len(labels)
    n_targets = len(target_parcel_indices)
    ctf_ctx360 = np.zeros((n_targets, n_labels), dtype=np.float64)
    row_energy = np.zeros(n_targets, dtype=np.float64)

    for row_i, p_idx in enumerate(target_parcel_indices):
        verts = parcel_verts[int(p_idx)]
        if verts.size == 0:
            continue
        if vector_rows:
            row_idx = (3 * verts[:, None] + np.arange(3, dtype=int)[None, :]).ravel()
        else:
            row_idx = verts
        r_sub = res[np.ix_(row_idx, ctx_cols)]
        col_energy = np.sum(r_sub**2, axis=0)
        raw_row = np.array(
            [float(col_energy[pv].sum()) if pv.size > 0 else 0.0 for pv in parcel_verts],
            dtype=np.float64,
        )
        total = float(raw_row.sum())
        row_energy[row_i] = total
        if total > 0.0:
            ctf_ctx360[row_i] = raw_row / total
    return ctf_ctx360, row_energy


def score_cortical_injection(
    null_rec: dict[str, Any],
    inj_rec: dict[str, Any],
    y_inj_band: np.ndarray,
    y_null_band: np.ndarray,
    *,
    inj_parcel_idx: int,
    target_parcel_idx: int,
    inj_pos_head_m: np.ndarray,
    all_rr: np.ndarray,
    n_cortex: int,
    n_ctx_labels: int,
    vert_to_parcel: np.ndarray,
    targ_flat: np.ndarray,
    tau_pow_ctx: np.ndarray,
) -> dict[str, Any]:
    """Score one cortical single-vertex injection on all 360 cortical parcels."""
    sig_seg = y_inj_band[:, targ_flat]
    bg_seg = y_null_band[:, targ_flat]
    sig_var = float(np.mean(np.var(sig_seg, axis=1)))
    bg_var = float(np.mean(np.var(bg_seg, axis=1)))
    ratio = float(sig_var / bg_var) if bg_var > 0.0 else 0.0
    snr_db = float(10.0 * np.log10(max(ratio, 1e-300)))

    null_pow = np.asarray(null_rec["targ_power"][:, :n_ctx_labels], dtype=np.float64)
    inj_pow = np.asarray(inj_rec["targ_power"][:, :n_ctx_labels], dtype=np.float64)
    null_db = np.asarray(null_rec["db"][:, :n_ctx_labels], dtype=np.float64)
    inj_db = np.asarray(inj_rec["db"][:, :n_ctx_labels], dtype=np.float64)

    fpr_ctx = np.mean(inj_pow > tau_pow_ctx[None, :], axis=0)
    auc_pow = float(_roc_auc(inj_pow[:, target_parcel_idx], null_pow[:, target_parcel_idx]))
    auc_db = float(_roc_auc(inj_db[:, target_parcel_idx], null_db[:, target_parcel_idx]))

    full_inj = np.asarray(inj_rec["full_targ_power"], dtype=np.float64)
    full_null = np.asarray(null_rec["full_targ_power"], dtype=np.float64)
    v_peak = int(np.argmax(full_inj - full_null))
    v_raw = int(np.argmax(full_inj))
    peak_pos = np.asarray(all_rr[v_peak], dtype=np.float64)
    dle_excess_mm = float(1000.0 * np.linalg.norm(peak_pos - inj_pos_head_m))
    dle_raw_mm = float(
        1000.0 * np.linalg.norm(np.asarray(all_rr[v_raw], dtype=np.float64) - inj_pos_head_m)
    )
    peak_in_cortex = bool(v_peak < n_cortex)
    peak_parcel_idx = int(vert_to_parcel[v_peak]) if peak_in_cortex else -1

    return {
        "inj_sensor_power_ratio": float(ratio),
        "inj_sensor_snr_db": snr_db,
        "fpr_at_p95": fpr_ctx,
        "single_win_auc_pow_target": auc_pow,
        "single_win_auc_db_target": auc_db,
        "dle_excess_mm": dle_excess_mm,
        "dle_raw_mm": dle_raw_mm,
        "v_peak_excess": v_peak,
        "peak_pos_head_m": peak_pos,
        "peak_in_cortex": peak_in_cortex,
        "peak_parcel_idx": peak_parcel_idx,
        "peak_in_target_parcel": bool(peak_parcel_idx == int(target_parcel_idx)),
        "peak_in_injected_parcel": bool(peak_parcel_idx == int(inj_parcel_idx)),
    }


def run_v5_buried_cortex_controls(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    moment_nam: float = BENCHMARK_MOMENT_NAM,
    canary: bool = False,
    seed: int = DEFAULT_CLOSED_LOOP_SEED,
    cp4_dir: str | Path | None = None,
) -> WorkflowResult:
    """Run blind V5 buried (anterior insula) and medial (pre-SMA, mid-cingulate) controls."""
    if band not in DEEP_VAL_BANDS:
        raise ValueError(f"Unknown band {band!r}; expected one of {DEEP_VAL_BANDS}.")

    t0 = time.monotonic()
    assets, snr_source = _load_assets_with_optional_cp4_snr(
        project, subject, stream, band, cp4_dir=cp4_dir
    )
    layout = assets["layout"]
    fwd = assets["fwd"]
    inv = assets["inv"]
    fwd_ctx_mag = assets["fwd_ctx_mag"]
    inv_names = assets["inv_names"]
    k_inv = assets["k_inv"]
    n_cortex = int(assets["n_cortex"])
    n_vol = int(assets["n_vol"])
    sim_info = assets["sim_info"]
    labels = assets["labels"]
    avg_mat = assets["avg_mat"]
    er_clean = assets["er_clean"]
    band_noise_cov = assets["band_noise_cov"]
    operator = assets["operator"]
    rank = int(assets["rank"])
    snr_rec = float(assets["snr_rec"])
    sfreq = float(sim_info["sfreq"])
    del assets["raw_real"], assets["er_clean_raw"]

    w_base_true, w_targ_true = cortical_task_weights(layout, subject, stream, band)
    n_sim = min(int(round(64.0 * sfreq)), int(er_clean.shape[1]))
    hl = half_length(sfreq, band)
    onsets, base_len, targ_len = make_trial_grid(
        sfreq, n_sim, hl, DEFAULT_N_TRIALS_PER_BLOCK
    )
    n_trials = int(len(onsets))
    n_ctx = len(labels)
    targ_flat = np.concatenate(
        [np.arange(o + base_len, o + base_len + targ_len, dtype=int) for o in onsets]
    )

    # Resolve V5 parcels & vertices.
    v5 = resolve_v5_parcels(labels)
    all_rr = np.asarray(fwd["source_rr"], dtype=np.float64)
    parcel_verts = [_label_global_vertices(fwd["src"], lbl) for lbl in labels]
    vert_to_parcel = np.full(n_cortex, -1, dtype=np.int32)
    for p_idx, pv in enumerate(parcel_verts):
        if pv.size > 0:
            vert_to_parcel[pv] = p_idx

    insula_verts = np.empty(6, dtype=np.int32)
    insula_pos = np.empty((6, 3), dtype=np.float64)
    op_nearest_verts = np.empty(6, dtype=np.int32)
    op_nearest_pidx = np.empty(6, dtype=np.int32)
    op_nearest_pos = np.empty((6, 3), dtype=np.float64)
    d_ins_op_mm = np.empty(6, dtype=np.float64)
    lh_op_idx = v5["opercular_lid_idx"][: len(V5_OPERCULAR_LID_CODES)]
    rh_op_idx = v5["opercular_lid_idx"][len(V5_OPERCULAR_LID_CODES) :]

    for k, p_idx in enumerate(v5["insula_idx"]):
        v_ins, pos_ins = select_cortex_parcel_centroid(all_rr, parcel_verts[int(p_idx)])
        insula_verts[k] = v_ins
        insula_pos[k] = pos_ins
        hemi_op_idx = lh_op_idx if labels[int(p_idx)].hemi == "lh" else rh_op_idx
        v_op, op_pidx, pos_op, dist_mm = select_nearest_opercular_vertex(
            all_rr, pos_ins, hemi_op_idx, parcel_verts
        )
        op_nearest_verts[k] = v_op
        op_nearest_pidx[k] = op_pidx
        op_nearest_pos[k] = pos_op
        d_ins_op_mm[k] = dist_mm

    medial_verts = np.empty(16, dtype=np.int32)
    medial_pos = np.empty((16, 3), dtype=np.float64)
    for k, p_idx in enumerate(v5["medial_all_idx"]):
        v_med, pos_med = select_cortex_parcel_centroid(all_rr, parcel_verts[int(p_idx)])
        medial_verts[k] = v_med
        medial_pos[k] = pos_med
    d_hemi_mm = np.array(
        [
            float(1000.0 * np.linalg.norm(medial_pos[2 * k] - medial_pos[2 * k + 1]))
            for k in range(len(V5_MEDIAL_ALL_CODES))
        ],
        dtype=np.float64,
    )

    # 1. Block 0 cortex-only null + exact resolution-matrix cortical CTFs.
    er_seg_0 = _emptyroom_block_segment(er_clean, n_sim, 0, 1)
    raw_null_0, scale_ctx_null = simulate_cortical_null_raw(
        sim_info,
        fwd_ctx_mag,
        labels,
        w_base_true,
        w_targ_true,
        er_seg_0,
        snr_rec,
        band,
        onsets,
        base_len,
        targ_len,
        _child_rng(seed, subject, stream, band, "v5_null", 0),
    )
    y_null_0 = raw_null_0.get_data()[:, :n_sim].copy()
    y_null_0_band = mne.filter.filter_data(
        y_null_0, sfreq, **_filter_kwargs(band), n_jobs=1, verbose=False
    )
    rec_null = reconstruct_oscillatory(
        raw_null_0,
        band,
        inv_names,
        k_inv,
        n_vol,
        fwd,
        band_noise_cov,
        operator,
        rank,
        avg_mat,
        onsets,
        base_len,
        targ_len,
        return_lcmv_filters=True,
    )
    lcmv_filters_0 = rec_null["lcmv_filters"]
    imag_max = float(rec_null["lcmv"]["imag_ratio"])
    del raw_null_0

    tau_pow_ctx = {
        m: np.percentile(rec_null[m]["targ_power"][:, :n_ctx], 95.0, axis=0)
        for m in _OSC_METHODS
    }

    # Exact cortical CTF matrices for insula (6) and medial wall (16), computed
    # sequentially so sLORETA and LCMV resolution matrices never coexist in RAM.
    ctf_data: dict[str, dict[str, np.ndarray]] = {}
    for m, estimator, src_ref in (
        ("sloreta", inv, inv["src"]),
        ("lcmv", lcmv_filters_0, fwd["src"]),
    ):
        resmat = resolution_matrix(sim_info, estimator, fwd, operator)
        ins_ctx360, ins_energy = cortical_parcel_ctf_matrix(
            resmat, src_ref, labels, v5["insula_idx"]
        )
        med_ctx360, med_energy = cortical_parcel_ctf_matrix(
            resmat, src_ref, labels, v5["medial_all_idx"]
        )
        ctf_data[m] = {
            "ctf_insula_opercular": ins_ctx360[:, v5["opercular_lid_idx"]],
            "ctf_insula_ctx360": ins_ctx360,
            "ctf_insula_row_energy": ins_energy,
            "ctf_medial_wall": med_ctx360[:, v5["medial_all_idx"]],
            "ctf_medial_ctx360": med_ctx360,
            "ctf_medial_row_energy": med_energy,
        }
        del resmat
    del lcmv_filters_0

    # 2. Build injection schedule (28 full, 1 canary).
    schedule: list[tuple[str, str, int, int, int, np.ndarray]] = []
    if canary:
        schedule.append(
            (
                "insula",
                v5["insula_names"][0],
                int(v5["insula_idx"][0]),
                int(v5["insula_idx"][0]),
                int(insula_verts[0]),
                insula_pos[0],
            )
        )
    else:
        for k in range(6):
            schedule.append(
                (
                    "insula",
                    v5["insula_names"][k],
                    int(v5["insula_idx"][k]),
                    int(v5["insula_idx"][k]),
                    int(insula_verts[k]),
                    insula_pos[k],
                )
            )
        for k in range(6):
            schedule.append(
                (
                    "opercular",
                    f"op_near_{v5['insula_names'][k]}",
                    int(op_nearest_pidx[k]),
                    int(v5["insula_idx"][k]),
                    int(op_nearest_verts[k]),
                    op_nearest_pos[k],
                )
            )
        for k in range(8):
            schedule.append(
                (
                    "medial_roi",
                    v5["medial_all_names"][k],
                    int(v5["medial_all_idx"][k]),
                    int(v5["medial_all_idx"][k]),
                    int(medial_verts[k]),
                    medial_pos[k],
                )
            )
        for k in range(8, 16):
            schedule.append(
                (
                    "medial_neighbour",
                    v5["medial_all_names"][k],
                    int(v5["medial_all_idx"][k]),
                    int(v5["medial_all_idx"][k]),
                    int(medial_verts[k]),
                    medial_pos[k],
                )
            )

    n_inj = len(schedule)
    inj_kind = [row[0] for row in schedule]
    inj_name = [row[1] for row in schedule]
    inj_parcel_idx = np.asarray([row[2] for row in schedule], dtype=np.int32)
    target_parcel_idx = np.asarray([row[3] for row in schedule], dtype=np.int32)
    inj_vert_global = np.asarray([row[4] for row in schedule], dtype=np.int32)
    inj_pos_head_m = np.asarray([row[5] for row in schedule], dtype=np.float64)

    v5_methods: dict[str, dict[str, np.ndarray]] = {
        m: {
            "inj_ctx_base_power": np.empty((n_inj, n_trials, n_ctx), dtype=np.float64),
            "inj_ctx_targ_power": np.empty((n_inj, n_trials, n_ctx), dtype=np.float64),
            "inj_ctx_db": np.empty((n_inj, n_trials, n_ctx), dtype=np.float64),
            "inj_sensor_power_ratio": np.empty(n_inj, dtype=np.float64),
            "inj_sensor_snr_db": np.empty(n_inj, dtype=np.float64),
            "fpr_at_p95": np.empty((n_inj, n_ctx), dtype=np.float64),
            "single_win_auc_pow_target": np.empty(n_inj, dtype=np.float64),
            "single_win_auc_db_target": np.empty(n_inj, dtype=np.float64),
            "dle_excess_mm": np.empty(n_inj, dtype=np.float64),
            "dle_raw_mm": np.empty(n_inj, dtype=np.float64),
            "v_peak_excess": np.empty(n_inj, dtype=np.int32),
            "peak_pos_head_m": np.empty((n_inj, 3), dtype=np.float64),
            "peak_in_cortex": np.empty(n_inj, dtype=bool),
            "peak_parcel_idx": np.empty(n_inj, dtype=np.int32),
            "peak_in_target_parcel": np.empty(n_inj, dtype=bool),
            "peak_in_injected_parcel": np.empty(n_inj, dtype=bool),
        }
        for m in _OSC_METHODS
    }

    for j, (kind, tag, inj_pidx, targ_pidx, v_global, pos_m) in enumerate(schedule):
        raw_vert = _simulate_single_cortex_vertex_raw(
            sim_info,
            fwd_ctx_mag,
            int(v_global),
            float(moment_nam),
            band,
            n_sim,
            onsets,
            base_len,
            targ_len,
            _child_rng(seed, subject, stream, band, "v5", kind, tag, float(moment_nam)),
        )
        y_vert = raw_vert.get_data()[:, :n_sim]
        y_vert_band = mne.filter.filter_data(
            y_vert, sfreq, **_filter_kwargs(band), n_jobs=1, verbose=False
        )
        raw_inj = mne.io.RawArray(y_null_0 + y_vert, sim_info.copy(), verbose=False)
        del raw_vert, y_vert

        rec_inj = reconstruct_oscillatory(
            raw_inj,
            band,
            inv_names,
            k_inv,
            n_vol,
            fwd,
            band_noise_cov,
            operator,
            rank,
            avg_mat,
            onsets,
            base_len,
            targ_len,
        )
        imag_max = max(imag_max, float(rec_inj["lcmv"]["imag_ratio"]))
        del raw_inj

        for m in _OSC_METHODS:
            v5_methods[m]["inj_ctx_base_power"][j] = rec_inj[m]["base_power"][:, :n_ctx]
            v5_methods[m]["inj_ctx_targ_power"][j] = rec_inj[m]["targ_power"][:, :n_ctx]
            v5_methods[m]["inj_ctx_db"][j] = rec_inj[m]["db"][:, :n_ctx]
            scored = score_cortical_injection(
                rec_null[m],
                rec_inj[m],
                y_vert_band,
                y_null_0_band,
                inj_parcel_idx=inj_pidx,
                target_parcel_idx=targ_pidx,
                inj_pos_head_m=pos_m,
                all_rr=all_rr,
                n_cortex=n_cortex,
                n_ctx_labels=n_ctx,
                vert_to_parcel=vert_to_parcel,
                targ_flat=targ_flat,
                tau_pow_ctx=tau_pow_ctx[m],
            )
            for key, val in scored.items():
                v5_methods[m][key][j] = val
        del rec_inj, y_vert_band

    # Count non-finite values across all floating-point datasets.
    all_floats: list[np.ndarray] = [
        insula_pos,
        op_nearest_pos,
        d_ins_op_mm,
        medial_pos,
        d_hemi_mm,
        inj_pos_head_m,
    ]
    for m in _OSC_METHODS:
        all_floats.extend(
            [
                rec_null[m]["base_power"][:, :n_ctx],
                rec_null[m]["targ_power"][:, :n_ctx],
                rec_null[m]["db"][:, :n_ctx],
                tau_pow_ctx[m],
            ]
        )
        all_floats.extend(ctf_data[m].values())
        all_floats.extend(v5_methods[m].values())
    n_nan, n_inf = _count_nonfinite(all_floats)

    wall_s = float(time.monotonic() - t0)
    prov = provenance_metadata(hdf5=True)
    mode_name = "v5_buried_cortex_canary" if canary else "v5_buried_cortex"
    stem = f"sub-{subject}_proc-{stream}_band-{band}_v5controls"
    if canary:
        stem = f"{stem}_canary"
    v5_dir = Path(out_dir) / "v5_controls"
    h5_path = v5_dir / f"{stem}.h5"
    json_path = v5_dir / f"{stem}.json"

    blind_meta: dict[str, Any] = {
        "subject": subject,
        "stream": stream,
        "band": band,
        "mode": mode_name,
        "canary": bool(canary),
        "moment_nam": float(moment_nam),
        "seed": int(seed),
        "snr_rec": float(snr_rec),
        "snr_source": snr_source,
        "rank": rank,
        "sfreq": sfreq,
        "n_sim": n_sim,
        "n_trials": n_trials,
        "n_recons": 1 + n_inj,
        "n_injections": n_inj,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "lcmv_imag_ratio_max": float(imag_max),
        "wall_s": round(wall_s, 3),
        "h5_file": h5_path.name,
        "commit": str(prov.get("git_commit") or ""),
        "git_commit": str(prov.get("git_commit") or ""),
        "git_dirty": bool(prov.get("git_dirty", False)),
        "mne_version": str(prov.get("mne_version") or mne.__version__),
    }
    extra_keys = sorted(set(blind_meta) - BLIND_V5_JSON_KEYS)
    if extra_keys:
        raise RuntimeError(f"Non-blind JSON keys detected: {extra_keys}")

    def _write_h5(handle: h5py.File) -> None:
        for key, val in blind_meta.items():
            handle.attrs[key] = val
        handle.attrs["scale_ctx_null"] = float(scale_ctx_null)

        gm = handle.create_group("meta")
        gm.create_dataset(
            "label_names", data=np.asarray([lbl.name for lbl in labels], dtype="S")
        )
        gm.create_dataset(
            "label_n_verts",
            data=np.asarray([pv.size for pv in parcel_verts], dtype=np.int32),
        )
        gm.create_dataset("insula_names", data=np.asarray(v5["insula_names"], dtype="S"))
        gm.create_dataset("insula_parcel_idx", data=v5["insula_idx"])
        gm.create_dataset(
            "opercular_lid_names", data=np.asarray(v5["opercular_lid_names"], dtype="S")
        )
        gm.create_dataset("opercular_lid_parcel_idx", data=v5["opercular_lid_idx"])
        gm.create_dataset(
            "medial_roi_names", data=np.asarray(v5["medial_roi_names"], dtype="S")
        )
        gm.create_dataset(
            "medial_neighbour_names",
            data=np.asarray(v5["medial_neighbour_names"], dtype="S"),
        )
        gm.create_dataset(
            "medial_all_names", data=np.asarray(v5["medial_all_names"], dtype="S")
        )
        gm.create_dataset("medial_all_parcel_idx", data=v5["medial_all_idx"])
        gm.create_dataset("inj_kind", data=np.asarray(inj_kind, dtype="S"))
        gm.create_dataset("inj_name", data=np.asarray(inj_name, dtype="S"))
        gm.create_dataset("inj_parcel_idx", data=inj_parcel_idx)
        gm.create_dataset("target_parcel_idx", data=target_parcel_idx)
        gm.create_dataset("inj_vert_global", data=inj_vert_global)
        gm.create_dataset("inj_pos_head_m", data=inj_pos_head_m)
        gm.create_dataset("insula_vert_global", data=insula_verts)
        gm.create_dataset("insula_pos_head_m", data=insula_pos)
        gm.create_dataset("opercular_nearest_vert_global", data=op_nearest_verts)
        gm.create_dataset("opercular_nearest_parcel_idx", data=op_nearest_pidx)
        gm.create_dataset("opercular_nearest_pos_head_m", data=op_nearest_pos)
        gm.create_dataset("d_ins_op_mm", data=d_ins_op_mm)
        gm.create_dataset("medial_vert_global", data=medial_verts)
        gm.create_dataset("medial_pos_head_m", data=medial_pos)
        gm.create_dataset(
            "medial_pair_codes", data=np.asarray(V5_MEDIAL_ALL_CODES, dtype="S")
        )
        gm.create_dataset("d_hemi_mm", data=d_hemi_mm)

        for m in _OSC_METHODS:
            g = handle.create_group(m)
            g.create_dataset(
                "null_ctx_base_power",
                data=rec_null[m]["base_power"][:, :n_ctx],
                compression="gzip",
                compression_opts=1,
            )
            g.create_dataset(
                "null_ctx_targ_power",
                data=rec_null[m]["targ_power"][:, :n_ctx],
                compression="gzip",
                compression_opts=1,
            )
            g.create_dataset(
                "null_ctx_db",
                data=rec_null[m]["db"][:, :n_ctx],
                compression="gzip",
                compression_opts=1,
            )
            g.create_dataset("tau_pow_ctx", data=tau_pow_ctx[m])
            for key, arr in v5_methods[m].items():
                if arr.ndim >= 2 and arr.size > 1024:
                    g.create_dataset(key, data=arr, compression="gzip", compression_opts=1)
                else:
                    g.create_dataset(key, data=arr)
            if not canary:
                g.create_dataset(
                    "medial_spillover_fpr",
                    data=v5_methods[m]["fpr_at_p95"][12:28, :][:, v5["medial_all_idx"]],
                )
            for key, arr in ctf_data[m].items():
                g.create_dataset(key, data=arr)

    _atomic_write_hdf5(h5_path, _write_h5)
    _atomic_write_json(json_path, blind_meta)
    return WorkflowResult(
        stage="deep_validation_v5_controls",
        outputs=[json_path, h5_path],
        settings=blind_meta,
    )


# ---------------------------------------------------------------------------
# Blind completeness & integrity checker
# ---------------------------------------------------------------------------


def check_blind_outputs(
    out_dir: str | Path,
    *,
    band: str = "beta",
    tier: str = "tier1d",
    subjects: Sequence[str] = ALL_SUBJECTS,
    streams: Sequence[str] = ("dss", "ica"),
    check_closed_loop: bool = True,
    check_v5: bool = True,
    canary: bool = False,
) -> dict[str, Any]:
    """Verify blind file completeness, zero partial/tmp files, and zero NaN/Inf.

    Reads only technical metadata and HDF5 finiteness counts; never prints or
    returns any validation statistic, surplus, FPR, AUC, or DLE.
    """
    root = Path(out_dir)
    partial_files = sorted(
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.is_file() and (p.name.endswith(".partial") or ".tmp" in p.name)
    )

    def _audit_suite(
        subdir: str,
        suffix: str,
        allowlist: frozenset[str],
    ) -> dict[str, Any]:
        folder = root / subdir
        missing: list[str] = []
        bad_json_keys: list[dict[str, Any]] = []
        nonfinite: list[dict[str, Any]] = []
        snr_values: list[float] = []
        wall_values: list[float] = []
        n_found = 0
        total_nan = 0
        total_inf = 0

        for sub in subjects:
            for stream in streams:
                stem = f"sub-{sub}_proc-{stream}_band-{band}_{suffix}"
                jp = folder / f"{stem}.json"
                hp = folder / f"{stem}.h5"
                if not jp.is_file() or not hp.is_file():
                    missing.append(f"{sub}/{stream}")
                    continue
                n_found += 1
                meta = json.loads(jp.read_text(encoding="utf-8"))
                extra = sorted(set(meta) - allowlist)
                if extra:
                    bad_json_keys.append({"file": jp.name, "extra_keys": extra})
                if "snr_rec" in meta:
                    val = float(meta["snr_rec"])
                    if not np.isfinite(val) or val <= 0.0:
                        total_nan += int(np.isnan(val))
                        total_inf += int(np.isinf(val))
                        nonfinite.append(
                            {"file": jp.name, "dataset": "json:snr_rec", "value": val}
                        )
                    else:
                        snr_values.append(val)
                if "lcmv_imag_ratio_max" in meta:
                    val = float(meta["lcmv_imag_ratio_max"])
                    if not np.isfinite(val):
                        total_nan += int(np.isnan(val))
                        total_inf += int(np.isinf(val))
                        nonfinite.append(
                            {
                                "file": jp.name,
                                "dataset": "json:lcmv_imag_ratio_max",
                                "value": val,
                            }
                        )
                if "wall_s" in meta:
                    wall_values.append(float(meta["wall_s"]))

                with h5py.File(hp, "r") as handle:
                    def _visit(name: str, obj: Any) -> None:
                        nonlocal total_nan, total_inf
                        if isinstance(obj, h5py.Dataset) and np.issubdtype(
                            obj.dtype, np.floating
                        ):
                            arr = obj[()]
                            nn = int(np.isnan(arr).sum())
                            ni = int(np.isinf(arr).sum())
                            if nn or ni:
                                total_nan += nn
                                total_inf += ni
                                nonfinite.append(
                                    {
                                        "file": hp.name,
                                        "dataset": name,
                                        "n_nan": nn,
                                        "n_inf": ni,
                                    }
                                )

                    handle.visititems(_visit)

        n_expected = len(subjects) * len(streams)
        return {
            "ok": (
                n_found == n_expected
                and not missing
                and not bad_json_keys
                and total_nan == 0
                and total_inf == 0
            ),
            "n_expected": n_expected,
            "n_found": n_found,
            "missing": missing,
            "bad_json_keys": bad_json_keys,
            "n_nan": total_nan,
            "n_inf": total_inf,
            "nonfinite_datasets": nonfinite,
            "snr_rec_min": float(min(snr_values)) if snr_values else None,
            "snr_rec_median": float(np.median(snr_values)) if snr_values else None,
            "snr_rec_max": float(max(snr_values)) if snr_values else None,
            "wall_s_min": float(min(wall_values)) if wall_values else None,
            "wall_s_median": float(np.median(wall_values)) if wall_values else None,
            "wall_s_max": float(max(wall_values)) if wall_values else None,
        }

    report: dict[str, Any] = {
        "out_dir": str(root),
        "band": band,
        "tier": tier,
        "canary": bool(canary),
        "n_partial_or_tmp": len(partial_files),
        "partial_or_tmp_files": partial_files,
    }
    ok = len(partial_files) == 0
    if check_closed_loop:
        cl_suffix = f"tier-{tier}_closedloop"
        report["closed_loop"] = _audit_suite(
            "closed_loop", cl_suffix, BLIND_CLOSED_LOOP_JSON_KEYS
        )
        ok = ok and bool(report["closed_loop"]["ok"])
    if check_v5:
        v5_suffix = "v5controls_canary" if canary else "v5controls"
        report["v5_controls"] = _audit_suite("v5_controls", v5_suffix, BLIND_V5_JSON_KEYS)
        ok = ok and bool(report["v5_controls"]["ok"])
    report["ok"] = ok

    check_path = root / "checks" / f"blind_check_band-{band}_tier-{tier}.json"
    _atomic_write_json(check_path, report)
    report["report_path"] = str(check_path)
    return report
