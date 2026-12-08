"""Closed-loop deep-source validation (V1-V4) and V5 buried/medial cortex controls.

Numerical arrays are written inside HDF5, while JSON sidecars and logs record
only technical integrity counters (file counts, SNR, wall time, and provenance).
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

from meg_tokens.core import STREAMS, ProjectConfig, WorkflowResult
from meg_tokens.io.atomic import atomic_write_json
from meg_tokens.meg.band_power import BANDS
from meg_tokens.meg.sources import VOLUME_LABELS, provenance_metadata, resolution_matrix
from meg_tokens.workflows.deep_validation import (
    ALL_SUBJECTS,
    BENCHMARK_MOMENT_NAM,
    DEFAULT_N_NULL_BLOCKS,
    OSC_METHODS,
    SubjectRun1Assets,
    child_rng,
    closed_loop_injection_leak_shifts,
    closed_loop_null_shifts,
    cortical_ctf_weights,
    emptyroom_segment,
    inject_and_reconstruct,
    load_run1_assets,
    random_unit_vector,
    reconstruct_oscillatory,
    run_null_blocks,
    score_injection,
    select_deep_dipole,
    simulate_burst_raw,
    simulate_cortical_null_raw,
    write_hdf5_tree,
)

DEFAULT_CLOSED_LOOP_SEED: int = 20261207
DEFAULT_R_LEAK: int = 5
CLOSED_LOOP_MOMENTS_NAM: tuple[float, ...] = (20.0, 40.0)
V5_MOMENTS_NAM: tuple[float, ...] = (10.0, 20.0, 40.0)

MERGED_DEEP_UNITS: dict[str, tuple[str, ...]] = {
    "Left-Striatum-Pallidum": ("Left-Pallidum", "Left-Caudate", "Left-Putamen"),
    "Right-Striatum-Pallidum": ("Right-Pallidum", "Right-Caudate", "Right-Putamen"),
}
DEEP_UNITS: tuple[str, ...] = VOLUME_LABELS + tuple(MERGED_DEEP_UNITS)
_MERGED_MEMBER_INDICES: tuple[tuple[int, ...], ...] = tuple(
    tuple(VOLUME_LABELS.index(member) for member in members) for members in MERGED_DEEP_UNITS.values()
)

CLOSED_LOOP_UNITS: tuple[str, ...] = (
    "Left-Cerebellum-Cortex",
    "Right-Cerebellum-Cortex",
    "Left-Striatum-Pallidum",
    "Right-Striatum-Pallidum",
    "Brain-Stem",
)
CLOSED_LOOP_TIERS: dict[str, dict[str, Any]] = {
    "tier2b": {
        "n_null_blocks": DEFAULT_N_NULL_BLOCKS,
        "injections": tuple((u, q) for u in CLOSED_LOOP_UNITS for q in CLOSED_LOOP_MOMENTS_NAM),
    },
}

V5_INSULA_CODES: tuple[str, ...] = ("AVI", "AAIC", "MI")
V5_OPERCULAR_LID_CODES: tuple[str, ...] = ("FOP4", "FOP5", "FOP2", "FOP3", "FOP1", "43", "OP4", "44", "45", "47l")
V5_MEDIAL_ROI_CODES: tuple[str, ...] = ("8BM", "SCEF", "24dv", "p24pr")
V5_MEDIAL_NEIGHBOUR_CODES: tuple[str, ...] = ("6ma", "24dd", "a24pr", "p32pr")
V5_MEDIAL_ALL_CODES: tuple[str, ...] = V5_MEDIAL_ROI_CODES + V5_MEDIAL_NEIGHBOUR_CODES

_COMMON_BLIND_KEYS: frozenset[str] = frozenset({
    "subject", "stream", "band", "seed", "snr_rec", "snr_source",
    "n_null_blocks", "n_injections", "n_recons", "n_sim", "sfreq", "rank",
    "lcmv_imag_ratio_max", "wall_s", "h5_file", "git_commit", "git_dirty", "mne_version",
})
BLIND_CLOSED_LOOP_JSON_KEYS: frozenset[str] = _COMMON_BLIND_KEYS | frozenset({
    "tier", "r_leak", "n_trials_per_block", "n_deep_units", "n_er_samples",
})
BLIND_V5_JSON_KEYS: frozenset[str] = _COMMON_BLIND_KEYS | frozenset({
    "mode", "buried_moments_nam", "n_trials",
})


def _read_cp4_snr(cp4_dir: str | Path, subject: str, stream: str, band: str) -> float:
    osc_json = Path(cp4_dir) / "osc" / f"sub-{subject}_proc-{stream}_band-{band}_osc.json"
    if not osc_json.is_file():
        raise FileNotFoundError(f"Expected Checkpoint 4 oscillatory JSON for SNR lookup: {osc_json}")
    raw_snr = json.loads(osc_json.read_text(encoding="utf-8")).get("snr_rec")
    if raw_snr is None or not np.isfinite(float(raw_snr)) or float(raw_snr) <= 0.0:
        raise ValueError(f"Invalid snr_rec ({raw_snr!r}) in {osc_json}")
    return float(raw_snr)


def _write_blind_json(path: Path, meta: dict[str, Any], allowlist: frozenset[str]) -> Path:
    extra = sorted(set(meta) - allowlist)
    if extra:
        raise RuntimeError(f"Non-blind JSON keys detected: {extra}")
    return atomic_write_json(path, meta)


def estimate_cortical_weights(base_power_ctx: np.ndarray, targ_power_ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-loop cortical amplitude weights ``sqrt(max(mean, 0))`` per parcel; raises on non-finite values."""
    base = np.asarray(base_power_ctx, dtype=np.float64)
    targ = np.asarray(targ_power_ctx, dtype=np.float64)
    if base.ndim != 2 or targ.ndim != 2 or base.shape != targ.shape or base.size == 0:
        raise ValueError(f"Expected non-empty matching 2D arrays; got base={base.shape}, targ={targ.shape}.")
    if not np.all(np.isfinite(base)) or not np.all(np.isfinite(targ)):
        raise ValueError("Non-finite cortical power values encountered in estimate_cortical_weights.")
    return np.sqrt(np.maximum(base.mean(axis=0), 0.0)), np.sqrt(np.maximum(targ.mean(axis=0), 0.0))


def extract_deep_unit_metrics(
    base_power: np.ndarray, targ_power: np.ndarray, n_ctx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-trial base power, target power, and dB for 17 ``VOLUME_LABELS`` + 2 merged striatopallidal units."""
    base_17 = np.asarray(base_power, dtype=np.float64)[:, n_ctx:]
    targ_17 = np.asarray(targ_power, dtype=np.float64)[:, n_ctx:]
    if base_17.shape != targ_17.shape or base_17.shape[1] != len(VOLUME_LABELS):
        raise ValueError(f"Expected {len(VOLUME_LABELS)} deep columns after n_ctx={n_ctx}; got {base_17.shape}.")
    merged_base = np.column_stack([base_17[:, list(idx)].sum(axis=1) for idx in _MERGED_MEMBER_INDICES])
    merged_targ = np.column_stack([targ_17[:, list(idx)].sum(axis=1) for idx in _MERGED_MEMBER_INDICES])
    unit_base = np.hstack([base_17, merged_base])
    unit_targ = np.hstack([targ_17, merged_targ])
    unit_db = 10.0 * np.log10(np.maximum(unit_targ, 1e-300) / np.maximum(unit_base, 1e-300))
    return unit_base, unit_targ, unit_db


def deep_unit_structures(structures: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Extend the 17 ``VOLUME_LABELS`` index map with merged striatopallidal vertex unions."""
    out = {name: np.asarray(structures[name], dtype=int) for name in VOLUME_LABELS}
    for unit_name, members in MERGED_DEEP_UNITS.items():
        out[unit_name] = np.unique(np.concatenate([out[m] for m in members])).astype(int)
    return out


def run_closed_loop_recording(
    raw_obs: mne.io.BaseRaw,
    assets: SubjectRun1Assets,
    *,
    band: str,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    leak_er_shifts: Sequence[int],
    leak_rngs: Sequence[np.random.Generator],
) -> dict[str, Any]:
    """Run one 3-step closed-loop validation recording (``1 + R`` reconstructions).

    Derives ``(w_base_hat, w_targ_hat)`` from step 1's sLORETA cortical
    estimates (``0:n_ctx``), then simulates ``R`` cortex-only leakage
    realisations from those estimated envelopes.
    """
    r_leak = len(leak_rngs)
    if len(leak_er_shifts) != r_leak or r_leak < 1:
        raise ValueError(f"leak_er_shifts ({len(leak_er_shifts)}) and leak_rngs ({r_leak}) must match and be >= 1.")
    n_ctx, n_sim = len(assets.labels), int(raw_obs.n_times)

    rec_obs = reconstruct_oscillatory(raw_obs, assets, band, onsets, base_len, targ_len)
    imag_max = float(rec_obs["lcmv"]["imag_ratio"])
    w_base_hat, w_targ_hat = estimate_cortical_weights(
        rec_obs["sloreta"]["base_power"][:, :n_ctx], rec_obs["sloreta"]["targ_power"][:, :n_ctx]
    )

    method_out: dict[str, dict[str, Any]] = {}
    for m in OSC_METHODS:
        obs_b, obs_t, obs_db = extract_deep_unit_metrics(rec_obs[m]["base_power"], rec_obs[m]["targ_power"], n_ctx)
        method_out[m] = {
            "obs_base_power": obs_b, "obs_targ_power": obs_t,
            "obs_db_mean": obs_db.mean(axis=0), "obs_ctx_db_mean": rec_obs[m]["db"][:, :n_ctx].mean(axis=0),
            "leak_base_power": [], "leak_targ_power": [], "leak_db_mean": [], "leak_ctx_db_mean": [],
        }
    del rec_obs

    crossfade = max(int(round(0.05 * float(assets.sim_info["sfreq"]))), 0)
    scale_ctx_leak = np.empty(r_leak, dtype=np.float64)
    for r in range(r_leak):
        er_seg_r = emptyroom_segment(assets.er_clean, n_sim, shift=int(leak_er_shifts[r]), crossfade_samples=crossfade)
        raw_leak_r, scale_r = simulate_cortical_null_raw(
            assets.sim_info, assets.fwd_ctx_mag, assets.labels, w_base_hat, w_targ_hat,
            er_seg_r, float(assets.snr_rec), band, onsets, base_len, targ_len, leak_rngs[r],
        )
        scale_ctx_leak[r] = float(scale_r)
        rec_leak_r = reconstruct_oscillatory(raw_leak_r, assets, band, onsets, base_len, targ_len)
        imag_max = max(imag_max, float(rec_leak_r["lcmv"]["imag_ratio"]))
        for m in OSC_METHODS:
            lb, lt, ldb = extract_deep_unit_metrics(rec_leak_r[m]["base_power"], rec_leak_r[m]["targ_power"], n_ctx)
            method_out[m]["leak_base_power"].append(lb)
            method_out[m]["leak_targ_power"].append(lt)
            method_out[m]["leak_db_mean"].append(ldb.mean(axis=0))
            method_out[m]["leak_ctx_db_mean"].append(rec_leak_r[m]["db"][:, :n_ctx].mean(axis=0))
        del raw_leak_r, rec_leak_r

    for m in OSC_METHODS:
        for key in ("leak_base_power", "leak_targ_power", "leak_db_mean", "leak_ctx_db_mean"):
            method_out[m][key] = np.stack(method_out[m][key], axis=0)
        leak_means = method_out[m]["leak_db_mean"]
        method_out[m]["surplus_db"] = method_out[m]["obs_db_mean"] - leak_means.mean(axis=0)
        method_out[m]["leak_db_sd"] = (
            leak_means.std(axis=0, ddof=1) if r_leak > 1 else np.zeros(len(DEEP_UNITS), dtype=np.float64)
        )

    return {
        "w_base_hat": w_base_hat, "w_targ_hat": w_targ_hat, "scale_ctx_leak": scale_ctx_leak,
        "lcmv_imag_ratio_max": imag_max, "methods": method_out,
    }


def _stack_method_records(records: list[dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    return {
        m: {key: np.stack([rec["methods"][m][key] for rec in records], axis=0) for key in records[0]["methods"][m]}
        for m in OSC_METHODS
    }


def run_closed_loop_subject_band(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    tier: str = "tier2b",
    r_leak: int = DEFAULT_R_LEAK,
    seed: int = DEFAULT_CLOSED_LOOP_SEED,
    cp4_dir: str | Path | None = None,
    assets: SubjectRun1Assets | None = None,
    cortical_weights: tuple[np.ndarray, np.ndarray] | None = None,
) -> WorkflowResult:
    """Run blind closed-loop validation (V1-V4) for one ``(subject, stream, band)``."""
    if band not in BANDS:
        raise ValueError(f"Unknown band {band!r}; expected one of {tuple(BANDS)}.")
    if tier not in CLOSED_LOOP_TIERS:
        raise ValueError(f"Unknown tier {tier!r}; expected one of {tuple(CLOSED_LOOP_TIERS)}.")
    if int(r_leak) < 1:
        raise ValueError(f"r_leak must be >= 1; got {r_leak}.")

    t0 = time.monotonic()
    spec = CLOSED_LOOP_TIERS[tier]
    n_null_blocks, r_leak_int = int(spec["n_null_blocks"]), int(r_leak)
    injections: tuple[tuple[str, float], ...] = spec["injections"]

    if assets is not None:
        run_assets, snr_source = assets, "provided"
    elif cp4_dir is not None:
        run_assets = load_run1_assets(project, subject, stream, band=band, snr_rec=_read_cp4_snr(cp4_dir, subject, stream, band))
        snr_source = "osc_json"
    else:
        run_assets, snr_source = load_run1_assets(project, subject, stream, band=band), "computed"
    if run_assets.snr_rec is None or not np.isfinite(float(run_assets.snr_rec)) or float(run_assets.snr_rec) <= 0.0:
        raise ValueError(f"snr_rec must be finite and positive; got {run_assets.snr_rec!r}.")

    sfreq = float(run_assets.sim_info["sfreq"])
    n_er = int(run_assets.er_clean.shape[1])
    crossfade = max(int(round(0.05 * sfreq)), 0)
    shifts_by_block = [closed_loop_null_shifts(n_er, b, n_null_blocks, r_leak_int) for b in range(n_null_blocks)]

    null_res = run_null_blocks(
        run_assets, subject=subject, stream=stream, band=band, seed=seed,
        n_null_blocks=n_null_blocks, cortical_weights=cortical_weights,
        er_segment_fn=lambda er, n, b, _nb: emptyroom_segment(er, n, shift=shifts_by_block[b][0], crossfade_samples=crossfade),
        block_rng_fn=lambda b: child_rng(seed, subject, stream, band, "cl_null_obs", b),
        on_block=lambda b, raw_b, _sc, ons, bl, tl: run_closed_loop_recording(
            raw_b, run_assets, band=band, onsets=ons, base_len=bl, targ_len=tl,
            leak_er_shifts=shifts_by_block[b][1],
            leak_rngs=[child_rng(seed, subject, stream, band, "cl_null_leak", b, r) for r in range(r_leak_int)],
        ),
    )
    n_sim, onsets, base_len, targ_len = int(null_res["n_sim"]), null_res["onsets"], null_res["base_len"], null_res["targ_len"]
    y_null_0, w_base_true, w_targ_true = null_res["y_null_0"], null_res["w_base"], null_res["w_targ"]
    null_scale_obs, null_results = null_res["scale_ctx_blocks"], null_res["block_results"]

    unit_structs = deep_unit_structures(run_assets.structures)
    ori_cache: dict[str, np.ndarray] = {}
    dipole_cache: dict[str, tuple[int, np.ndarray]] = {}
    inj_results: list[dict[str, Any]] = []
    inj_meta: list[tuple[str, int, float, int, np.ndarray, np.ndarray]] = []
    for unit_name, moment_nam in injections:
        if unit_name not in dipole_cache:
            dipole_cache[unit_name] = select_deep_dipole(run_assets.fwd, unit_structs, unit_name, locus="centroid")
            ori_cache[unit_name] = random_unit_vector(child_rng(seed, subject, stream, band, "cl_inj_ori", unit_name))
        vert_in_vol, pos_head_m = dipole_cache[unit_name]
        ori_unit = ori_cache[unit_name]
        raw_deep = simulate_burst_raw(
            run_assets.sim_info, run_assets.fwd_mag, vert_in_vol, float(moment_nam), band,
            n_sim, onsets, base_len, targ_len,
            child_rng(seed, subject, stream, band, "cl_inj_wave", unit_name, float(moment_nam)), ori_unit=ori_unit,
        )
        raw_inj = mne.io.RawArray(y_null_0 + raw_deep.get_data()[:, :n_sim], run_assets.sim_info.copy(), verbose=False)
        del raw_deep
        leak_shifts = closed_loop_injection_leak_shifts(
            n_er, r_leak_int, child_rng(seed, subject, stream, band, "cl_inj_er_shift", unit_name, float(moment_nam))
        )
        inj_results.append(
            run_closed_loop_recording(
                raw_inj, run_assets, band=band, onsets=onsets, base_len=base_len, targ_len=targ_len,
                leak_er_shifts=leak_shifts,
                leak_rngs=[child_rng(seed, subject, stream, band, "cl_inj_leak", unit_name, float(moment_nam), r) for r in range(r_leak_int)],
            )
        )
        inj_meta.append((unit_name, DEEP_UNITS.index(unit_name), float(moment_nam), int(vert_in_vol), pos_head_m, ori_unit))
        del raw_inj

    stem = f"sub-{subject}_proc-{stream}_band-{band}_tier-{tier}_closedloop"
    cl_dir = Path(out_dir) / "closed_loop"
    h5_path, json_path = cl_dir / f"{stem}.h5", cl_dir / f"{stem}.json"
    blind_meta: dict[str, Any] = {
        "subject": subject, "stream": stream, "band": band, "tier": tier, "seed": int(seed),
        "snr_rec": float(run_assets.snr_rec), "snr_source": snr_source,
        "n_null_blocks": n_null_blocks, "r_leak": r_leak_int, "n_injections": len(injections),
        "n_recons": (n_null_blocks + len(injections)) * (1 + r_leak_int),
        "n_trials_per_block": int(len(onsets)), "n_deep_units": len(DEEP_UNITS),
        "n_sim": n_sim, "n_er_samples": n_er, "sfreq": sfreq, "rank": run_assets.rank,
        "lcmv_imag_ratio_max": float(max(r["lcmv_imag_ratio_max"] for r in (*null_results, *inj_results))),
        "wall_s": round(float(time.monotonic() - t0), 3), "h5_file": h5_path.name,
        **provenance_metadata(hdf5=True),
    }

    h5_tree = {
        "deep_units": list(DEEP_UNITS),
        "methods": list(OSC_METHODS),
        "ctx_labels": [lbl.name for lbl in run_assets.labels],
        "w_base_true": w_base_true,
        "w_targ_true": w_targ_true,
        "null": {
            "w_base_hat": np.stack([r["w_base_hat"] for r in null_results], axis=0),
            "w_targ_hat": np.stack([r["w_targ_hat"] for r in null_results], axis=0),
            "scale_ctx_obs": null_scale_obs,
            "scale_ctx_leak": np.stack([r["scale_ctx_leak"] for r in null_results], axis=0),
            **_stack_method_records(null_results),
        },
        "injections": {
            "unit_names": [row[0] for row in inj_meta],
            "unit_indices": np.asarray([row[1] for row in inj_meta], dtype=np.int64),
            "moments_nam": np.asarray([row[2] for row in inj_meta], dtype=np.float64),
            "vert_in_vol": np.asarray([row[3] for row in inj_meta], dtype=np.int64),
            "pos_head_m": np.stack([row[4] for row in inj_meta], axis=0),
            "ori_unit": np.stack([row[5] for row in inj_meta], axis=0),
            "w_base_hat": np.stack([r["w_base_hat"] for r in inj_results], axis=0),
            "w_targ_hat": np.stack([r["w_targ_hat"] for r in inj_results], axis=0),
            "scale_ctx_leak": np.stack([r["scale_ctx_leak"] for r in inj_results], axis=0),
            **_stack_method_records(inj_results),
        },
    }
    write_hdf5_tree(h5_path, h5_tree, attrs=blind_meta, compress_min_size=1024, compression_opts=4)
    _write_blind_json(json_path, blind_meta, BLIND_CLOSED_LOOP_JSON_KEYS)
    return WorkflowResult(stage="deep_validation_closed_loop", outputs=[json_path, h5_path], settings=blind_meta)


def resolve_v5_parcels(labels: Sequence[mne.Label]) -> dict[str, Any]:
    """Resolve exact HCP-MMP1 parcel names and indices for V5 buried/medial controls."""
    name_to_idx = {lbl.name: i for i, lbl in enumerate(labels)}

    def _lookup(names: list[str]) -> np.ndarray:
        missing = [name for name in names if name not in name_to_idx]
        if missing:
            raise KeyError(f"Missing HCP-MMP1 labels for V5 controls: {missing}")
        return np.asarray([name_to_idx[name] for name in names], dtype=np.int32)

    insula = [f"{'L' if h == 'lh' else 'R'}_{c}_ROI-{h}" for c in V5_INSULA_CODES for h in ("lh", "rh")]
    opercular = [f"{'L' if h == 'lh' else 'R'}_{c}_ROI-{h}" for h in ("lh", "rh") for c in V5_OPERCULAR_LID_CODES]
    med_roi = [f"{'L' if h == 'lh' else 'R'}_{c}_ROI-{h}" for c in V5_MEDIAL_ROI_CODES for h in ("lh", "rh")]
    med_nbr = [f"{'L' if h == 'lh' else 'R'}_{c}_ROI-{h}" for c in V5_MEDIAL_NEIGHBOUR_CODES for h in ("lh", "rh")]
    med_all = med_roi + med_nbr
    return {
        "insula_names": insula, "insula_idx": _lookup(insula),
        "opercular_lid_names": opercular, "opercular_lid_idx": _lookup(opercular),
        "medial_roi_names": med_roi, "medial_roi_idx": _lookup(med_roi),
        "medial_neighbour_names": med_nbr, "medial_neighbour_idx": _lookup(med_nbr),
        "medial_all_names": med_all, "medial_all_idx": _lookup(med_all),
    }


def select_cortex_parcel_centroid(all_rr: np.ndarray, parcel_verts: np.ndarray) -> tuple[int, np.ndarray]:
    """Select the in-use cortical vertex closest to the parcel's geometric centroid."""
    verts = np.asarray(parcel_verts, dtype=int)
    if verts.size == 0:
        raise ValueError("Cannot select centroid vertex for an empty cortical parcel.")
    rr = np.asarray(all_rr[verts], dtype=np.float64)
    best = int(np.argmin(np.linalg.norm(rr - rr.mean(axis=0), axis=1)))
    return int(verts[best]), rr[best].copy()


def select_nearest_opercular_vertex(
    all_rr: np.ndarray, pos_ins_m: np.ndarray, opercular_parcel_indices: Sequence[int], parcel_verts_map: Sequence[np.ndarray],
) -> tuple[int, int, np.ndarray, float]:
    """Select the nearest Euclidean vertex inside the same-hemisphere opercular lid."""
    cand_v, cand_p = [], []
    for p_idx in opercular_parcel_indices:
        verts = np.asarray(parcel_verts_map[int(p_idx)], dtype=int)
        if verts.size > 0:
            cand_v.append(verts)
            cand_p.append(np.full(verts.size, int(p_idx), dtype=np.int32))
    if not cand_v:
        raise ValueError("Overlying opercular lid has no in-use cortical vertices.")
    verts_all, parcels_all = np.concatenate(cand_v), np.concatenate(cand_p)
    dists = np.linalg.norm(np.asarray(all_rr[verts_all], dtype=np.float64) - np.asarray(pos_ins_m)[None, :], axis=1)
    best = int(np.argmin(dists))
    v_op = int(verts_all[best])
    return v_op, int(parcels_all[best]), np.asarray(all_rr[v_op], dtype=np.float64).copy(), float(1000.0 * dists[best])


def build_v5_schedule(
    v5: dict[str, Any],
    insula_verts: np.ndarray,
    insula_pos: np.ndarray,
    op_nearest_verts: np.ndarray,
    op_nearest_pidx: np.ndarray,
    op_nearest_pos: np.ndarray,
    medial_verts: np.ndarray,
    medial_pos: np.ndarray,
) -> list[tuple[str, str, int, int, int, np.ndarray, float]]:
    """Build the 52-injection V5 schedule (18 insula + 18 opercular at 10/20/40 nAm, 16 medial at 20 nAm)."""
    schedule: list[tuple[str, str, int, int, int, np.ndarray, float]] = []
    for q_nam in V5_MOMENTS_NAM:
        for k in range(len(v5["insula_idx"])):
            schedule.append((
                "insula", v5["insula_names"][k], int(v5["insula_idx"][k]), int(v5["insula_idx"][k]),
                int(insula_verts[k]), insula_pos[k], float(q_nam),
            ))
    for q_nam in V5_MOMENTS_NAM:
        for k in range(len(v5["insula_idx"])):
            schedule.append((
                "opercular", f"op_near_{v5['insula_names'][k]}", int(op_nearest_pidx[k]), int(v5["insula_idx"][k]),
                int(op_nearest_verts[k]), op_nearest_pos[k], float(q_nam),
            ))
    n_med_roi = len(v5["medial_roi_idx"])
    for k in range(len(v5["medial_all_idx"])):
        kind = "medial_roi" if k < n_med_roi else "medial_neighbour"
        schedule.append((
            kind, v5["medial_all_names"][k], int(v5["medial_all_idx"][k]), int(v5["medial_all_idx"][k]),
            int(medial_verts[k]), medial_pos[k], BENCHMARK_MOMENT_NAM,
        ))
    return schedule


def run_v5_buried_cortex_controls(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    n_null_blocks: int = DEFAULT_N_NULL_BLOCKS,
    seed: int = DEFAULT_CLOSED_LOOP_SEED,
    cp4_dir: str | Path | None = None,
    assets: SubjectRun1Assets | None = None,
    cortical_weights: tuple[np.ndarray, np.ndarray] | None = None,
) -> WorkflowResult:
    """Run blind V5 buried (insula and operculum: 10/20/40 nAm) and medial (pre-SMA, mid-cingulate: 20 nAm) controls."""
    if band not in BANDS:
        raise ValueError(f"Unknown band {band!r}; expected one of {tuple(BANDS)}.")

    t0 = time.monotonic()
    n_null = int(n_null_blocks)
    if assets is not None:
        run_assets, snr_source = assets, "provided"
    elif cp4_dir is not None:
        run_assets = load_run1_assets(project, subject, stream, band=band, snr_rec=_read_cp4_snr(cp4_dir, subject, stream, band))
        snr_source = "osc_json"
    else:
        run_assets, snr_source = load_run1_assets(project, subject, stream, band=band), "computed"
    if run_assets.snr_rec is None or not np.isfinite(float(run_assets.snr_rec)) or float(run_assets.snr_rec) <= 0.0:
        raise ValueError(f"snr_rec must be finite and positive; got {run_assets.snr_rec!r}.")

    labels = run_assets.labels
    n_ctx = len(labels)
    all_rr = np.asarray(run_assets.fwd["source_rr"], dtype=np.float64)

    v5 = resolve_v5_parcels(labels)
    parcel_verts = [run_assets.avg_mat.getrow(i).indices.astype(np.int32) for i in range(n_ctx)]
    vert_to_parcel = np.full(run_assets.n_cortex, -1, dtype=np.int32)
    for p_idx, pv in enumerate(parcel_verts):
        if pv.size > 0:
            vert_to_parcel[pv] = p_idx

    lh_op = v5["opercular_lid_idx"][: len(V5_OPERCULAR_LID_CODES)]
    rh_op = v5["opercular_lid_idx"][len(V5_OPERCULAR_LID_CODES) :]
    insula_verts, insula_pos = np.empty(6, dtype=np.int32), np.empty((6, 3), dtype=np.float64)
    op_verts, op_pidx, op_pos, d_ins_op_mm = (
        np.empty(6, dtype=np.int32), np.empty(6, dtype=np.int32), np.empty((6, 3), dtype=np.float64), np.empty(6, dtype=np.float64)
    )
    for k, p_idx in enumerate(v5["insula_idx"]):
        insula_verts[k], insula_pos[k] = select_cortex_parcel_centroid(all_rr, parcel_verts[int(p_idx)])
        hemi_op = lh_op if labels[int(p_idx)].hemi == "lh" else rh_op
        op_verts[k], op_pidx[k], op_pos[k], d_ins_op_mm[k] = select_nearest_opercular_vertex(
            all_rr, insula_pos[k], hemi_op, parcel_verts
        )

    medial_verts, medial_pos = np.empty(16, dtype=np.int32), np.empty((16, 3), dtype=np.float64)
    for k, p_idx in enumerate(v5["medial_all_idx"]):
        medial_verts[k], medial_pos[k] = select_cortex_parcel_centroid(all_rr, parcel_verts[int(p_idx)])
    d_hemi_mm = np.array(
        [float(1000.0 * np.linalg.norm(medial_pos[2 * k] - medial_pos[2 * k + 1])) for k in range(len(V5_MEDIAL_ALL_CODES))],
        dtype=np.float64,
    )

    null_res = run_null_blocks(
        run_assets, subject=subject, stream=stream, band=band, seed=seed,
        n_null_blocks=n_null, return_lcmv_filters=True, cortical_weights=cortical_weights,
    )
    onsets, base_len, targ_len = null_res["onsets"], null_res["base_len"], null_res["targ_len"]
    n_sim = int(null_res["n_sim"])
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    y_null_0, y_null_0_band, null_pooled = null_res["y_null_0"], null_res["y_null_0_band"], null_res["null_pooled"]
    imag_max = float(null_res["lcmv_imag_ratio_max"])

    ins_targets = [parcel_verts[int(i)] for i in v5["insula_idx"]]
    med_targets = [parcel_verts[int(i)] for i in v5["medial_all_idx"]]
    ctf_data: dict[str, dict[str, np.ndarray]] = {}
    for m, estimator, src_ref in (
        ("sloreta", run_assets.inv, run_assets.inv["src"]),
        ("lcmv", null_res["lcmv_filters_0"], run_assets.fwd["src"]),
    ):
        resmat = resolution_matrix(run_assets.sim_info, estimator, run_assets.fwd, run_assets.operator)
        ins_ctx360, ins_energy = cortical_ctf_weights(resmat, src_ref, labels, ins_targets, avg_mat=run_assets.avg_mat, return_row_energy=True)
        med_ctx360, med_energy = cortical_ctf_weights(resmat, src_ref, labels, med_targets, avg_mat=run_assets.avg_mat, return_row_energy=True)
        ctf_data[m] = {
            "ctf_insula_ctx360": ins_ctx360, "ctf_insula_row_energy": ins_energy,
            "ctf_medial_ctx360": med_ctx360, "ctf_medial_row_energy": med_energy,
        }
        del resmat
    del null_res["lcmv_filters_0"]

    schedule = build_v5_schedule(v5, insula_verts, insula_pos, op_verts, op_pidx, op_pos, medial_verts, medial_pos)
    per_method_rows: dict[str, list[dict[str, Any]]] = {m: [] for m in OSC_METHODS}
    for kind, tag, inj_pidx, targ_pidx, v_global, pos_m, q_nam in schedule:
        raw_vert = simulate_burst_raw(
            run_assets.sim_info, run_assets.fwd_ctx_mag, int(v_global), q_nam, band,
            n_sim, onsets, base_len, targ_len, child_rng(seed, subject, stream, band, "v5", kind, tag, q_nam),
        )
        rec_inj, y_vert_band = inject_and_reconstruct(run_assets, y_null_0, raw_vert, band, onsets, base_len, targ_len)
        imag_max = max(imag_max, float(rec_inj["lcmv"]["imag_ratio"]))
        del raw_vert

        for m in OSC_METHODS:
            sc = score_injection(
                null_pooled[m], rec_inj[m], y_vert_band, y_null_0_band, targ_pidx, pos_m, all_rr,
                run_assets.n_cortex, parcel_verts[targ_pidx], targ_idx, null_pooled[m]["tau_pow"], n_ctx_labels=n_ctx,
            )
            v_peak = int(sc["v_peak_excess"])
            peak_pidx = int(vert_to_parcel[v_peak]) if sc["peak_in_cortex"] else -1
            per_method_rows[m].append({
                "inj_ctx_base_power": rec_inj[m]["base_power"][:, :n_ctx],
                "inj_ctx_targ_power": rec_inj[m]["targ_power"][:, :n_ctx],
                "inj_sensor_power_ratio": float(sc["inj_sensor_power_ratio"]),
                "inj_sensor_snr_db": float(sc["inj_sensor_snr_db"]),
                "fpr_at_p95": sc["ctx_fpr"],
                "single_win_auc_pow_target": float(sc["single_win_auc_pow"]),
                "single_win_auc_db_target": float(sc["single_win_auc_db"]),
                "dle_excess_mm": float(sc["dle_excess_mm"]), "dle_raw_mm": float(sc["dle_raw_mm"]),
                "v_peak_excess": np.int32(v_peak), "peak_pos_head_m": sc["peak_pos_head_m"],
                "peak_in_cortex": bool(sc["peak_in_cortex"]), "peak_parcel_idx": np.int32(peak_pidx),
                "peak_in_target_parcel": bool(peak_pidx == int(targ_pidx)),
                "peak_in_injected_parcel": bool(peak_pidx == int(inj_pidx)),
            })
        del rec_inj, y_vert_band

    v5_methods = {
        m: {key: np.asarray([row[key] for row in per_method_rows[m]]) for key in per_method_rows[m][0]}
        for m in OSC_METHODS
    }
    stem = f"sub-{subject}_proc-{stream}_band-{band}_v5controls"
    v5_dir = Path(out_dir) / "v5_controls"
    h5_path, json_path = v5_dir / f"{stem}.h5", v5_dir / f"{stem}.json"
    blind_meta: dict[str, Any] = {
        "subject": subject, "stream": stream, "band": band, "mode": "v5_buried_cortex",
        "buried_moments_nam": list(V5_MOMENTS_NAM), "seed": int(seed),
        "snr_rec": float(run_assets.snr_rec), "snr_source": snr_source, "n_null_blocks": n_null,
        "rank": run_assets.rank, "sfreq": float(run_assets.sim_info["sfreq"]), "n_sim": n_sim,
        "n_trials": int(len(onsets)), "n_recons": n_null + len(schedule), "n_injections": len(schedule),
        "lcmv_imag_ratio_max": float(imag_max), "wall_s": round(float(time.monotonic() - t0), 3),
        "h5_file": h5_path.name, **provenance_metadata(hdf5=True),
    }

    h5_tree: dict[str, Any] = {
        "meta": {
            "label_names": [lbl.name for lbl in labels],
            "label_n_verts": np.asarray([pv.size for pv in parcel_verts], dtype=np.int32),
            "insula_names": v5["insula_names"], "insula_parcel_idx": v5["insula_idx"],
            "opercular_lid_names": v5["opercular_lid_names"], "opercular_lid_parcel_idx": v5["opercular_lid_idx"],
            "medial_roi_names": v5["medial_roi_names"], "medial_neighbour_names": v5["medial_neighbour_names"],
            "medial_all_names": v5["medial_all_names"], "medial_all_parcel_idx": v5["medial_all_idx"],
            "inj_kind": [row[0] for row in schedule], "inj_name": [row[1] for row in schedule],
            "inj_parcel_idx": np.asarray([row[2] for row in schedule], dtype=np.int32),
            "target_parcel_idx": np.asarray([row[3] for row in schedule], dtype=np.int32),
            "inj_vert_global": np.asarray([row[4] for row in schedule], dtype=np.int32),
            "inj_pos_head_m": np.stack([row[5] for row in schedule], axis=0),
            "inj_moment_nam": np.asarray([row[6] for row in schedule], dtype=np.float64),
            "insula_vert_global": insula_verts, "insula_pos_head_m": insula_pos,
            "opercular_nearest_vert_global": op_verts, "opercular_nearest_parcel_idx": op_pidx,
            "opercular_nearest_pos_head_m": op_pos, "d_ins_op_mm": d_ins_op_mm,
            "medial_vert_global": medial_verts, "medial_pos_head_m": medial_pos,
            "medial_pair_codes": list(V5_MEDIAL_ALL_CODES), "d_hemi_mm": d_hemi_mm,
        },
        **{
            m: {
                "null_ctx_base_power": null_pooled[m]["base_power"][:, :n_ctx],
                "null_ctx_targ_power": null_pooled[m]["targ_power"][:, :n_ctx],
                "tau_pow_ctx": null_pooled[m]["tau_pow"][:n_ctx],
                **v5_methods[m],
                **ctf_data[m],
            }
            for m in OSC_METHODS
        },
    }
    write_hdf5_tree(
        h5_path, h5_tree, attrs={**blind_meta, "scale_ctx_null": float(null_res["scale_ctx_0"])},
        compress_min_size=1024, compression_opts=1,
    )
    _write_blind_json(json_path, blind_meta, BLIND_V5_JSON_KEYS)
    return WorkflowResult(stage="deep_validation_v5_controls", outputs=[json_path, h5_path], settings=blind_meta)


def check_blind_outputs(
    out_dir: str | Path,
    *,
    band: str = "beta",
    tier: str = "tier2b",
    subjects: Sequence[str] = ALL_SUBJECTS,
    streams: Sequence[str] = STREAMS,
    suites: Sequence[str] = ("closed_loop", "v5_controls"),
) -> dict[str, Any]:
    """Verify blind file completeness, zero partial/tmp files, JSON allowlists, positive SNR, and zero NaN/Inf."""
    suite_specs = {
        "closed_loop": ("closed_loop", f"tier-{tier}_closedloop", BLIND_CLOSED_LOOP_JSON_KEYS),
        "v5_controls": ("v5_controls", "v5controls", BLIND_V5_JSON_KEYS),
    }
    if not suites or any(s not in suite_specs for s in suites):
        raise ValueError(f"suites must be a non-empty subset of {tuple(suite_specs)}; got {suites!r}.")

    root = Path(out_dir)
    partial_files = sorted(
        str(p.relative_to(root)) for p in root.rglob("*")
        if p.is_file() and (p.name.endswith(".partial") or ".tmp" in p.name)
    )

    def _audit_suite(subdir: str, suffix: str, allowlist: frozenset[str]) -> dict[str, Any]:
        folder = root / subdir
        missing, bad_keys, nonfinite, snr_vals, wall_vals = [], [], [], [], []
        n_found = total_nan = total_inf = 0

        for sub in subjects:
            for stream in streams:
                stem = f"sub-{sub}_proc-{stream}_band-{band}_{suffix}"
                jp, hp = folder / f"{stem}.json", folder / f"{stem}.h5"
                if not jp.is_file() or not hp.is_file():
                    missing.append(f"{sub}/{stream}")
                    continue
                n_found += 1
                meta = json.loads(jp.read_text(encoding="utf-8"))
                extra = sorted(set(meta) - allowlist)
                if extra:
                    bad_keys.append({"file": jp.name, "extra_keys": extra})
                for key, positive in (("snr_rec", True), ("lcmv_imag_ratio_max", False)):
                    if key in meta:
                        raw_v = meta[key]
                        val = float("nan") if raw_v is None else float(raw_v)
                        if not np.isfinite(val) or (positive and val <= 0.0):
                            total_nan += int(np.isnan(val))
                            total_inf += int(np.isinf(val))
                            nonfinite.append({"file": jp.name, "dataset": f"json:{key}", "value": val})
                        elif key == "snr_rec":
                            snr_vals.append(val)
                if "wall_s" in meta:
                    wall_vals.append(float(meta["wall_s"]))

                with h5py.File(hp, "r") as handle:
                    def _visit(name: str, obj: Any) -> None:
                        nonlocal total_nan, total_inf
                        if isinstance(obj, h5py.Dataset) and np.issubdtype(obj.dtype, np.floating):
                            arr = obj[()]
                            nn, ni = int(np.isnan(arr).sum()), int(np.isinf(arr).sum())
                            if nn or ni:
                                total_nan += nn
                                total_inf += ni
                                nonfinite.append({"file": hp.name, "dataset": name, "n_nan": nn, "n_inf": ni})

                    handle.visititems(_visit)

        n_expected = len(subjects) * len(streams)
        return {
            "ok": n_found == n_expected and not missing and not bad_keys and not nonfinite and total_nan == 0 and total_inf == 0,
            "n_expected": n_expected, "n_found": n_found, "missing": missing,
            "bad_json_keys": bad_keys, "n_nan": total_nan, "n_inf": total_inf, "nonfinite_datasets": nonfinite,
            "snr_rec_min": float(min(snr_vals)) if snr_vals else None,
            "snr_rec_median": float(np.median(snr_vals)) if snr_vals else None,
            "snr_rec_max": float(max(snr_vals)) if snr_vals else None,
            "wall_s_min": float(min(wall_vals)) if wall_vals else None,
            "wall_s_median": float(np.median(wall_vals)) if wall_vals else None,
            "wall_s_max": float(max(wall_vals)) if wall_vals else None,
        }

    report: dict[str, Any] = {
        "out_dir": str(root), "band": band, "tier": tier, "suites": list(suites),
        "n_partial_or_tmp": len(partial_files), "partial_or_tmp_files": partial_files,
    }
    ok = len(partial_files) == 0
    for name in suites:
        subdir, suffix, allowlist = suite_specs[name]
        report[name] = _audit_suite(subdir, suffix, allowlist)
        ok = ok and bool(report[name]["ok"])
    report["ok"] = ok

    check_path = root / "checks" / f"blind_check_band-{band}_tier-{tier}_suite-{'-'.join(suites)}.json"
    atomic_write_json(check_path, report)
    report["report_path"] = str(check_path)
    return report
