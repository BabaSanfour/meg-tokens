"""Closed-loop deep-source leakage test and buried/medial cortex controls.

Numerical arrays and minimal run attributes are stored inside HDF5 files only.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import h5py
import mne
import numpy as np
import pandas as pd
from coco_pipe.utils import resolve_n_jobs, run_task_batch
from scipy import stats
from scipy.spatial import KDTree

from meg_tokens.analysis.deep_sources_simulation import (
    SubjectRun1Assets,
    child_rng,
    cortical_task_weights,
    default_benchmark_dir,
    inject_and_reconstruct,
    load_run1_assets,
    make_trial_grid,
    nearest_centroid_vertex,
    power_to_db,
    reconstruct_narrowband,
    recorded_band_snr,
    require_verified_benchmark_dir,
    resolution_ctf_by_method,
    run_null_blocks,
    score_injection,
    select_deep_dipole,
    simulate_burst_raw,
    simulate_cortical_null_raw,
)
from meg_tokens.core import ProjectConfig, WorkflowResult
from meg_tokens.core.constants import (
    BAND_NAMES,
    BURIED_CORTEX_HDF5_COMPRESSION,
    BURIED_CORTEX_MOMENTS_NAM,
    CEREBELLUM_STRUCTURES,
    CLOSED_LOOP_HDF5_COMPRESSION,
    CLOSED_LOOP_MOMENTS_NAM,
    CLOSED_LOOP_SEED,
    CLOSED_LOOP_UNITS,
    DEEP_BENCHMARK_MOMENT_NAM,
    DEEP_BONFERRONI_ALPHA,
    DEEP_CI_LEVEL,
    DEEP_DETECTION_RESAMPLES,
    DEEP_INTERVAL_RESAMPLES,
    DEEP_LEAKAGE_REALISATIONS,
    DEEP_NULL_BLOCKS,
    DEEP_PERM_RESAMPLES,
    DEEP_SIM_BLOCK_S,
    DEEP_THRESHOLD_ATOL,
    DEEP_UNIT_ALTERNATIVE,
    DEEP_UNITS,
    HDF5_COMPRESS_MIN_SIZE,
    INSULA_PARCEL_CODES,
    M_TO_MM,
    MEDIAL_NEIGHBOUR_CODES,
    MEDIAL_ROI_CODES,
    MERGED_DEEP_UNITS,
    NULL_CALIBRATION_ALPHA,
    OPERCULAR_LID_CODES,
    POSITIVE_CONTROL_HIGH_MOMENT_NAM,
    POSITIVE_CONTROL_MIN_DET_20,
    POSITIVE_CONTROL_MIN_DET_40,
    Q80_THRESHOLD,
    SENSITIVITY_UNDERPOWERED_DET_20,
    SOURCE_METHODS,
    STREAMS,
    VOLUME_LABELS,
)
from meg_tokens.io import runtime_provenance, save_table, write_hdf5_tree
from meg_tokens.meg.band_power import half_length
from meg_tokens.meg.meg_bids import resolve_subjects
from meg_tokens.workflows.deep_sources_benchmark import require_complete_cohort

_PROVENANCE_PACKAGES: tuple[str, ...] = ("mne", "coco-pipe")
_MERGED_MEMBER_INDICES: tuple[tuple[int, ...], ...] = tuple(
    tuple(VOLUME_LABELS.index(member) for member in members)
    for members in MERGED_DEEP_UNITS.values()
)

_NULL_SURPLUS_COLS = (
    "band", "method", "stream", "unit", "n_subjects", "n_blocks", "surplus_med_db",
    "surplus_ci95_lo_db", "surplus_ci95_hi_db", "surplus_mean_db", "surplus_iqr_db",
    "leak_sd_med_db", "null_fpr", "null_fpr_one_sided",
)
_NULL_CAL_COLS = (
    "band", "method", "n_subjects", "n_units", "n_streams", "n_blocks", "n_tests", "n_reject",
    "fpr", "cell_fpr_threshold", "n_reject_one_sided", "fpr_one_sided",
    "null_calibration_verdict",
)
_SENSITIVITY_COLS = (
    "band", "method", "stream", "unit", "member", "row_type", "moment_nam", "n_subjects",
    "test_alternative", "surplus_med_db", "surplus_ci95_lo_db", "surplus_ci95_hi_db",
    "surplus_mean_db", "surplus_iqr_db", "p_perm", "p_perm_one_sided", "p_perm_two_sided",
    "detection_rate", "detection_rate_one_sided", "detection_rate_two_sided",
    "detection_rate_bonferroni", "worst_member", "open_loop_surplus_med_db",
    "open_loop_detection_rate", "open_loop_q80_nam", "attenuation_ratio", "q80_nam",
    "sensitivity_flag",
)
_POS_CTRL_COLS = (
    "band", "method", "n_subjects", "cb_min_det_20", "cb_min_det_40",
    "pass_20", "pass_40", "positive_control_verdict",
)
_BURIED_SUMMARY_COLS = (
    "band", "method", "stream", "kind", "inj_name", "inj_parcel", "target_parcel", "moment_nam",
    "n_subjects", "cohort_auc_db", "single_win_auc_db_med", "fpr_at_p95_med",
    "dle_excess_mm_med", "peak_in_target_frac", "peak_in_deep_frac",
    "peak_cortex_unassigned_frac", "d_ins_op_mm_med", "d_hemi_mm_med", "opercular_ctf_frac_med",
)
_INSULA_VERDICT_COLS = (
    "band", "method", "stream", "target_parcel", "moment_nam", "n_subjects", "insula_fpr_med",
    "opercular_fpr_med", "insula_single_win_auc_med", "opercular_single_win_auc_med",
    "insula_cohort_auc_db", "opercular_cohort_auc_db", "d_ins_op_mm_med",
    "opercular_ctf_frac_med", "buried_cortex_verdict",
)
_MEDIAL_SPILLOVER_COLS = (
    "band", "method", "stream", "inj_kind", "inj_parcel", "measured_parcel", "relation",
    "moment_nam", "n_subjects", "fpr_at_p95_med", "ctf_weight_med", "cohort_auc_db",
    "peak_in_measured_frac", "d_hemi_mm_med",
)


def binomial_fpr_upper_bound(
    n_tests: int,
    alpha: float = NULL_CALIBRATION_ALPHA,
    confidence: float = DEEP_CI_LEVEL,
) -> float:
    """Exact binomial upper-quantile FPR threshold for ``n_tests`` at level ``alpha``."""
    count = int(n_tests)
    if count <= 0:
        raise ValueError(f"n_tests must be positive (got {n_tests})")
    return float(stats.binom.ppf(float(confidence), count, float(alpha)) / count)


def phase_randomised_emptyroom(
    er_rfft: np.ndarray, n_er: int, n_sim: int, rng: np.random.Generator,
) -> np.ndarray:
    """Phase-randomised empty-room surrogate preserving amplitude spectra and covariance."""
    n_full = int(n_er)
    spec = np.array(er_rfft, dtype=np.complex128, copy=True)
    stop = (n_full + 1) // 2
    spec[:, 1:stop] *= np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=stop - 1))
    return np.ascontiguousarray(np.fft.irfft(spec, n=n_full, axis=1)[:, : int(n_sim)], float)


def extract_deep_unit_metrics(
    rec_method: Mapping[str, np.ndarray],
    n_ctx: int,
    structures: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-trial base, target, and dB for 17 ``VOLUME_LABELS`` + 2 vertex-weighted merged units."""
    base_17 = rec_method["base_power"][:, n_ctx:]
    targ_17 = rec_method["targ_power"][:, n_ctx:]
    weights = np.zeros((len(VOLUME_LABELS), len(_MERGED_MEMBER_INDICES)), dtype=np.float64)
    for col, idx in enumerate(_MERGED_MEMBER_INDICES):
        cnt = np.asarray([len(structures[VOLUME_LABELS[i]]) for i in idx], dtype=np.float64)
        weights[list(idx), col] = cnt / cnt.sum()
    merged_base = base_17 @ weights
    merged_targ = targ_17 @ weights
    return (
        np.hstack([base_17, merged_base]),
        np.hstack([targ_17, merged_targ]),
        np.hstack([rec_method["db"][:, n_ctx:], power_to_db(merged_targ, merged_base)]),
    )


def _leakage_test_rep_task(
    task: tuple[np.random.Generator, np.random.Generator],
    *,
    assets: SubjectRun1Assets,
    w_base_hat: np.ndarray,
    w_targ_hat: np.ndarray,
    snr_meas: float,
    band: str,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    er_rfft: np.ndarray,
    n_er: int,
    n_sim: int,
    n_ctx: int,
) -> dict[str, Any]:
    er_rng, ctx_rng = task
    er_seg_r = phase_randomised_emptyroom(er_rfft, n_er, n_sim, er_rng)
    raw_leak_r = simulate_cortical_null_raw(
        assets.sim_info, assets.fwd_ctx_mag, assets.labels, w_base_hat, w_targ_hat,
        er_seg_r, snr_meas, band, onsets, base_len, targ_len, ctx_rng,
    )
    rec_leak_r = reconstruct_narrowband(raw_leak_r, assets, band, onsets, base_len, targ_len)
    methods: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for method in SOURCE_METHODS:
        lb, lt, ldb = extract_deep_unit_metrics(rec_leak_r[method], n_ctx, assets.structures)
        methods[method] = (lb, lt, ldb.mean(axis=0))
    return {"imag_ratio": float(rec_leak_r["lcmv"]["imag_ratio"]), "methods": methods}


def run_leakage_test_recording(
    raw_obs: mne.io.BaseRaw,
    assets: SubjectRun1Assets,
    *,
    band: str,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    er_rfft: np.ndarray,
    leak_er_rngs: Sequence[np.random.Generator],
    leak_rngs: Sequence[np.random.Generator],
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Run one 3-step closed-loop leakage-test recording (``1 + R`` reconstructions)."""
    max_workers = resolve_n_jobs(n_jobs)
    n_ctx = len(assets.labels)
    n_sim = int(raw_obs.n_times)
    n_er = int(assets.er_clean.shape[1])

    snr_meas = recorded_band_snr(raw_obs, float(assets.er_band_power), band)
    rec_obs = reconstruct_narrowband(raw_obs, assets, band, onsets, base_len, targ_len)
    imag_max = float(rec_obs["lcmv"]["imag_ratio"])
    w_base_hat = np.sqrt(np.maximum(rec_obs["sloreta"]["base_power"][:, :n_ctx].mean(axis=0), 0.0))
    w_targ_hat = np.sqrt(np.maximum(rec_obs["sloreta"]["targ_power"][:, :n_ctx].mean(axis=0), 0.0))

    method_out: dict[str, dict[str, Any]] = {}
    for method in SOURCE_METHODS:
        obs_b, obs_t, obs_db = extract_deep_unit_metrics(rec_obs[method], n_ctx, assets.structures)
        method_out[method] = {
            "obs_base_power": obs_b,
            "obs_targ_power": obs_t,
            "obs_db_mean": obs_db.mean(axis=0),
        }
    del rec_obs

    leak_worker = partial(
        _leakage_test_rep_task,
        assets=assets, w_base_hat=w_base_hat, w_targ_hat=w_targ_hat, snr_meas=snr_meas,
        band=band, onsets=onsets, base_len=base_len, targ_len=targ_len,
        er_rfft=er_rfft, n_er=n_er, n_sim=n_sim, n_ctx=n_ctx,
    )
    leak_results = run_task_batch(list(zip(leak_er_rngs, leak_rngs)), leak_worker, max_workers)

    imag_max = max([imag_max, *(float(res["imag_ratio"]) for res in leak_results)])
    for method in SOURCE_METHODS:
        lb, lt, ldb = zip(*(res["methods"][method] for res in leak_results))
        method_out[method].update({
            "leak_base_power": np.stack(lb, axis=0),
            "leak_targ_power": np.stack(lt, axis=0),
            "leak_db_mean": np.stack(ldb, axis=0),
        })

    return {
        "snr_meas": snr_meas,
        "lcmv_imag_ratio_max": imag_max,
        "methods": method_out,
    }


def _stack_method_records(records: list[dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    return {
        method: {
            key: np.stack([rec["methods"][method][key] for rec in records], axis=0)
            for key in records[0]["methods"][method]
        }
        for method in SOURCE_METHODS
    }


def _leakage_test_null_task(
    task: tuple[
        int,
        np.random.Generator,
        np.random.Generator,
        list[np.random.Generator],
        list[np.random.Generator],
    ],
    *,
    run_assets: SubjectRun1Assets,
    w_base: np.ndarray,
    w_targ: np.ndarray,
    band: str,
    er_rfft: np.ndarray,
    n_er: int,
    n_sim: int,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
) -> tuple[dict[str, Any], np.ndarray | None]:
    block_idx, er_obs_rng, ctx_obs_rng, leak_er_rngs, leak_rngs = task
    er_obs = phase_randomised_emptyroom(er_rfft, n_er, n_sim, er_obs_rng)
    raw_b = simulate_cortical_null_raw(
        run_assets.sim_info, run_assets.fwd_ctx_mag, run_assets.labels, w_base, w_targ,
        er_obs, float(run_assets.snr_rec), band, onsets, base_len, targ_len, ctx_obs_rng,
    )
    y_null_0 = raw_b.get_data()[:, :n_sim].copy() if block_idx == 0 else None
    rec = run_leakage_test_recording(
        raw_b, run_assets, band=band, onsets=onsets, base_len=base_len, targ_len=targ_len,
        er_rfft=er_rfft, leak_er_rngs=leak_er_rngs, leak_rngs=leak_rngs, n_jobs=1,
    )
    return rec, y_null_0


def _leakage_test_inj_task(
    task: tuple[
        int,
        np.ndarray,
        float,
        np.random.Generator,
        list[np.random.Generator],
        list[np.random.Generator],
    ],
    *,
    run_assets: SubjectRun1Assets,
    y_null_0: np.ndarray,
    band: str,
    er_rfft: np.ndarray,
    n_sim: int,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
) -> dict[str, Any]:
    vert_in_vol, ori_unit, moment_nam, wave_rng, leak_er_rngs, leak_rngs = task
    raw_deep = simulate_burst_raw(
        run_assets.sim_info, run_assets.fwd_mag, vert_in_vol, moment_nam, band,
        n_sim, onsets, base_len, targ_len, wave_rng, ori_unit=ori_unit,
    )
    raw_inj = mne.io.RawArray(
        y_null_0 + raw_deep.get_data()[:, :n_sim], run_assets.sim_info.copy(), verbose=False,
    )
    del raw_deep
    return run_leakage_test_recording(
        raw_inj, run_assets, band=band, onsets=onsets, base_len=base_len, targ_len=targ_len,
        er_rfft=er_rfft, leak_er_rngs=leak_er_rngs, leak_rngs=leak_rngs, n_jobs=1,
    )


def run_leakage_test_subject_band(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    benchmark_dir: str | Path,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Run closed-loop leakage-test simulation for one subject, stream, and band."""
    if benchmark_dir is None:
        raise ValueError("benchmark_dir is required")
    max_workers = resolve_n_jobs(n_jobs)
    run_assets = load_run1_assets(
        project, subject, stream, band=band, benchmark_dir=benchmark_dir,
    )
    er_rfft = np.fft.rfft(run_assets.er_clean, axis=1)
    n_er = int(run_assets.er_clean.shape[1])
    w_base, w_targ = cortical_task_weights(run_assets.layout, subject, stream, band)
    sfreq = float(run_assets.sim_info["sfreq"])
    n_sim = int(round(DEEP_SIM_BLOCK_S * sfreq))
    onsets, base_len, targ_len, _ = make_trial_grid(sfreq, n_sim, half_length(sfreq, band))

    make_rng = partial(child_rng, CLOSED_LOOP_SEED, subject, stream, band)
    null_tasks = [
        (
            b_idx,
            make_rng("er_surrogate", "null_calibration", b_idx, "obs"),
            make_rng("null_calibration_obs", b_idx),
            [
                make_rng("er_surrogate", "null_calibration", b_idx, "leak", r)
                for r in range(DEEP_LEAKAGE_REALISATIONS)
            ],
            [make_rng("null_calibration_leak", b_idx, r) for r in range(DEEP_LEAKAGE_REALISATIONS)],
        )
        for b_idx in range(DEEP_NULL_BLOCKS)
    ]
    null_worker = partial(
        _leakage_test_null_task,
        run_assets=run_assets, w_base=w_base, w_targ=w_targ, band=band,
        er_rfft=er_rfft, n_er=n_er, n_sim=n_sim, onsets=onsets,
        base_len=base_len, targ_len=targ_len,
    )
    null_pairs = run_task_batch(null_tasks, null_worker, max_workers)
    null_results = [rec for rec, _ in null_pairs]
    y_null_0 = null_pairs[0][1]

    inj_tasks = []
    inj_meta: list[tuple[str, str, float]] = []
    for unit_name in CLOSED_LOOP_UNITS:
        for member_name in MERGED_DEEP_UNITS.get(unit_name, (unit_name,)):
            site_tag = (
                unit_name
                if member_name == unit_name
                else f"sensitivity_{unit_name}_{member_name}"
            )
            vert_in_vol, _ = select_deep_dipole(run_assets.fwd, run_assets.structures, member_name)
            ori_unit = np.asarray(
                stats.uniform_direction(3).rvs(
                    random_state=make_rng("sensitivity_ori", site_tag)
                ),
                dtype=np.float64,
            )
            for moment_nam in CLOSED_LOOP_MOMENTS_NAM:
                q_val = float(moment_nam)
                inj_tasks.append((
                    vert_in_vol,
                    ori_unit,
                    q_val,
                    make_rng("sensitivity_wave", site_tag, q_val),
                    [
                        make_rng("er_surrogate", "sensitivity", site_tag, q_val, r)
                        for r in range(DEEP_LEAKAGE_REALISATIONS)
                    ],
                    [
                        make_rng("sensitivity_leak", site_tag, q_val, r)
                        for r in range(DEEP_LEAKAGE_REALISATIONS)
                    ],
                ))
                inj_meta.append((unit_name, member_name, q_val))

    inj_worker = partial(
        _leakage_test_inj_task,
        run_assets=run_assets, y_null_0=y_null_0, band=band, er_rfft=er_rfft,
        n_sim=n_sim, onsets=onsets, base_len=base_len, targ_len=targ_len,
    )
    inj_results = run_task_batch(inj_tasks, inj_worker, max_workers)

    h5_name = f"sub-{subject}_proc-{stream}_band-{band}_closed_loop.h5"
    h5_path = Path(out_dir) / "closed_loop" / h5_name
    all_records = (*null_results, *inj_results)
    attrs: dict[str, Any] = {
        "subject": subject,
        "stream": stream,
        "band": band,
        "seed": int(CLOSED_LOOP_SEED),
        "snr_rec": float(run_assets.snr_rec),
        "null_snr_meas": [r["snr_meas"] for r in null_results],
        "inj_snr_meas": [r["snr_meas"] for r in inj_results],
        "lcmv_imag_ratio_max": float(max(r["lcmv_imag_ratio_max"] for r in all_records)),
        **runtime_provenance(packages=_PROVENANCE_PACKAGES, hdf5=True),
    }
    h5_tree = {
        "null": _stack_method_records(null_results),
        "injections": {
            "unit_names": [row[0] for row in inj_meta],
            "member_names": [row[1] for row in inj_meta],
            "moments_nam": np.asarray([row[2] for row in inj_meta], dtype=np.float64),
            **_stack_method_records(inj_results),
        },
    }
    write_hdf5_tree(
        h5_path, h5_tree, attrs=attrs,
        compress_min_size=HDF5_COMPRESS_MIN_SIZE,
        compression_opts=CLOSED_LOOP_HDF5_COMPRESSION,
    )
    return WorkflowResult(stage="deep_sources_leakage_test", outputs=(h5_path,), settings=attrs)


def resolve_buried_cortex_parcels(labels: Sequence[mne.Label]) -> dict[str, Any]:
    """Resolve exact HCP-MMP1 parcel names and indices for buried/medial cortex controls."""
    idx_of = {lbl.name: i for i, lbl in enumerate(labels)}

    def _hcp(code: str, hemi: str) -> str:
        return f"{'L' if hemi == 'lh' else 'R'}_{code}_ROI-{hemi}"

    def _idx(names: list[str]) -> np.ndarray:
        return np.asarray([idx_of[n] for n in names], dtype=np.int32)

    insula_names = [_hcp(c, h) for c in INSULA_PARCEL_CODES for h in ("lh", "rh")]
    opercular_names = [_hcp(c, h) for h in ("lh", "rh") for c in OPERCULAR_LID_CODES]
    medial_roi_names = [_hcp(c, h) for c in MEDIAL_ROI_CODES for h in ("lh", "rh")]
    medial_nb_names = [_hcp(c, h) for c in MEDIAL_NEIGHBOUR_CODES for h in ("lh", "rh")]
    medial_all_names = medial_roi_names + medial_nb_names
    return {
        "insula_names": insula_names,
        "insula_idx": _idx(insula_names),
        "opercular_lid_idx": _idx(opercular_names),
        "medial_roi_idx": _idx(medial_roi_names),
        "medial_all_names": medial_all_names,
        "medial_all_idx": _idx(medial_all_names),
    }


def _buried_cortex_inj_task(
    task: tuple[int, int, np.ndarray, float, np.random.Generator],
    *,
    run_assets: SubjectRun1Assets,
    band: str,
    null_res: Mapping[str, Any],
    all_rr: np.ndarray,
    parcel_verts: Sequence[np.ndarray],
    vert_to_parcel: np.ndarray,
    n_ctx: int,
) -> tuple[float, dict[str, dict[str, Any]]]:
    targ_pidx, v_global, pos_m, q_nam, wave_rng = task
    raw_vert = simulate_burst_raw(
        run_assets.sim_info, run_assets.fwd_ctx_mag, v_global, q_nam, band,
        int(null_res["n_sim"]), null_res["onsets"], null_res["base_len"],
        null_res["targ_len"], wave_rng,
    )
    rec_inj, y_vert_band = inject_and_reconstruct(
        run_assets, null_res["y_null_0"], raw_vert, band,
        null_res["onsets"], null_res["base_len"], null_res["targ_len"],
    )
    imag_ratio = float(rec_inj["lcmv"]["imag_ratio"])
    del raw_vert

    rows_by_method: dict[str, dict[str, Any]] = {}
    for method in SOURCE_METHODS:
        sc = score_injection(
            null_res["null_pooled"][method], rec_inj[method], y_vert_band,
            null_res["y_null_0_band"], targ_pidx, pos_m, all_rr, run_assets.n_cortex,
            parcel_verts[targ_pidx], null_res["targ_idx"], n_ctx_labels=n_ctx,
        )
        peak_pidx = int(vert_to_parcel[int(sc["v_peak_excess"])]) if sc["peak_in_cortex"] else -1
        rows_by_method[method] = {
            "inj_ctx_base_power": rec_inj[method]["base_power"][:, :n_ctx],
            "inj_ctx_targ_power": rec_inj[method]["targ_power"][:, :n_ctx],
            "fpr_at_p95": sc["ctx_fpr"],
            "single_win_auc_db_target": float(sc["single_win_auc_db"]),
            "dle_excess_mm": float(sc["dle_excess_mm"]),
            "peak_parcel_idx": np.int32(peak_pidx),
            "peak_in_cortex": np.bool_(sc["peak_in_cortex"]),
        }
    return imag_ratio, rows_by_method


def run_buried_cortex_subject_band(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    benchmark_dir: str | Path,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Run buried (insula/operculum: 10/20/40 nAm) and medial (20 nAm) cortex controls."""
    if benchmark_dir is None:
        raise ValueError("benchmark_dir is required")
    max_workers = resolve_n_jobs(n_jobs)
    run_assets = load_run1_assets(
        project, subject, stream, band=band, benchmark_dir=benchmark_dir,
    )
    er_rfft = np.fft.rfft(run_assets.er_clean, axis=1)
    n_er = int(run_assets.er_clean.shape[1])
    labels = run_assets.labels
    n_ctx = len(run_assets.labels)
    all_rr = np.asarray(run_assets.fwd["source_rr"], dtype=np.float64)

    parcels = resolve_buried_cortex_parcels(labels)
    parcel_verts = [run_assets.avg_mat.getrow(i).indices.astype(np.int32) for i in range(n_ctx)]
    vert_to_parcel = np.full(run_assets.n_cortex, -1, dtype=np.int32)
    for p_idx, pv in enumerate(parcel_verts):
        vert_to_parcel[pv] = p_idx

    n_op_hemi = len(OPERCULAR_LID_CODES)
    op_lid_idx = parcels["opercular_lid_idx"]
    lh_op_verts = np.concatenate([parcel_verts[int(p)] for p in op_lid_idx[:n_op_hemi]])
    rh_op_verts = np.concatenate([parcel_verts[int(p)] for p in op_lid_idx[n_op_hemi:]])
    ins_pairs = [
        nearest_centroid_vertex(all_rr, parcel_verts[int(p)]) for p in parcels["insula_idx"]
    ]
    insula_verts = np.asarray([v for v, _ in ins_pairs], dtype=np.int32)
    insula_pos = np.stack([pos for _, pos in ins_pairs], axis=0)
    op_trees = {
        "lh": (lh_op_verts, KDTree(all_rr[lh_op_verts])),
        "rh": (rh_op_verts, KDTree(all_rr[rh_op_verts])),
    }
    op_verts_list: list[int] = []
    d_ins_op_list: list[float] = []
    for k, p in enumerate(parcels["insula_idx"]):
        hemi_verts, tree = op_trees[labels[int(p)].hemi]
        dist_m, best = tree.query(insula_pos[k])
        op_verts_list.append(int(hemi_verts[int(best)]))
        d_ins_op_list.append(float(M_TO_MM * float(dist_m)))
    op_verts = np.asarray(op_verts_list, dtype=np.int32)
    op_pidx = vert_to_parcel[op_verts]
    op_pos = all_rr[op_verts].copy()
    d_ins_op_mm = np.asarray(d_ins_op_list, dtype=np.float64)

    med_pairs = [
        nearest_centroid_vertex(all_rr, parcel_verts[int(p)]) for p in parcels["medial_all_idx"]
    ]
    medial_verts = np.asarray([v for v, _ in med_pairs], dtype=np.int32)
    medial_pos = np.stack([pos for _, pos in med_pairs], axis=0)
    d_hemi_mm = M_TO_MM * np.linalg.norm(medial_pos[0::2] - medial_pos[1::2], axis=1)

    make_rng = partial(child_rng, CLOSED_LOOP_SEED, subject, stream, band)
    n_sim = int(round(DEEP_SIM_BLOCK_S * float(run_assets.sim_info["sfreq"])))
    null_res = run_null_blocks(
        run_assets,
        subject=subject,
        stream=stream,
        band=band,
        seed=CLOSED_LOOP_SEED,
        er_segment_fn=lambda block_idx: phase_randomised_emptyroom(
            er_rfft, n_er, n_sim, make_rng("er_surrogate", "buried_cortex_null", block_idx),
        ),
        n_jobs=max_workers,
    )
    null_pooled = null_res["null_pooled"]
    imag_max = float(null_res["lcmv_imag_ratio_max"])

    ctf_raw = resolution_ctf_by_method(
        run_assets,
        null_res.pop("lcmv_filters_0"),
        {
            "insula": [parcel_verts[int(i)] for i in parcels["insula_idx"]],
            "medial": [parcel_verts[int(i)] for i in parcels["medial_all_idx"]],
        },
    )
    ctf_data = {
        method: {
            "ctf_insula_ctx360": ctf_raw[method]["insula"],
            "ctf_medial_ctx360": ctf_raw[method]["medial"],
        }
        for method in SOURCE_METHODS
    }

    n_med_roi = len(parcels["medial_roi_idx"])
    schedule = [
        *(
            (
                "insula", parcels["insula_names"][k], int(parcels["insula_idx"][k]),
                int(parcels["insula_idx"][k]), int(insula_verts[k]), insula_pos[k], float(q_val),
            )
            for q_val in BURIED_CORTEX_MOMENTS_NAM
            for k in range(len(parcels["insula_idx"]))
        ),
        *(
            (
                "opercular", f"op_near_{parcels['insula_names'][k]}", int(op_pidx[k]),
                int(parcels["insula_idx"][k]), int(op_verts[k]), op_pos[k], float(q_val),
            )
            for q_val in BURIED_CORTEX_MOMENTS_NAM
            for k in range(len(parcels["insula_idx"]))
        ),
        *(
            (
                "medial_roi" if k < n_med_roi else "medial_neighbour",
                parcels["medial_all_names"][k], int(parcels["medial_all_idx"][k]),
                int(parcels["medial_all_idx"][k]), int(medial_verts[k]), medial_pos[k],
                DEEP_BENCHMARK_MOMENT_NAM,
            )
            for k in range(len(parcels["medial_all_idx"]))
        ),
    ]
    inj_tasks = [
        (targ_pidx, int(v_global), pos_m, q_nam, make_rng("buried_cortex", kind, tag, q_nam))
        for kind, tag, _inj_pidx, targ_pidx, v_global, pos_m, q_nam in schedule
    ]
    inj_worker = partial(
        _buried_cortex_inj_task,
        run_assets=run_assets, band=band, null_res=null_res, all_rr=all_rr,
        parcel_verts=parcel_verts, vert_to_parcel=vert_to_parcel, n_ctx=n_ctx,
    )
    inj_outputs = run_task_batch(inj_tasks, inj_worker, max_workers)

    imag_max = max([imag_max, *(img for img, _ in inj_outputs)])
    bc_methods = {
        method: {
            key: np.asarray([rows[method][key] for _, rows in inj_outputs])
            for key in inj_outputs[0][1][method]
        }
        for method in SOURCE_METHODS
    }
    h5_name = f"sub-{subject}_proc-{stream}_band-{band}_buried_cortex.h5"
    h5_path = Path(out_dir) / "buried_cortex" / h5_name
    attrs: dict[str, Any] = {
        "subject": subject,
        "stream": stream,
        "band": band,
        "seed": int(CLOSED_LOOP_SEED),
        "snr_rec": float(run_assets.snr_rec),
        "lcmv_imag_ratio_max": float(imag_max),
        **runtime_provenance(packages=_PROVENANCE_PACKAGES, hdf5=True),
    }
    h5_tree: dict[str, Any] = {
        "meta": {
            "label_names": [lbl.name for lbl in labels],
            "insula_parcel_idx": parcels["insula_idx"],
            "opercular_lid_parcel_idx": parcels["opercular_lid_idx"],
            "medial_all_parcel_idx": parcels["medial_all_idx"],
            "inj_kind": [row[0] for row in schedule],
            "inj_name": [row[1] for row in schedule],
            "inj_parcel_idx": np.asarray([row[2] for row in schedule], dtype=np.int32),
            "target_parcel_idx": np.asarray([row[3] for row in schedule], dtype=np.int32),
            "inj_moment_nam": np.asarray([row[6] for row in schedule], dtype=np.float64),
            "d_ins_op_mm": d_ins_op_mm,
            "d_hemi_mm": d_hemi_mm,
        },
        **{
            method: {
                "null_ctx_base_power": null_pooled[method]["base_power"][:, :n_ctx],
                "null_ctx_targ_power": null_pooled[method]["targ_power"][:, :n_ctx],
                **bc_methods[method],
                **ctf_data[method],
            }
            for method in SOURCE_METHODS
        },
    }
    write_hdf5_tree(
        h5_path, h5_tree, attrs=attrs,
        compress_min_size=HDF5_COMPRESS_MIN_SIZE,
        compression_opts=BURIED_CORTEX_HDF5_COMPRESSION,
    )
    return WorkflowResult(stage="deep_sources_buried_cortex", outputs=(h5_path,), settings=attrs)


def _sign_flip_pvalue(
    values: np.ndarray, *, alternative: str, n_perm: int, rng: np.random.Generator,
) -> np.ndarray | float:
    """One-sample sign-flip permutation p-value(s) along the last axis via SciPy."""
    arr = np.asarray(values, dtype=np.float64)
    res = stats.permutation_test(
        (arr,),
        lambda a, axis: np.mean(a, axis=axis),
        permutation_type="samples",
        vectorized=True,
        n_resamples=int(n_perm),
        batch=100,
        alternative=alternative,
        axis=-1,
        random_state=rng,
    )
    return float(res.pvalue) if arr.ndim == 1 else np.asarray(res.pvalue, dtype=np.float64)


def _median_ci95(
    values: np.ndarray, *, n_resamples: int, rng: np.random.Generator,
) -> tuple[float, float]:
    """Percentile 95% bootstrap confidence interval for the cohort median."""
    res = stats.bootstrap(
        (np.asarray(values, dtype=np.float64).ravel(),),
        np.median,
        n_resamples=int(n_resamples),
        confidence_level=DEEP_CI_LEVEL,
        method="percentile",
        random_state=rng,
    )
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def _q80_label(det_by_moment: Mapping[float, float]) -> str:
    for mom in sorted(det_by_moment):
        if det_by_moment[mom] >= Q80_THRESHOLD - DEEP_THRESHOLD_ATOL:
            return f"{mom:.1f}"
    return f">{max(det_by_moment):g}"


def _sensitivity_flag(det_by_moment: Mapping[float, float]) -> str:
    det_20 = det_by_moment.get(DEEP_BENCHMARK_MOMENT_NAM, float("nan"))
    if not np.isfinite(det_20):
        return "not computed"
    if det_20 < SENSITIVITY_UNDERPOWERED_DET_20 - DEEP_THRESHOLD_ATOL:
        return "UNDERPOWERED"
    return "ADEQUATE"


def _np_mean(values: pd.Series) -> float:
    return float(np.mean(values.to_numpy(dtype=np.float64)))


def _cohort_auc_db(grp: pd.DataFrame, n_sq: float) -> float:
    return float(
        stats.mannwhitneyu(
            grp["inj_db"].to_numpy(dtype=np.float64),
            grp["null_b0_db"].to_numpy(dtype=np.float64),
            nan_policy="raise",
        ).statistic
        / n_sq
    )


def _collect_suite_paths(
    root: Path, subdir: str, suffix: str, band: str, subjects: Sequence[str], *, ext: str = "h5",
) -> dict[str, list[Path]]:
    by_stream: dict[str, list[Path]] = {}
    seen: list[tuple[str, str, str]] = []
    for stream in STREAMS:
        paths: list[Path] = []
        for sub in subjects:
            fp = root / subdir / f"sub-{sub}_proc-{stream}_band-{band}_{suffix}.{ext}"
            if fp.is_file():
                paths.append(fp)
                seen.append((stream, band, sub))
        by_stream[stream] = paths
    require_complete_cohort(seen, subjects, STREAMS, (band,), subdir)
    return by_stream


def _load_closed_loop_frames(
    paths_by_stream: Mapping[str, Sequence[Path]],
    benchmark_paths_by_stream: Mapping[str, Sequence[Path]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, tuple[float, ...], int, int]:
    """Load closed-loop HDF5 and open-loop benchmark JSON files into long DataFrames."""
    null_surplus: dict[tuple[str, str], np.ndarray] = {}
    null_leak_sd: dict[tuple[str, str], np.ndarray] = {}
    inj_surplus: dict[tuple[str, str], np.ndarray] = {}
    inj_meta_ref: tuple[tuple[str, ...], tuple[str, ...], tuple[float, ...]] | None = None

    for stream in STREAMS:
        ns_acc: dict[str, list[np.ndarray]] = {m: [] for m in SOURCE_METHODS}
        sd_acc: dict[str, list[np.ndarray]] = {m: [] for m in SOURCE_METHODS}
        is_acc: dict[str, list[np.ndarray]] = {m: [] for m in SOURCE_METHODS}
        for hp in paths_by_stream[stream]:
            with h5py.File(hp, "r") as handle:
                inj_grp = handle["injections"]
                meta_key = (
                    tuple(inj_grp["unit_names"].asstr()[:]),
                    tuple(inj_grp["member_names"].asstr()[:]),
                    tuple(float(v) for v in inj_grp["moments_nam"][:]),
                )
                if inj_meta_ref is None:
                    inj_meta_ref = meta_key
                elif meta_key != inj_meta_ref:
                    raise ValueError(f"Mismatched closed-loop injection metadata in {hp}")
                for m in SOURCE_METHODS:
                    n_obs = np.asarray(handle["null"][m]["obs_db_mean"][:], dtype=np.float64)
                    n_leak = np.asarray(handle["null"][m]["leak_db_mean"][:], dtype=np.float64)
                    if not (np.all(np.isfinite(n_obs)) and np.all(np.isfinite(n_leak))):
                        raise ValueError(f"Non-finite null values in {hp} ({m})")
                    ns_acc[m].append(n_obs - n_leak.mean(axis=1))
                    sd_acc[m].append(n_leak.std(axis=1, ddof=1))

                    i_obs = np.asarray(inj_grp[m]["obs_db_mean"][:], dtype=np.float64)
                    i_leak = np.asarray(inj_grp[m]["leak_db_mean"][:], dtype=np.float64)
                    if not (np.all(np.isfinite(i_obs)) and np.all(np.isfinite(i_leak))):
                        raise ValueError(f"Non-finite injection values in {hp} ({m})")
                    is_acc[m].append(i_obs - i_leak.mean(axis=1))
        for m in SOURCE_METHODS:
            null_surplus[(m, stream)] = np.stack(ns_acc[m], axis=0)
            null_leak_sd[(m, stream)] = np.stack(sd_acc[m], axis=0)
            inj_surplus[(m, stream)] = np.stack(is_acc[m], axis=0)

    n_sub, n_blocks, _ = next(iter(null_surplus.values())).shape
    null_df = pd.MultiIndex.from_product(
        [SOURCE_METHODS, STREAMS, range(n_sub), range(n_blocks), DEEP_UNITS],
        names=["method", "stream", "subject_idx", "block_idx", "unit"],
    ).to_frame(index=False)
    null_df["surplus"] = np.stack(
        [np.stack([null_surplus[(m, s)] for s in STREAMS]) for m in SOURCE_METHODS]
    ).ravel()
    null_df["leak_sd"] = np.stack(
        [np.stack([null_leak_sd[(m, s)] for s in STREAMS]) for m in SOURCE_METHODS]
    ).ravel()

    assert inj_meta_ref is not None
    unit_names, member_names, moments_nam = inj_meta_ref
    unit_col = {u: i for i, u in enumerate(DEEP_UNITS)}
    inj_arange = np.arange(len(unit_names), dtype=int)
    targ_cols = np.asarray([unit_col[u] for u in unit_names], dtype=int)
    inj_df = pd.MultiIndex.from_product(
        [SOURCE_METHODS, STREAMS, range(len(unit_names)), range(n_sub)],
        names=["method", "stream", "inj_idx", "subject_idx"],
    ).to_frame(index=False)
    inj_df["unit"] = np.asarray(unit_names, dtype=object)[inj_df["inj_idx"]]
    inj_df["member"] = np.asarray(member_names, dtype=object)[inj_df["inj_idx"]]
    inj_df["moment_nam"] = np.asarray(moments_nam, dtype=np.float64)[inj_df["inj_idx"]]
    inj_df["surplus"] = np.stack(
        [
            np.stack([inj_surplus[(m, s)][:, inj_arange, targ_cols].T for s in STREAMS])
            for m in SOURCE_METHODS
        ]
    ).ravel()

    vol_idx = {name: idx for idx, name in enumerate(VOLUME_LABELS)}
    open_surplus: dict[tuple[str, str], np.ndarray] = {}
    open_moments: tuple[float, ...] | None = None
    for stream in STREAMS:
        open_acc: dict[str, list[np.ndarray]] = {m: [] for m in SOURCE_METHODS}
        for jp in benchmark_paths_by_stream[stream]:
            payload = json.loads(jp.read_text(encoding="utf-8"))
            n_blocks_open = int(payload["n_null_blocks"])
            if n_blocks_open <= 1:
                raise ValueError(f"Expected >1 null blocks in {jp}, got {n_blocks_open}")
            centroid_rows = [row for row in payload["injections"] if row["locus"] == "centroid"]
            cur_moms = tuple(sorted({float(row["moment_nam"]) for row in centroid_rows}))
            if not cur_moms:
                raise ValueError(f"No centroid injections in {jp}")
            if open_moments is None:
                open_moments = cur_moms
            elif cur_moms != open_moments:
                raise ValueError(f"Mismatched open-loop moments in {jp}")
            mom_idx = {mom: idx for idx, mom in enumerate(open_moments)}
            for m in SOURCE_METHODS:
                null_all = np.asarray(payload["null"][m]["null_db_mean"], dtype=np.float64)
                null_b0 = np.asarray(payload["null"][m]["null_b0_db_mean"], dtype=np.float64)
                null_b14 = (n_blocks_open * null_all - null_b0) / float(n_blocks_open - 1)
                if not np.all(np.isfinite(null_b14)):
                    raise ValueError(f"Non-finite open-loop null values in {jp} ({m})")
                inj_db = np.full((len(open_moments), len(VOLUME_LABELS)), np.nan, dtype=np.float64)
                for row in centroid_rows:
                    if row["method"] == m:
                        val = float(row["inj_db_mean"])
                        if not np.isfinite(val):
                            raise ValueError(f"Non-finite open-loop injection in {jp} ({m})")
                        inj_db[mom_idx[float(row["moment_nam"])], vol_idx[row["structure"]]] = val
                open_acc[m].append(inj_db - null_b14[None, :])
        for m in SOURCE_METHODS:
            open_surplus[(m, stream)] = np.stack(open_acc[m], axis=0)

    assert open_moments is not None
    open_df = pd.MultiIndex.from_product(
        [SOURCE_METHODS, STREAMS, open_moments, VOLUME_LABELS, range(n_sub)],
        names=["method", "stream", "moment_nam", "member", "subject_idx"],
    ).to_frame(index=False)
    open_df["surplus"] = np.stack(
        [
            np.stack([open_surplus[(m, s)].transpose(1, 2, 0) for s in STREAMS])
            for m in SOURCE_METHODS
        ]
    ).ravel()
    return null_df, inj_df, open_df, open_moments, n_sub, n_blocks


def _aggregate_closed_loop(
    paths_by_stream: Mapping[str, Sequence[Path]],
    benchmark_paths_by_stream: Mapping[str, Sequence[Path]],
    *,
    band: str,
    n_boot: int,
    n_perm: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate one band of closed-loop HDF5 and open-loop benchmark JSON files."""
    null_df, inj_df, open_df, open_moments, n_sub, n_blocks = _load_closed_loop_frames(
        paths_by_stream, benchmark_paths_by_stream
    )
    null_perm_rng = partial(child_rng, CLOSED_LOOP_SEED, "null_calibration_perm", band)
    null_boot_rng = partial(child_rng, CLOSED_LOOP_SEED, "null_surplus_boot", band)
    sens_boot_rng = partial(child_rng, CLOSED_LOOP_SEED, "sensitivity_boot", band)
    sens_perm_rng = partial(child_rng, CLOSED_LOOP_SEED, "sensitivity_perm", band)

    block_df = pd.DataFrame([
        {
            "method": method,
            "stream": stream,
            "unit": unit,
            "block_idx": int(block_idx),
            "reject_two": int(
                _sign_flip_pvalue(
                    vals, alternative="two-sided", n_perm=n_perm,
                    rng=null_perm_rng(method, stream, unit, int(block_idx)),
                )
                < NULL_CALIBRATION_ALPHA
            ),
            "reject_one": int(
                _sign_flip_pvalue(
                    vals, alternative="greater", n_perm=n_perm,
                    rng=null_perm_rng(method, stream, unit, int(block_idx)),
                )
                < NULL_CALIBRATION_ALPHA
            ),
        }
        for (method, stream, unit, block_idx), grp in null_df.groupby(
            ["method", "stream", "unit", "block_idx"], sort=False
        )
        for vals in (grp["surplus"].to_numpy(dtype=np.float64),)
    ])

    null_sub_df = null_df.groupby(
        ["method", "stream", "unit", "subject_idx"], sort=False, as_index=False
    ).agg(surplus=("surplus", _np_mean), leak_sd=("leak_sd", _np_mean))
    unit_fpr = block_df.groupby(["method", "stream", "unit"], sort=False, as_index=False).agg(
        null_fpr=("reject_two", "mean"),
        null_fpr_one_sided=("reject_one", "mean"),
    )
    null_surplus_df = (
        null_sub_df.groupby(["method", "stream", "unit"], sort=False, as_index=False)
        .agg(
            surplus_med_db=("surplus", "median"),
            surplus_mean_db=("surplus", _np_mean),
            surplus_iqr_db=("surplus", stats.iqr),
            leak_sd_med_db=("leak_sd", "median"),
        )
        .merge(unit_fpr, on=["method", "stream", "unit"], how="left", sort=False)
    )
    null_cis = [
        _median_ci95(
            grp["surplus"].to_numpy(dtype=np.float64),
            n_resamples=DEEP_INTERVAL_RESAMPLES,
            rng=null_boot_rng(method, stream, unit),
        )
        for (method, stream, unit), grp in null_sub_df.groupby(
            ["method", "stream", "unit"], sort=False
        )
    ]
    null_surplus_df["band"] = band
    null_surplus_df["n_subjects"] = n_sub
    null_surplus_df["n_blocks"] = n_blocks
    null_surplus_df["surplus_ci95_lo_db"] = [lo for lo, _ in null_cis]
    null_surplus_df["surplus_ci95_hi_db"] = [hi for _, hi in null_cis]
    null_surplus_df = null_surplus_df[list(_NULL_SURPLUS_COLS)]

    null_cal_df = block_df.groupby("method", sort=False, as_index=False).agg(
        n_tests=("reject_two", "size"),
        n_reject=("reject_two", "sum"),
        n_reject_one_sided=("reject_one", "sum"),
    )
    null_cal_df["band"] = band
    null_cal_df["n_subjects"] = n_sub
    null_cal_df["n_units"] = len(DEEP_UNITS)
    null_cal_df["n_streams"] = len(STREAMS)
    null_cal_df["n_blocks"] = n_blocks
    null_cal_df["fpr"] = null_cal_df["n_reject"] / null_cal_df["n_tests"]
    null_cal_df["cell_fpr_threshold"] = [
        binomial_fpr_upper_bound(int(n_t)) for n_t in null_cal_df["n_tests"]
    ]
    null_cal_df["fpr_one_sided"] = null_cal_df["n_reject_one_sided"] / null_cal_df["n_tests"]
    null_cal_df["null_calibration_verdict"] = np.where(
        null_cal_df["fpr"] <= null_cal_df["cell_fpr_threshold"] + DEEP_THRESHOLD_ATOL,
        "PASS",
        "FAIL_UNCALIBRATED",
    )
    null_cal_df = null_cal_df[list(_NULL_CAL_COLS)]

    sens_rows: list[dict[str, Any]] = []
    for (method, stream, u_name, mem_name, mom), grp in inj_df.groupby(
        ["method", "stream", "unit", "member", "moment_nam"], sort=False
    ):
        mom_val = float(mom)
        vals = grp["surplus"].to_numpy(dtype=np.float64)
        test_alt = DEEP_UNIT_ALTERNATIVE[u_name]
        tags = (method, stream, u_name, mem_name, mom_val)
        boot = vals[sens_boot_rng(*tags).integers(0, n_sub, size=(int(n_boot), n_sub))]
        p_b1 = _sign_flip_pvalue(
            boot, alternative="greater", n_perm=n_perm, rng=sens_perm_rng(*tags, "boot"),
        )
        p_b2 = _sign_flip_pvalue(
            boot, alternative="two-sided", n_perm=n_perm, rng=sens_perm_rng(*tags, "boot"),
        )
        det_one = float(np.mean(p_b1 < NULL_CALIBRATION_ALPHA))
        det_two = float(np.mean(p_b2 < NULL_CALIBRATION_ALPHA))
        p_b_prim = p_b1 if test_alt == "greater" else p_b2
        ci_lo, ci_hi = _median_ci95(
            vals, n_resamples=DEEP_INTERVAL_RESAMPLES, rng=sens_boot_rng(*tags, "ci"),
        )
        p_one = _sign_flip_pvalue(
            vals, alternative="greater", n_perm=n_perm, rng=sens_perm_rng(*tags),
        )
        p_two = _sign_flip_pvalue(
            vals, alternative="two-sided", n_perm=n_perm, rng=sens_perm_rng(*tags),
        )
        sens_rows.append({
            "band": band,
            "method": method,
            "stream": stream,
            "unit": u_name,
            "member": mem_name,
            "row_type": "member" if u_name in MERGED_DEEP_UNITS else "unit",
            "moment_nam": mom_val,
            "n_subjects": n_sub,
            "test_alternative": test_alt,
            "surplus_med_db": float(np.median(vals)),
            "surplus_ci95_lo_db": ci_lo,
            "surplus_ci95_hi_db": ci_hi,
            "surplus_mean_db": float(np.mean(vals)),
            "surplus_iqr_db": float(stats.iqr(vals)),
            "p_perm": p_one if test_alt == "greater" else p_two,
            "p_perm_one_sided": p_one,
            "p_perm_two_sided": p_two,
            "detection_rate": det_one if test_alt == "greater" else det_two,
            "detection_rate_one_sided": det_one,
            "detection_rate_two_sided": det_two,
            "detection_rate_bonferroni": float(np.mean(p_b_prim < DEEP_BONFERRONI_ALPHA)),
            "worst_member": "n/a",
        })

    key_cols = ["method", "stream", "unit", "member"]
    sens_base_df = pd.DataFrame(sens_rows)
    unit_keys_df = sens_base_df[key_cols].drop_duplicates().reset_index(drop=True)
    unit_keys_df["_key_rank"] = np.arange(len(unit_keys_df), dtype=int)
    sens_base_df = (
        sens_base_df.merge(unit_keys_df, on=key_cols, how="left", sort=False)
        .sort_values(["_key_rank", "moment_nam"], kind="mergesort")
        .drop(columns=["_key_rank"])
        .reset_index(drop=True)
    )

    open_groups = {
        key: grp["surplus"].to_numpy(dtype=np.float64)
        for key, grp in open_df.groupby(["method", "stream", "member", "moment_nam"], sort=False)
    }
    open_rows: list[dict[str, Any]] = []
    for row in unit_keys_df.itertuples(index=False):
        for omom in open_moments:
            omom_val = float(omom)
            o_vals = open_groups[(row.method, row.stream, row.member, omom_val)]
            if not np.all(np.isfinite(o_vals)):
                raise ValueError(
                    f"Missing or non-finite open-loop surplus for "
                    f"({band}, {row.method}, {row.stream}, {row.member}, {omom_val})"
                )
            otags = (row.method, row.stream, row.unit, row.member, omom_val, "open_loop")
            o_boot = o_vals[sens_boot_rng(*otags).integers(0, n_sub, size=(int(n_boot), n_sub))]
            o_p = _sign_flip_pvalue(
                o_boot, alternative=DEEP_UNIT_ALTERNATIVE[row.unit],
                n_perm=n_perm, rng=sens_perm_rng(*otags),
            )
            open_rows.append({
                "method": row.method,
                "stream": row.stream,
                "unit": row.unit,
                "member": row.member,
                "moment_nam": omom_val,
                "open_loop_surplus_med_db": float(np.median(o_vals)),
                "open_loop_detection_rate": float(np.mean(o_p < NULL_CALIBRATION_ALPHA)),
            })

    open_summary_df = pd.DataFrame(open_rows)
    open_q80_df = pd.DataFrame([
        {
            "method": m,
            "stream": s,
            "unit": u,
            "member": mem,
            "open_loop_q80_nam": _q80_label(
                dict(zip(grp["moment_nam"], grp["open_loop_detection_rate"]))
            ),
        }
        for (m, s, u, mem), grp in open_summary_df.groupby(key_cols, sort=False)
    ])
    cl_curve_df = pd.DataFrame([
        {
            "method": m,
            "stream": s,
            "unit": u,
            "member": mem,
            "q80_nam": _q80_label(det_map),
            "sensitivity_flag": _sensitivity_flag(det_map),
        }
        for (m, s, u, mem), grp in sens_base_df.groupby(key_cols, sort=False)
        for det_map in (dict(zip(grp["moment_nam"], grp["detection_rate"])),)
    ])

    sens_member_df = (
        sens_base_df.merge(open_summary_df, on=[*key_cols, "moment_nam"], how="left", sort=False)
        .merge(open_q80_df, on=key_cols, how="left", sort=False)
        .merge(cl_curve_df, on=key_cols, how="left", sort=False)
    )
    o_med = sens_member_df["open_loop_surplus_med_db"].to_numpy(dtype=np.float64)
    c_med = sens_member_df["surplus_med_db"].to_numpy(dtype=np.float64)
    att = np.full(len(sens_member_df), np.nan, dtype=np.float64)
    np.divide(c_med, o_med, out=att, where=o_med > 0.0)
    sens_member_df["attenuation_ratio"] = att
    sens_member_df = sens_member_df[list(_SENSITIVITY_COLS)]

    present_merged = [u for u in MERGED_DEEP_UNITS if u in set(sens_member_df["unit"])]
    if present_merged:
        u_rank = {u: i for i, u in enumerate(present_merged)}
        m_rank = {m: i for i, m in enumerate(SOURCE_METHODS)}
        s_rank = {s: i for i, s in enumerate(STREAMS)}
        mem_rank = {
            (u, mem): i for u in present_merged for i, mem in enumerate(MERGED_DEEP_UNITS[u])
        }
        merged_cl = sens_member_df[sens_member_df["unit"].isin(present_merged)].copy()
        merged_cl["_u_rank"] = merged_cl["unit"].map(u_rank)
        merged_cl["_m_rank"] = merged_cl["method"].map(m_rank)
        merged_cl["_s_rank"] = merged_cl["stream"].map(s_rank)
        merged_cl["_mem_rank"] = [
            mem_rank[(u, mem)] for u, mem in zip(merged_cl["unit"], merged_cl["member"])
        ]
        merged_cl = merged_cl.sort_values(
            [
                "_u_rank", "_m_rank", "_s_rank", "moment_nam",
                "detection_rate", "surplus_med_db", "_mem_rank",
            ],
            kind="mergesort",
        )
        worst_df = (
            merged_cl.groupby(["unit", "method", "stream", "moment_nam"], sort=False)
            .head(1)
            .drop(columns=["_u_rank", "_m_rank", "_s_rank", "_mem_rank"])
            .reset_index(drop=True)
        )
        cl_min = merged_cl.groupby(
            ["unit", "method", "stream", "moment_nam"], sort=False, as_index=False
        )["detection_rate"].min()
        open_min = (
            open_summary_df[open_summary_df["unit"].isin(present_merged)]
            .groupby(["unit", "method", "stream", "moment_nam"], sort=False, as_index=False)[
                "open_loop_detection_rate"
            ]
            .min()
        )
        worst_cl_curve = pd.DataFrame([
            {
                "unit": u,
                "method": m,
                "stream": s,
                "q80_nam": _q80_label(det_map),
                "sensitivity_flag": _sensitivity_flag(det_map),
            }
            for (u, m, s), grp in cl_min.groupby(["unit", "method", "stream"], sort=False)
            for det_map in (dict(zip(grp["moment_nam"], grp["detection_rate"])),)
        ])
        worst_open_curve = pd.DataFrame([
            {
                "unit": u,
                "method": m,
                "stream": s,
                "open_loop_q80_nam": _q80_label(
                    dict(zip(grp["moment_nam"], grp["open_loop_detection_rate"]))
                ),
            }
            for (u, m, s), grp in open_min.groupby(["unit", "method", "stream"], sort=False)
        ])
        worst_df["worst_member"] = worst_df["member"]
        worst_df["member"] = "worst_of_three"
        worst_df["row_type"] = "worst_of_three"
        worst_df = (
            worst_df.drop(columns=["q80_nam", "open_loop_q80_nam", "sensitivity_flag"])
            .merge(worst_cl_curve, on=["unit", "method", "stream"], how="left", sort=False)
            .merge(worst_open_curve, on=["unit", "method", "stream"], how="left", sort=False)
        )[list(_SENSITIVITY_COLS)]
        sens_df = pd.concat([sens_member_df, worst_df], ignore_index=True)
    else:
        sens_df = sens_member_df

    cb_df = sens_member_df[
        sens_member_df["unit"].isin(CEREBELLUM_STRUCTURES)
        & (sens_member_df["member"] == sens_member_df["unit"])
    ]
    cb_agg = cb_df.groupby(["method", "moment_nam"], sort=False).agg(
        min_det=("detection_rate", "min"), count=("detection_rate", "size"),
    )
    n_cb_cells = len(STREAMS) * len(CEREBELLUM_STRUCTURES)
    pos_ctrl_rows: list[dict[str, Any]] = []
    for m in SOURCE_METHODS:
        m20 = (
            float(cb_agg.loc[(m, DEEP_BENCHMARK_MOMENT_NAM), "min_det"])
            if (m, DEEP_BENCHMARK_MOMENT_NAM) in cb_agg.index
            and int(cb_agg.loc[(m, DEEP_BENCHMARK_MOMENT_NAM), "count"]) == n_cb_cells
            else float("nan")
        )
        m40 = (
            float(cb_agg.loc[(m, POSITIVE_CONTROL_HIGH_MOMENT_NAM), "min_det"])
            if (m, POSITIVE_CONTROL_HIGH_MOMENT_NAM) in cb_agg.index
            and int(cb_agg.loc[(m, POSITIVE_CONTROL_HIGH_MOMENT_NAM), "count"]) == n_cb_cells
            else float("nan")
        )
        tol = DEEP_THRESHOLD_ATOL
        pass_20 = bool(np.isfinite(m20) and m20 >= POSITIVE_CONTROL_MIN_DET_20 - tol)
        pass_40 = bool(np.isfinite(m40) and m40 >= POSITIVE_CONTROL_MIN_DET_40 - tol)
        pos_ctrl_rows.append({
            "band": band,
            "method": m,
            "n_subjects": n_sub,
            "cb_min_det_20": m20,
            "cb_min_det_40": m40,
            "pass_20": pass_20,
            "pass_40": pass_40,
            "positive_control_verdict": (
                "PASS" if (pass_20 and pass_40) else "FAIL_POSITIVE_CONTROL"
            ),
        })
    pos_ctrl_df = pd.DataFrame(pos_ctrl_rows, columns=_POS_CTRL_COLS)
    return null_cal_df, null_surplus_df, sens_df, pos_ctrl_df


def _load_buried_cortex_frames(
    paths_by_stream: Mapping[str, Sequence[Path]],
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, ...], tuple[int, ...], int]:
    """Load buried-cortex HDF5 files into long summary and medial-spillover DataFrames."""
    meta_ref: tuple[Any, ...] | None = None
    d_ins_op_by_s: dict[str, np.ndarray] = {}
    d_hemi_by_s: dict[str, np.ndarray] = {}
    inj_pidx_by_s: dict[str, np.ndarray] = {}
    data_by_ms: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    metric_keys = (
        "null_b0_db", "inj_db", "fpr", "sw_auc", "dle", "pk_pidx", "pk_ctx", "ctf_ins", "ctf_med",
    )
    for stream in STREAMS:
        d_io_list: list[np.ndarray] = []
        d_h_list: list[np.ndarray] = []
        ip_list: list[np.ndarray] = []
        acc: dict[str, dict[str, list[np.ndarray]]] = {
            m: {k: [] for k in metric_keys} for m in SOURCE_METHODS
        }
        for hp in paths_by_stream[stream]:
            with h5py.File(hp, "r") as handle:
                meta = handle["meta"]
                cur_meta = (
                    tuple(meta["label_names"].asstr()[:]),
                    tuple(int(v) for v in meta["insula_parcel_idx"][:]),
                    tuple(int(v) for v in meta["opercular_lid_parcel_idx"][:]),
                    tuple(int(v) for v in meta["medial_all_parcel_idx"][:]),
                    tuple(meta["inj_kind"].asstr()[:]),
                    tuple(meta["inj_name"].asstr()[:]),
                    tuple(int(v) for v in meta["target_parcel_idx"][:]),
                    tuple(float(v) for v in meta["inj_moment_nam"][:]),
                )
                if meta_ref is None:
                    meta_ref = cur_meta
                elif cur_meta != meta_ref:
                    raise ValueError(f"Mismatched buried-cortex metadata in {hp}")
                d_io_list.append(np.asarray(meta["d_ins_op_mm"][:], dtype=np.float64))
                d_h_list.append(np.asarray(meta["d_hemi_mm"][:], dtype=np.float64))
                ip_list.append(np.asarray(meta["inj_parcel_idx"][:], dtype=np.int32))
                for m in SOURCE_METHODS:
                    grp = handle[m]
                    ib = np.asarray(grp["inj_ctx_base_power"][:], dtype=np.float64)
                    it = np.asarray(grp["inj_ctx_targ_power"][:], dtype=np.float64)
                    n_b0 = ib.shape[1]
                    nb = np.asarray(grp["null_ctx_base_power"][:n_b0], dtype=np.float64)
                    nt = np.asarray(grp["null_ctx_targ_power"][:n_b0], dtype=np.float64)
                    acc[m]["null_b0_db"].append(power_to_db(nt, nb).mean(axis=0))
                    acc[m]["inj_db"].append(power_to_db(it, ib).mean(axis=1))
                    acc[m]["fpr"].append(np.asarray(grp["fpr_at_p95"][:], dtype=np.float64))
                    acc[m]["sw_auc"].append(
                        np.asarray(grp["single_win_auc_db_target"][:], dtype=np.float64)
                    )
                    acc[m]["dle"].append(np.asarray(grp["dle_excess_mm"][:], dtype=np.float64))
                    acc[m]["pk_pidx"].append(np.asarray(grp["peak_parcel_idx"][:], dtype=np.int32))
                    acc[m]["pk_ctx"].append(np.asarray(grp["peak_in_cortex"][:], dtype=bool))
                    acc[m]["ctf_ins"].append(
                        np.asarray(grp["ctf_insula_ctx360"][:], dtype=np.float64)
                    )
                    acc[m]["ctf_med"].append(
                        np.asarray(grp["ctf_medial_ctx360"][:], dtype=np.float64)
                    )
        d_ins_op_by_s[stream] = np.stack(d_io_list, axis=0)
        d_hemi_by_s[stream] = np.stack(d_h_list, axis=0)
        inj_pidx_by_s[stream] = np.stack(ip_list, axis=0)
        for m in SOURCE_METHODS:
            data_by_ms[(m, stream)] = {k: np.stack(v, axis=0) for k, v in acc[m].items()}

    assert meta_ref is not None
    (
        label_names, insula_idx, op_idx, medial_idx, inj_kind, inj_name, targ_pidx, inj_mom,
    ) = meta_ref
    n_sub = next(iter(d_ins_op_by_s.values())).shape[0]
    n_inj = len(inj_kind)
    insula_pos = {p: k for k, p in enumerate(insula_idx)}
    medial_pos = {p: k for k, p in enumerate(medial_idx)}
    n_op_hemi = len(op_idx) // 2
    lh_op_idx = np.asarray(op_idx[:n_op_hemi], dtype=np.int32)
    rh_op_idx = np.asarray(op_idx[n_op_hemi:], dtype=np.int32)

    targ_arr = np.asarray(targ_pidx, dtype=int)
    inj_arange = np.arange(n_inj, dtype=int)
    is_ins_op = np.asarray([k in ("insula", "opercular") for k in inj_kind], dtype=bool)
    ins_j = np.flatnonzero(is_ins_op)
    med_j = np.flatnonzero(~is_ins_op)
    ins_k = np.asarray([insula_pos[targ_pidx[j]] for j in ins_j], dtype=int)
    is_lh_ins = np.asarray([label_names[targ_pidx[j]].endswith("-lh") for j in ins_j], dtype=bool)
    med_tp = np.asarray([targ_pidx[j] for j in med_j], dtype=int)
    med_a = np.asarray([medial_pos[tp] for tp in med_tp], dtype=int)
    mp_arr = np.asarray(medial_idx, dtype=int)
    b_arr = np.arange(len(medial_idx), dtype=int)
    is_self = med_a[:, None] == b_arr[None, :]
    is_contra = (~is_self) & ((med_a[:, None] // 2) == (b_arr[None, :] // 2))
    rel_mat = np.where(is_self, "self", np.where(is_contra, "contralateral_homologue", "neighbour"))

    summary_parts: list[pd.DataFrame] = []
    medial_parts: list[pd.DataFrame] = []
    targ_labels = np.asarray([label_names[tp] for tp in targ_pidx], dtype=object)
    med_inj_kinds = np.asarray([inj_kind[j] for j in med_j], dtype=object)
    med_inj_labels = np.asarray([label_names[tp] for tp in med_tp], dtype=object)
    med_moms = np.asarray([inj_mom[j] for j in med_j], dtype=np.float64)
    meas_labels = np.asarray([label_names[mp] for mp in medial_idx], dtype=object)

    for m in SOURCE_METHODS:
        for stream in STREAMS:
            d = data_by_ms[(m, stream)]
            d_io = d_ins_op_by_s[stream]
            d_h = d_hemi_by_s[stream]
            pk_ctx, pk_pidx = d["pk_ctx"], d["pk_pidx"]

            d_io_mat = np.full((n_sub, n_inj), np.nan, dtype=np.float64)
            d_h_mat = np.full((n_sub, n_inj), np.nan, dtype=np.float64)
            op_ctf_mat = np.full((n_sub, n_inj), np.nan, dtype=np.float64)
            if ins_j.size:
                d_io_mat[:, ins_j] = d_io[:, ins_k]
                lh_sum = d["ctf_ins"][:, :, lh_op_idx].sum(axis=2)
                rh_sum = d["ctf_ins"][:, :, rh_op_idx].sum(axis=2)
                op_ctf_mat[:, ins_j] = np.where(
                    is_lh_ins[None, :], lh_sum[:, ins_k], rh_sum[:, ins_k]
                )
            if med_j.size:
                d_h_mat[:, med_j] = d_h[:, med_a // 2]

            s_frame = pd.MultiIndex.from_product(
                [range(n_inj), range(n_sub)], names=["inj_idx", "subject_idx"]
            ).to_frame(index=False)
            s_frame["method"] = m
            s_frame["stream"] = stream
            s_frame["kind"] = np.asarray(inj_kind, dtype=object)[s_frame["inj_idx"]]
            s_frame["inj_name"] = np.asarray(inj_name, dtype=object)[s_frame["inj_idx"]]
            s_frame["target_parcel"] = targ_labels[s_frame["inj_idx"]]
            s_frame["moment_nam"] = np.asarray(inj_mom, dtype=np.float64)[s_frame["inj_idx"]]
            s_frame["inj_parcel_idx"] = inj_pidx_by_s[stream].T.ravel()
            s_frame["inj_db"] = d["inj_db"][:, inj_arange, targ_arr].T.ravel()
            s_frame["null_b0_db"] = d["null_b0_db"][:, targ_arr].T.ravel()
            s_frame["sw_auc"] = d["sw_auc"].T.ravel()
            s_frame["fpr"] = d["fpr"][:, inj_arange, targ_arr].T.ravel()
            s_frame["dle"] = d["dle"].T.ravel()
            s_frame["peak_in_target"] = (pk_ctx & (pk_pidx == targ_arr[None, :])).T.ravel()
            s_frame["peak_in_deep"] = (~pk_ctx).T.ravel()
            s_frame["peak_cortex_unassigned"] = (pk_ctx & (pk_pidx == -1)).T.ravel()
            s_frame["d_ins_op_mm"] = d_io_mat.T.ravel()
            s_frame["d_hemi_mm"] = d_h_mat.T.ravel()
            s_frame["opercular_ctf_frac"] = op_ctf_mat.T.ravel()
            summary_parts.append(s_frame)

            if med_j.size:
                m_frame = pd.MultiIndex.from_product(
                    [range(med_j.size), range(len(medial_idx)), range(n_sub)],
                    names=["inj_pos", "meas_pos", "subject_idx"],
                ).to_frame(index=False)
                m_frame["method"] = m
                m_frame["stream"] = stream
                m_frame["inj_kind"] = med_inj_kinds[m_frame["inj_pos"]]
                m_frame["inj_parcel"] = med_inj_labels[m_frame["inj_pos"]]
                m_frame["measured_parcel"] = meas_labels[m_frame["meas_pos"]]
                m_frame["relation"] = rel_mat[m_frame["inj_pos"], m_frame["meas_pos"]]
                m_frame["moment_nam"] = med_moms[m_frame["inj_pos"]]
                m_frame["inj_db"] = (
                    d["inj_db"][:, med_j, :][:, :, mp_arr].transpose(1, 2, 0).ravel()
                )
                m_frame["null_b0_db"] = (
                    np.broadcast_to(
                        d["null_b0_db"][:, mp_arr][:, None, :],
                        (n_sub, med_j.size, len(medial_idx)),
                    )
                    .transpose(1, 2, 0)
                    .ravel()
                )
                m_frame["fpr"] = d["fpr"][:, med_j, :][:, :, mp_arr].transpose(1, 2, 0).ravel()
                m_frame["ctf_weight"] = d["ctf_med"][:, :, med_tp].transpose(2, 1, 0).ravel()
                m_frame["peak_in_measured"] = (
                    (pk_ctx[:, med_j, None] & (pk_pidx[:, med_j, None] == mp_arr[None, None, :]))
                    .transpose(1, 2, 0)
                    .ravel()
                )
                m_frame["d_hemi_mm"] = (
                    np.where(is_contra[None, :, :], d_h[:, med_a // 2][:, :, None], np.nan)
                    .transpose(1, 2, 0)
                    .ravel()
                )
                medial_parts.append(m_frame)

    summary_sub_df = pd.concat(summary_parts, ignore_index=True)
    medial_sub_df = pd.concat(medial_parts, ignore_index=True) if medial_parts else pd.DataFrame()
    return summary_sub_df, medial_sub_df, label_names, insula_idx, n_sub


def _aggregate_buried_cortex(
    paths_by_stream: Mapping[str, Sequence[Path]], *, band: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate one band of buried-cortex HDF5 files into summary, insula, and medial tables."""
    summary_sub_df, medial_sub_df, label_names, insula_idx, n_sub = _load_buried_cortex_frames(
        paths_by_stream
    )
    n_sq = float(n_sub * n_sub)

    def _first_mode_parcel(values: pd.Series) -> str:
        return label_names[Counter(int(v) for v in values).most_common(1)[0][0]]

    sum_group_cols = ["method", "stream", "inj_idx"]
    summary_df = summary_sub_df.groupby(sum_group_cols, sort=False, as_index=False).agg(
        kind=("kind", "first"),
        inj_name=("inj_name", "first"),
        inj_parcel=("inj_parcel_idx", _first_mode_parcel),
        target_parcel=("target_parcel", "first"),
        moment_nam=("moment_nam", "first"),
        single_win_auc_db_med=("sw_auc", "median"),
        fpr_at_p95_med=("fpr", "median"),
        dle_excess_mm_med=("dle", "median"),
        peak_in_target_frac=("peak_in_target", "mean"),
        peak_in_deep_frac=("peak_in_deep", "mean"),
        peak_cortex_unassigned_frac=("peak_cortex_unassigned", "mean"),
        d_ins_op_mm_med=("d_ins_op_mm", "median"),
        d_hemi_mm_med=("d_hemi_mm", "median"),
        opercular_ctf_frac_med=("opercular_ctf_frac", "median"),
    )
    summary_df["band"] = band
    summary_df["n_subjects"] = n_sub
    summary_df["cohort_auc_db"] = [
        _cohort_auc_db(grp, n_sq) for _, grp in summary_sub_df.groupby(sum_group_cols, sort=False)
    ]
    summary_df = summary_df[list(_BURIED_SUMMARY_COLS)]

    ins_op = summary_df[summary_df["kind"] == "insula"].merge(
        summary_df[summary_df["kind"] == "opercular"],
        on=["band", "method", "stream", "target_parcel", "moment_nam"],
        suffixes=("_ins", "_op"),
        how="left",
        sort=False,
        validate="one_to_one",
        indicator=True,
    )
    ins_op["_m_rank"] = ins_op["method"].map({m: i for i, m in enumerate(SOURCE_METHODS)})
    ins_op["_s_rank"] = ins_op["stream"].map({s: i for i, s in enumerate(STREAMS)})
    ins_op["_ins_rank"] = ins_op["target_parcel"].map(
        {label_names[tp]: i for i, tp in enumerate(insula_idx)}
    )
    ins_op = ins_op.sort_values(
        ["_m_rank", "_s_rank", "_ins_rank", "moment_nam"], kind="mergesort"
    ).reset_index(drop=True)
    missing_op = ins_op[ins_op["_merge"] != "both"]
    if not missing_op.empty:
        first = missing_op.iloc[0]
        raise KeyError((
            first["method"],
            first["stream"],
            "opercular",
            first["target_parcel"],
            float(first["moment_nam"]),
        ))
    requires = (
        (ins_op["fpr_at_p95_med_op"] >= ins_op["fpr_at_p95_med_ins"] - DEEP_THRESHOLD_ATOL)
        | (
            ins_op["single_win_auc_db_med_op"]
            >= ins_op["single_win_auc_db_med_ins"] - DEEP_THRESHOLD_ATOL
        )
        | (ins_op["cohort_auc_db_op"] >= ins_op["cohort_auc_db_ins"] - DEEP_THRESHOLD_ATOL)
    )
    insula_df = pd.DataFrame({
        "band": ins_op["band"],
        "method": ins_op["method"],
        "stream": ins_op["stream"],
        "target_parcel": ins_op["target_parcel"],
        "moment_nam": ins_op["moment_nam"],
        "n_subjects": ins_op["n_subjects_ins"],
        "insula_fpr_med": ins_op["fpr_at_p95_med_ins"],
        "opercular_fpr_med": ins_op["fpr_at_p95_med_op"],
        "insula_single_win_auc_med": ins_op["single_win_auc_db_med_ins"],
        "opercular_single_win_auc_med": ins_op["single_win_auc_db_med_op"],
        "insula_cohort_auc_db": ins_op["cohort_auc_db_ins"],
        "opercular_cohort_auc_db": ins_op["cohort_auc_db_op"],
        "d_ins_op_mm_med": ins_op["d_ins_op_mm_med_ins"],
        "opercular_ctf_frac_med": ins_op["opercular_ctf_frac_med_ins"],
        "buried_cortex_verdict": np.where(requires, "REQUIRES_LEAVE_ROI_OUT", "SEPARABLE"),
    })[list(_INSULA_VERDICT_COLS)]

    if medial_sub_df.empty:
        medial_df = pd.DataFrame(columns=_MEDIAL_SPILLOVER_COLS)
    else:
        med_group_cols = ["method", "stream", "inj_pos", "meas_pos"]
        medial_df = medial_sub_df.groupby(med_group_cols, sort=False, as_index=False).agg(
            inj_kind=("inj_kind", "first"),
            inj_parcel=("inj_parcel", "first"),
            measured_parcel=("measured_parcel", "first"),
            relation=("relation", "first"),
            moment_nam=("moment_nam", "first"),
            fpr_at_p95_med=("fpr", "median"),
            ctf_weight_med=("ctf_weight", "median"),
            peak_in_measured_frac=("peak_in_measured", "mean"),
            d_hemi_mm_med=("d_hemi_mm", "median"),
        )
        medial_df["band"] = band
        medial_df["n_subjects"] = n_sub
        medial_df["cohort_auc_db"] = [
            _cohort_auc_db(grp, n_sq)
            for _, grp in medial_sub_df.groupby(med_group_cols, sort=False)
        ]
        medial_df = medial_df[list(_MEDIAL_SPILLOVER_COLS)]

    return summary_df, insula_df, medial_df


def aggregate_leakage_test(
    out_dir: str | Path,
    *,
    closed_loop_bands: Sequence[str] = (),
    buried_cortex_bands: Sequence[str] = (),
    benchmark_dir: str | Path | None = None,
    bids_root: str | Path | None = None,
    subjects: Sequence[str] | None = None,
    n_boot: int = DEEP_DETECTION_RESAMPLES,
    n_perm: int = DEEP_PERM_RESAMPLES,
) -> WorkflowResult:
    """Aggregate closed-loop leakage-test and buried-cortex HDF5 files into report TSVs."""
    cl_bands = tuple(closed_loop_bands)
    bc_bands = tuple(buried_cortex_bands)
    if not cl_bands and not bc_bands:
        raise ValueError("Provide at least one band in closed_loop_bands or buried_cortex_bands")
    bad_bands = [b for b in (*cl_bands, *bc_bands) if b not in BAND_NAMES]
    if bad_bands:
        raise ValueError(f"Unknown bands {bad_bands}; expected subset of {BAND_NAMES}")
    subject_tuple = tuple(resolve_subjects(bids_root, subjects))

    root = Path(out_dir)
    benchmark_root: Path | None = None
    if cl_bands or benchmark_dir is not None:
        if benchmark_dir is None:
            if bids_root is None:
                raise ValueError(
                    "Provide benchmark_dir or bids_root to locate verified benchmark outputs"
                )
            benchmark_root = require_verified_benchmark_dir(default_benchmark_dir(bids_root))
        else:
            benchmark_root = require_verified_benchmark_dir(benchmark_dir)
    rep_dir = root / "report"

    cl_by_band = {
        b: _collect_suite_paths(root, "closed_loop", "closed_loop", b, subject_tuple)
        for b in cl_bands
    }
    bm_by_band = (
        {
            b: _collect_suite_paths(benchmark_root, "osc", "osc", b, subject_tuple, ext="json")
            for b in cl_bands
        }
        if cl_bands and benchmark_root is not None
        else {}
    )
    bc_by_band = {
        b: _collect_suite_paths(root, "buried_cortex", "buried_cortex", b, subject_tuple)
        for b in bc_bands
    }

    tables: list[tuple[str, pd.DataFrame]] = []
    if cl_bands:
        nc_frames, ns_frames, sn_frames, pc_frames = [], [], [], []
        for cur_band in cl_bands:
            nc_df, ns_df, sn_df, pc_df = _aggregate_closed_loop(
                cl_by_band[cur_band],
                bm_by_band[cur_band],
                band=cur_band,
                n_boot=n_boot,
                n_perm=n_perm,
            )
            nc_frames.append(nc_df)
            ns_frames.append(ns_df)
            sn_frames.append(sn_df)
            pc_frames.append(pc_df)

        all_null_cal = pd.concat(nc_frames, ignore_index=True)
        total_tests = int(all_null_cal["n_tests"].sum())
        overall_fpr = float(int(all_null_cal["n_reject"].sum()) / total_tests)
        overall_thresh = binomial_fpr_upper_bound(total_tests)
        all_null_cal["overall_n_tests"] = total_tests
        all_null_cal["overall_fpr"] = overall_fpr
        all_null_cal["overall_fpr_threshold"] = overall_thresh
        all_null_cal["overall_fpr_pass"] = bool(
            overall_fpr <= overall_thresh + DEEP_THRESHOLD_ATOL
        )
        tables.extend((
            ("closed_loop_null_calibration", all_null_cal),
            ("closed_loop_null_surplus", pd.concat(ns_frames, ignore_index=True)),
            ("closed_loop_sensitivity", pd.concat(sn_frames, ignore_index=True)),
            ("closed_loop_cerebellum_positive_control", pd.concat(pc_frames, ignore_index=True)),
        ))

    if bc_bands:
        sum_frames, ins_frames, med_frames = [], [], []
        for cur_band in bc_bands:
            sum_df, ins_df, med_df = _aggregate_buried_cortex(bc_by_band[cur_band], band=cur_band)
            sum_frames.append(sum_df)
            ins_frames.append(ins_df)
            med_frames.append(med_df)
        tables.extend((
            ("buried_cortex_summary", pd.concat(sum_frames, ignore_index=True)),
            ("buried_cortex_insula_verdict", pd.concat(ins_frames, ignore_index=True)),
            ("buried_cortex_medial_spillover", pd.concat(med_frames, ignore_index=True)),
        ))

    outputs = tuple(
        save_table(rep_dir / f"{stem}.tsv", frame, sidecar=False, format_cells=True)
        for stem, frame in tables
    )
    return WorkflowResult(
        stage="deep_sources_leakage_test_aggregate",
        outputs=outputs,
        settings={
            "out_dir": str(root),
            "report_dir": str(rep_dir),
            "closed_loop_bands": list(cl_bands),
            "buried_cortex_bands": list(bc_bands),
            "benchmark_dir": str(benchmark_root) if benchmark_root is not None else None,
            "n_subjects": len(subject_tuple),
            "n_boot": int(n_boot),
            "n_perm": int(n_perm),
        },
    )
