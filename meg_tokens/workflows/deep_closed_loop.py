"""Closed-loop deep-source validation and buried/medial cortex controls.

Numerical arrays and minimal run attributes are stored inside HDF5 files only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import h5py
import mne
import numpy as np
from coco_pipe.utils import resolve_n_jobs, run_task_batch
from scipy import stats
from scipy.spatial import KDTree
from sklearn.metrics import roc_auc_score

from meg_tokens.core import STREAMS, ProjectConfig, WorkflowResult
from meg_tokens.io.atomic import atomic_write_tsv, write_hdf5_tree
from meg_tokens.meg.band_power import half_length
from meg_tokens.meg.sources import VOLUME_LABELS, provenance_metadata
from meg_tokens.workflows.deep_constants import (
    BENCHMARK_MOMENT_NAM,
    BH_FDR_ALPHA,
    BURIED_CORTEX_HDF5_COMPRESSION,
    BURIED_CORTEX_MOMENTS_NAM,
    CEREBELLUM_STRUCTURES,
    CI_LEVEL,
    CLOSED_LOOP_HDF5_COMPRESSION,
    CLOSED_LOOP_MOMENTS_NAM,
    CLOSED_LOOP_UNITS,
    DEEP_UNITS,
    DEFAULT_BAND,
    DEFAULT_CLOSED_LOOP_SEED,
    DEFAULT_DETECTION_RESAMPLES,
    DEFAULT_INTERVAL_RESAMPLES,
    DEFAULT_N_NULL_BLOCKS,
    DEFAULT_PERM_RESAMPLES,
    DEFAULT_R_LEAK,
    F_DEEP_PRIMARY_M,
    HDF5_COMPRESS_MIN_SIZE,
    INSULA_PARCEL_CODES,
    M_TO_MM,
    MEDIAL_NEIGHBOUR_CODES,
    MEDIAL_ROI_CODES,
    MERGED_DEEP_UNITS,
    NULL_CALIBRATION_ALPHA,
    OPERCULAR_LID_CODES,
    OSC_METHODS,
    POSITIVE_CONTROL_HIGH_MOMENT_NAM,
    POSITIVE_CONTROL_MIN_DET_20,
    POSITIVE_CONTROL_MIN_DET_40,
    Q80_THRESHOLD,
    SENSITIVITY_UNDERPOWERED_DET_20,
    SIM_BLOCK_SEC,
    THRESHOLD_ATOL,
    binomial_fpr_upper_bound,
    cohort_subjects,
    power_to_db,
    require_complete_cohort,
)
from meg_tokens.workflows.deep_validation import (
    SubjectRun1Assets,
    child_rng,
    cortical_task_weights,
    inject_and_reconstruct,
    load_band_assets,
    make_trial_grid,
    nearest_centroid_vertex,
    reconstruct_oscillatory,
    recorded_band_snr,
    resolution_ctf_by_method,
    run_null_blocks,
    score_injection,
    select_deep_dipole,
    simulate_burst_raw,
    simulate_cortical_null_raw,
)

_MERGED_MEMBER_INDICES: tuple[tuple[int, ...], ...] = tuple(
    tuple(VOLUME_LABELS.index(member) for member in members)
    for members in MERGED_DEEP_UNITS.values()
)


def phase_randomised_emptyroom(
    er_clean: np.ndarray,
    n_sim: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Phase-randomised empty-room surrogate preserving amplitude spectra and covariance."""
    data = np.asarray(er_clean, dtype=np.float64)
    n_er = int(data.shape[1])
    n_out = int(n_sim)
    if n_out <= 0 or n_out > n_er:
        raise ValueError(
            f"Requested n_sim={n_out} outside available empty-room length {n_er}"
        )
    spec = np.fft.rfft(data, axis=1)
    stop = (n_er + 1) // 2
    phases = rng.uniform(0.0, 2.0 * np.pi, size=stop - 1)
    spec[:, 1:stop] *= np.exp(1j * phases)
    surrogate = np.fft.irfft(spec, n=n_er, axis=1)[:, :n_out]
    return np.ascontiguousarray(surrogate, dtype=np.float64)


def extract_deep_unit_metrics(
    rec_method: Mapping[str, np.ndarray],
    n_ctx: int,
    structures: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-trial base, target, and dB for 17 ``VOLUME_LABELS`` + 2 vertex-weighted merged units."""
    base_17 = rec_method["base_power"][:, n_ctx:]
    targ_17 = rec_method["targ_power"][:, n_ctx:]
    counts = [
        np.asarray([len(structures[member]) for member in members], dtype=np.float64)
        for members in MERGED_DEEP_UNITS.values()
    ]
    merged_base = np.column_stack(
        [
            (base_17[:, list(idx)] @ cnt) / cnt.sum()
            for idx, cnt in zip(_MERGED_MEMBER_INDICES, counts)
        ]
    )
    merged_targ = np.column_stack(
        [
            (targ_17[:, list(idx)] @ cnt) / cnt.sum()
            for idx, cnt in zip(_MERGED_MEMBER_INDICES, counts)
        ]
    )
    merged_db = power_to_db(merged_targ, merged_base)
    return (
        np.hstack([base_17, merged_base]),
        np.hstack([targ_17, merged_targ]),
        np.hstack([rec_method["db"][:, n_ctx:], merged_db]),
    )


def _closed_loop_leak_task(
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
    n_sim: int,
    n_ctx: int,
) -> dict[str, Any]:
    er_rng, ctx_rng = task
    er_seg_r = phase_randomised_emptyroom(assets.er_clean, n_sim, er_rng)
    raw_leak_r, _ = simulate_cortical_null_raw(
        assets.sim_info,
        assets.fwd_ctx_mag,
        assets.labels,
        w_base_hat,
        w_targ_hat,
        er_seg_r,
        snr_meas,
        band,
        onsets,
        base_len,
        targ_len,
        ctx_rng,
    )
    rec_leak_r = reconstruct_oscillatory(raw_leak_r, assets, band, onsets, base_len, targ_len)
    methods: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for method in OSC_METHODS:
        lb, lt, ldb = extract_deep_unit_metrics(rec_leak_r[method], n_ctx, assets.structures)
        methods[method] = (lb, lt, ldb.mean(axis=0))
    return {
        "imag_ratio": float(rec_leak_r["lcmv"]["imag_ratio"]),
        "methods": methods,
    }


def run_closed_loop_recording(
    raw_obs: mne.io.BaseRaw,
    assets: SubjectRun1Assets,
    *,
    band: str,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
    leak_er_rngs: Sequence[np.random.Generator],
    leak_rngs: Sequence[np.random.Generator],
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Run one 3-step closed-loop validation recording (``1 + R`` reconstructions)."""
    max_workers = resolve_n_jobs(n_jobs)
    n_ctx = len(assets.labels)
    n_sim = int(raw_obs.n_times)

    er_raw = mne.io.RawArray(assets.er_clean, assets.sim_info.copy(), verbose=False)
    snr_meas, snr_meas_raw = recorded_band_snr(raw_obs, er_raw, band)
    rec_obs = reconstruct_oscillatory(raw_obs, assets, band, onsets, base_len, targ_len)
    imag_max = float(rec_obs["lcmv"]["imag_ratio"])
    w_base_hat = np.sqrt(
        np.maximum(rec_obs["sloreta"]["base_power"][:, :n_ctx].mean(axis=0), 0.0)
    )
    w_targ_hat = np.sqrt(
        np.maximum(rec_obs["sloreta"]["targ_power"][:, :n_ctx].mean(axis=0), 0.0)
    )

    method_out: dict[str, dict[str, Any]] = {}
    for method in OSC_METHODS:
        obs_b, obs_t, obs_db = extract_deep_unit_metrics(
            rec_obs[method], n_ctx, assets.structures
        )
        method_out[method] = {
            "obs_base_power": obs_b,
            "obs_targ_power": obs_t,
            "obs_db_mean": obs_db.mean(axis=0),
            "leak_base_power": [],
            "leak_targ_power": [],
            "leak_db_mean": [],
        }
    del rec_obs

    leak_tasks = list(zip(leak_er_rngs, leak_rngs))
    leak_worker = partial(
        _closed_loop_leak_task,
        assets=assets,
        w_base_hat=w_base_hat,
        w_targ_hat=w_targ_hat,
        snr_meas=snr_meas,
        band=band,
        onsets=onsets,
        base_len=base_len,
        targ_len=targ_len,
        n_sim=n_sim,
        n_ctx=n_ctx,
    )
    leak_results = run_task_batch(leak_tasks, leak_worker, max_workers)

    for res in leak_results:
        imag_max = max(imag_max, float(res["imag_ratio"]))
        for method in OSC_METHODS:
            lb, lt, ldb_mean = res["methods"][method]
            method_out[method]["leak_base_power"].append(lb)
            method_out[method]["leak_targ_power"].append(lt)
            method_out[method]["leak_db_mean"].append(ldb_mean)

    for method in OSC_METHODS:
        for key in ("leak_base_power", "leak_targ_power", "leak_db_mean"):
            method_out[method][key] = np.stack(method_out[method][key], axis=0)

    return {
        "w_base_hat": w_base_hat,
        "w_targ_hat": w_targ_hat,
        "snr_meas": snr_meas,
        "snr_meas_raw": snr_meas_raw,
        "lcmv_imag_ratio_max": imag_max,
        "methods": method_out,
    }


def _stack_method_records(records: list[dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    return {
        method: {
            key: np.stack([rec["methods"][method][key] for rec in records], axis=0)
            for key in records[0]["methods"][method]
        }
        for method in OSC_METHODS
    }


def _closed_loop_null_task(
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
    n_sim: int,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
) -> tuple[dict[str, Any], np.ndarray | None]:
    block_idx, er_obs_rng, ctx_obs_rng, leak_er_rngs, leak_rngs = task
    er_obs = phase_randomised_emptyroom(run_assets.er_clean, n_sim, er_obs_rng)
    raw_b, _ = simulate_cortical_null_raw(
        run_assets.sim_info,
        run_assets.fwd_ctx_mag,
        run_assets.labels,
        w_base,
        w_targ,
        er_obs,
        float(run_assets.snr_rec),
        band,
        onsets,
        base_len,
        targ_len,
        ctx_obs_rng,
    )
    y_null_0 = raw_b.get_data()[:, :n_sim].copy() if block_idx == 0 else None
    rec = run_closed_loop_recording(
        raw_b,
        run_assets,
        band=band,
        onsets=onsets,
        base_len=base_len,
        targ_len=targ_len,
        leak_er_rngs=leak_er_rngs,
        leak_rngs=leak_rngs,
        n_jobs=1,
    )
    return rec, y_null_0


def _closed_loop_inj_task(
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
    n_sim: int,
    onsets: np.ndarray,
    base_len: int,
    targ_len: int,
) -> dict[str, Any]:
    vert_in_vol, ori_unit, moment_nam, wave_rng, leak_er_rngs, leak_rngs = task
    raw_deep = simulate_burst_raw(
        run_assets.sim_info,
        run_assets.fwd_mag,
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
    raw_inj = mne.io.RawArray(
        y_null_0 + raw_deep.get_data()[:, :n_sim],
        run_assets.sim_info.copy(),
        verbose=False,
    )
    del raw_deep
    return run_closed_loop_recording(
        raw_inj,
        run_assets,
        band=band,
        onsets=onsets,
        base_len=base_len,
        targ_len=targ_len,
        leak_er_rngs=leak_er_rngs,
        leak_rngs=leak_rngs,
        n_jobs=1,
    )


def run_closed_loop_subject_band(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    osc_dir: str | Path | None = None,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Run closed-loop validation for one subject, stream, and band."""
    max_workers = resolve_n_jobs(n_jobs)
    run_assets = load_band_assets(project, subject, stream, band, osc_dir=osc_dir)
    w_base, w_targ = cortical_task_weights(run_assets.layout, subject, stream, band)
    sfreq = float(run_assets.sim_info["sfreq"])
    n_sim = int(round(SIM_BLOCK_SEC * sfreq))
    onsets, base_len, targ_len = make_trial_grid(sfreq, n_sim, half_length(sfreq, band))

    null_tasks = []
    for block_idx in range(DEFAULT_N_NULL_BLOCKS):
        er_obs_rng = child_rng(
            DEFAULT_CLOSED_LOOP_SEED,
            subject,
            stream,
            band,
            "er_surrogate",
            "null_calibration",
            block_idx,
            "obs",
        )
        ctx_obs_rng = child_rng(
            DEFAULT_CLOSED_LOOP_SEED,
            subject,
            stream,
            band,
            "null_calibration_obs",
            block_idx,
        )
        leak_er_rngs = [
            child_rng(
                DEFAULT_CLOSED_LOOP_SEED,
                subject,
                stream,
                band,
                "er_surrogate",
                "null_calibration",
                block_idx,
                "leak",
                rep_idx,
            )
            for rep_idx in range(DEFAULT_R_LEAK)
        ]
        leak_rngs = [
            child_rng(
                DEFAULT_CLOSED_LOOP_SEED,
                subject,
                stream,
                band,
                "null_calibration_leak",
                block_idx,
                rep_idx,
            )
            for rep_idx in range(DEFAULT_R_LEAK)
        ]
        null_tasks.append((block_idx, er_obs_rng, ctx_obs_rng, leak_er_rngs, leak_rngs))

    null_worker = partial(
        _closed_loop_null_task,
        run_assets=run_assets,
        w_base=w_base,
        w_targ=w_targ,
        band=band,
        n_sim=n_sim,
        onsets=onsets,
        base_len=base_len,
        targ_len=targ_len,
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
            vert_in_vol, _ = select_deep_dipole(
                run_assets.fwd,
                run_assets.structures,
                member_name,
            )
            ori_rng = child_rng(
                DEFAULT_CLOSED_LOOP_SEED,
                subject,
                stream,
                band,
                "sensitivity_ori",
                site_tag,
            )
            ori_unit = np.asarray(
                stats.uniform_direction(3).rvs(random_state=ori_rng),
                dtype=np.float64,
            )
            for moment_nam in CLOSED_LOOP_MOMENTS_NAM:
                q_val = float(moment_nam)
                wave_rng = child_rng(
                    DEFAULT_CLOSED_LOOP_SEED,
                    subject,
                    stream,
                    band,
                    "sensitivity_wave",
                    site_tag,
                    q_val,
                )
                leak_er_rngs = [
                    child_rng(
                        DEFAULT_CLOSED_LOOP_SEED,
                        subject,
                        stream,
                        band,
                        "er_surrogate",
                        "sensitivity",
                        site_tag,
                        q_val,
                        rep_idx,
                    )
                    for rep_idx in range(DEFAULT_R_LEAK)
                ]
                leak_rngs = [
                    child_rng(
                        DEFAULT_CLOSED_LOOP_SEED,
                        subject,
                        stream,
                        band,
                        "sensitivity_leak",
                        site_tag,
                        q_val,
                        rep_idx,
                    )
                    for rep_idx in range(DEFAULT_R_LEAK)
                ]
                inj_tasks.append(
                    (vert_in_vol, ori_unit, q_val, wave_rng, leak_er_rngs, leak_rngs)
                )
                inj_meta.append((unit_name, member_name, q_val))

    inj_worker = partial(
        _closed_loop_inj_task,
        run_assets=run_assets,
        y_null_0=y_null_0,
        band=band,
        n_sim=n_sim,
        onsets=onsets,
        base_len=base_len,
        targ_len=targ_len,
    )
    inj_results = run_task_batch(inj_tasks, inj_worker, max_workers)

    h5_name = f"sub-{subject}_proc-{stream}_band-{band}_closed_loop.h5"
    h5_path = Path(out_dir) / "closed_loop" / h5_name
    all_records = (*null_results, *inj_results)
    snr_raw = (
        float("nan")
        if run_assets.snr_rec_raw is None
        else float(run_assets.snr_rec_raw)
    )
    attrs: dict[str, Any] = {
        "subject": subject,
        "stream": stream,
        "band": band,
        "seed": int(DEFAULT_CLOSED_LOOP_SEED),
        "snr_rec": float(run_assets.snr_rec),
        "snr_rec_raw": snr_raw,
        "null_snr_meas": [r["snr_meas"] for r in null_results],
        "null_snr_meas_raw": [r["snr_meas_raw"] for r in null_results],
        "inj_snr_meas": [r["snr_meas"] for r in inj_results],
        "inj_snr_meas_raw": [r["snr_meas_raw"] for r in inj_results],
        "lcmv_imag_ratio_max": float(max(r["lcmv_imag_ratio_max"] for r in all_records)),
        **provenance_metadata(hdf5=True),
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
        h5_path,
        h5_tree,
        attrs=attrs,
        compress_min_size=HDF5_COMPRESS_MIN_SIZE,
        compression_opts=CLOSED_LOOP_HDF5_COMPRESSION,
    )
    return WorkflowResult(
        stage="deep_validation_closed_loop",
        outputs=[h5_path],
        settings=attrs,
    )


def resolve_buried_cortex_parcels(labels: Sequence[mne.Label]) -> dict[str, Any]:
    """Resolve exact HCP-MMP1 parcel names and indices for buried/medial cortex controls."""
    idx_of = {lbl.name: i for i, lbl in enumerate(labels)}

    def _hcp(code: str, hemi: str) -> str:
        prefix = "L" if hemi == "lh" else "R"
        return f"{prefix}_{code}_ROI-{hemi}"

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


def select_nearest_opercular_vertex(
    all_rr: np.ndarray,
    pos_ins_m: np.ndarray,
    op_verts: np.ndarray,
    vert_to_parcel: np.ndarray,
) -> tuple[int, int, np.ndarray, float]:
    """Select the nearest Euclidean vertex inside the same-hemisphere opercular lid."""
    dist_m, best = KDTree(all_rr[op_verts]).query(pos_ins_m)
    v_op = int(op_verts[int(best)])
    return (
        v_op,
        int(vert_to_parcel[v_op]),
        all_rr[v_op].copy(),
        float(M_TO_MM * float(dist_m)),
    )


def _buried_cortex_inj_task(
    task: tuple[int, int, np.ndarray, float, np.random.Generator],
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
    parcel_verts: Sequence[np.ndarray],
    vert_to_parcel: np.ndarray,
    n_ctx: int,
) -> tuple[float, dict[str, dict[str, Any]]]:
    targ_pidx, v_global, pos_m, q_nam, wave_rng = task
    raw_vert = simulate_burst_raw(
        run_assets.sim_info,
        run_assets.fwd_ctx_mag,
        v_global,
        q_nam,
        band,
        n_sim,
        onsets,
        base_len,
        targ_len,
        wave_rng,
    )
    rec_inj, y_vert_band = inject_and_reconstruct(
        run_assets,
        y_null_0,
        raw_vert,
        band,
        onsets,
        base_len,
        targ_len,
    )
    imag_ratio = float(rec_inj["lcmv"]["imag_ratio"])
    del raw_vert

    rows_by_method: dict[str, dict[str, Any]] = {}
    for method in OSC_METHODS:
        sc = score_injection(
            null_pooled[method],
            rec_inj[method],
            y_vert_band,
            y_null_0_band,
            targ_pidx,
            pos_m,
            all_rr,
            run_assets.n_cortex,
            parcel_verts[targ_pidx],
            targ_idx,
            n_ctx_labels=n_ctx,
        )
        if sc["peak_in_cortex"]:
            peak_pidx = int(vert_to_parcel[int(sc["v_peak_excess"])])
        else:
            peak_pidx = -1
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


def run_buried_cortex_controls(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    osc_dir: str | Path | None = None,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Run buried (insula/operculum: 10/20/40 nAm) and medial (20 nAm) cortex controls."""
    max_workers = resolve_n_jobs(n_jobs)
    run_assets = load_band_assets(project, subject, stream, band, osc_dir=osc_dir)
    labels = run_assets.labels
    n_ctx = len(run_assets.labels)
    all_rr = np.asarray(run_assets.fwd["source_rr"], dtype=np.float64)

    parcels = resolve_buried_cortex_parcels(labels)
    parcel_verts = [
        run_assets.avg_mat.getrow(i).indices.astype(np.int32)
        for i in range(n_ctx)
    ]
    vert_to_parcel = np.full(run_assets.n_cortex, -1, dtype=np.int32)
    for p_idx, pv in enumerate(parcel_verts):
        vert_to_parcel[pv] = p_idx

    n_op_hemi = len(OPERCULAR_LID_CODES)
    lh_op_verts = np.concatenate(
        [parcel_verts[int(p)] for p in parcels["opercular_lid_idx"][:n_op_hemi]]
    )
    rh_op_verts = np.concatenate(
        [parcel_verts[int(p)] for p in parcels["opercular_lid_idx"][n_op_hemi:]]
    )
    ins_pairs = [
        nearest_centroid_vertex(all_rr, parcel_verts[int(p)])
        for p in parcels["insula_idx"]
    ]
    insula_verts = np.asarray([v for v, _ in ins_pairs], dtype=np.int32)
    insula_pos = np.stack([pos for _, pos in ins_pairs], axis=0)
    op_tuples = [
        select_nearest_opercular_vertex(
            all_rr,
            insula_pos[k],
            lh_op_verts if labels[int(p)].hemi == "lh" else rh_op_verts,
            vert_to_parcel,
        )
        for k, p in enumerate(parcels["insula_idx"])
    ]
    op_verts = np.asarray([t[0] for t in op_tuples], dtype=np.int32)
    op_pidx = np.asarray([t[1] for t in op_tuples], dtype=np.int32)
    op_pos = np.stack([t[2] for t in op_tuples], axis=0)
    d_ins_op_mm = np.asarray([t[3] for t in op_tuples], dtype=np.float64)

    med_pairs = [
        nearest_centroid_vertex(all_rr, parcel_verts[int(p)])
        for p in parcels["medial_all_idx"]
    ]
    medial_verts = np.asarray([v for v, _ in med_pairs], dtype=np.int32)
    medial_pos = np.stack([pos for _, pos in med_pairs], axis=0)
    d_hemi_mm = M_TO_MM * np.linalg.norm(medial_pos[0::2] - medial_pos[1::2], axis=1)

    n_sim = int(round(SIM_BLOCK_SEC * float(run_assets.sim_info["sfreq"])))
    null_res = run_null_blocks(
        run_assets,
        subject=subject,
        stream=stream,
        band=band,
        seed=DEFAULT_CLOSED_LOOP_SEED,
        er_segment_fn=lambda block_idx: phase_randomised_emptyroom(
            run_assets.er_clean,
            n_sim,
            child_rng(
                DEFAULT_CLOSED_LOOP_SEED,
                subject,
                stream,
                band,
                "er_surrogate",
                "buried_cortex_null",
                block_idx,
            ),
        ),
        n_jobs=max_workers,
    )
    onsets = null_res["onsets"]
    base_len = null_res["base_len"]
    targ_len = null_res["targ_len"]
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    y_null_0 = null_res["y_null_0"]
    y_null_0_band = null_res["y_null_0_band"]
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
            "ctf_insula_ctx360": ctf_raw[method]["insula"][0],
            "ctf_insula_row_energy": ctf_raw[method]["insula"][1],
            "ctf_medial_ctx360": ctf_raw[method]["medial"][0],
            "ctf_medial_row_energy": ctf_raw[method]["medial"][1],
        }
        for method in OSC_METHODS
    }

    n_med_roi = len(parcels["medial_roi_idx"])
    schedule = [
        *(
            (
                "insula",
                parcels["insula_names"][k],
                int(parcels["insula_idx"][k]),
                int(parcels["insula_idx"][k]),
                int(insula_verts[k]),
                insula_pos[k],
                float(q_val),
            )
            for q_val in BURIED_CORTEX_MOMENTS_NAM
            for k in range(len(parcels["insula_idx"]))
        ),
        *(
            (
                "opercular",
                f"op_near_{parcels['insula_names'][k]}",
                int(op_pidx[k]),
                int(parcels["insula_idx"][k]),
                int(op_verts[k]),
                op_pos[k],
                float(q_val),
            )
            for q_val in BURIED_CORTEX_MOMENTS_NAM
            for k in range(len(parcels["insula_idx"]))
        ),
        *(
            (
                "medial_roi" if k < n_med_roi else "medial_neighbour",
                parcels["medial_all_names"][k],
                int(parcels["medial_all_idx"][k]),
                int(parcels["medial_all_idx"][k]),
                int(medial_verts[k]),
                medial_pos[k],
                BENCHMARK_MOMENT_NAM,
            )
            for k in range(len(parcels["medial_all_idx"]))
        ),
    ]
    inj_tasks = [
        (
            targ_pidx,
            int(v_global),
            pos_m,
            q_nam,
            child_rng(
                DEFAULT_CLOSED_LOOP_SEED,
                subject,
                stream,
                band,
                "buried_cortex",
                kind,
                tag,
                q_nam,
            ),
        )
        for kind, tag, _inj_pidx, targ_pidx, v_global, pos_m, q_nam in schedule
    ]
    inj_worker = partial(
        _buried_cortex_inj_task,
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
        parcel_verts=parcel_verts,
        vert_to_parcel=vert_to_parcel,
        n_ctx=n_ctx,
    )
    inj_outputs = run_task_batch(inj_tasks, inj_worker, max_workers)

    per_method_rows: dict[str, list[dict[str, Any]]] = {method: [] for method in OSC_METHODS}
    for imag_ratio, rows_by_method in inj_outputs:
        imag_max = max(imag_max, imag_ratio)
        for method in OSC_METHODS:
            per_method_rows[method].append(rows_by_method[method])

    bc_methods = {
        method: {
            key: np.asarray([row[key] for row in per_method_rows[method]])
            for key in per_method_rows[method][0]
        }
        for method in OSC_METHODS
    }
    h5_name = f"sub-{subject}_proc-{stream}_band-{band}_buried_cortex.h5"
    h5_path = Path(out_dir) / "buried_cortex" / h5_name
    snr_raw = (
        float("nan")
        if run_assets.snr_rec_raw is None
        else float(run_assets.snr_rec_raw)
    )
    attrs: dict[str, Any] = {
        "subject": subject,
        "stream": stream,
        "band": band,
        "seed": int(DEFAULT_CLOSED_LOOP_SEED),
        "snr_rec": float(run_assets.snr_rec),
        "snr_rec_raw": snr_raw,
        "lcmv_imag_ratio_max": float(imag_max),
        **provenance_metadata(hdf5=True),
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
                "tau_pow_ctx": null_pooled[method]["tau_pow"][:n_ctx],
                **bc_methods[method],
                **ctf_data[method],
            }
            for method in OSC_METHODS
        },
    }
    write_hdf5_tree(
        h5_path,
        h5_tree,
        attrs=attrs,
        compress_min_size=HDF5_COMPRESS_MIN_SIZE,
        compression_opts=BURIED_CORTEX_HDF5_COMPRESSION,
    )
    return WorkflowResult(
        stage="deep_validation_buried_cortex",
        outputs=[h5_path],
        settings=attrs,
    )


def _sign_flip_pvalue(
    values: np.ndarray,
    *,
    alternative: str,
    n_perm: int,
    rng: np.random.Generator,
) -> np.ndarray | float:
    """One-sample sign-flip permutation p-value(s) along the last axis via SciPy."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Sign-flip test requires non-empty finite values")
    if not np.any(arr):
        return 1.0 if arr.ndim == 1 else np.ones(arr.shape[:-1], dtype=np.float64)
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
    pvals = np.asarray(res.pvalue, dtype=np.float64)
    zero_mask = ~np.any(arr != 0.0, axis=-1)
    pvals = np.where(zero_mask, 1.0, pvals)
    return float(pvals) if arr.ndim == 1 else pvals


def _median_ci95(
    values: np.ndarray,
    *,
    n_resamples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Percentile 95% bootstrap confidence interval for the cohort median."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Bootstrap CI requires non-empty finite values")
    res = stats.bootstrap(
        (arr,),
        np.median,
        n_resamples=int(n_resamples),
        confidence_level=CI_LEVEL,
        method="percentile",
        random_state=rng,
    )
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def _q80_label(det_by_moment: Mapping[float, float]) -> str:
    for mom in sorted(det_by_moment):
        if det_by_moment[mom] >= Q80_THRESHOLD - THRESHOLD_ATOL:
            return f"{mom:.1f}"
    return f">{max(det_by_moment):g}"


def _sensitivity_flag(det_by_moment: Mapping[float, float]) -> str:
    if BENCHMARK_MOMENT_NAM not in det_by_moment:
        return "not computed"
    det_20 = det_by_moment[BENCHMARK_MOMENT_NAM]
    if not np.isfinite(det_20):
        return "not computed"
    if det_20 < SENSITIVITY_UNDERPOWERED_DET_20 - THRESHOLD_ATOL:
        return "UNDERPOWERED"
    return "ADEQUATE"


def _label_hemi(name: str) -> str:
    if name.startswith("L_") or name.endswith("-lh"):
        return "lh"
    if name.startswith("R_") or name.endswith("-rh"):
        return "rh"
    raise ValueError(f"Cannot determine hemisphere from parcel label '{name}'")


def _collect_suite_paths(
    root: Path,
    subdir: str,
    suffix: str,
    band: str,
    subjects: Sequence[str],
) -> dict[str, list[Path]]:
    by_stream: dict[str, list[Path]] = {}
    seen: list[tuple[str, str, str]] = []
    for stream in STREAMS:
        paths: list[Path] = []
        for sub in subjects:
            hp = root / subdir / f"sub-{sub}_proc-{stream}_band-{band}_{suffix}.h5"
            if hp.is_file():
                paths.append(hp)
                seen.append((stream, band, sub))
        by_stream[stream] = paths
    require_complete_cohort(seen, subjects, STREAMS, (band,), subdir)
    return by_stream


def _aggregate_closed_loop(
    paths_by_stream: Mapping[str, Sequence[Path]],
    *,
    band: str,
    n_boot: int = DEFAULT_DETECTION_RESAMPLES,
    n_interval_boot: int = DEFAULT_INTERVAL_RESAMPLES,
    n_perm: int = DEFAULT_PERM_RESAMPLES,
    fdr_family_size: int = F_DEEP_PRIMARY_M,
    seed: int = DEFAULT_CLOSED_LOOP_SEED,
    osc_paths_by_stream: Mapping[str, Sequence[Path]] | None = None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    if int(n_boot) <= 0 or int(n_interval_boot) <= 0 or int(n_perm) <= 0:
        raise ValueError("n_boot, n_interval_boot, and n_perm must be positive")
    if int(fdr_family_size) <= 0:
        raise ValueError(f"fdr_family_size must be positive, got {fdr_family_size}")

    null_surplus: dict[tuple[str, str], np.ndarray] = {}
    null_leak_sd: dict[tuple[str, str], np.ndarray] = {}
    inj_surplus: dict[tuple[str, str], np.ndarray] = {}
    inj_meta_ref: tuple[tuple[str, ...], tuple[str, ...], tuple[float, ...]] | None = None

    for stream in STREAMS:
        ns_acc: dict[str, list[np.ndarray]] = {m: [] for m in OSC_METHODS}
        sd_acc: dict[str, list[np.ndarray]] = {m: [] for m in OSC_METHODS}
        is_acc: dict[str, list[np.ndarray]] = {m: [] for m in OSC_METHODS}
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
                for m in OSC_METHODS:
                    n_obs = np.asarray(handle["null"][m]["obs_db_mean"][:], dtype=np.float64)
                    n_leak = np.asarray(handle["null"][m]["leak_db_mean"][:], dtype=np.float64)
                    if n_leak.ndim != 3 or n_leak.shape[1] < 2:
                        raise ValueError(
                            f"Expected at least 2 null leakage replicates in {hp} ({m}), "
                            f"got shape {n_leak.shape}"
                        )
                    if not (np.all(np.isfinite(n_obs)) and np.all(np.isfinite(n_leak))):
                        raise ValueError(f"Non-finite null values in {hp} ({m})")
                    ns_acc[m].append(n_obs - n_leak.mean(axis=1))
                    sd_acc[m].append(n_leak.std(axis=1, ddof=1))

                    i_obs = np.asarray(inj_grp[m]["obs_db_mean"][:], dtype=np.float64)
                    i_leak = np.asarray(inj_grp[m]["leak_db_mean"][:], dtype=np.float64)
                    if i_leak.ndim != 3 or i_leak.shape[1] < 2:
                        raise ValueError(
                            f"Expected at least 2 injection leakage replicates in {hp} ({m}), "
                            f"got shape {i_leak.shape}"
                        )
                    if not (np.all(np.isfinite(i_obs)) and np.all(np.isfinite(i_leak))):
                        raise ValueError(f"Non-finite injection values in {hp} ({m})")
                    is_acc[m].append(i_obs - i_leak.mean(axis=1))
        for m in OSC_METHODS:
            null_surplus[(m, stream)] = np.stack(ns_acc[m], axis=0)
            null_leak_sd[(m, stream)] = np.stack(sd_acc[m], axis=0)
            inj_surplus[(m, stream)] = np.stack(is_acc[m], axis=0)

    if inj_meta_ref is None:
        raise ValueError(f"No closed-loop HDF5 files provided for band '{band}'")

    n_sub, n_blocks, n_units = next(iter(null_surplus.values())).shape
    if n_units != len(DEEP_UNITS):
        raise ValueError(f"Expected {len(DEEP_UNITS)} deep units, got {n_units}")

    open_surplus: dict[tuple[str, str], np.ndarray] | None = None
    open_moments: tuple[float, ...] = ()
    open_struct_idx: dict[str, int] = {}
    if osc_paths_by_stream is not None:
        open_surplus = {}
        open_meta_ref: tuple[tuple[float, ...], tuple[str, ...]] | None = None
        for stream in STREAMS:
            open_acc: dict[str, list[np.ndarray]] = {m: [] for m in OSC_METHODS}
            for hp in osc_paths_by_stream[stream]:
                with h5py.File(hp, "r") as handle:
                    n_trials_block = int(
                        np.asarray(handle.attrs["n_trials_per_block"]).item()
                    )
                    if n_trials_block <= 0:
                        raise ValueError(
                            f"Invalid n_trials_per_block ({n_trials_block}) in {hp}"
                        )
                    cur_moms = tuple(float(v) for v in handle["moments_nam"][:])
                    cur_structs = tuple(handle["structures"].asstr()[:])
                    cur_meta = (cur_moms, cur_structs)
                    if open_meta_ref is None:
                        open_meta_ref = cur_meta
                    elif cur_meta != open_meta_ref:
                        raise ValueError(f"Mismatched open-loop osc metadata in {hp}")
                    for m in OSC_METHODS:
                        grp = handle[m]
                        inj_db = np.asarray(grp["inj_deep_db_mean"][:], dtype=np.float64)
                        null_db = np.asarray(grp["null_deep_db"][:], dtype=np.float64)
                        if (
                            null_db.ndim != 2
                            or null_db.shape[0] <= n_trials_block
                            or null_db.shape[1] != len(cur_structs)
                        ):
                            raise ValueError(
                                f"Invalid null_deep_db shape {null_db.shape} in {hp} ({m})"
                            )
                        if inj_db.shape != (len(cur_moms), len(cur_structs)):
                            raise ValueError(
                                f"Invalid inj_deep_db_mean shape {inj_db.shape} in {hp} ({m})"
                            )
                        if not (np.all(np.isfinite(inj_db)) and np.all(np.isfinite(null_db))):
                            raise ValueError(f"Non-finite open-loop values in {hp} ({m})")
                        null_b14 = null_db[n_trials_block:].mean(axis=0)
                        open_acc[m].append(inj_db - null_b14[None, :])
            for m in OSC_METHODS:
                stacked = np.stack(open_acc[m], axis=0)
                if stacked.shape[0] != n_sub:
                    raise ValueError(
                        f"Subject count mismatch between closed-loop ({n_sub}) and open-loop "
                        f"({stacked.shape[0]}) for ({band}, {m}, {stream})"
                    )
                open_surplus[(m, stream)] = stacked
        if open_meta_ref is None:
            raise ValueError(f"No open-loop osc files provided for band '{band}'")
        open_moments, open_structures = open_meta_ref
        open_struct_idx = {name: idx for idx, name in enumerate(open_structures)}

    null_surplus_rows: list[dict[str, Any]] = []
    null_cal_counts: dict[str, tuple[int, int, int]] = {}
    for m in OSC_METHODS:
        cell_rej_two = 0
        cell_rej_one = 0
        cell_tests = 0
        for stream in STREAMS:
            s_arr = null_surplus[(m, stream)]
            sd_arr = null_leak_sd[(m, stream)]
            s_sub = s_arr.mean(axis=1)
            sd_sub = sd_arr.mean(axis=1)
            for u_idx, unit in enumerate(DEEP_UNITS):
                u_rej_two = 0
                u_rej_one = 0
                for block_idx in range(n_blocks):
                    block_vals = s_arr[:, block_idx, u_idx]
                    p_two = _sign_flip_pvalue(
                        block_vals,
                        alternative="two-sided",
                        n_perm=n_perm,
                        rng=child_rng(
                            seed, "null_calibration_perm", band, m, stream, unit, block_idx,
                        ),
                    )
                    p_one = _sign_flip_pvalue(
                        block_vals,
                        alternative="greater",
                        n_perm=n_perm,
                        rng=child_rng(
                            seed, "null_calibration_perm", band, m, stream, unit, block_idx,
                        ),
                    )
                    u_rej_two += int(p_two < NULL_CALIBRATION_ALPHA)
                    u_rej_one += int(p_one < NULL_CALIBRATION_ALPHA)
                cell_rej_two += u_rej_two
                cell_rej_one += u_rej_one
                cell_tests += n_blocks

                vals = s_sub[:, u_idx]
                med = float(np.median(vals))
                ci_lo, ci_hi = _median_ci95(
                    vals,
                    n_resamples=n_interval_boot,
                    rng=child_rng(seed, "null_surplus_boot", band, m, stream, unit),
                )
                null_surplus_rows.append({
                    "band": band,
                    "method": m,
                    "stream": stream,
                    "unit": unit,
                    "n_subjects": n_sub,
                    "n_blocks": n_blocks,
                    "surplus_med_db": med,
                    "surplus_ci95_lo_db": ci_lo,
                    "surplus_ci95_hi_db": ci_hi,
                    "surplus_mean_db": float(np.mean(vals)),
                    "surplus_iqr_db": float(stats.iqr(vals)),
                    "leak_sd_med_db": float(np.median(sd_sub[:, u_idx])),
                    "null_fpr": float(u_rej_two / n_blocks),
                    "null_fpr_one_sided": float(u_rej_one / n_blocks),
                })
        null_cal_counts[m] = (cell_rej_two, cell_rej_one, cell_tests)

    total_rej_two = sum(v[0] for v in null_cal_counts.values())
    total_tests = sum(v[2] for v in null_cal_counts.values())
    overall_fpr = float(total_rej_two / total_tests)
    overall_thresh = binomial_fpr_upper_bound(
        total_tests,
        alpha=NULL_CALIBRATION_ALPHA,
        confidence=CI_LEVEL,
    )
    overall_pass = bool(overall_fpr <= overall_thresh + THRESHOLD_ATOL)
    null_cal_rows: list[dict[str, Any]] = []
    for m, (n_r2, n_r1, n_t) in null_cal_counts.items():
        cell_fpr = float(n_r2 / n_t)
        cell_thresh = binomial_fpr_upper_bound(
            n_t,
            alpha=NULL_CALIBRATION_ALPHA,
            confidence=CI_LEVEL,
        )
        verdict = "PASS" if cell_fpr <= cell_thresh + THRESHOLD_ATOL else "FAIL_UNCALIBRATED"
        null_cal_rows.append({
            "band": band,
            "method": m,
            "n_subjects": n_sub,
            "n_units": n_units,
            "n_streams": len(STREAMS),
            "n_blocks": n_blocks,
            "n_tests": n_t,
            "n_reject": n_r2,
            "fpr": cell_fpr,
            "cell_fpr_threshold": cell_thresh,
            "n_reject_one_sided": n_r1,
            "fpr_one_sided": float(n_r1 / n_t),
            "overall_n_tests": total_tests,
            "overall_fpr": overall_fpr,
            "overall_fpr_threshold": overall_thresh,
            "overall_fpr_pass": overall_pass,
            "null_calibration_verdict": verdict,
        })

    unit_names, member_names, moments_nam = inj_meta_ref
    unit_col = {u: i for i, u in enumerate(DEEP_UNITS)}
    fdr_alpha = BH_FDR_ALPHA / float(fdr_family_size)

    rec_by_key: dict[tuple[str, str, str, str], dict[float, dict[str, Any]]] = {}
    for m in OSC_METHODS:
        for stream in STREAMS:
            s_inj = inj_surplus[(m, stream)]
            for j, (u_name, mem_name, mom) in enumerate(
                zip(unit_names, member_names, moments_nam)
            ):
                vals = s_inj[:, j, unit_col[u_name]]
                test_alt = "greater" if u_name in CEREBELLUM_STRUCTURES else "two-sided"
                boot_idx = child_rng(
                    seed, "sensitivity_boot", band, m, stream, u_name, mem_name, mom,
                ).integers(0, n_sub, size=(int(n_boot), n_sub))
                boot = vals[boot_idx]
                p_boot_one = _sign_flip_pvalue(
                    boot,
                    alternative="greater",
                    n_perm=n_perm,
                    rng=child_rng(
                        seed, "sensitivity_perm", band, m, stream, u_name, mem_name, mom, "boot",
                    ),
                )
                p_boot_two = _sign_flip_pvalue(
                    boot,
                    alternative="two-sided",
                    n_perm=n_perm,
                    rng=child_rng(
                        seed, "sensitivity_perm", band, m, stream, u_name, mem_name, mom, "boot",
                    ),
                )
                det_one = float(np.mean(p_boot_one < NULL_CALIBRATION_ALPHA))
                det_two = float(np.mean(p_boot_two < NULL_CALIBRATION_ALPHA))
                p_boot_primary = p_boot_one if test_alt == "greater" else p_boot_two
                det_rate = det_one if test_alt == "greater" else det_two
                det_fdr = float(np.mean(p_boot_primary < fdr_alpha))
                ci_lo, ci_hi = _median_ci95(
                    vals,
                    n_resamples=n_interval_boot,
                    rng=child_rng(
                        seed, "sensitivity_boot", band, m, stream, u_name, mem_name, mom, "ci",
                    ),
                )
                p_one = _sign_flip_pvalue(
                    vals,
                    alternative="greater",
                    n_perm=n_perm,
                    rng=child_rng(
                        seed, "sensitivity_perm", band, m, stream, u_name, mem_name, mom,
                    ),
                )
                p_two = _sign_flip_pvalue(
                    vals,
                    alternative="two-sided",
                    n_perm=n_perm,
                    rng=child_rng(
                        seed, "sensitivity_perm", band, m, stream, u_name, mem_name, mom,
                    ),
                )
                p_primary = p_one if test_alt == "greater" else p_two
                rec_by_key.setdefault((m, stream, u_name, mem_name), {})[mom] = {
                    "band": band,
                    "method": m,
                    "stream": stream,
                    "unit": u_name,
                    "member": mem_name,
                    "row_type": "member" if u_name in MERGED_DEEP_UNITS else "unit",
                    "moment_nam": mom,
                    "n_subjects": n_sub,
                    "test_alternative": test_alt,
                    "surplus_med_db": float(np.median(vals)),
                    "surplus_ci95_lo_db": ci_lo,
                    "surplus_ci95_hi_db": ci_hi,
                    "surplus_mean_db": float(np.mean(vals)),
                    "surplus_iqr_db": float(stats.iqr(vals)),
                    "p_perm": p_primary,
                    "p_perm_one_sided": p_one,
                    "p_perm_two_sided": p_two,
                    "detection_rate": det_rate,
                    "detection_rate_one_sided": det_one,
                    "detection_rate_two_sided": det_two,
                    "detection_rate_fdr": det_fdr,
                    "fdr_alpha": fdr_alpha,
                    "worst_member": None,
                }

    open_det_by_key: dict[tuple[str, str, str, str], dict[float, float]] = {}
    open_med_by_key: dict[tuple[str, str, str, str], dict[float, float]] = {}
    if open_surplus is not None:
        for key in rec_by_key:
            m, stream, u_name, mem_name = key
            if mem_name not in open_struct_idx:
                continue
            s_idx = open_struct_idx[mem_name]
            test_alt = "greater" if u_name in CEREBELLUM_STRUCTURES else "two-sided"
            det_map: dict[float, float] = {}
            med_map: dict[float, float] = {}
            for o_idx, omom in enumerate(open_moments):
                o_vals = open_surplus[(m, stream)][:, o_idx, s_idx]
                o_boot_idx = child_rng(
                    seed, "sensitivity_boot", band, m, stream, u_name, mem_name, omom, "open_loop",
                ).integers(0, n_sub, size=(int(n_boot), n_sub))
                o_boot = o_vals[o_boot_idx]
                o_p = _sign_flip_pvalue(
                    o_boot,
                    alternative=test_alt,
                    n_perm=n_perm,
                    rng=child_rng(
                        seed,
                        "sensitivity_perm",
                        band,
                        m,
                        stream,
                        u_name,
                        mem_name,
                        omom,
                        "open_loop",
                    ),
                )
                det_map[omom] = float(np.mean(o_p < NULL_CALIBRATION_ALPHA))
                med_map[omom] = float(np.median(o_vals))
            open_det_by_key[key] = det_map
            open_med_by_key[key] = med_map

    sens_rows: list[dict[str, Any]] = []
    for key, mom_map in rec_by_key.items():
        det_by_mom = {mom: row["detection_rate"] for mom, row in mom_map.items()}
        q80 = _q80_label(det_by_mom)
        sens_flag = _sensitivity_flag(det_by_mom)
        o_det_map = open_det_by_key.get(key)
        o_med_map = open_med_by_key.get(key)
        open_q80 = _q80_label(o_det_map) if o_det_map else "n/a"
        for mom in sorted(mom_map):
            row = mom_map[mom]
            if o_det_map is not None and o_med_map is not None and mom in o_det_map:
                o_med = o_med_map[mom]
                o_det = o_det_map[mom]
                att_ratio = (
                    float(row["surplus_med_db"] / o_med)
                    if (np.isfinite(o_med) and o_med > 0.0)
                    else float("nan")
                )
            else:
                o_med = float("nan")
                o_det = float("nan")
                att_ratio = float("nan")
            row["open_loop_surplus_med_db"] = o_med
            row["open_loop_detection_rate"] = o_det
            row["open_loop_q80_nam"] = open_q80
            row["attenuation_ratio"] = att_ratio
            sens_rows.append({
                **row,
                "q80_nam": q80,
                "sensitivity_flag": sens_flag,
            })

    for u_name, members in MERGED_DEEP_UNITS.items():
        if u_name not in unit_names:
            continue
        for m in OSC_METHODS:
            for stream in STREAMS:
                moms = sorted(rec_by_key[(m, stream, u_name, members[0])])
                min_det_curve = {
                    mom: min(
                        rec_by_key[(m, stream, u_name, mem)][mom]["detection_rate"]
                        for mem in members
                    )
                    for mom in moms
                }
                q80_worst = _q80_label(min_det_curve)
                sens_flag = _sensitivity_flag(min_det_curve)
                if all((m, stream, u_name, mem) in open_det_by_key for mem in members):
                    open_moms = sorted(
                        set.intersection(
                            *(
                                set(open_det_by_key[(m, stream, u_name, mem)])
                                for mem in members
                            )
                        )
                    )
                else:
                    open_moms = []
                if open_moms:
                    open_min_det_curve = {
                        omom: min(
                            open_det_by_key[(m, stream, u_name, mem)][omom]
                            for mem in members
                        )
                        for omom in open_moms
                    }
                    open_q80_worst = _q80_label(open_min_det_curve)
                else:
                    open_q80_worst = "n/a"
                for mom in moms:
                    w_rec = min(
                        (rec_by_key[(m, stream, u_name, mem)][mom] for mem in members),
                        key=lambda r: (r["detection_rate"], r["surplus_med_db"]),
                    )
                    sens_rows.append({
                        **w_rec,
                        "member": "worst_of_three",
                        "row_type": "worst_of_three",
                        "q80_nam": q80_worst,
                        "open_loop_q80_nam": open_q80_worst,
                        "worst_member": w_rec["member"],
                        "sensitivity_flag": sens_flag,
                    })

    pos_ctrl_rows: list[dict[str, Any]] = []
    for m in OSC_METHODS:
        cb_maps = [
            rec_by_key.get((m, stream, unit, unit), {})
            for stream in STREAMS
            for unit in CEREBELLUM_STRUCTURES
        ]
        if all(BENCHMARK_MOMENT_NAM in mm for mm in cb_maps):
            min_20 = float(min(mm[BENCHMARK_MOMENT_NAM]["detection_rate"] for mm in cb_maps))
            pass_20 = bool(min_20 >= POSITIVE_CONTROL_MIN_DET_20 - THRESHOLD_ATOL)
        else:
            min_20 = float("nan")
            pass_20 = False
        if all(POSITIVE_CONTROL_HIGH_MOMENT_NAM in mm for mm in cb_maps):
            min_40 = float(
                min(mm[POSITIVE_CONTROL_HIGH_MOMENT_NAM]["detection_rate"] for mm in cb_maps)
            )
            pass_40 = bool(min_40 >= POSITIVE_CONTROL_MIN_DET_40 - THRESHOLD_ATOL)
        else:
            min_40 = float("nan")
            pass_40 = False
        verdict = "PASS" if (pass_20 and pass_40) else "FAIL_POSITIVE_CONTROL"
        pos_ctrl_rows.append({
            "band": band,
            "method": m,
            "n_subjects": n_sub,
            "cb_min_det_20": min_20,
            "cb_min_det_40": min_40,
            "pass_20": pass_20,
            "pass_40": pass_40,
            "positive_control_verdict": verdict,
        })

    return null_cal_rows, null_surplus_rows, sens_rows, pos_ctrl_rows


def _aggregate_buried_cortex(
    paths_by_stream: Mapping[str, Sequence[Path]],
    *,
    band: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    meta_ref: tuple[Any, ...] | None = None
    d_ins_op_by_s: dict[str, np.ndarray] = {}
    d_hemi_by_s: dict[str, np.ndarray] = {}
    inj_pidx_by_s: dict[str, np.ndarray] = {}
    data_by_ms: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    metric_keys = (
        "null_b0_db",
        "inj_db",
        "fpr",
        "sw_auc",
        "dle",
        "pk_pidx",
        "pk_ctx",
        "ctf_ins",
        "ctf_med",
    )
    for stream in STREAMS:
        d_io_list: list[np.ndarray] = []
        d_h_list: list[np.ndarray] = []
        ip_list: list[np.ndarray] = []
        acc: dict[str, dict[str, list[np.ndarray]]] = {
            m: {k: [] for k in metric_keys} for m in OSC_METHODS
        }
        for hp in paths_by_stream[stream]:
            with h5py.File(hp, "r") as handle:
                meta = handle["meta"]
                label_names = tuple(meta["label_names"].asstr()[:])
                insula_idx = tuple(int(v) for v in meta["insula_parcel_idx"][:])
                op_idx = tuple(int(v) for v in meta["opercular_lid_parcel_idx"][:])
                medial_idx = tuple(int(v) for v in meta["medial_all_parcel_idx"][:])
                inj_kind = tuple(meta["inj_kind"].asstr()[:])
                inj_name = tuple(meta["inj_name"].asstr()[:])
                targ_pidx = tuple(int(v) for v in meta["target_parcel_idx"][:])
                inj_mom = tuple(float(v) for v in meta["inj_moment_nam"][:])
                cur_meta = (
                    label_names,
                    insula_idx,
                    op_idx,
                    medial_idx,
                    inj_kind,
                    inj_name,
                    targ_pidx,
                    inj_mom,
                )
                if meta_ref is None:
                    meta_ref = cur_meta
                elif cur_meta != meta_ref:
                    raise ValueError(f"Mismatched buried-cortex metadata in {hp}")
                d_io_list.append(np.asarray(meta["d_ins_op_mm"][:], dtype=np.float64))
                d_h_list.append(np.asarray(meta["d_hemi_mm"][:], dtype=np.float64))
                ip_list.append(np.asarray(meta["inj_parcel_idx"][:], dtype=np.int32))
                for m in OSC_METHODS:
                    grp = handle[m]
                    ib = np.asarray(grp["inj_ctx_base_power"][:], dtype=np.float64)
                    it = np.asarray(grp["inj_ctx_targ_power"][:], dtype=np.float64)
                    n_b0 = ib.shape[1]
                    nb = np.asarray(grp["null_ctx_base_power"][:n_b0], dtype=np.float64)
                    nt = np.asarray(grp["null_ctx_targ_power"][:n_b0], dtype=np.float64)
                    null_db = power_to_db(nt, nb)
                    inj_db = power_to_db(it, ib)
                    acc[m]["null_b0_db"].append(null_db.mean(axis=0))
                    acc[m]["inj_db"].append(inj_db.mean(axis=1))
                    acc[m]["fpr"].append(np.asarray(grp["fpr_at_p95"][:], dtype=np.float64))
                    acc[m]["sw_auc"].append(
                        np.asarray(grp["single_win_auc_db_target"][:], dtype=np.float64)
                    )
                    acc[m]["dle"].append(np.asarray(grp["dle_excess_mm"][:], dtype=np.float64))
                    acc[m]["pk_pidx"].append(
                        np.asarray(grp["peak_parcel_idx"][:], dtype=np.int32)
                    )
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
        for m in OSC_METHODS:
            data_by_ms[(m, stream)] = {k: np.stack(v, axis=0) for k, v in acc[m].items()}

    if meta_ref is None:
        raise ValueError(f"No buried-cortex HDF5 files provided for band '{band}'")

    (
        label_names,
        insula_idx,
        op_idx,
        medial_idx,
        inj_kind,
        inj_name,
        targ_pidx,
        inj_mom,
    ) = meta_ref
    insula_pos = {p: k for k, p in enumerate(insula_idx)}
    medial_pos = {p: k for k, p in enumerate(medial_idx)}
    if len(op_idx) == 0 or len(op_idx) % 2 != 0:
        raise ValueError(
            f"opercular_lid_parcel_idx must have non-zero even length, got {len(op_idx)}"
        )
    n_op_hemi = len(op_idx) // 2
    lh_op_idx = np.asarray(op_idx[:n_op_hemi], dtype=np.int32)
    rh_op_idx = np.asarray(op_idx[n_op_hemi:], dtype=np.int32)
    if any(_label_hemi(label_names[int(p)]) != "lh" for p in lh_op_idx):
        raise ValueError("First half of opercular_lid_parcel_idx must contain lh parcels")
    if any(_label_hemi(label_names[int(p)]) != "rh" for p in rh_op_idx):
        raise ValueError("Second half of opercular_lid_parcel_idx must contain rh parcels")

    summary_rows: list[dict[str, Any]] = []
    insula_lookup: dict[tuple[str, str, str, str, float], dict[str, Any]] = {}
    medial_rows: list[dict[str, Any]] = []

    for m in OSC_METHODS:
        for stream in STREAMS:
            d = data_by_ms[(m, stream)]
            n_sub = d["sw_auc"].shape[0]
            y_auc = np.concatenate([np.ones(n_sub, dtype=int), np.zeros(n_sub, dtype=int)])
            d_io = d_ins_op_by_s[stream]
            d_h = d_hemi_by_s[stream]
            ip_mat = inj_pidx_by_s[stream]
            for j, (kind, name, tp, mom) in enumerate(
                zip(inj_kind, inj_name, targ_pidx, inj_mom)
            ):
                pk_ctx = d["pk_ctx"][:, j]
                pk_pidx = d["pk_pidx"][:, j]
                modal_ip_idx = Counter(int(v) for v in ip_mat[:, j]).most_common(1)[0][0]
                modal_ip = label_names[modal_ip_idx]
                t_label = label_names[tp]
                if kind in ("insula", "opercular"):
                    k_ins = insula_pos[tp]
                    d_io_med = float(np.median(d_io[:, k_ins]))
                    same_hemi_op = lh_op_idx if _label_hemi(t_label) == "lh" else rh_op_idx
                    op_ctf_med = float(
                        np.median(d["ctf_ins"][:, k_ins, same_hemi_op].sum(axis=1))
                    )
                    d_h_med = float("nan")
                else:
                    k_med = medial_pos[tp]
                    d_io_med = float("nan")
                    op_ctf_med = float("nan")
                    d_h_med = float(np.median(d_h[:, k_med // 2]))
                cohort_auc = float(
                    roc_auc_score(
                        y_auc,
                        np.concatenate([d["inj_db"][:, j, tp], d["null_b0_db"][:, tp]]),
                    )
                )
                row = {
                    "band": band,
                    "method": m,
                    "stream": stream,
                    "kind": kind,
                    "inj_name": name,
                    "inj_parcel": modal_ip,
                    "target_parcel": t_label,
                    "moment_nam": mom,
                    "n_subjects": n_sub,
                    "cohort_auc_db": cohort_auc,
                    "single_win_auc_db_med": float(np.median(d["sw_auc"][:, j])),
                    "fpr_at_p95_med": float(np.median(d["fpr"][:, j, tp])),
                    "dle_excess_mm_med": float(np.median(d["dle"][:, j])),
                    "peak_in_target_frac": float(np.mean(pk_ctx & (pk_pidx == tp))),
                    "peak_in_deep_frac": float(np.mean(~pk_ctx)),
                    "peak_cortex_unassigned_frac": float(np.mean(pk_ctx & (pk_pidx == -1))),
                    "d_ins_op_mm_med": d_io_med,
                    "d_hemi_mm_med": d_h_med,
                    "opercular_ctf_frac_med": op_ctf_med,
                }
                summary_rows.append(row)
                if kind in ("insula", "opercular"):
                    insula_lookup[(m, stream, kind, t_label, mom)] = row
                else:
                    a = medial_pos[tp]
                    for b, mp in enumerate(medial_idx):
                        if a == b:
                            rel = "self"
                        elif a // 2 == b // 2:
                            rel = "contralateral_homologue"
                        else:
                            rel = "neighbour"
                        med_auc = float(
                            roc_auc_score(
                                y_auc,
                                np.concatenate(
                                    [d["inj_db"][:, j, mp], d["null_b0_db"][:, mp]]
                                ),
                            )
                        )
                        d_hemi_rel = (
                            float(np.median(d_h[:, a // 2]))
                            if rel == "contralateral_homologue"
                            else float("nan")
                        )
                        medial_rows.append({
                            "band": band,
                            "method": m,
                            "stream": stream,
                            "inj_kind": kind,
                            "inj_parcel": t_label,
                            "measured_parcel": label_names[mp],
                            "relation": rel,
                            "moment_nam": mom,
                            "n_subjects": n_sub,
                            "fpr_at_p95_med": float(np.median(d["fpr"][:, j, mp])),
                            "ctf_weight_med": float(np.median(d["ctf_med"][:, b, tp])),
                            "cohort_auc_db": med_auc,
                            "peak_in_measured_frac": float(np.mean(pk_ctx & (pk_pidx == mp))),
                            "d_hemi_mm_med": d_hemi_rel,
                        })

    insula_rows: list[dict[str, Any]] = []
    for m in OSC_METHODS:
        for stream in STREAMS:
            for tp in insula_idx:
                t_name = label_names[tp]
                moms = sorted(
                    {
                        mom
                        for kind, t_i, mom in zip(inj_kind, targ_pidx, inj_mom)
                        if kind == "insula" and t_i == tp
                    }
                )
                for mom in moms:
                    ins = insula_lookup[(m, stream, "insula", t_name, mom)]
                    op = insula_lookup[(m, stream, "opercular", t_name, mom)]
                    requires = (
                        op["fpr_at_p95_med"] >= ins["fpr_at_p95_med"] - THRESHOLD_ATOL
                        or op["single_win_auc_db_med"]
                        >= ins["single_win_auc_db_med"] - THRESHOLD_ATOL
                        or op["cohort_auc_db"] >= ins["cohort_auc_db"] - THRESHOLD_ATOL
                    )
                    verdict = "REQUIRES_LEAVE_ROI_OUT" if requires else "SEPARABLE"
                    insula_rows.append({
                        "band": band,
                        "method": m,
                        "stream": stream,
                        "target_parcel": t_name,
                        "moment_nam": mom,
                        "n_subjects": ins["n_subjects"],
                        "insula_fpr_med": ins["fpr_at_p95_med"],
                        "opercular_fpr_med": op["fpr_at_p95_med"],
                        "insula_single_win_auc_med": ins["single_win_auc_db_med"],
                        "opercular_single_win_auc_med": op["single_win_auc_db_med"],
                        "insula_cohort_auc_db": ins["cohort_auc_db"],
                        "opercular_cohort_auc_db": op["cohort_auc_db"],
                        "d_ins_op_mm_med": ins["d_ins_op_mm_med"],
                        "opercular_ctf_frac_med": ins["opercular_ctf_frac_med"],
                        "buried_cortex_verdict": verdict,
                    })
    return summary_rows, insula_rows, medial_rows


def aggregate_closed_loop(
    out_dir: str | Path,
    *,
    bands: Sequence[str] | str | None = None,
    band: str | None = None,
    suites: Sequence[str] | str = ("closed_loop", "buried_cortex"),
    osc_dir: str | Path | None = None,
    subjects: Sequence[str] | None = None,
    bids_root: str | Path | None = None,
    report_dir: str | Path | None = None,
    n_boot: int = DEFAULT_DETECTION_RESAMPLES,
    n_interval_boot: int = DEFAULT_INTERVAL_RESAMPLES,
    n_perm: int = DEFAULT_PERM_RESAMPLES,
    fdr_family_size: int = F_DEEP_PRIMARY_M,
    seed: int = DEFAULT_CLOSED_LOOP_SEED,
) -> WorkflowResult:
    """Aggregate closed-loop and buried-cortex HDF5 files into cohort report TSVs."""
    if band is not None and bands is not None:
        raise ValueError("Pass either 'bands' or 'band', not both")
    if band is not None:
        band_tuple = (str(band),)
    elif bands is None:
        band_tuple = (DEFAULT_BAND,)
    elif isinstance(bands, str):
        band_tuple = (bands,)
    else:
        band_tuple = tuple(bands)
    if not band_tuple:
        raise ValueError("At least one band must be requested")

    suite_tuple = (suites,) if isinstance(suites, str) else tuple(suites)
    if not suite_tuple:
        raise ValueError("At least one suite must be requested")
    valid_suites = ("closed_loop", "buried_cortex")
    unknown_suites = [s for s in suite_tuple if s not in valid_suites]
    if unknown_suites:
        raise ValueError(f"Unknown validation suites: {unknown_suites}")

    subject_tuple = cohort_subjects(bids_root=bids_root, subjects=subjects)

    root = Path(out_dir)
    rep_dir = root / "report" if report_dir is None else Path(report_dir)

    cl_paths_by_band: dict[str, dict[str, list[Path]]] = {}
    osc_paths_by_band: dict[str, dict[str, list[Path]] | None] = {}
    if "closed_loop" in suite_tuple:
        for cur_band in band_tuple:
            cl_paths_by_band[cur_band] = _collect_suite_paths(
                root, "closed_loop", "closed_loop", cur_band, subject_tuple,
            )
            if osc_dir is not None:
                osc_paths_by_band[cur_band] = _collect_suite_paths(
                    Path(osc_dir), "osc", "osc", cur_band, subject_tuple,
                )
            else:
                osc_paths_by_band[cur_band] = None

    bc_paths_by_band: dict[str, dict[str, list[Path]]] = {}
    if "buried_cortex" in suite_tuple:
        for cur_band in band_tuple:
            bc_paths_by_band[cur_band] = _collect_suite_paths(
                root, "buried_cortex", "buried_cortex", cur_band, subject_tuple,
            )

    inputs: list[Path] = []
    outputs: list[Path] = []

    if "closed_loop" in suite_tuple:
        all_null_cal: list[dict[str, Any]] = []
        all_null_surplus: list[dict[str, Any]] = []
        all_sens: list[dict[str, Any]] = []
        all_pos_ctrl: list[dict[str, Any]] = []
        for cur_band in band_tuple:
            cl_paths = cl_paths_by_band[cur_band]
            osc_paths = osc_paths_by_band[cur_band]
            inputs.extend(p for s in STREAMS for p in cl_paths[s])
            if osc_paths is not None:
                inputs.extend(p for s in STREAMS for p in osc_paths[s])
            nc_rows, ns_rows, sn_rows, pc_rows = _aggregate_closed_loop(
                cl_paths,
                band=cur_band,
                n_boot=n_boot,
                n_interval_boot=n_interval_boot,
                n_perm=n_perm,
                fdr_family_size=fdr_family_size,
                seed=seed,
                osc_paths_by_stream=osc_paths,
            )
            all_null_cal.extend(nc_rows)
            all_null_surplus.extend(ns_rows)
            all_sens.extend(sn_rows)
            all_pos_ctrl.extend(pc_rows)

        total_rej = sum(int(row["n_reject"]) for row in all_null_cal)
        total_tests = sum(int(row["n_tests"]) for row in all_null_cal)
        overall_fpr = float(total_rej / total_tests)
        overall_thresh = binomial_fpr_upper_bound(
            total_tests,
            alpha=NULL_CALIBRATION_ALPHA,
            confidence=CI_LEVEL,
        )
        overall_pass = bool(overall_fpr <= overall_thresh + THRESHOLD_ATOL)
        for row in all_null_cal:
            row["overall_n_tests"] = total_tests
            row["overall_fpr"] = overall_fpr
            row["overall_fpr_threshold"] = overall_thresh
            row["overall_fpr_pass"] = overall_pass

        for stem, rows in (
            ("closed_loop_null_calibration", all_null_cal),
            ("closed_loop_null_surplus", all_null_surplus),
            ("closed_loop_sensitivity", all_sens),
            ("closed_loop_cerebellum_positive_control", all_pos_ctrl),
        ):
            outputs.append(atomic_write_tsv(rep_dir / f"{stem}.tsv", rows))

    if "buried_cortex" in suite_tuple:
        all_summary: list[dict[str, Any]] = []
        all_insula: list[dict[str, Any]] = []
        all_medial: list[dict[str, Any]] = []
        for cur_band in band_tuple:
            bc_paths = bc_paths_by_band[cur_band]
            inputs.extend(p for s in STREAMS for p in bc_paths[s])
            sum_rows, ins_rows, med_rows = _aggregate_buried_cortex(
                bc_paths,
                band=cur_band,
            )
            all_summary.extend(sum_rows)
            all_insula.extend(ins_rows)
            all_medial.extend(med_rows)

        for stem, rows in (
            ("buried_cortex_summary", all_summary),
            ("buried_cortex_insula_verdict", all_insula),
            ("buried_cortex_medial_spillover", all_medial),
        ):
            outputs.append(atomic_write_tsv(rep_dir / f"{stem}.tsv", rows))

    return WorkflowResult(
        stage="deep_validation_closed_loop_aggregate",
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        settings={
            "out_dir": str(root),
            "report_dir": str(rep_dir),
            "bands": list(band_tuple),
            "suites": list(suite_tuple),
            "osc_dir": None if osc_dir is None else str(osc_dir),
            "n_subjects": len(subject_tuple),
            "n_boot": int(n_boot),
            "n_interval_boot": int(n_interval_boot),
            "n_perm": int(n_perm),
            "fdr_family_size": int(fdr_family_size),
            "seed": int(seed),
        },
    )
