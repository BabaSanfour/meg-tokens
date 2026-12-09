"""Closed-loop deep-source validation (V1-V4) and V5 buried/medial cortex controls.

Numerical arrays and minimal run attributes are stored inside HDF5 files only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import mne
import numpy as np
from scipy import stats

from meg_tokens.core import STREAMS, ProjectConfig, WorkflowResult
from meg_tokens.io.atomic import atomic_write_tsv, write_hdf5_tree
from meg_tokens.meg.band_power import half_length
from meg_tokens.meg.sources import VOLUME_LABELS, provenance_metadata
from meg_tokens.workflows.deep_validation import (
    ALL_SUBJECTS,
    BENCHMARK_MOMENT_NAM,
    DEFAULT_N_NULL_BLOCKS,
    OSC_METHODS,
    SIM_BLOCK_SEC,
    THRESHOLD_ATOL,
    SubjectRun1Assets,
    _roc_auc,
    child_rng,
    cortical_task_weights,
    inject_and_reconstruct,
    load_band_assets,
    make_trial_grid,
    nearest_centroid_vertex,
    random_unit_vector,
    reconstruct_oscillatory,
    recorded_band_snr,
    resolution_ctf_by_method,
    run_null_blocks,
    score_injection,
    select_deep_dipole,
    simulate_burst_raw,
    simulate_cortical_null_raw,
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
    "Left-Cerebellum-Cortex", "Right-Cerebellum-Cortex",
    "Left-Striatum-Pallidum", "Right-Striatum-Pallidum", "Brain-Stem",
)

V5_INSULA_CODES: tuple[str, ...] = ("AVI", "AAIC", "MI")
V5_OPERCULAR_LID_CODES: tuple[str, ...] = ("FOP4", "FOP5", "FOP2", "FOP3", "FOP1", "43", "OP4", "44", "45", "47l")
V5_MEDIAL_ROI_CODES: tuple[str, ...] = ("8BM", "SCEF", "24dv", "p24pr")
V5_MEDIAL_NEIGHBOUR_CODES: tuple[str, ...] = ("6ma", "24dd", "a24pr", "p32pr")

V1_ALPHA: float = 0.05
V1_MAX_OVERALL_FPR: float = 0.05
V1_MAX_CELL_FPR: float = 0.08
V3_CEREBELLUM_UNITS: tuple[str, ...] = ("Left-Cerebellum-Cortex", "Right-Cerebellum-Cortex")
V3_MIN_DET_20: float = 0.80
V3_MIN_DET_40: float = 0.95
V4_UNDERPOWERED_DET_20: float = 0.50
Q80_THRESHOLD: float = 0.80


def phase_randomised_emptyroom(er_clean: np.ndarray, n_sim: int, rng: np.random.Generator) -> np.ndarray:
    """Phase-randomised empty-room surrogate preserving amplitude spectra and channel covariance."""
    data = np.asarray(er_clean, dtype=np.float64)
    n_er = int(data.shape[1])
    spec = np.fft.rfft(data, axis=1)
    stop = (n_er + 1) // 2
    spec[:, 1:stop] *= np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=stop - 1))
    return np.ascontiguousarray(np.fft.irfft(spec, n=n_er, axis=1)[:, : int(n_sim)], dtype=np.float64)


def extract_deep_unit_metrics(
    rec_method: Mapping[str, np.ndarray], n_ctx: int, structures: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-trial base power, target power, and dB for 17 ``VOLUME_LABELS`` + 2 vertex-weighted merged units."""
    base_17, targ_17 = rec_method["base_power"][:, n_ctx:], rec_method["targ_power"][:, n_ctx:]
    counts = [np.asarray([len(structures[m]) for m in ms], dtype=np.float64) for ms in MERGED_DEEP_UNITS.values()]
    merged_base = np.column_stack([(base_17[:, list(idx)] @ c) / c.sum() for idx, c in zip(_MERGED_MEMBER_INDICES, counts)])
    merged_targ = np.column_stack([(targ_17[:, list(idx)] @ c) / c.sum() for idx, c in zip(_MERGED_MEMBER_INDICES, counts)])
    merged_db = 10.0 * np.log10(np.maximum(merged_targ, 1e-300) / np.maximum(merged_base, 1e-300))
    return (
        np.hstack([base_17, merged_base]),
        np.hstack([targ_17, merged_targ]),
        np.hstack([rec_method["db"][:, n_ctx:], merged_db]),
    )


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
) -> dict[str, Any]:
    """Run one 3-step closed-loop validation recording (``1 + R`` reconstructions)."""
    n_ctx, n_sim = len(assets.labels), int(raw_obs.n_times)

    snr_meas, snr_meas_raw = recorded_band_snr(
        raw_obs, mne.io.RawArray(assets.er_clean, assets.sim_info.copy(), verbose=False), band,
    )
    rec_obs = reconstruct_oscillatory(raw_obs, assets, band, onsets, base_len, targ_len)
    imag_max = float(rec_obs["lcmv"]["imag_ratio"])
    w_base_hat, w_targ_hat = (
        np.sqrt(np.maximum(rec_obs["sloreta"][k][:, :n_ctx].mean(axis=0), 0.0))
        for k in ("base_power", "targ_power")
    )

    method_out: dict[str, dict[str, Any]] = {}
    for m in OSC_METHODS:
        obs_b, obs_t, obs_db = extract_deep_unit_metrics(rec_obs[m], n_ctx, assets.structures)
        method_out[m] = {
            "obs_base_power": obs_b, "obs_targ_power": obs_t, "obs_db_mean": obs_db.mean(axis=0),
            "leak_base_power": [], "leak_targ_power": [], "leak_db_mean": [],
        }
    del rec_obs

    for er_rng, ctx_rng in zip(leak_er_rngs, leak_rngs):
        er_seg_r = phase_randomised_emptyroom(assets.er_clean, n_sim, er_rng)
        raw_leak_r, _ = simulate_cortical_null_raw(
            assets.sim_info, assets.fwd_ctx_mag, assets.labels, w_base_hat, w_targ_hat,
            er_seg_r, snr_meas, band, onsets, base_len, targ_len, ctx_rng,
        )
        rec_leak_r = reconstruct_oscillatory(raw_leak_r, assets, band, onsets, base_len, targ_len)
        imag_max = max(imag_max, float(rec_leak_r["lcmv"]["imag_ratio"]))
        for m in OSC_METHODS:
            lb, lt, ldb = extract_deep_unit_metrics(rec_leak_r[m], n_ctx, assets.structures)
            method_out[m]["leak_base_power"].append(lb)
            method_out[m]["leak_targ_power"].append(lt)
            method_out[m]["leak_db_mean"].append(ldb.mean(axis=0))
        del raw_leak_r, rec_leak_r

    for m in OSC_METHODS:
        for key in ("leak_base_power", "leak_targ_power", "leak_db_mean"):
            method_out[m][key] = np.stack(method_out[m][key], axis=0)

    return {
        "w_base_hat": w_base_hat, "w_targ_hat": w_targ_hat,
        "snr_meas": snr_meas, "snr_meas_raw": snr_meas_raw,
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
    cp4_dir: str | Path | None = None,
) -> WorkflowResult:
    """Run blind closed-loop validation (V1-V4) for one ``(subject, stream, band)``."""
    run_assets = load_band_assets(project, subject, stream, band, cp4_dir=cp4_dir)
    w_base, w_targ = cortical_task_weights(run_assets.layout, subject, stream, band)
    sfreq = float(run_assets.sim_info["sfreq"])
    n_sim = int(round(SIM_BLOCK_SEC * sfreq))
    onsets, base_len, targ_len = make_trial_grid(sfreq, n_sim, half_length(sfreq, band))

    null_results: list[dict[str, Any]] = []
    y_null_0: np.ndarray | None = None
    for b in range(DEFAULT_N_NULL_BLOCKS):
        er_obs = phase_randomised_emptyroom(run_assets.er_clean, n_sim, child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "er_surrogate", "cl_null", b, "obs"))
        raw_b, _ = simulate_cortical_null_raw(
            run_assets.sim_info, run_assets.fwd_ctx_mag, run_assets.labels, w_base, w_targ,
            er_obs, float(run_assets.snr_rec), band, onsets, base_len, targ_len,
            child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "cl_null_obs", b),
        )
        if b == 0:
            y_null_0 = raw_b.get_data()[:, :n_sim].copy()
        null_results.append(run_closed_loop_recording(
            raw_b, run_assets, band=band, onsets=onsets, base_len=base_len, targ_len=targ_len,
            leak_er_rngs=[child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "er_surrogate", "cl_null", b, "leak", r) for r in range(DEFAULT_R_LEAK)],
            leak_rngs=[child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "cl_null_leak", b, r) for r in range(DEFAULT_R_LEAK)],
        ))
        del raw_b

    inj_results: list[dict[str, Any]] = []
    inj_meta: list[tuple[str, str, float]] = []
    for unit_name in CLOSED_LOOP_UNITS:
        for member_name in MERGED_DEEP_UNITS.get(unit_name, (unit_name,)):
            site_tag = unit_name if member_name == unit_name else f"cl_inj_{unit_name}_{member_name}"
            vert_in_vol, _ = select_deep_dipole(run_assets.fwd, run_assets.structures, member_name)
            ori_unit = random_unit_vector(child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "cl_inj_ori", site_tag))
            for moment_nam in CLOSED_LOOP_MOMENTS_NAM:
                raw_deep = simulate_burst_raw(
                    run_assets.sim_info, run_assets.fwd_mag, vert_in_vol, float(moment_nam), band,
                    n_sim, onsets, base_len, targ_len,
                    child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "cl_inj_wave", site_tag, float(moment_nam)), ori_unit=ori_unit,
                )
                raw_inj = mne.io.RawArray(y_null_0 + raw_deep.get_data()[:, :n_sim], run_assets.sim_info.copy(), verbose=False)
                del raw_deep
                inj_results.append(run_closed_loop_recording(
                    raw_inj, run_assets, band=band, onsets=onsets, base_len=base_len, targ_len=targ_len,
                    leak_er_rngs=[child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "er_surrogate", "cl_inj", site_tag, float(moment_nam), r) for r in range(DEFAULT_R_LEAK)],
                    leak_rngs=[child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "cl_inj_leak", site_tag, float(moment_nam), r) for r in range(DEFAULT_R_LEAK)],
                ))
                inj_meta.append((unit_name, member_name, float(moment_nam)))
                del raw_inj

    h5_path = Path(out_dir) / "closed_loop" / f"sub-{subject}_proc-{stream}_band-{band}_closedloop.h5"
    attrs: dict[str, Any] = {
        "subject": subject, "stream": stream, "band": band, "seed": int(DEFAULT_CLOSED_LOOP_SEED),
        "snr_rec": float(run_assets.snr_rec),
        "snr_rec_raw": float("nan") if run_assets.snr_rec_raw is None else float(run_assets.snr_rec_raw),
        "null_snr_meas": [r["snr_meas"] for r in null_results],
        "null_snr_meas_raw": [r["snr_meas_raw"] for r in null_results],
        "inj_snr_meas": [r["snr_meas"] for r in inj_results],
        "inj_snr_meas_raw": [r["snr_meas_raw"] for r in inj_results],
        "lcmv_imag_ratio_max": float(max(r["lcmv_imag_ratio_max"] for r in (*null_results, *inj_results))),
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
    write_hdf5_tree(h5_path, h5_tree, attrs=attrs, compress_min_size=1024, compression_opts=4)
    return WorkflowResult(stage="deep_validation_closed_loop", outputs=[h5_path], settings=attrs)


def resolve_v5_parcels(labels: Sequence[mne.Label]) -> dict[str, Any]:
    """Resolve exact HCP-MMP1 parcel names and indices for V5 buried/medial controls."""
    idx_of = {lbl.name: i for i, lbl in enumerate(labels)}

    def _hcp(code: str, hemi: str) -> str:
        return f"{'L' if hemi == 'lh' else 'R'}_{code}_ROI-{hemi}"

    def _idx(names: list[str]) -> np.ndarray:
        return np.asarray([idx_of[n] for n in names], dtype=np.int32)

    insula_names = [_hcp(c, h) for c in V5_INSULA_CODES for h in ("lh", "rh")]
    opercular_names = [_hcp(c, h) for h in ("lh", "rh") for c in V5_OPERCULAR_LID_CODES]
    medial_roi_names = [_hcp(c, h) for c in V5_MEDIAL_ROI_CODES for h in ("lh", "rh")]
    medial_all_names = medial_roi_names + [_hcp(c, h) for c in V5_MEDIAL_NEIGHBOUR_CODES for h in ("lh", "rh")]
    return {
        "insula_names": insula_names,
        "insula_idx": _idx(insula_names),
        "opercular_lid_idx": _idx(opercular_names),
        "medial_roi_idx": _idx(medial_roi_names),
        "medial_all_names": medial_all_names,
        "medial_all_idx": _idx(medial_all_names),
    }


def select_nearest_opercular_vertex(
    all_rr: np.ndarray, pos_ins_m: np.ndarray, op_verts: np.ndarray, vert_to_parcel: np.ndarray,
) -> tuple[int, int, np.ndarray, float]:
    """Select the nearest Euclidean vertex inside the same-hemisphere opercular lid."""
    dists = np.linalg.norm(all_rr[op_verts] - pos_ins_m, axis=1)
    best = int(np.argmin(dists))
    v_op = int(op_verts[best])
    return v_op, int(vert_to_parcel[v_op]), all_rr[v_op].copy(), float(1000.0 * dists[best])


def run_v5_buried_cortex_controls(
    project: ProjectConfig,
    *,
    subject: str,
    stream: str,
    band: str,
    out_dir: str | Path,
    cp4_dir: str | Path | None = None,
) -> WorkflowResult:
    """Run blind V5 buried (insula and operculum: 10/20/40 nAm) and medial (pre-SMA, mid-cingulate: 20 nAm) controls."""
    run_assets = load_band_assets(project, subject, stream, band, cp4_dir=cp4_dir)
    labels, n_ctx = run_assets.labels, len(run_assets.labels)
    all_rr = np.asarray(run_assets.fwd["source_rr"], dtype=np.float64)

    v5 = resolve_v5_parcels(labels)
    parcel_verts = [run_assets.avg_mat.getrow(i).indices.astype(np.int32) for i in range(n_ctx)]
    vert_to_parcel = np.full(run_assets.n_cortex, -1, dtype=np.int32)
    for p_idx, pv in enumerate(parcel_verts):
        vert_to_parcel[pv] = p_idx

    n_op_hemi = len(V5_OPERCULAR_LID_CODES)
    lh_op_verts = np.concatenate([parcel_verts[int(p)] for p in v5["opercular_lid_idx"][:n_op_hemi]])
    rh_op_verts = np.concatenate([parcel_verts[int(p)] for p in v5["opercular_lid_idx"][n_op_hemi:]])
    ins_pairs = [nearest_centroid_vertex(all_rr, parcel_verts[int(p)]) for p in v5["insula_idx"]]
    insula_verts = np.asarray([v for v, _ in ins_pairs], dtype=np.int32)
    insula_pos = np.stack([p for _, p in ins_pairs], axis=0)
    op_tuples = [
        select_nearest_opercular_vertex(all_rr, insula_pos[k], lh_op_verts if labels[int(p)].hemi == "lh" else rh_op_verts, vert_to_parcel)
        for k, p in enumerate(v5["insula_idx"])
    ]
    op_verts = np.asarray([t[0] for t in op_tuples], dtype=np.int32)
    op_pidx = np.asarray([t[1] for t in op_tuples], dtype=np.int32)
    op_pos = np.stack([t[2] for t in op_tuples], axis=0)
    d_ins_op_mm = np.asarray([t[3] for t in op_tuples], dtype=np.float64)

    med_pairs = [nearest_centroid_vertex(all_rr, parcel_verts[int(p)]) for p in v5["medial_all_idx"]]
    medial_verts = np.asarray([v for v, _ in med_pairs], dtype=np.int32)
    medial_pos = np.stack([p for _, p in med_pairs], axis=0)
    d_hemi_mm = 1000.0 * np.linalg.norm(medial_pos[0::2] - medial_pos[1::2], axis=1)

    n_sim = int(round(SIM_BLOCK_SEC * float(run_assets.sim_info["sfreq"])))
    null_res = run_null_blocks(
        run_assets, subject=subject, stream=stream, band=band, seed=DEFAULT_CLOSED_LOOP_SEED,
        er_segment_fn=lambda b: phase_randomised_emptyroom(
            run_assets.er_clean, n_sim, child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "er_surrogate", "v5_null", b),
        ),
    )
    onsets, base_len, targ_len = null_res["onsets"], null_res["base_len"], null_res["targ_len"]
    targ_idx = onsets[:, None] + base_len + np.arange(targ_len, dtype=int)[None, :]
    y_null_0, y_null_0_band, null_pooled = null_res["y_null_0"], null_res["y_null_0_band"], null_res["null_pooled"]
    imag_max = float(null_res["lcmv_imag_ratio_max"])

    ctf_raw = resolution_ctf_by_method(
        run_assets, null_res.pop("lcmv_filters_0"),
        {"insula": [parcel_verts[int(i)] for i in v5["insula_idx"]], "medial": [parcel_verts[int(i)] for i in v5["medial_all_idx"]]},
    )
    ctf_data = {
        m: {
            "ctf_insula_ctx360": ctf_raw[m]["insula"][0], "ctf_insula_row_energy": ctf_raw[m]["insula"][1],
            "ctf_medial_ctx360": ctf_raw[m]["medial"][0], "ctf_medial_row_energy": ctf_raw[m]["medial"][1],
        }
        for m in OSC_METHODS
    }

    n_med_roi = len(v5["medial_roi_idx"])
    schedule = [
        *(("insula", v5["insula_names"][k], int(v5["insula_idx"][k]), int(v5["insula_idx"][k]), int(insula_verts[k]), insula_pos[k], float(q))
          for q in V5_MOMENTS_NAM for k in range(len(v5["insula_idx"]))),
        *(("opercular", f"op_near_{v5['insula_names'][k]}", int(op_pidx[k]), int(v5["insula_idx"][k]), int(op_verts[k]), op_pos[k], float(q))
          for q in V5_MOMENTS_NAM for k in range(len(v5["insula_idx"]))),
        *(("medial_roi" if k < n_med_roi else "medial_neighbour", v5["medial_all_names"][k], int(v5["medial_all_idx"][k]), int(v5["medial_all_idx"][k]), int(medial_verts[k]), medial_pos[k], BENCHMARK_MOMENT_NAM)
          for k in range(len(v5["medial_all_idx"]))),
    ]
    per_method_rows: dict[str, list[dict[str, Any]]] = {m: [] for m in OSC_METHODS}
    for kind, tag, _inj_pidx, targ_pidx, v_global, pos_m, q_nam in schedule:
        raw_vert = simulate_burst_raw(
            run_assets.sim_info, run_assets.fwd_ctx_mag, int(v_global), q_nam, band,
            n_sim, onsets, base_len, targ_len, child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "v5", kind, tag, q_nam),
        )
        rec_inj, y_vert_band = inject_and_reconstruct(run_assets, y_null_0, raw_vert, band, onsets, base_len, targ_len)
        imag_max = max(imag_max, float(rec_inj["lcmv"]["imag_ratio"]))
        del raw_vert

        for m in OSC_METHODS:
            sc = score_injection(
                null_pooled[m], rec_inj[m], y_vert_band, y_null_0_band, targ_pidx, pos_m, all_rr,
                run_assets.n_cortex, parcel_verts[targ_pidx], targ_idx, n_ctx_labels=n_ctx,
            )
            peak_pidx = int(vert_to_parcel[int(sc["v_peak_excess"])]) if sc["peak_in_cortex"] else -1
            per_method_rows[m].append({
                "inj_ctx_base_power": rec_inj[m]["base_power"][:, :n_ctx],
                "inj_ctx_targ_power": rec_inj[m]["targ_power"][:, :n_ctx],
                "fpr_at_p95": sc["ctx_fpr"],
                "single_win_auc_db_target": float(sc["single_win_auc_db"]),
                "dle_excess_mm": float(sc["dle_excess_mm"]),
                "peak_parcel_idx": np.int32(peak_pidx),
                "peak_in_cortex": np.bool_(sc["peak_in_cortex"]),
            })
        del rec_inj, y_vert_band

    v5_methods = {
        m: {key: np.asarray([row[key] for row in per_method_rows[m]]) for key in per_method_rows[m][0]}
        for m in OSC_METHODS
    }
    h5_path = Path(out_dir) / "v5_controls" / f"sub-{subject}_proc-{stream}_band-{band}_v5controls.h5"
    attrs: dict[str, Any] = {
        "subject": subject, "stream": stream, "band": band, "seed": int(DEFAULT_CLOSED_LOOP_SEED),
        "snr_rec": float(run_assets.snr_rec),
        "snr_rec_raw": float("nan") if run_assets.snr_rec_raw is None else float(run_assets.snr_rec_raw),
        "lcmv_imag_ratio_max": float(imag_max),
        **provenance_metadata(hdf5=True),
    }
    h5_tree: dict[str, Any] = {
        "meta": {
            "label_names": [lbl.name for lbl in labels],
            "insula_parcel_idx": v5["insula_idx"], "opercular_lid_parcel_idx": v5["opercular_lid_idx"],
            "medial_all_parcel_idx": v5["medial_all_idx"],
            "inj_kind": [row[0] for row in schedule], "inj_name": [row[1] for row in schedule],
            "inj_parcel_idx": np.asarray([row[2] for row in schedule], dtype=np.int32),
            "target_parcel_idx": np.asarray([row[3] for row in schedule], dtype=np.int32),
            "inj_moment_nam": np.asarray([row[6] for row in schedule], dtype=np.float64),
            "d_ins_op_mm": d_ins_op_mm, "d_hemi_mm": d_hemi_mm,
        },
        **{
            m: {
                "null_ctx_base_power": null_pooled[m]["base_power"][:, :n_ctx],
                "null_ctx_targ_power": null_pooled[m]["targ_power"][:, :n_ctx],
                "tau_pow_ctx": null_pooled[m]["tau_pow"][:n_ctx],
                **v5_methods[m], **ctf_data[m],
            }
            for m in OSC_METHODS
        },
    }
    write_hdf5_tree(h5_path, h5_tree, attrs=attrs, compress_min_size=1024, compression_opts=1)
    return WorkflowResult(stage="deep_validation_v5_controls", outputs=[h5_path], settings=attrs)


def check_blind_outputs(out_dir: str | Path, *, band: str = "beta") -> dict[str, dict[str, Any]]:
    """Count blind HDF5 files present/missing, NaN/Inf entries, and ``snr_rec`` min/median/max."""
    root = Path(out_dir)
    out: dict[str, dict[str, Any]] = {}
    for subdir, suffix in (("closed_loop", "closedloop"), ("v5_controls", "v5controls")):
        paths = [root / subdir / f"sub-{sub}_proc-{s}_band-{band}_{suffix}.h5" for sub in ALL_SUBJECTS for s in STREAMS]
        present = [p for p in paths if p.is_file()]
        snrs: list[float] = []
        n_nan = n_inf = 0
        for hp in present:
            with h5py.File(hp, "r") as handle:
                snrs.append(float(handle.attrs["snr_rec"]))
                def _count(_name: str, obj: Any) -> None:
                    nonlocal n_nan, n_inf
                    if isinstance(obj, h5py.Dataset) and np.issubdtype(obj.dtype, np.floating):
                        arr = obj[()]
                        n_nan += int(np.isnan(arr).sum())
                        n_inf += int(np.isinf(arr).sum())
                handle.visititems(_count)
        out[subdir] = {
            "present": len(present), "missing": len(paths) - len(present),
            "n_nan": n_nan, "n_inf": n_inf,
            "snr_rec_min": float(min(snrs)) if snrs else None,
            "snr_rec_median": float(np.median(snrs)) if snrs else None,
            "snr_rec_max": float(max(snrs)) if snrs else None,
        }
    return out


def _sign_flip_pvalues(values: np.ndarray, n_perm: int, rng: np.random.Generator) -> tuple[float, float]:
    """Paired one-sample sign-flip permutation p-values: (two-sided, one-sided S > 0)."""
    x = np.asarray(values, dtype=np.float64).ravel()
    scale = float(np.sum(np.abs(x)))
    if scale == 0.0:
        return 1.0, 1.0
    obs = float(np.sum(x))
    tol = 1e-12 * scale
    n = x.size
    if n <= 16 and (1 << n) <= n_perm:
        bits = (np.arange(1 << n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1
        sums = (2.0 * bits - 1.0) @ x
        return float(np.mean(np.abs(sums) >= abs(obs) - tol)), float(np.mean(sums >= obs - tol))
    signs = rng.integers(0, 2, size=(int(n_perm), n), dtype=np.int8) * 2 - 1
    sums = signs @ x
    denom = float(n_perm + 1)
    return float((1 + np.sum(np.abs(sums) >= abs(obs) - tol)) / denom), float((1 + np.sum(sums >= obs - tol)) / denom)


def _q80_label(det_by_moment: Mapping[float, float]) -> str:
    for mom in sorted(det_by_moment):
        if det_by_moment[mom] >= Q80_THRESHOLD - THRESHOLD_ATOL:
            return f"{mom:.1f}"
    return f">{max(det_by_moment):g}"


def _max_q80_label(labels: Sequence[str], max_moment: float) -> str:
    if any(lbl.startswith(">") for lbl in labels):
        return f">{max_moment:g}"
    return f"{max(float(lbl) for lbl in labels):.1f}"


def _collect_suite_paths(root: Path, subdir: str, suffix: str, band: str) -> dict[str, list[Path]] | None:
    by_stream: dict[str, list[Path]] = {}
    missing: list[str] = []
    n_present = 0
    for stream in STREAMS:
        paths: list[Path] = []
        miss_s: list[str] = []
        for sub in ALL_SUBJECTS:
            hp = root / subdir / f"sub-{sub}_proc-{stream}_band-{band}_{suffix}.h5"
            if hp.is_file():
                paths.append(hp)
                n_present += 1
            else:
                miss_s.append(sub)
        by_stream[stream] = paths
        if miss_s:
            missing.append(f"{subdir}({stream}, {band}): missing {len(miss_s)}/{len(ALL_SUBJECTS)} [{', '.join(miss_s)}]")
    if n_present == 0:
        return None
    if missing:
        raise ValueError("Incomplete blind validation cohort: " + "; ".join(missing))
    return by_stream


def _aggregate_closed_loop(
    paths_by_stream: Mapping[str, Sequence[Path]], *, band: str, n_boot: int, n_perm: int, seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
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
                    ns_acc[m].append(n_obs - n_leak.mean(axis=1))
                    sd_acc[m].append(n_leak.std(axis=1, ddof=1) if n_leak.shape[1] > 1 else np.zeros_like(n_obs))
                    i_obs = np.asarray(inj_grp[m]["obs_db_mean"][:], dtype=np.float64)
                    i_leak = np.asarray(inj_grp[m]["leak_db_mean"][:], dtype=np.float64)
                    is_acc[m].append(i_obs - i_leak.mean(axis=1))
        for m in OSC_METHODS:
            null_surplus[(m, stream)] = np.stack(ns_acc[m], axis=0)
            null_leak_sd[(m, stream)] = np.stack(sd_acc[m], axis=0)
            inj_surplus[(m, stream)] = np.stack(is_acc[m], axis=0)

    n_sub, n_blocks, n_units = next(iter(null_surplus.values())).shape
    if n_units != len(DEEP_UNITS):
        raise ValueError(f"Expected {len(DEEP_UNITS)} deep units, got {n_units}")

    v2_rows: list[dict[str, Any]] = []
    v1_counts: dict[str, tuple[int, int, int]] = {}
    for m in OSC_METHODS:
        cell_rej_two = cell_rej_one = cell_tests = 0
        for stream in STREAMS:
            s_arr, sd_arr = null_surplus[(m, stream)], null_leak_sd[(m, stream)]
            s_sub, sd_sub = s_arr.mean(axis=1), sd_arr.mean(axis=1)
            for u_idx, unit in enumerate(DEEP_UNITS):
                u_rej_two = u_rej_one = 0
                for b_idx in range(n_blocks):
                    p_two, p_one = _sign_flip_pvalues(
                        s_arr[:, b_idx, u_idx], n_perm, child_rng(seed, "v1_perm", band, m, stream, unit, b_idx),
                    )
                    u_rej_two += int(p_two < V1_ALPHA)
                    u_rej_one += int(p_one < V1_ALPHA)
                cell_rej_two += u_rej_two
                cell_rej_one += u_rej_one
                cell_tests += n_blocks

                vals = s_sub[:, u_idx]
                med = float(np.median(vals))
                b_idx = child_rng(seed, "v2_boot", band, m, stream, unit).integers(0, n_sub, size=(int(n_boot), n_sub))
                ci_lo, ci_hi = np.percentile(np.median(vals[b_idx], axis=1), [2.5, 97.5])
                v2_rows.append({
                    "band": band, "method": m, "stream": stream, "unit": unit,
                    "n_subjects": n_sub, "n_blocks": n_blocks,
                    "surplus_med_db": med, "surplus_ci95_lo_db": float(ci_lo), "surplus_ci95_hi_db": float(ci_hi),
                    "surplus_mean_db": float(np.mean(vals)), "surplus_iqr_db": float(stats.iqr(vals)),
                    "leak_sd_med_db": float(np.median(sd_sub[:, u_idx])),
                    "null_fpr": float(u_rej_two / n_blocks), "null_fpr_one_sided": float(u_rej_one / n_blocks),
                    "v2_verdict": "PASS" if med <= THRESHOLD_ATOL else "FAIL_POSITIVE_BIAS",
                })
        v1_counts[m] = (cell_rej_two, cell_rej_one, cell_tests)

    total_rej_two = sum(v[0] for v in v1_counts.values())
    total_tests = sum(v[2] for v in v1_counts.values())
    overall_fpr = float(total_rej_two / total_tests)
    v1_rows = [
        {
            "band": band, "method": m, "n_subjects": n_sub, "n_units": n_units,
            "n_streams": len(STREAMS), "n_blocks": n_blocks, "n_tests": n_t,
            "n_reject": n_r2, "fpr": (c_fpr := float(n_r2 / n_t)),
            "n_reject_one_sided": n_r1, "fpr_one_sided": float(n_r1 / n_t),
            "overall_fpr": overall_fpr,
            "v1_verdict": (
                "PASS"
                if (c_fpr <= V1_MAX_CELL_FPR + THRESHOLD_ATOL and overall_fpr <= V1_MAX_OVERALL_FPR + THRESHOLD_ATOL)
                else "FAIL_UNCALIBRATED"
            ),
        }
        for m, (n_r2, n_r1, n_t) in v1_counts.items()
    ]

    unit_names, member_names, moments_nam = inj_meta_ref
    unit_col = {u: i for i, u in enumerate(DEEP_UNITS)}
    t_crit = float(stats.t.ppf(0.95, df=n_sub - 1))
    sqrt_n = float(np.sqrt(n_sub))

    # One-sided one-sample t-test (S > 0 at alpha=0.05) across subject-level bootstrap resamples.
    rec_by_key: dict[tuple[str, str, str, str], dict[float, dict[str, Any]]] = {}
    for m in OSC_METHODS:
        for stream in STREAMS:
            s_inj = inj_surplus[(m, stream)]
            for j, (u_name, mem_name, mom) in enumerate(zip(unit_names, member_names, moments_nam)):
                vals = s_inj[:, j, unit_col[u_name]]
                b_idx = child_rng(seed, "v34_boot", band, m, stream, u_name, mem_name, mom).integers(
                    0, n_sub, size=(int(n_boot), n_sub),
                )
                boot = vals[b_idx]
                means, stds = boot.mean(axis=1), boot.std(axis=1, ddof=1)
                det_rate = float(np.mean(np.where(stds > 0.0, means * sqrt_n > t_crit * stds, means > 0.0)))
                ci_lo, ci_hi = np.percentile(np.median(boot, axis=1), [2.5, 97.5])
                _, p_one = _sign_flip_pvalues(vals, n_perm, child_rng(seed, "v34_perm", band, m, stream, u_name, mem_name, mom))
                rec_by_key.setdefault((m, stream, u_name, mem_name), {})[mom] = {
                    "band": band, "method": m, "stream": stream, "unit": u_name, "member": mem_name,
                    "row_type": "member" if u_name in MERGED_DEEP_UNITS else "unit",
                    "moment_nam": mom, "n_subjects": n_sub,
                    "surplus_med_db": float(np.median(vals)),
                    "surplus_ci95_lo_db": float(ci_lo), "surplus_ci95_hi_db": float(ci_hi),
                    "surplus_mean_db": float(np.mean(vals)), "surplus_iqr_db": float(stats.iqr(vals)),
                    "p_perm_one_sided": p_one, "detection_rate": det_rate, "worst_member": None,
                }

    v34_rows: list[dict[str, Any]] = []
    q80_of: dict[tuple[str, str, str, str], str] = {}
    for key, mom_map in rec_by_key.items():
        det_by_mom = {mom: row["detection_rate"] for mom, row in mom_map.items()}
        q80 = _q80_label(det_by_mom)
        q80_of[key] = q80
        det_20 = det_by_mom.get(BENCHMARK_MOMENT_NAM, float("nan"))
        v4_flag = "UNDERPOWERED" if (np.isfinite(det_20) and det_20 < V4_UNDERPOWERED_DET_20 - THRESHOLD_ATOL) else "ADEQUATE"
        for mom in sorted(mom_map):
            v34_rows.append({**mom_map[mom], "q80_nam": q80, "v4_flag": v4_flag})

    for u_name, members in MERGED_DEEP_UNITS.items():
        if u_name not in unit_names:
            continue
        for m in OSC_METHODS:
            for stream in STREAMS:
                moms = sorted(rec_by_key[(m, stream, u_name, members[0])])
                q80_worst = _max_q80_label([q80_of[(m, stream, u_name, mem)] for mem in members], max(moms))
                worst_at_mom = {
                    mom: min((rec_by_key[(m, stream, u_name, mem)][mom] for mem in members), key=lambda r: (r["detection_rate"], r["surplus_med_db"]))
                    for mom in moms
                }
                det_20 = worst_at_mom[BENCHMARK_MOMENT_NAM]["detection_rate"] if BENCHMARK_MOMENT_NAM in worst_at_mom else float("nan")
                v4_flag = "UNDERPOWERED" if (np.isfinite(det_20) and det_20 < V4_UNDERPOWERED_DET_20 - THRESHOLD_ATOL) else "ADEQUATE"
                for mom in moms:
                    w_rec = worst_at_mom[mom]
                    v34_rows.append({
                        **w_rec, "member": "worst_of_three", "row_type": "worst_of_three",
                        "q80_nam": q80_worst, "worst_member": w_rec["member"], "v4_flag": v4_flag,
                    })

    v3_rows: list[dict[str, Any]] = []
    for m in OSC_METHODS:
        det_20s = [rec_by_key[(m, s, u, u)][20.0]["detection_rate"] for s in STREAMS for u in V3_CEREBELLUM_UNITS]
        det_40s = [rec_by_key[(m, s, u, u)][40.0]["detection_rate"] for s in STREAMS for u in V3_CEREBELLUM_UNITS]
        min_20, min_40 = float(min(det_20s)), float(min(det_40s))
        pass_20, pass_40 = min_20 >= V3_MIN_DET_20 - THRESHOLD_ATOL, min_40 >= V3_MIN_DET_40 - THRESHOLD_ATOL
        v3_rows.append({
            "band": band, "method": m, "n_subjects": n_sub,
            "cb_min_det_20": min_20, "cb_min_det_40": min_40,
            "pass_20": pass_20, "pass_40": pass_40,
            "v3_verdict": "PASS" if (pass_20 and pass_40) else "FAIL_POSITIVE_CONTROL",
        })
    return v1_rows, v2_rows, v34_rows, v3_rows


def _aggregate_v5(
    paths_by_stream: Mapping[str, Sequence[Path]], *, band: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    meta_ref: tuple[Any, ...] | None = None
    d_ins_op_by_s: dict[str, np.ndarray] = {}
    d_hemi_by_s: dict[str, np.ndarray] = {}
    inj_pidx_by_s: dict[str, np.ndarray] = {}
    data_by_ms: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for stream in STREAMS:
        d_io_list, d_h_list, ip_list = [], [], []
        acc: dict[str, dict[str, list[np.ndarray]]] = {
            m: {k: [] for k in (
                "null_b0_db", "inj_db", "fpr", "sw_auc", "dle", "pk_pidx", "pk_ctx", "ctf_ins", "ctf_med",
            )}
            for m in OSC_METHODS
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
                cur_meta = (label_names, insula_idx, op_idx, medial_idx, inj_kind, inj_name, targ_pidx, inj_mom)
                if meta_ref is None:
                    meta_ref = cur_meta
                elif cur_meta != meta_ref:
                    raise ValueError(f"Mismatched V5 control metadata in {hp}")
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
                    acc[m]["null_b0_db"].append((10.0 * np.log10(np.maximum(nt, 1e-300) / np.maximum(nb, 1e-300))).mean(axis=0))
                    acc[m]["inj_db"].append((10.0 * np.log10(np.maximum(it, 1e-300) / np.maximum(ib, 1e-300))).mean(axis=1))
                    acc[m]["fpr"].append(np.asarray(grp["fpr_at_p95"][:], dtype=np.float64))
                    acc[m]["sw_auc"].append(np.asarray(grp["single_win_auc_db_target"][:], dtype=np.float64))
                    acc[m]["dle"].append(np.asarray(grp["dle_excess_mm"][:], dtype=np.float64))
                    acc[m]["pk_pidx"].append(np.asarray(grp["peak_parcel_idx"][:], dtype=np.int32))
                    acc[m]["pk_ctx"].append(np.asarray(grp["peak_in_cortex"][:], dtype=bool))
                    acc[m]["ctf_ins"].append(np.asarray(grp["ctf_insula_ctx360"][:], dtype=np.float64))
                    acc[m]["ctf_med"].append(np.asarray(grp["ctf_medial_ctx360"][:], dtype=np.float64))
        d_ins_op_by_s[stream] = np.stack(d_io_list, axis=0)
        d_hemi_by_s[stream] = np.stack(d_h_list, axis=0)
        inj_pidx_by_s[stream] = np.stack(ip_list, axis=0)
        for m in OSC_METHODS:
            data_by_ms[(m, stream)] = {k: np.stack(v, axis=0) for k, v in acc[m].items()}

    label_names, insula_idx, op_idx, medial_idx, inj_kind, inj_name, targ_pidx, inj_mom = meta_ref
    insula_pos = {p: k for k, p in enumerate(insula_idx)}
    medial_pos = {p: k for k, p in enumerate(medial_idx)}
    op_idx_arr = np.asarray(op_idx, dtype=np.int32)

    summary_rows: list[dict[str, Any]] = []
    insula_lookup: dict[tuple[str, str, str, str, float], dict[str, Any]] = {}
    medial_rows: list[dict[str, Any]] = []

    for m in OSC_METHODS:
        for stream in STREAMS:
            d = data_by_ms[(m, stream)]
            n_sub = d["sw_auc"].shape[0]
            d_io, d_h, ip_mat = d_ins_op_by_s[stream], d_hemi_by_s[stream], inj_pidx_by_s[stream]
            for j, (kind, name, tp, mom) in enumerate(zip(inj_kind, inj_name, targ_pidx, inj_mom)):
                pk_ctx, pk_pidx = d["pk_ctx"][:, j], d["pk_pidx"][:, j]
                modal_ip = label_names[Counter(int(v) for v in ip_mat[:, j]).most_common(1)[0][0]]
                if kind in ("insula", "opercular"):
                    k_ins = insula_pos[tp]
                    d_io_med = float(np.median(d_io[:, k_ins]))
                    op_ctf_med = float(np.median(d["ctf_ins"][:, k_ins, op_idx_arr].sum(axis=1)))
                    d_h_med = float("nan")
                else:
                    k_med = medial_pos[tp]
                    d_io_med, op_ctf_med = float("nan"), float("nan")
                    d_h_med = float(np.median(d_h[:, k_med // 2]))
                row = {
                    "band": band, "method": m, "stream": stream, "kind": kind,
                    "inj_name": name, "inj_parcel": modal_ip, "target_parcel": label_names[tp],
                    "moment_nam": mom, "n_subjects": n_sub,
                    "cohort_auc_db": _roc_auc(d["inj_db"][:, j, tp], d["null_b0_db"][:, tp]),
                    "single_win_auc_db_med": float(np.median(d["sw_auc"][:, j])),
                    "fpr_at_p95_med": float(np.median(d["fpr"][:, j, tp])),
                    "dle_excess_mm_med": float(np.median(d["dle"][:, j])),
                    "peak_in_target_frac": float(np.mean(pk_ctx & (pk_pidx == tp))),
                    "peak_in_deep_frac": float(np.mean(~pk_ctx)),
                    "peak_cortex_unassigned_frac": float(np.mean(pk_ctx & (pk_pidx == -1))),
                    "d_ins_op_mm_med": d_io_med, "d_hemi_mm_med": d_h_med, "opercular_ctf_frac_med": op_ctf_med,
                }
                summary_rows.append(row)
                if kind in ("insula", "opercular"):
                    insula_lookup[(m, stream, kind, label_names[tp], mom)] = row
                else:
                    a = medial_pos[tp]
                    for b, mp in enumerate(medial_idx):
                        rel = "self" if a == b else ("contralateral_homologue" if a // 2 == b // 2 else "neighbour")
                        medial_rows.append({
                            "band": band, "method": m, "stream": stream, "inj_kind": kind,
                            "inj_parcel": label_names[tp], "measured_parcel": label_names[mp],
                            "relation": rel, "moment_nam": mom, "n_subjects": n_sub,
                            "fpr_at_p95_med": float(np.median(d["fpr"][:, j, mp])),
                            "ctf_weight_med": float(np.median(d["ctf_med"][:, b, tp])),
                            "cohort_auc_db": _roc_auc(d["inj_db"][:, j, mp], d["null_b0_db"][:, mp]),
                            "peak_in_measured_frac": float(np.mean(pk_ctx & (pk_pidx == mp))),
                            "d_hemi_mm_med": float(np.median(d_h[:, a // 2])) if rel == "contralateral_homologue" else float("nan"),
                        })

    insula_rows: list[dict[str, Any]] = []
    for m in OSC_METHODS:
        for stream in STREAMS:
            for tp in insula_idx:
                t_name = label_names[tp]
                moms = sorted({mom for kind, t_i, mom in zip(inj_kind, targ_pidx, inj_mom) if kind == "insula" and t_i == tp})
                for mom in moms:
                    ins = insula_lookup[(m, stream, "insula", t_name, mom)]
                    op = insula_lookup[(m, stream, "opercular", t_name, mom)]
                    requires = (
                        op["fpr_at_p95_med"] >= ins["fpr_at_p95_med"] - THRESHOLD_ATOL
                        or op["single_win_auc_db_med"] >= ins["single_win_auc_db_med"] - THRESHOLD_ATOL
                        or op["cohort_auc_db"] >= ins["cohort_auc_db"] - THRESHOLD_ATOL
                    )
                    insula_rows.append({
                        "band": band, "method": m, "stream": stream, "target_parcel": t_name,
                        "moment_nam": mom, "n_subjects": ins["n_subjects"],
                        "insula_fpr_med": ins["fpr_at_p95_med"], "opercular_fpr_med": op["fpr_at_p95_med"],
                        "insula_single_win_auc_med": ins["single_win_auc_db_med"],
                        "opercular_single_win_auc_med": op["single_win_auc_db_med"],
                        "insula_cohort_auc_db": ins["cohort_auc_db"], "opercular_cohort_auc_db": op["cohort_auc_db"],
                        "d_ins_op_mm_med": ins["d_ins_op_mm_med"],
                        "opercular_ctf_frac_med": ins["opercular_ctf_frac_med"],
                        "v5_verdict": "REQUIRES_LEAVE_ROI_OUT" if requires else "SEPARABLE",
                    })
    return summary_rows, insula_rows, medial_rows


def aggregate_closed_loop_and_v5(
    out_dir: str | Path,
    *,
    band: str = "beta",
    report_dir: str | Path | None = None,
    n_boot: int = 500,
    n_perm: int = 10000,
    seed: int = DEFAULT_CLOSED_LOOP_SEED,
) -> WorkflowResult:
    """Aggregate blind closed-loop (V1-V4) and V5 buried/medial HDF5 files into verdict TSVs."""
    root = Path(out_dir)
    rep_dir = root / "report" if report_dir is None else Path(report_dir)
    cl_paths = _collect_suite_paths(root, "closed_loop", "closedloop", band)
    v5_paths = _collect_suite_paths(root, "v5_controls", "v5controls", band)
    if cl_paths is None and v5_paths is None:
        raise ValueError(f"No closed_loop or v5_controls HDF5 files found for band '{band}' in {root}")

    inputs: list[Path] = []
    outputs: list[Path] = []
    if cl_paths is not None:
        inputs.extend(p for s in STREAMS for p in cl_paths[s])
        v1_rows, v2_rows, v34_rows, v3_rows = _aggregate_closed_loop(
            cl_paths, band=band, n_boot=n_boot, n_perm=n_perm, seed=seed,
        )
        for stem, rows in (
            (f"cl_{band}_v1_null_calibration", v1_rows),
            (f"cl_{band}_v2_null_surplus", v2_rows),
            (f"cl_{band}_v3_v4_sensitivity", v34_rows),
            (f"cl_{band}_v3_verdict", v3_rows),
        ):
            outputs.append(atomic_write_tsv(rep_dir / f"{stem}.tsv", rows))

    if v5_paths is not None:
        inputs.extend(p for s in STREAMS for p in v5_paths[s])
        summary_rows, insula_rows, medial_rows = _aggregate_v5(v5_paths, band=band)
        for stem, rows in (
            (f"v5_{band}_buried_cortex_summary", summary_rows),
            (f"v5_{band}_insula_verdict", insula_rows),
            (f"v5_{band}_medial_spillover", medial_rows),
        ):
            outputs.append(atomic_write_tsv(rep_dir / f"{stem}.tsv", rows))

    return WorkflowResult(
        stage="deep_validation_closed_loop_aggregate",
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        settings={
            "out_dir": str(root), "report_dir": str(rep_dir), "band": band,
            "n_boot": int(n_boot), "n_perm": int(n_perm), "seed": int(seed),
            "has_closed_loop": cl_paths is not None, "has_v5_controls": v5_paths is not None,
        },
    )
