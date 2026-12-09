"""Closed-loop deep-source validation (V1-V4) and V5 buried/medial cortex controls.

Numerical arrays and minimal run attributes are stored inside HDF5 files only.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import mne
import numpy as np

from meg_tokens.core import STREAMS, ProjectConfig, WorkflowResult
from meg_tokens.io.atomic import write_hdf5_tree
from meg_tokens.meg.band_power import half_length
from meg_tokens.meg.sources import VOLUME_LABELS, provenance_metadata
from meg_tokens.workflows.deep_validation import (
    ALL_SUBJECTS,
    BENCHMARK_MOMENT_NAM,
    DEFAULT_N_NULL_BLOCKS,
    OSC_METHODS,
    SIM_BLOCK_SEC,
    SubjectRun1Assets,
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

    scale_ctx_leak = np.empty(len(leak_rngs), dtype=np.float64)
    for r, (er_rng, ctx_rng) in enumerate(zip(leak_er_rngs, leak_rngs)):
        er_seg_r = phase_randomised_emptyroom(assets.er_clean, n_sim, er_rng)
        raw_leak_r, scale_r = simulate_cortical_null_raw(
            assets.sim_info, assets.fwd_ctx_mag, assets.labels, w_base_hat, w_targ_hat,
            er_seg_r, snr_meas, band, onsets, base_len, targ_len, ctx_rng,
        )
        scale_ctx_leak[r] = float(scale_r)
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
        "w_base_hat": w_base_hat, "w_targ_hat": w_targ_hat, "scale_ctx_leak": scale_ctx_leak,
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

    null_scale_obs = np.empty(DEFAULT_N_NULL_BLOCKS, dtype=np.float64)
    null_results: list[dict[str, Any]] = []
    y_null_0: np.ndarray | None = None
    for b in range(DEFAULT_N_NULL_BLOCKS):
        er_obs = phase_randomised_emptyroom(run_assets.er_clean, n_sim, child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "er_surrogate", "cl_null", b, "obs"))
        raw_b, scale_b = simulate_cortical_null_raw(
            run_assets.sim_info, run_assets.fwd_ctx_mag, run_assets.labels, w_base, w_targ,
            er_obs, float(run_assets.snr_rec), band, onsets, base_len, targ_len,
            child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "cl_null_obs", b),
        )
        null_scale_obs[b] = float(scale_b)
        if b == 0:
            y_null_0 = raw_b.get_data()[:, :n_sim].copy()
        null_results.append(run_closed_loop_recording(
            raw_b, run_assets, band=band, onsets=onsets, base_len=base_len, targ_len=targ_len,
            leak_er_rngs=[child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "er_surrogate", "cl_null", b, "leak", r) for r in range(DEFAULT_R_LEAK)],
            leak_rngs=[child_rng(DEFAULT_CLOSED_LOOP_SEED, subject, stream, band, "cl_null_leak", b, r) for r in range(DEFAULT_R_LEAK)],
        ))
        del raw_b

    inj_results: list[dict[str, Any]] = []
    inj_meta: list[tuple[str, str, float, int, np.ndarray, np.ndarray]] = []
    for unit_name in CLOSED_LOOP_UNITS:
        for member_name in MERGED_DEEP_UNITS.get(unit_name, (unit_name,)):
            site_tag = unit_name if member_name == unit_name else f"cl_inj_{unit_name}_{member_name}"
            vert_in_vol, pos_head_m = select_deep_dipole(run_assets.fwd, run_assets.structures, member_name)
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
                inj_meta.append((unit_name, member_name, float(moment_nam), int(vert_in_vol), pos_head_m, ori_unit))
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
        "deep_units": list(DEEP_UNITS),
        "methods": list(OSC_METHODS),
        "ctx_labels": [lbl.name for lbl in run_assets.labels],
        "null": {
            "w_base_hat": np.stack([r["w_base_hat"] for r in null_results], axis=0),
            "w_targ_hat": np.stack([r["w_targ_hat"] for r in null_results], axis=0),
            "scale_ctx_obs": null_scale_obs,
            "scale_ctx_leak": np.stack([r["scale_ctx_leak"] for r in null_results], axis=0),
            **_stack_method_records(null_results),
        },
        "injections": {
            "unit_names": [row[0] for row in inj_meta],
            "member_names": [row[1] for row in inj_meta],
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
            "label_n_verts": np.asarray([pv.size for pv in parcel_verts], dtype=np.int32),
            "insula_parcel_idx": v5["insula_idx"], "opercular_lid_parcel_idx": v5["opercular_lid_idx"],
            "medial_all_parcel_idx": v5["medial_all_idx"],
            "inj_kind": [row[0] for row in schedule], "inj_name": [row[1] for row in schedule],
            "inj_parcel_idx": np.asarray([row[2] for row in schedule], dtype=np.int32),
            "target_parcel_idx": np.asarray([row[3] for row in schedule], dtype=np.int32),
            "inj_vert_global": np.asarray([row[4] for row in schedule], dtype=np.int32),
            "inj_pos_head_m": np.stack([row[5] for row in schedule], axis=0),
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
