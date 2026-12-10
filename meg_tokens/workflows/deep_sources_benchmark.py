"""Deep-source simulation benchmark workflows, criteria C1-C4, and cohort aggregation."""

from __future__ import annotations

import itertools
import json
from collections.abc import Collection, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from coco_pipe.utils import resolve_n_jobs, run_task_batch
from scipy import stats
from scipy.spatial import KDTree
from scipy.spatial.distance import pdist

from meg_tokens.analysis.deep_sources_simulation import (
    SubjectRun1Assets,
    child_rng,
    default_benchmark_dir,
    inject_and_reconstruct,
    load_run1_assets,
    nearest_centroid_vertex,
    require_verified_benchmark_dir,
    resolution_ctf_by_method,
    run_gamma_map_evoked,
    run_null_blocks,
    score_injection,
    score_null_leakage_gain,
    select_deep_dipole,
    simulate_burst_raw,
    simulate_evoked_nulls,
    volume_vector_stc,
)
from meg_tokens.core import BANDS, FAST_CONDITION, STREAMS, ProjectConfig, WorkflowResult
from meg_tokens.core.constants import (
    CEREBELLUM_STRUCTURES,
    DEEP_BENCHMARK_DEFAULT_BANDS,
    DEEP_BENCHMARK_MOMENT_NAM,
    DEEP_BENCHMARK_SEED,
    DEEP_CONTROL_SUBJECTS,
    DEEP_EVOKED_FWHM_S,
    DEEP_LENIENT_RULE,
    DEEP_NULL_BLOCKS,
    DEEP_REF_RUN,
    DEEP_SIM_MOMENTS_NAM,
    DEEP_STRICT_RULE,
    DEEP_TARGET_STRUCTURES,
    DEEP_THRESHOLD_ATOL,
    GAMMA_MAP_ALPHAS,
    GAMMA_MAP_ENERGY_FLOOR,
    M_TO_MM,
    MOMENT_MATCH_ATOL,
    NAM_TO_AM,
    NEAREST_CORTEX_TARGETS,
    NULL_POWER_QUANTILE,
    OMITTED_CONTROL_STRUCTURES,
    SINGLE_WINDOW_AUC_Q25,
    SOURCE_METHODS,
    VOLUME_LABELS,
)
from meg_tokens.io import require_file, runtime_provenance, save_json, save_table, write_hdf5_tree
from meg_tokens.meg.meg_bids import resolve_subjects
from meg_tokens.meg.sources import (
    ASEG_FILE,
    MINDIST_MM,
    VOLUME_SPACING_MM,
    cleaned_forward,
    cleaned_noise,
    volume_structure_map,
)

_PROVENANCE_PACKAGES: tuple[str, ...] = ("mne", "coco-pipe")
_VOLUME_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(VOLUME_LABELS)}
_TASK_GRID_SPECS: dict[str, tuple[str, tuple[str, ...] | None]] = {
    "benchmark-injection": ("all", DEEP_BENCHMARK_DEFAULT_BANDS),
    "benchmark-gamma-map": ("all", None),
    "benchmark-controls": ("controls", tuple(BANDS)),
    "leakage-test": ("all", None),
    "buried-cortex": ("all", None),
}

_TABLE1_COLS: tuple[str, ...] = (
    "structure",
    "method",
    "stream",
    "band",
    "n_subjects",
    "n_null_blocks",
    "n_null_trials_per_sub",
    "snr_rec_med",
    "null_db_med",
    "null_db_iqr",
    "ctx_driver_db_med",
    "leakage_gain_med",
    "leakage_gain_iqr",
    "n_valid_gain",
    "n_fallback_abs_denom",
    "n_nan_denom",
    "pass_criterion2",
)
_TABLE2_COLS: tuple[str, ...] = (
    "structure",
    "locus",
    "method",
    "stream",
    "band",
    "moment_nam",
    "n_subjects",
    "inj_sensor_power_ratio_med",
    "inj_sensor_power_ratio_iqr",
    "inj_sensor_snr_db_med",
    "cohort_auc_db",
    "single_win_auc_db_med",
    "single_win_auc_db_q25",
    "dle_excess_mm_med",
    "peak_in_target_frac",
    "peak_in_target_n",
    "max_incoming_fpr",
    "worst_incoming_source",
    "max_other_deep_fpr",
    "worst_other_deep",
    "max_cortex_fpr",
    "worst_cortex_roi",
)
_TABLE4_COLS: tuple[str, ...] = (
    "structure",
    "hand",
    "stream",
    "alpha",
    "moment_nam",
    "converged_frac",
    "n_iter_med",
    "null_active_frac",
    "null_energy_share_med",
    "cohort_auc_energy",
    "dle_all_mm_med",
    "dle_vol_mm_med",
    "active_in_target_frac",
    "max_incoming_active_frac",
    "worst_incoming_source",
    "max_other_deep_active_frac",
    "worst_other_deep",
)
_TABLE5_COLS: tuple[str, ...] = (
    "control_type",
    "injected_locus",
    "method",
    "stream",
    "band",
    "moment_nam",
    "n_subjects",
    "target_structure",
    "cohort_auc_or_attr_frac",
    "fpr_at_p95",
    "dle_mm_med",
    "peak_in_target_frac",
    "peak_in_target_n",
)


def passes_criterion2(
    gain_med: float,
    n_valid: int,
    rule: Mapping[str, float | int] = DEEP_STRICT_RULE,
) -> bool:
    """Evaluate Criterion 2 (leakage gain and valid-subject count) under ``rule``."""
    min_valid = int(rule["c2_min_valid_gain"])
    max_gain = float(rule["c2_leakage_gain_med"])
    return bool(int(n_valid) >= min_valid and float(gain_med) <= max_gain + DEEP_THRESHOLD_ATOL)


def require_complete_cohort(
    seen: Collection[tuple[str, str | None, str]],
    expected_subjects: Sequence[str],
    streams: Sequence[str],
    bands: Sequence[str | None],
    stage_label: str,
) -> None:
    """Raise ``ValueError`` if any ``(stream, band, subject)`` cell is absent from ``seen``."""
    seen_set = set(seen)
    expected = tuple(expected_subjects)
    missing_entries: list[str] = []
    for stream in streams:
        for band in bands:
            missing = [sub for sub in expected if (stream, band, sub) not in seen_set]
            if missing:
                label = (
                    f"{stage_label}({stream})"
                    if band is None
                    else f"{stage_label}({stream}, {band})"
                )
                joined = ", ".join(missing)
                missing_entries.append(
                    f"{label}: missing {len(missing)}/{len(expected)} [{joined}]"
                )
    if missing_entries:
        raise ValueError(f"Incomplete {stage_label} cohort: " + "; ".join(missing_entries))


def benchmark_task_grid(
    stage: str,
    *,
    bids_root: str | Path,
    scope: str | None = None,
    bands: Sequence[str] | None = None,
) -> list[tuple[str, str, str]]:
    """Return the ``(subject, stream, band)`` Slurm task grid for one stage."""
    if stage not in _TASK_GRID_SPECS:
        raise ValueError(f"Unknown deep-sources stage {stage!r}")
    default_scope, default_bands = _TASK_GRID_SPECS[stage]
    resolved_scope = default_scope if scope is None else scope
    if resolved_scope == "controls":
        subjects: Sequence[str] = DEEP_CONTROL_SUBJECTS
    elif resolved_scope == "all":
        subjects = resolve_subjects(bids_root)
    else:
        raise ValueError(f"Unknown subject scope {resolved_scope!r}")
    if default_bands is None:
        if bands is not None:
            raise ValueError(f"--bands is not supported for stage {stage!r}")
        resolved_bands: tuple[str, ...] = ("-",)
    elif bands is None:
        resolved_bands = default_bands
    else:
        raw_bands = tuple(bands)
        if "all" in raw_bands:
            if len(raw_bands) > 1:
                raise ValueError("'all' cannot be combined with explicit band names")
            resolved_bands = tuple(BANDS)
        else:
            resolved_bands = raw_bands
    return list(itertools.product(subjects, STREAMS, resolved_bands))


def _injection_cell_task(
    task: tuple[str, str, int, int, np.ndarray, np.ndarray, float, np.random.Generator],
    *,
    assets: SubjectRun1Assets,
    null_res: Mapping[str, Any],
    all_rr: np.ndarray,
    label_names: Sequence[str],
    band: str,
) -> list[dict[str, Any]]:
    """Simulate, reconstruct, and score one deep-dipole injection cell."""
    name, locus, s_idx, vert_in_vol, pos_head, ori_unit, moment_nam, wave_rng = task
    n_ctx_labels = len(label_names)
    target_verts = assets.n_cortex + assets.structures[name]
    raw_deep = simulate_burst_raw(
        assets.sim_info,
        assets.fwd_mag,
        vert_in_vol,
        moment_nam,
        band,
        int(null_res["n_sim"]),
        null_res["onsets"],
        null_res["base_len"],
        null_res["targ_len"],
        wave_rng,
        ori_unit=ori_unit,
    )
    rec_inj, y_deep_band = inject_and_reconstruct(
        assets,
        null_res["y_null_0"],
        raw_deep,
        band,
        null_res["onsets"],
        null_res["base_len"],
        null_res["targ_len"],
    )
    del raw_deep
    rows: list[dict[str, Any]] = []
    for method in SOURCE_METHODS:
        sc = score_injection(
            null_res["null_pooled"][method],
            rec_inj[method],
            y_deep_band,
            null_res["y_null_0_band"],
            n_ctx_labels + s_idx,
            pos_head,
            all_rr,
            assets.n_cortex,
            target_verts,
            null_res["targ_idx"],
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


def run_injection_subject_band(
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
        seed=DEEP_BENCHMARK_SEED,
        n_jobs=max_workers,
    )
    n_trials = int(null_res["onsets"].size)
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
        assets,
        null_res.pop("lcmv_filters_0"),
        {"deep": deep_groups},
    )
    ctf_w = {method: res["deep"][0] for method, res in ctf_by_method.items()}

    n_ctx_labels = len(assets.labels)
    label_names = [label.name for label in assets.labels]
    null_summary_json = score_null_leakage_gain(null_pooled, ctf_w, n_ctx_labels)

    cells = [(name, "centroid") for name in DEEP_TARGET_STRUCTURES] + [
        (name, "lateral") for name in CEREBELLUM_STRUCTURES
    ]
    tasks = []
    for name, locus in cells:
        s_idx = _VOLUME_INDEX[name]
        vert_in_vol, pos_head = select_deep_dipole(
            assets.fwd,
            assets.structures,
            name,
            locus=locus,
        )
        ori_rng = child_rng(DEEP_BENCHMARK_SEED, subject, stream, band, name, locus, "ori")
        ori_unit = np.asarray(
            stats.uniform_direction(3).rvs(random_state=ori_rng),
            dtype=np.float64,
        )
        for moment_nam in DEEP_SIM_MOMENTS_NAM:
            wave_rng = child_rng(
                DEEP_BENCHMARK_SEED,
                subject,
                stream,
                band,
                name,
                locus,
                float(moment_nam),
            )
            tasks.append((
                name,
                locus,
                s_idx,
                vert_in_vol,
                pos_head,
                ori_unit,
                float(moment_nam),
                wave_rng,
            ))

    worker = partial(
        _injection_cell_task,
        assets=assets,
        null_res=null_res,
        all_rr=all_rr,
        label_names=label_names,
        band=band,
    )
    nested_rows = run_task_batch(tasks, worker, max_workers)
    injection_records = [row for chunk in nested_rows for row in chunk]

    json_path = Path(out_dir) / "osc" / f"sub-{subject}_proc-{stream}_band-{band}_osc.json"
    save_json(
        json_path,
        {
            **runtime_provenance(packages=_PROVENANCE_PACKAGES),
            "subject": subject,
            "stream": stream,
            "band": band,
            "n_null_blocks": DEEP_NULL_BLOCKS,
            "n_null_trials": DEEP_NULL_BLOCKS * n_trials,
            "er_rolled": bool(null_res["er_rolled"]),
            "snr_rec": float(assets.snr_rec),
            "centroids_head_m": centroids_head_m.tolist(),
            "null": null_summary_json,
            "injections": injection_records,
        },
    )
    return WorkflowResult(
        stage="deep_sources_injection",
        outputs=(json_path,),
        settings={"subject": subject, "stream": stream, "band": band},
    )


def _gamma_map_call_task(
    task: tuple[float, str, str | None, float],
    *,
    assets: SubjectRun1Assets,
    ev_null_by_hand: Mapping[str, mne.EvokedArray],
    cov_scaled: mne.Covariance,
    dipoles: Mapping[str, tuple[int, np.ndarray]],
    oris: Mapping[tuple[str, str], np.ndarray],
    all_rr: np.ndarray,
    vol_to_struct: np.ndarray,
    sigma: float,
) -> dict[str, Any]:
    """Run one null or deep-injected Gamma-MAP evoked inversion."""
    alpha, hand, struct_name, moment_nam = task
    ev_null = ev_null_by_hand[hand]
    extra_kw: dict[str, Any] = {}
    if struct_name is None:
        ev_in = ev_null
        kind = "null"
        out_struct = "null"
    else:
        vert_in_vol, pos_head = dipoles[struct_name]
        pulse = (float(moment_nam) * NAM_TO_AM) * np.exp(-0.5 * (ev_null.times / sigma) ** 2)
        stc_deep = volume_vector_stc(
            assets.fwd_mag["src"],
            vert_in_vol,
            oris[(hand, struct_name)],
            pulse,
            tmin=float(ev_null.times[0]),
            tstep=1.0 / float(assets.sim_info["sfreq"]),
        )
        ev_deep = mne.simulation.simulate_evoked(
            assets.fwd_mag,
            stc_deep,
            assets.sim_info,
            cov=None,
            verbose=False,
        )
        ev_in = mne.EvokedArray(
            ev_null.data + ev_deep.data[:, : ev_null.data.shape[1]],
            assets.sim_info.copy(),
            tmin=float(ev_null.times[0]),
            nave=int(ev_null.nave),
            comment=f"{hand}-{struct_name}-{moment_nam:g}nAm",
            verbose=False,
        )
        kind = "injected"
        out_struct = struct_name
        extra_kw = {"target_struct_idx": _VOLUME_INDEX[struct_name], "pos_head": pos_head}
    res = run_gamma_map_evoked(
        ev_in,
        assets.fwd_clean,
        cov_scaled,
        assets.rank,
        alpha,
        vol_to_struct,
        all_rr,
        assets.n_cortex,
        **extra_kw,
    )
    return {
        "kind": kind,
        "hand": hand,
        "alpha": float(alpha),
        "structure": out_struct,
        "moment_nam": 0.0 if struct_name is None else float(moment_nam),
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
    """Run all 83 Gamma-MAP evoked benchmark calls for one ``(subject, stream)``."""
    max_workers = resolve_n_jobs(n_jobs)
    assets = load_run1_assets(project, subject, stream, band=None)
    cov_path = require_file(
        assets.layout.source_models(subject=subject)["cov"],
        purpose=f"{subject} broadband empty-room noise covariance",
    )
    cov_raw = mne.read_cov(cov_path, verbose=False)
    cov_clean_base = cleaned_noise(assets.sim_info, cov_raw, assets.operator)
    all_rr = np.asarray(assets.fwd["source_rr"], dtype=np.float64)
    vol_to_struct = volume_structure_map(assets.n_vol, assets.structures, names=VOLUME_LABELS)

    ev_null_by_hand, n_seg, evoked_floor_hits = simulate_evoked_nulls(assets, subject, stream)
    cov_scaled = cov_clean_base.copy()
    cov_scaled["data"] = cov_scaled["data"] / float(n_seg)

    alpha_low, alpha_high = GAMMA_MAP_ALPHAS
    right_cb, left_cb = CEREBELLUM_STRUCTURES
    call_plan: list[tuple[float, str, str | None, float]] = [
        (alpha_low, "right", None, 0.0),
        *((alpha_low, "right", n, m) for n in DEEP_TARGET_STRUCTURES for m in DEEP_SIM_MOMENTS_NAM),
        (alpha_low, "left", None, 0.0),
        *((alpha_low, "left", left_cb, m) for m in DEEP_SIM_MOMENTS_NAM),
        (alpha_high, "right", None, 0.0),
        *((alpha_high, "right", right_cb, m) for m in DEEP_SIM_MOMENTS_NAM),
        *((alpha_high, "right", left_cb, m) for m in DEEP_SIM_MOMENTS_NAM),
    ]
    dipoles = {
        struct: select_deep_dipole(assets.fwd, assets.structures, struct)
        for struct in DEEP_TARGET_STRUCTURES
    }
    oris = {
        (hand, struct): np.asarray(
            stats.uniform_direction(3).rvs(
                random_state=child_rng(
                    DEEP_BENCHMARK_SEED,
                    subject,
                    stream,
                    "gmap_ori",
                    hand,
                    struct,
                )
            ),
            dtype=np.float64,
        )
        for _, hand, struct, _ in call_plan
        if struct is not None
    }
    sigma = DEEP_EVOKED_FWHM_S / (2.0 * np.sqrt(2.0 * np.log(2.0)))

    worker = partial(
        _gamma_map_call_task,
        assets=assets,
        ev_null_by_hand=ev_null_by_hand,
        cov_scaled=cov_scaled,
        dipoles=dipoles,
        oris=oris,
        all_rr=all_rr,
        vol_to_struct=vol_to_struct,
        sigma=sigma,
    )
    calls = run_task_batch(call_plan, worker, max_workers)

    json_path = Path(out_dir) / "gmap" / f"sub-{subject}_proc-{stream}_gmap.json"
    save_json(
        json_path,
        {
            **runtime_provenance(packages=_PROVENANCE_PACKAGES),
            "subject": subject,
            "stream": stream,
            "evoked_floor_hits": evoked_floor_hits,
            "calls": calls,
        },
    )
    return WorkflowResult(
        stage="deep_sources_gamma_map",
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
    null_res: Mapping[str, Any],
    all_rr: np.ndarray,
    vol_to_struct: np.ndarray,
) -> list[dict[str, Any]]:
    """Simulate and score one omitted deep-structure control at ``DEEP_BENCHMARK_MOMENT_NAM``."""
    omitted_name, ori_rng, wave_rng = task
    n_ctx_labels = len(run_assets.labels)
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
        fwd_omit,
        run_assets.mag_names,
        ordered=True,
        verbose=False,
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
        DEEP_BENCHMARK_MOMENT_NAM,
        band,
        int(null_res["n_sim"]),
        null_res["onsets"],
        null_res["base_len"],
        null_res["targ_len"],
        wave_rng,
        ori_unit=ori_unit,
    )
    rec_inj, _ = inject_and_reconstruct(
        run_assets,
        null_res["y_null_0"],
        raw_omit,
        band,
        null_res["onsets"],
        null_res["base_len"],
        null_res["targ_len"],
    )
    del raw_omit

    rows: list[dict[str, Any]] = []
    for method in SOURCE_METHODS:
        null_m = null_res["null_pooled"][method]
        tau = null_m["tau_pow"]
        fpr_deep = np.mean(
            rec_inj[method]["targ_power"][:, n_ctx_labels:] > tau[None, n_ctx_labels:],
            axis=0,
        )
        excess = rec_inj[method]["full_targ_power"] - null_m["full_targ_power"]
        v_peak = int(np.argmax(excess))
        if v_peak < run_assets.n_cortex:
            global_peak = "cortex"
        else:
            s_id = int(vol_to_struct[v_peak - run_assets.n_cortex])
            global_peak = VOLUME_LABELS[s_id] if s_id >= 0 else "unassigned"
        deep_id = int(vol_to_struct[int(np.argmax(excess[run_assets.n_cortex :]))])
        peak_deep = VOLUME_LABELS[deep_id] if deep_id >= 0 else "unassigned"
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
    null_res: Mapping[str, Any],
    all_rr: np.ndarray,
) -> list[dict[str, Any]]:
    """Simulate and score one nearest-cortex vs true-deep confusion pair."""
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
    n_ctx_labels = len(run_assets.labels)
    target_verts = run_assets.n_cortex + run_assets.structures[target_name]
    raw_ctx_near = simulate_burst_raw(
        run_assets.sim_info,
        run_assets.fwd_ctx_mag,
        v_ctx_near,
        DEEP_BENCHMARK_MOMENT_NAM,
        band,
        int(null_res["n_sim"]),
        null_res["onsets"],
        null_res["base_len"],
        null_res["targ_len"],
        near_wave_rng,
    )
    rec_near, y_ctx_near_band = inject_and_reconstruct(
        run_assets,
        null_res["y_null_0"],
        raw_ctx_near,
        band,
        null_res["onsets"],
        null_res["base_len"],
        null_res["targ_len"],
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
        DEEP_BENCHMARK_MOMENT_NAM,
        band,
        int(null_res["n_sim"]),
        null_res["onsets"],
        null_res["base_len"],
        null_res["targ_len"],
        true_wave_rng,
        ori_unit=ori_deep,
    )
    rec_true, y_true_band = inject_and_reconstruct(
        run_assets,
        null_res["y_null_0"],
        raw_true,
        band,
        null_res["onsets"],
        null_res["base_len"],
        null_res["targ_len"],
    )
    del raw_true

    rows: list[dict[str, Any]] = []
    for method in SOURCE_METHODS:
        null_m = null_res["null_pooled"][method]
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
                null_m,
                rec_m,
                y_band,
                null_res["y_null_0_band"],
                n_ctx_labels + s_idx,
                pos_ref,
                all_rr,
                run_assets.n_cortex,
                target_verts,
                null_res["targ_idx"],
                n_ctx_labels=n_ctx_labels,
            )
            rows.append({
                "control_type": ctype,
                "injected_locus": locus_lbl,
                "target_structure": target_name,
                "method": method,
                "inj_db_mean": sc["inj_db_mean"],
                "null_b0_db_mean": float(null_m["block0_db_mean"][n_ctx_labels + s_idx]),
                "fpr_at_p95": float(sc["deep_fpr"][s_idx]),
                "dle_excess_mm": sc["dle_excess_mm"],
                "peak_in_target": sc["peak_in_target"],
            })
    return rows


def run_controls_subject_band(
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
        run_assets.layout.trans(subject=subject, run=DEEP_REF_RUN, condition=FAST_CONDITION),
        purpose=f"{subject} {FAST_CONDITION} run {DEEP_REF_RUN} transform",
    )
    bem = mne.read_bem_solution(bem_path, verbose=False)
    trans = mne.read_trans(trans_path, verbose=False)

    null_res = run_null_blocks(
        run_assets,
        subject=subject,
        stream=stream,
        band=band,
        seed=DEEP_BENCHMARK_SEED,
        n_jobs=max_workers,
    )
    null_res.pop("lcmv_filters_0")

    all_rr = np.asarray(run_assets.fwd["source_rr"], dtype=np.float64)
    vol_to_struct = volume_structure_map(
        run_assets.n_vol,
        run_assets.structures,
        names=VOLUME_LABELS,
    )

    omit_tasks = [
        (
            omitted_name,
            child_rng(DEEP_BENCHMARK_SEED, subject, stream, band, "omitted_ori", omitted_name),
            child_rng(DEEP_BENCHMARK_SEED, subject, stream, band, "omitted_wave", omitted_name),
        )
        for omitted_name in OMITTED_CONTROL_STRUCTURES
    ]
    omit_worker = partial(
        _omitted_control_task,
        run_assets=run_assets,
        bem=bem,
        trans=trans,
        band=band,
        null_res=null_res,
        all_rr=all_rr,
        vol_to_struct=vol_to_struct,
    )
    omit_nested = run_task_batch(omit_tasks, omit_worker, max_workers)
    omitted_records = [row for chunk in omit_nested for row in chunk]

    ctx_tree = KDTree(all_rr[: run_assets.n_cortex])
    near_tasks = []
    for target_name in NEAREST_CORTEX_TARGETS:
        s_idx = _VOLUME_INDEX[target_name]
        vert_in_vol, pos_deep = select_deep_dipole(
            run_assets.fwd,
            run_assets.structures,
            target_name,
        )
        _, v_ctx_near_raw = ctx_tree.query(pos_deep)
        v_ctx_near = int(v_ctx_near_raw)
        pos_ctx_near = all_rr[v_ctx_near].copy()
        near_wave_rng = child_rng(
            DEEP_BENCHMARK_SEED,
            subject,
            stream,
            band,
            "nearest_ctx_wave",
            target_name,
        )
        ori_rng = child_rng(
            DEEP_BENCHMARK_SEED,
            subject,
            stream,
            band,
            target_name,
            "centroid",
            "ori",
        )
        true_wave_rng = child_rng(
            DEEP_BENCHMARK_SEED,
            subject,
            stream,
            band,
            target_name,
            "centroid",
            DEEP_BENCHMARK_MOMENT_NAM,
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
        null_res=null_res,
        all_rr=all_rr,
    )
    near_nested = run_task_batch(near_tasks, near_worker, max_workers)
    nearest_records = [row for chunk in near_nested for row in chunk]

    json_path = Path(out_dir) / "ctrl" / f"sub-{subject}_proc-{stream}_band-{band}_ctrl.json"
    save_json(
        json_path,
        {
            **runtime_provenance(packages=_PROVENANCE_PACKAGES),
            "subject": subject,
            "stream": stream,
            "band": band,
            "er_rolled": bool(null_res["er_rolled"]),
            "snr_rec": float(run_assets.snr_rec),
            "omitted_controls": omitted_records,
            "nearest_cortex_controls": nearest_records,
        },
    )
    return WorkflowResult(
        stage="deep_sources_controls",
        outputs=(json_path,),
        settings={"subject": subject, "stream": stream, "band": band},
    )


def evaluate_decision_rule(
    table1: Sequence[Mapping[str, Any]] | pd.DataFrame,
    table2: Sequence[Mapping[str, Any]] | pd.DataFrame,
    *,
    rule: Mapping[str, float | int] = DEEP_STRICT_RULE,
    pass_label: str = "PASSES_C1_C4",
    fail_label: str = "LEAKAGE_CONTROL_ONLY",
) -> list[dict[str, Any]]:
    """Evaluate Criteria 1-4 across both streams at ``DEEP_BENCHMARK_MOMENT_NAM``."""
    t1_rows = table1.to_dict("records") if isinstance(table1, pd.DataFrame) else table1
    t2_rows = table2.to_dict("records") if isinstance(table2, pd.DataFrame) else table2
    t1_idx = {(r["structure"], r["method"], r["stream"], r["band"]): r for r in t1_rows}
    t2_idx = {
        (r["structure"], r["method"], r["stream"], r["band"]): r
        for r in t2_rows
        if r["locus"] == "centroid"
        and abs(float(r["moment_nam"]) - DEEP_BENCHMARK_MOMENT_NAM) <= MOMENT_MATCH_ATOL
    }
    ordered_combos = sorted(
        {(s, m, b) for (s, m, _, b) in (*t1_idx, *t2_idx)},
        key=lambda x: (
            DEEP_TARGET_STRUCTURES.index(x[0]),
            SOURCE_METHODS.index(x[1]),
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
            float(r["cohort_auc_db"]) >= float(rule["c1_cohort_auc"]) - DEEP_THRESHOLD_ATOL
            and float(r["single_win_auc_db_med"])
            >= float(rule["c1_sw_auc_med"]) - DEEP_THRESHOLD_ATOL
            and float(r["single_win_auc_db_q25"])
            >= float(rule["c1_sw_auc_q25"]) - DEEP_THRESHOLD_ATOL
            for r in (r2_d, r2_i)
        )
        c2_ok = all(
            passes_criterion2(float(r["leakage_gain_med"]), int(r["n_valid_gain"]), rule)
            for r in (r1_d, r1_i)
        )
        c3_ok = all(
            float(r["dle_excess_mm_med"]) <= float(rule["c3_dle_mm_med"]) + DEEP_THRESHOLD_ATOL
            and int(r["peak_in_target_n"]) >= int(rule["c3_min_peak_in_target_n"])
            and float(r["peak_in_target_frac"])
            >= float(rule["c3_min_peak_in_target_frac"]) - DEEP_THRESHOLD_ATOL
            for r in (r2_d, r2_i)
        )
        c4_ok = all(
            float(r["max_incoming_fpr"])
            <= float(rule["c4_max_incoming_fpr"]) + DEEP_THRESHOLD_ATOL
            for r in (r2_d, r2_i)
        )
        failing = [
            code
            for code, passed in (("C1", c1_ok), ("C2", c2_ok), ("C3", c3_ok), ("C4", c4_ok))
            if not passed
        ]
        metrics: dict[str, Any] = {}
        for col, src, cast, is_t1 in metric_cols:
            for stream in STREAMS:
                src_row = (
                    (r1_d if is_t1 else r2_d) if stream == "dss" else (r1_i if is_t1 else r2_i)
                )
                metrics[f"{col}_{stream}"] = cast(src_row[src])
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


def _iqr_valid(series: pd.Series) -> float:
    valid = series.dropna()
    return float(stats.iqr(valid)) if valid.size else float("nan")


def _mannwhitney_auc(
    pos: Sequence[float] | np.ndarray,
    neg: Sequence[float] | np.ndarray,
) -> float:
    pos_arr = np.asarray(pos, dtype=np.float64)
    neg_arr = np.asarray(neg, dtype=np.float64)
    stat = stats.mannwhitneyu(pos_arr, neg_arr, nan_policy="raise").statistic
    return float(stat / (pos_arr.size * neg_arr.size))


def _worst_other_volume(values: np.ndarray, self_idx: int) -> tuple[float, str]:
    masked = values.copy()
    masked[self_idx] = -1.0
    best = int(np.argmax(masked))
    return float(max(masked[best], 0.0)), VOLUME_LABELS[best]


def _build_null_table(inj_records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Aggregate cortex-only null metrics (Table 1) from per-recording JSON records."""
    long_df = pd.DataFrame.from_records(
        {
            "stream": rec["stream"],
            "band": rec["band"],
            "method": method,
            "structure": struct_name,
            "snr_rec": float(rec["snr_rec"]),
            "n_null_blocks": int(rec["n_null_blocks"]),
            "n_null_trials": int(rec["n_null_trials"]),
            "null_db": float(null_m["null_db_mean"][v_idx]),
            "ctx_driver_db": float(null_m["ctx_driver_db"][v_idx]),
            "leakage_gain": (
                raw_gain
                if np.isfinite(raw_gain := float(null_m["leakage_gain"][v_idx]))
                else np.nan
            ),
            "used_abs_fallback": bool(null_m["used_abs_fallback"][v_idx]),
            "is_nan_denom": bool(null_m["is_nan_denom"][v_idx]),
        }
        for rec in inj_records
        for method in SOURCE_METHODS
        for null_m in (rec["null"][method],)
        for struct_name in DEEP_TARGET_STRUCTURES
        for v_idx in (_VOLUME_INDEX[struct_name],)
    )
    for col, cats in (
        ("stream", STREAMS),
        ("band", tuple(BANDS)),
        ("method", SOURCE_METHODS),
        ("structure", DEEP_TARGET_STRUCTURES),
    ):
        long_df[col] = pd.Categorical(long_df[col], categories=cats, ordered=True)
    agg = (
        long_df.groupby(["stream", "band", "method", "structure"], sort=True, observed=True)
        .agg(
            n_subjects=("null_db", "size"),
            n_null_blocks=("n_null_blocks", "median"),
            n_null_trials_per_sub=("n_null_trials", "median"),
            snr_rec_med=("snr_rec", "median"),
            null_db_med=("null_db", "median"),
            null_db_iqr=("null_db", stats.iqr),
            ctx_driver_db_med=("ctx_driver_db", "median"),
            leakage_gain_med=("leakage_gain", "median"),
            leakage_gain_iqr=("leakage_gain", _iqr_valid),
            n_valid_gain=("leakage_gain", "count"),
            n_fallback_abs_denom=("used_abs_fallback", "sum"),
            n_nan_denom=("is_nan_denom", "sum"),
        )
        .reset_index()
    )
    agg["n_null_blocks"] = agg["n_null_blocks"].astype(int)
    agg["n_null_trials_per_sub"] = agg["n_null_trials_per_sub"].astype(int)
    agg["pass_criterion2"] = [
        passes_criterion2(gain, count)
        for gain, count in zip(agg["leakage_gain_med"], agg["n_valid_gain"], strict=True)
    ]
    return agg[list(_TABLE1_COLS)]


def _build_injection_table(
    inj_records: Sequence[Mapping[str, Any]],
) -> tuple[pd.DataFrame, dict[tuple[str, str, str, float], np.ndarray]]:
    """Aggregate injected detection (Table 2) and centroid spillover matrices (Table 3)."""
    n_deep = len(VOLUME_LABELS)
    q25_frac = SINGLE_WINDOW_AUC_Q25 / 100.0
    long_df = pd.DataFrame.from_records(
        {
            "stream": rec["stream"],
            "band": rec["band"],
            "method": inj["method"],
            "structure": inj["structure"],
            "locus": inj["locus"],
            "moment_nam": float(inj["moment_nam"]),
            "inj_sensor_power_ratio": float(inj["inj_sensor_power_ratio"]),
            "inj_sensor_snr_db": float(inj["inj_sensor_snr_db"]),
            "inj_db_mean": float(inj["inj_db_mean"]),
            "null_b0_db_mean": float(
                rec["null"][inj["method"]]["null_b0_db_mean"][_VOLUME_INDEX[inj["structure"]]]
            ),
            "single_win_auc_db": float(inj["single_win_auc_db"]),
            "dle_excess_mm": float(inj["dle_excess_mm"]),
            "peak_in_target": bool(inj["peak_in_target"]),
            "max_cortex_fpr": float(inj["max_cortex_fpr"]),
            "worst_cortex_roi": str(inj["worst_cortex_roi"]),
            "deep_fpr": np.asarray(inj["deep_fpr"], dtype=np.float64),
        }
        for rec in inj_records
        for inj in rec["injections"]
    )
    for col, cats in (
        ("stream", STREAMS),
        ("band", tuple(BANDS)),
        ("method", SOURCE_METHODS),
        ("locus", ("centroid", "lateral")),
        ("structure", DEEP_TARGET_STRUCTURES),
    ):
        long_df[col] = pd.Categorical(long_df[col], categories=cats, ordered=True)

    agg = (
        long_df.groupby(
            ["stream", "band", "method", "locus", "structure", "moment_nam"],
            sort=True,
            observed=True,
        )
        .agg(
            n_subjects=("inj_db_mean", "size"),
            inj_sensor_power_ratio_med=("inj_sensor_power_ratio", "median"),
            inj_sensor_power_ratio_iqr=("inj_sensor_power_ratio", stats.iqr),
            inj_sensor_snr_db_med=("inj_sensor_snr_db", "median"),
            single_win_auc_db_med=("single_win_auc_db", "median"),
            single_win_auc_db_q25=("single_win_auc_db", lambda s: float(s.quantile(q25_frac))),
            dle_excess_mm_med=("dle_excess_mm", "median"),
            peak_in_target_frac=("peak_in_target", "mean"),
            peak_in_target_n=("peak_in_target", "sum"),
            max_cortex_fpr=("max_cortex_fpr", "median"),
            worst_cortex_roi=("worst_cortex_roi", lambda s: str(s.value_counts().index[0])),
            inj_db=("inj_db_mean", list),
            null_db=("null_b0_db_mean", list),
            deep_fpr=("deep_fpr", list),
        )
        .reset_index()
    )
    deep_fpr_meds = [np.median(np.stack(arrs, axis=0), axis=0) for arrs in agg["deep_fpr"]]
    spillover_med: dict[tuple[str, str, str, float], np.ndarray] = {}
    for row, fpr_med in zip(agg.itertuples(index=False), deep_fpr_meds, strict=True):
        if row.locus == "centroid":
            sp_key = (str(row.method), str(row.stream), str(row.band), float(row.moment_nam))
            mat = spillover_med.setdefault(sp_key, np.zeros((n_deep, n_deep), dtype=np.float64))
            mat[_VOLUME_INDEX[str(row.structure)], :] = fpr_med

    agg["cohort_auc_db"] = [
        _mannwhitney_auc(pos, neg) for pos, neg in zip(agg["inj_db"], agg["null_db"], strict=True)
    ]
    incoming = [
        _worst_other_volume(
            spillover_med[(str(row.method), str(row.stream), str(row.band), float(row.moment_nam))][
                :, _VOLUME_INDEX[str(row.structure)]
            ],
            _VOLUME_INDEX[str(row.structure)],
        )
        for row in agg.itertuples(index=False)
    ]
    outgoing = [
        _worst_other_volume(fpr_med, _VOLUME_INDEX[str(row.structure)])
        for row, fpr_med in zip(agg.itertuples(index=False), deep_fpr_meds, strict=True)
    ]
    agg["max_incoming_fpr"], agg["worst_incoming_source"] = zip(*incoming, strict=True)
    agg["max_other_deep_fpr"], agg["worst_other_deep"] = zip(*outgoing, strict=True)
    return agg[list(_TABLE2_COLS)], spillover_med


def _build_gamma_map_table(gmap_records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Aggregate Gamma-MAP evoked results (Table 4) from per-recording JSON records."""
    null_df = pd.DataFrame.from_records(
        {
            "stream": rec["stream"],
            "hand": call["hand"],
            "alpha": float(call["alpha"]),
            "total_energy": max(float(call["total_energy"]), GAMMA_MAP_ENERGY_FLOOR),
            "structure_energies": np.asarray(call["structure_energies"], dtype=np.float64),
        }
        for rec in gmap_records
        for call in rec["calls"]
        if call["kind"] == "null"
    )
    null_agg = null_df.groupby(["stream", "hand", "alpha"], sort=False).agg(
        total_energy=("total_energy", list),
        structure_energies=("structure_energies", list),
    )
    null_stats: dict[tuple[str, str, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for (stream, hand, alpha), n_row in null_agg.iterrows():
        null_e_mat = np.stack(n_row["structure_energies"], axis=0)
        null_tot = np.asarray(n_row["total_energy"], dtype=np.float64)
        tau_vec = np.percentile(null_e_mat, NULL_POWER_QUANTILE, axis=0)
        null_stats[(str(stream), str(hand), float(alpha))] = (null_e_mat, null_tot, tau_vec)

    inj_df = pd.DataFrame.from_records(
        {
            "stream": rec["stream"],
            "hand": call["hand"],
            "alpha": float(call["alpha"]),
            "moment_nam": float(call["moment_nam"]),
            "structure": call["structure"],
            "converged": bool(call["converged"]),
            "n_iter": int(call["n_iterations"]),
            "dle_all_mm": dle_all if np.isfinite(dle_all := float(call["dle_all_mm"])) else np.nan,
            "dle_vol_mm": dle_vol if np.isfinite(dle_vol := float(call["dle_vol_mm"])) else np.nan,
            "active_in_target": bool(call["active_in_target"]),
            "structure_energies": np.asarray(call["structure_energies"], dtype=np.float64),
        }
        for rec in gmap_records
        for call in rec["calls"]
        if call["kind"] != "null"
    )
    inj_df["stream"] = pd.Categorical(inj_df["stream"], categories=STREAMS, ordered=True)
    inj_df["structure"] = pd.Categorical(
        inj_df["structure"], categories=DEEP_TARGET_STRUCTURES, ordered=True
    )
    # Keep hand as plain str so sort=True orders alphabetically ("left" before "right").
    agg = (
        inj_df.groupby(
            ["stream", "hand", "alpha", "moment_nam", "structure"],
            sort=True,
            observed=True,
        )
        .agg(
            converged_frac=("converged", "mean"),
            n_iter_med=("n_iter", "median"),
            dle_all_mm_med=("dle_all_mm", "median"),
            dle_vol_mm_med=("dle_vol_mm", "median"),
            active_in_target_frac=("active_in_target", "mean"),
            structure_energies=("structure_energies", list),
        )
        .reset_index()
    )
    mats = [np.stack(arrs, axis=0) for arrs in agg["structure_energies"]]
    exceed_by_block: dict[tuple[str, str, float, float], dict[str, np.ndarray]] = {}
    for row, mat in zip(agg.itertuples(index=False), mats, strict=True):
        _, _, tau_vec = null_stats[(str(row.stream), str(row.hand), float(row.alpha))]
        b_key = (str(row.stream), str(row.hand), float(row.alpha), float(row.moment_nam))
        exceed_by_block.setdefault(b_key, {})[str(row.structure)] = np.mean(
            mat > tau_vec[None, :],
            axis=0,
        )

    extra_rows: list[tuple[float, float, float, float, Any, float, str]] = []
    for row, mat in zip(agg.itertuples(index=False), mats, strict=True):
        struct = str(row.structure)
        s_idx = _VOLUME_INDEX[struct]
        null_e_mat, null_tot, _ = null_stats[(str(row.stream), str(row.hand), float(row.alpha))]
        inj_e = mat[:, s_idx]
        null_e = null_e_mat[:, s_idx]
        exceed = exceed_by_block[
            (str(row.stream), str(row.hand), float(row.alpha), float(row.moment_nam))
        ]
        incoming = [
            (float(ex_vec[s_idx]), s_src)
            for s_src, ex_vec in exceed.items()
            if s_src != struct
        ]
        if incoming:
            best_in_val, best_in_src = max(incoming, key=lambda x: x[0])
        else:
            best_in_val = float("nan")
            best_in_src = float("nan")
        out_val, out_src = _worst_other_volume(exceed[struct], s_idx)
        extra_rows.append((
            float(np.mean(null_e > 0.0)),
            float(np.median(null_e / null_tot)),
            _mannwhitney_auc(inj_e, null_e),
            best_in_val,
            best_in_src,
            out_val,
            out_src,
        ))
    extra_cols = (
        "null_active_frac",
        "null_energy_share_med",
        "cohort_auc_energy",
        "max_incoming_active_frac",
        "worst_incoming_source",
        "max_other_deep_active_frac",
        "worst_other_deep",
    )
    for col, vals in zip(extra_cols, zip(*extra_rows, strict=True), strict=True):
        if col == "worst_incoming_source":
            agg[col] = pd.Series(list(vals), dtype=object)
        else:
            agg[col] = list(vals)
    return agg[list(_TABLE4_COLS)]


def _build_controls_table(ctrl_records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Aggregate omitted-structure and nearest-cortex controls (Table 5)."""
    omit_df = pd.DataFrame.from_records(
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
        for target_name in DEEP_TARGET_STRUCTURES
    )
    omit_df["target_structure"] = pd.Categorical(
        omit_df["target_structure"], categories=DEEP_TARGET_STRUCTURES, ordered=True
    )
    omit_agg = (
        omit_df.groupby(
            ["injected_locus", "method", "stream", "band", "target_structure"],
            sort=True,
            observed=True,
        )
        .agg(
            n_subjects=("fpr_at_p95", "size"),
            cohort_auc_or_attr_frac=("is_peak_deep", "mean"),
            fpr_at_p95=("fpr_at_p95", "median"),
            dle_mm_med=("dle_excess_mm", "median"),
            peak_in_target_frac=("is_global_peak", "mean"),
            peak_in_target_n=("is_global_peak", "sum"),
        )
        .reset_index()
    )
    omit_agg["control_type"] = "omitted_structure"
    omit_agg["moment_nam"] = DEEP_BENCHMARK_MOMENT_NAM

    near_df = pd.DataFrame.from_records(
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
    )
    near_agg = (
        near_df.groupby(
            ["control_type", "injected_locus", "target_structure", "method", "stream", "band"],
            sort=True,
        )
        .agg(
            n_subjects=("fpr_at_p95", "size"),
            fpr_at_p95=("fpr_at_p95", "median"),
            dle_mm_med=("dle_excess_mm", "median"),
            peak_in_target_frac=("peak_in_target", "mean"),
            peak_in_target_n=("peak_in_target", "sum"),
            inj_db=("inj_db_mean", list),
            null_db=("null_b0_db_mean", list),
        )
        .reset_index()
    )
    near_agg["cohort_auc_or_attr_frac"] = [
        _mannwhitney_auc(pos, neg)
        for pos, neg in zip(near_agg["inj_db"], near_agg["null_db"], strict=True)
    ]
    near_agg["moment_nam"] = DEEP_BENCHMARK_MOMENT_NAM
    return pd.concat(
        [omit_agg[list(_TABLE5_COLS)], near_agg[list(_TABLE5_COLS)]],
        ignore_index=True,
    )


def _build_centroid_distance_table(inj_records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Aggregate pairwise deep-structure centroid distances across subjects (Table 8)."""
    subject_centroids: dict[str, np.ndarray] = {}
    for rec in inj_records:
        subject_centroids.setdefault(
            rec["subject"],
            np.asarray(rec["centroids_head_m"], dtype=np.float64),
        )
    pair_i, pair_j = np.triu_indices(len(VOLUME_LABELS), k=1)
    dists_mm = np.vstack(
        [pdist(arr) * M_TO_MM for _, arr in sorted(subject_centroids.items())]
    )
    table = pd.DataFrame({
        "structure_a": [VOLUME_LABELS[int(i)] for i in pair_i],
        "structure_b": [VOLUME_LABELS[int(j)] for j in pair_j],
        "n_subjects": int(dists_mm.shape[0]),
        "centroid_dist_mm_med": np.median(dists_mm, axis=0),
        "centroid_dist_mm_min": np.min(dists_mm, axis=0),
        "centroid_dist_mm_max": np.max(dists_mm, axis=0),
        "centroid_dist_mm_iqr": stats.iqr(dists_mm, axis=0),
    })
    return table.sort_values(
        ["centroid_dist_mm_med", "structure_a", "structure_b"],
        kind="mergesort",
    ).reset_index(drop=True)


def aggregate_benchmark(
    in_dir: str | Path | None,
    out_dir: str | Path,
    *,
    subjects: Sequence[str] | None = None,
    bids_root: str | Path | None = None,
) -> WorkflowResult:
    """Pool benchmark outputs, write Tables 1-6b & 8 + Table 3 HDF5 + Figures 1-5."""
    if in_dir is None:
        if bids_root is None:
            raise ValueError("Provide in_dir or bids_root to locate benchmark inputs")
        in_dir = default_benchmark_dir(bids_root)
    in_root = require_verified_benchmark_dir(in_dir)
    report_dir = Path(out_dir) / "report"
    expected_cohort = tuple(resolve_subjects(bids_root, subjects))

    inj_paths = sorted((in_root / "osc").glob("sub-*_proc-*_band-*_osc.json"))
    gmap_paths = sorted((in_root / "gmap").glob("sub-*_proc-*_gmap.json"))
    ctrl_paths = sorted((in_root / "ctrl").glob("sub-*_proc-*_band-*_ctrl.json"))
    inj_records = [json.loads(p.read_text(encoding="utf-8")) for p in inj_paths]
    gmap_records = [json.loads(p.read_text(encoding="utf-8")) for p in gmap_paths]
    ctrl_records = [json.loads(p.read_text(encoding="utf-8")) for p in ctrl_paths]

    for stage, recs, expected_subs, bands in (
        ("injection", inj_records, expected_cohort, tuple(BANDS)),
        ("gamma-map", gmap_records, expected_cohort, (None,)),
        ("controls", ctrl_records, DEEP_CONTROL_SUBJECTS, tuple(BANDS)),
    ):
        seen = {(r["stream"], r.get("band"), r["subject"]) for r in recs}
        require_complete_cohort(seen, expected_subs, STREAMS, bands, stage)

    table1_df = _build_null_table(inj_records)
    table2_df, spillover_med = _build_injection_table(inj_records)
    table4_df = _build_gamma_map_table(gmap_records)
    table5_df = _build_controls_table(ctrl_records)
    table6_df = pd.DataFrame(evaluate_decision_rule(table1_df, table2_df, rule=DEEP_STRICT_RULE))
    table6b_df = pd.DataFrame(
        evaluate_decision_rule(
            table1_df,
            table2_df,
            rule=DEEP_LENIENT_RULE,
            pass_label="LENIENT_PASS",
            fail_label="LENIENT_FAIL",
        )
    )
    table8_df = _build_centroid_distance_table(inj_records)

    outputs: list[Path] = [
        save_table(
            report_dir / f"{stem}.tsv",
            frame,
            sidecar=False,
            format_cells=True,
        )
        for stem, frame in (
            ("table1_cortex_only_null", table1_df),
            ("table2_injected_detection", table2_df),
            ("table4_gamma_map_evoked", table4_df),
            ("table5_omitted_and_nearest_controls", table5_df),
            ("table6_strict_verdict", table6_df),
            ("table6b_lenient_verdict", table6b_df),
            ("table8_structure_centroid_distances", table8_df),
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
            attrs=runtime_provenance(packages=_PROVENANCE_PACKAGES, hdf5=True),
        )
    )

    from meg_tokens.reports.deep_sources_benchmark import (
        build_benchmark_figures,
        save_benchmark_figures,
    )

    figs = build_benchmark_figures(
        inj_records,
        table1_df.to_dict("records"),
        table2_df.to_dict("records"),
        spillover_med,
        table4_df.to_dict("records"),
        table5_df.to_dict("records"),
    )
    outputs.extend(save_benchmark_figures(figs, report_dir))

    return WorkflowResult(
        stage="deep_sources_aggregate",
        outputs=tuple(outputs),
        settings={
            "in_dir": str(in_root),
            "report_dir": str(report_dir),
            "n_injection": len(inj_paths),
            "n_gamma_map": len(gmap_paths),
            "n_controls": len(ctrl_paths),
        },
    )


__all__ = [
    "aggregate_benchmark",
    "benchmark_task_grid",
    "evaluate_decision_rule",
    "passes_criterion2",
    "require_complete_cohort",
    "run_controls_subject_band",
    "run_gamma_map_subject",
    "run_injection_subject_band",
]
