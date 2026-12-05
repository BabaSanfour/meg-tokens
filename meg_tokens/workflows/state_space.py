"""Step 2 workflow: measure transform, group means, PCA fit, replication, projections, run baselines."""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd

from meg_tokens.analysis.pca import (
    fit_pca,
    loo_stability,
    project_centered,
    projected_variance_explained,
    split_half_replication,
    window_mask,
)
from meg_tokens.analysis.trials import build_condition_groups, build_error_groups
from meg_tokens.core import StateSpaceConfig, WorkflowResult
from meg_tokens.io import DerivativeLayout, StateSpaceLayout, require_file
from meg_tokens.meg.band_power import PARCELLATION
from meg_tokens.meg.sources import VOLUME_LABELS
from meg_tokens.workflows._state_space import (
    _collect_git_info,
    _decode_str,
    _discover_subjects,
    _init_worker,
    _mp_context,
    _n_workers,
    _write_provenance,
)
from meg_tokens.workflows.band_power import _groups as _band_power_groups

# Baseline windows (seconds on the go lock):
# - db_run (main): per-run mean linear power over -0.5 to -0.2 s before go.
# - db_trial (check): per-trial mean linear power over -0.2 to 0.0 s before go.
DB_RUN_BASELINE_S: tuple[float, float] = (-0.5, -0.2)
DB_TRIAL_BASELINE_S: tuple[float, float] = (-0.2, 0.0)
RUN_BASELINE_MIN_TRIALS: int = 10
TRIAL_BLOCK: int = 16


def _run_key(condition: object, run: object) -> tuple[str, str]:
    cond_s = str(condition).strip().lower()
    run_s = str(run).strip()
    if run_s.endswith(".0"):
        run_s = run_s[:-2]
    return cond_s, run_s


def _trial_run_keys(trials: pd.DataFrame) -> list[tuple[str, str]]:
    if "condition" not in trials.columns or "run" not in trials.columns:
        raise ValueError("Trial table requires 'condition' and 'run' columns for per-run baselines")
    return [
        _run_key(cond, run)
        for cond, run in zip(trials["condition"].tolist(), trials["run"].tolist(), strict=True)
    ]


def _contiguous_slice(selector: np.ndarray | Sequence[int]) -> slice | None:
    arr = np.asarray(selector)
    idx = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(int)
    if idx.size == 0:
        return None
    if int(idx[-1]) - int(idx[0]) + 1 == int(idx.size) and np.all(np.diff(idx) == 1):
        return slice(int(idx[0]), int(idx[-1]) + 1)
    return None


def _read_power_block(
    power_ds: h5py.Dataset,
    start: int,
    stop: int,
    *,
    band_idx: list[int],
    band_slice: slice | None,
    cortex_mask: np.ndarray,
    cortex_slice: slice | None,
    time_mask: np.ndarray | None = None,
    time_slice: slice | None = None,
) -> np.ndarray:
    """Read a trial block via native HDF5 contiguous hyperslab slicing when possible."""
    b_sel = band_slice if band_slice is not None else slice(None)
    c_sel = cortex_slice if cortex_slice is not None else slice(None)
    t_sel = time_slice if time_slice is not None else slice(None)
    blk = power_ds[start:stop, b_sel, c_sel, t_sel]
    if band_slice is None:
        blk = blk[:, band_idx]
    if cortex_slice is None:
        blk = blk[:, :, cortex_mask, :]
    if time_mask is not None and time_slice is None:
        blk = blk[..., time_mask]
    return blk


def _band_indices(file_bands: Sequence[str], wanted: Sequence[str]) -> list[int]:
    lookup = {name: idx for idx, name in enumerate(file_bands)}
    missing = [b for b in wanted if b not in lookup]
    if missing:
        raise ValueError(f"Requested band(s) missing from power file: {missing}")
    return [lookup[b] for b in wanted]


def _subject_log10_center(
    meg_layout: DerivativeLayout,
    *,
    subject: str,
    stream: str,
    variant: str | None,
    band_idx: list[int],
    cortex_mask: np.ndarray,
    fit_lock: str,
) -> np.ndarray:
    """Participant's whole-epoch log10 power centre on ``fit_lock``, shape (n_bands, n_cortex)."""
    power_path = require_file(
        meg_layout.band_power(
            subject=subject, stream=stream, lock=fit_lock, space=PARCELLATION, variant=variant
        ),
        purpose=f"{subject} {stream} {fit_lock} band power",
    )
    b_slc = _contiguous_slice(band_idx)
    c_slc = _contiguous_slice(cortex_mask)
    with h5py.File(power_path, "r") as handle:
        power = handle["power"]
        n_trials = power.shape[0]
        total = np.zeros((len(band_idx), int(cortex_mask.sum())), dtype=np.float64)
        count = np.zeros_like(total)
        for start in range(0, n_trials, TRIAL_BLOCK):
            stop = min(start + TRIAL_BLOCK, n_trials)
            block = _read_power_block(
                power,
                start,
                stop,
                band_idx=band_idx,
                band_slice=b_slc,
                cortex_mask=cortex_mask,
                cortex_slice=c_slc,
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                logged = np.log10(block.astype(np.float64, copy=False))
            fin = np.isfinite(logged)
            total += np.where(fin, logged, 0.0).sum(axis=(0, -1))
            count += fin.sum(axis=(0, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return total / count


def _subject_run_baselines(
    meg_layout: DerivativeLayout,
    run_layout: StateSpaceLayout,
    *,
    subject: str,
    stream: str,
    variant: str | None,
    band_idx: list[int],
    cortex_mask: np.ndarray,
    all_sources: Sequence[str],
    file_bands: Sequence[str],
) -> tuple[dict[tuple[str, str], np.ndarray], list[dict[str, Any]], Path]:
    """Per-run linear reference ``B_run`` and mean log10 power over ``[-0.5, -0.2] s`` before go.

    A run is uniquely identified by ``(condition, run)`` in the go-locked trial
    table (Fast run 1 and Slow run 1 are distinct recordings). Computed directly
    from the matching per-trial go-lock power file.
    """
    go_trials_path = require_file(
        run_layout.trial_table(subject=subject, lock="go"),
        purpose=f"{subject} go joined trial table (for per-run baseline)",
    )
    go_trials = pd.read_csv(go_trials_path, sep="\t", low_memory=False)
    go_path = require_file(
        meg_layout.band_power(
            subject=subject, stream=stream, lock="go", space=PARCELLATION, variant=variant
        ),
        purpose=f"{subject} {stream} go band power (for per-run baseline)",
    )
    run_keys = _trial_run_keys(go_trials)
    unique_runs = sorted(set(run_keys))
    run_rows = [
        np.flatnonzero([rk == target for rk in run_keys]).astype(int) for target in unique_runs
    ]
    n_runs = len(unique_runs)
    n_bands = len(band_idx)
    n_cortex = int(cortex_mask.sum())

    b_slc = _contiguous_slice(band_idx)
    c_slc = _contiguous_slice(cortex_mask)

    with h5py.File(go_path, "r") as handle:
        if _decode_str(handle["sources"][:]) != list(all_sources):
            raise ValueError(f"{subject} go sources do not match fit lock")
        if _decode_str(handle["bands"][:]) != list(file_bands):
            raise ValueError(f"{subject} go bands do not match fit lock")
        power = handle["power"]
        if power.shape[0] != len(go_trials):
            raise ValueError(
                f"{subject} go power trial count ({power.shape[0]}) != trial table ({len(go_trials)})"
            )
        times = handle["times"][:]
        span = window_mask(times, DB_RUN_BASELINE_S)
        if not np.any(span):
            raise ValueError(
                f"{subject} go times [{times[0]}, {times[-1]}] contain no samples in {DB_RUN_BASELINE_S}"
            )
        t_slc = _contiguous_slice(span)

        lin_sums = np.zeros((n_runs, n_bands, n_cortex), dtype=np.float64)
        lin_cnts = np.zeros((n_runs, n_bands, n_cortex), dtype=np.float64)
        log_sums = np.zeros((n_runs, n_bands, n_cortex), dtype=np.float64)
        log_cnts = np.zeros((n_runs, n_bands, n_cortex), dtype=np.float64)

        for start in range(0, power.shape[0], TRIAL_BLOCK):
            stop = min(start + TRIAL_BLOCK, power.shape[0])
            raw_blk = _read_power_block(
                power,
                start,
                stop,
                band_idx=band_idx,
                band_slice=b_slc,
                cortex_mask=cortex_mask,
                cortex_slice=c_slc,
                time_mask=span,
                time_slice=t_slc,
            )
            arr = np.asarray(raw_blk, dtype=np.float64)
            fin_lin = np.isfinite(arr)
            clean_lin = np.where(fin_lin, arr, 0.0)

            with np.errstate(divide="ignore", invalid="ignore"):
                logged = np.log10(arr)
            fin_log = np.isfinite(logged)
            clean_log = np.where(fin_log, logged, 0.0)

            for r_pos, rows in enumerate(run_rows):
                lo = int(np.searchsorted(rows, start, side="left"))
                hi = int(np.searchsorted(rows, stop, side="left"))
                if hi > lo:
                    loc = rows[lo:hi] - start
                    lin_sums[r_pos] += clean_lin[loc].sum(axis=(0, -1))
                    lin_cnts[r_pos] += fin_lin[loc].sum(axis=(0, -1))
                    log_sums[r_pos] += clean_log[loc].sum(axis=(0, -1))
                    log_cnts[r_pos] += fin_log[loc].sum(axis=(0, -1))

    with np.errstate(divide="ignore", invalid="ignore"):
        b_run_all = lin_sums / lin_cnts
        mean_log10_all = log_sums / log_cnts

    b_run_by_key: dict[tuple[str, str], np.ndarray] = {}
    records: list[dict[str, Any]] = []
    for r_pos, rk in enumerate(unique_runs):
        b_run_by_key[rk] = b_run_all[r_pos]
        records.append(
            {
                "subject": subject,
                "condition": rk[0],
                "run": rk[1],
                "n_go_trials": int(run_rows[r_pos].size),
                "b_run_linear": b_run_all[r_pos],
                "mean_log10_power": mean_log10_all[r_pos],
            }
        )
    return b_run_by_key, records, go_path


def _subject_go_baselines(
    meg_layout: DerivativeLayout,
    run_layout: StateSpaceLayout,
    *,
    subject: str,
    stream: str,
    variant: str | None,
    band_idx: list[int],
    cortex_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Per-trial linear go baseline power ``[-0.2, 0.0] s`` keyed by ``trial_id`` (``db_trial``)."""
    go_trials = pd.read_csv(run_layout.trial_table(subject=subject, lock="go"), sep="\t", low_memory=False)
    go_path = require_file(
        meg_layout.band_power(
            subject=subject, stream=stream, lock="go", space=PARCELLATION, variant=variant
        ),
        purpose=f"{subject} {stream} go band power (for db_trial baseline)",
    )
    b_slc = _contiguous_slice(band_idx)
    c_slc = _contiguous_slice(cortex_mask)
    with h5py.File(go_path, "r") as handle:
        power = handle["power"]
        times = handle["times"][:]
        span = window_mask(times, DB_TRIAL_BASELINE_S)
        t_slc = _contiguous_slice(span)
        chunks = []
        for start in range(0, power.shape[0], TRIAL_BLOCK):
            stop = min(start + TRIAL_BLOCK, power.shape[0])
            block = _read_power_block(
                power,
                start,
                stop,
                band_idx=band_idx,
                band_slice=b_slc,
                cortex_mask=cortex_mask,
                cortex_slice=c_slc,
                time_mask=span,
                time_slice=t_slc,
            )
            arr = block.astype(np.float64, copy=False)
            fin = np.isfinite(arr)
            denom = fin.sum(axis=-1)
            with np.errstate(divide="ignore", invalid="ignore"):
                chunks.append(np.where(fin, arr, 0.0).sum(axis=-1) / denom)
        base = np.concatenate(chunks, axis=0)
    return {tid: base[i] for i, tid in enumerate(go_trials["trial_id"].astype(str))}


def _transform_power_block(
    linear_block: np.ndarray,
    *,
    measure: str,
    log10_center: np.ndarray | None,
    trial_ids: Sequence[str],
    go_baselines: Mapping[str, np.ndarray] | None,
    run_keys: Sequence[tuple[str, str]] | None = None,
    run_baselines: Mapping[tuple[str, str], np.ndarray] | None = None,
) -> np.ndarray:
    """Transform ``(n_blk, n_bands, n_cortex, n_times)`` linear power under ``measure``."""
    logged = np.array(linear_block, dtype=np.float64, copy=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.log10(logged, out=logged)
    if measure == "db_run":
        if run_baselines is None or run_keys is None:
            raise ValueError("measure='db_run' requires run_baselines and run_keys")
        missing = sorted({rk for rk in run_keys if rk not in run_baselines})
        if missing:
            raise ValueError(f"Missing go-lock B_run baseline for run(s): {missing}")
        base = np.stack([run_baselines[rk] for rk in run_keys], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            logged -= np.log10(base)[..., None]
        logged *= 10.0
        return logged
    if measure == "log10":
        if log10_center is None:
            raise ValueError("measure='log10' requires log10_center")
        logged -= log10_center[None, :, :, None]
        return logged
    if measure == "db_trial":
        if go_baselines is None:
            raise ValueError("measure='db_trial' requires go_baselines")
        base = np.full(linear_block.shape[:3], np.nan, dtype=np.float64)
        for i, tid in enumerate(trial_ids):
            if tid in go_baselines:
                base[i] = go_baselines[tid]
        with np.errstate(divide="ignore", invalid="ignore"):
            logged -= np.log10(base)[..., None]
        logged *= 10.0
        return logged
    raise ValueError(f"Unsupported measure: {measure!r}")


def _accumulate_block_into_sums(
    trans: np.ndarray,
    start: int,
    stop: int,
    group_rows: Sequence[np.ndarray],
    sums: np.ndarray,
    counts: np.ndarray,
) -> None:
    """Accumulate one transformed trial block ``(n_blk, n_bands, n_cortex, n_times)`` into group sums."""
    fin = np.isfinite(trans)
    clean = np.where(fin, trans, 0.0)
    for g_pos, rows in enumerate(group_rows):
        if rows.size == 0:
            continue
        lo = int(np.searchsorted(rows, start, side="left"))
        hi = int(np.searchsorted(rows, stop, side="left"))
        if hi > lo:
            loc = rows[lo:hi] - start
            sums[:, g_pos] += clean[loc].sum(axis=0)
            counts[:, g_pos] += fin[loc].sum(axis=0)


def _accumulate_group_means(
    power_ds: h5py.Dataset,
    *,
    band_idx: list[int],
    cortex_mask: np.ndarray,
    time_mask: np.ndarray | None,
    groups: Mapping[str, np.ndarray],
    trial_ids: Sequence[str],
    measure: str,
    log10_center: np.ndarray | None,
    go_baselines: Mapping[str, np.ndarray] | None,
    run_keys: Sequence[tuple[str, str]] | None = None,
    run_baselines: Mapping[tuple[str, str], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream ``power_ds`` in trial blocks to compute group means ``(n_bands, n_groups, n_times, n_cortex)``."""
    n_trials = power_ds.shape[0]
    n_bands = len(band_idx)
    n_cortex = int(cortex_mask.sum())
    n_times = int(time_mask.sum()) if time_mask is not None else int(power_ds.shape[-1])
    group_names = list(groups)
    n_groups = len(group_names)

    group_rows = [np.sort(np.asarray(groups[g_name], dtype=int)) for g_name in group_names]
    counts_trials = np.array([rows.size for rows in group_rows], dtype=np.int32)
    b_slc = _contiguous_slice(band_idx)
    c_slc = _contiguous_slice(cortex_mask)
    t_slc = _contiguous_slice(time_mask) if time_mask is not None else None

    sums = np.zeros((n_bands, n_groups, n_cortex, n_times), dtype=np.float64)
    counts = np.zeros((n_bands, n_groups, n_cortex, n_times), dtype=np.float64)

    for start in range(0, n_trials, TRIAL_BLOCK):
        stop = min(start + TRIAL_BLOCK, n_trials)
        has_any = any(
            int(np.searchsorted(rows, stop, side="left")) > int(np.searchsorted(rows, start, side="left"))
            for rows in group_rows
            if rows.size
        )
        if not has_any:
            continue
        raw_blk = _read_power_block(
            power_ds,
            start,
            stop,
            band_idx=band_idx,
            band_slice=b_slc,
            cortex_mask=cortex_mask,
            cortex_slice=c_slc,
            time_mask=time_mask,
            time_slice=t_slc,
        )
        trans = _transform_power_block(
            raw_blk,
            measure=measure,
            log10_center=log10_center,
            trial_ids=trial_ids[start:stop],
            go_baselines=go_baselines,
            run_keys=run_keys[start:stop] if run_keys is not None else None,
            run_baselines=run_baselines,
        )
        _accumulate_block_into_sums(trans, start, stop, group_rows, sums, counts)

    with np.errstate(divide="ignore", invalid="ignore"):
        means = sums / counts
    # Transpose to (n_bands, n_groups, n_times, n_cortex).
    return np.swapaxes(means, 2, 3), counts_trials


def _pass1_subject_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Read one subject's fit-lock power file and accumulate condition means."""
    subject = task["subject"]
    config: StateSpaceConfig = task["config"]
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)
    variant = config.source_variant
    band_idx = task["band_idx"]
    cortex_mask = task["cortex_mask"]
    all_sources = task["all_sources"]
    file_bands = task["file_bands"]
    fit_full_times = task["fit_full_times"]
    fit_crop = task["fit_crop"]
    first_subject = task["first_subject"]

    trials_path = require_file(
        run_layout.trial_table(subject=subject, lock=config.fit_lock),
        purpose=f"{subject} {config.fit_lock} joined trial table; run `state-space trial-tables` first",
    )
    trials = pd.read_csv(trials_path, sep="\t", low_memory=False)
    groups = build_condition_groups(trials, config.condition_set)
    empty = [g for g, rows in groups.items() if rows.size == 0]
    if empty:
        raise ValueError(
            f"{subject} {config.stream} {config.fit_lock}: empty fit group(s) {empty}"
        )

    # Always compute the per-run pre-go (-0.5 to -0.2 s) baseline & tonic table when go exists
    # (required for db_run; also persisted in Step 2 for the run-level tonic test).
    go_power_path = meg_layout.band_power(
        subject=subject, stream=config.stream, lock="go", space=PARCELLATION, variant=variant
    )
    go_trials_path = run_layout.trial_table(subject=subject, lock="go")
    extra_inputs: list[Path] = []
    if config.measure == "db_run" or (go_power_path.is_file() and go_trials_path.is_file()):
        run_baselines, run_records, used_go_path = _subject_run_baselines(
            meg_layout,
            run_layout,
            subject=subject,
            stream=config.stream,
            variant=variant,
            band_idx=band_idx,
            cortex_mask=cortex_mask,
            all_sources=all_sources,
            file_bands=file_bands,
        )
        extra_inputs.append(used_go_path)
    else:
        run_baselines, run_records = None, []

    log10_center = (
        _subject_log10_center(
            meg_layout,
            subject=subject,
            stream=config.stream,
            variant=variant,
            band_idx=band_idx,
            cortex_mask=cortex_mask,
            fit_lock=config.fit_lock,
        )
        if config.measure == "log10"
        else None
    )
    go_base = (
        _subject_go_baselines(
            meg_layout,
            run_layout,
            subject=subject,
            stream=config.stream,
            variant=variant,
            band_idx=band_idx,
            cortex_mask=cortex_mask,
        )
        if config.measure == "db_trial"
        else None
    )
    run_keys = _trial_run_keys(trials) if config.measure == "db_run" else None

    power_path = require_file(
        meg_layout.band_power(
            subject=subject,
            stream=config.stream,
            lock=config.fit_lock,
            space=PARCELLATION,
            variant=variant,
        ),
        purpose=f"{subject} {config.stream} {config.fit_lock} band power",
    )
    with h5py.File(power_path, "r") as handle:
        if _decode_str(handle["sources"][:]) != all_sources:
            raise ValueError(f"{subject} {config.fit_lock} sources do not match {first_subject}")
        if _decode_str(handle["bands"][:]) != file_bands:
            raise ValueError(f"{subject} {config.fit_lock} bands do not match {first_subject}")
        subj_times = handle["times"][:]
        if subj_times.shape != fit_full_times.shape or not np.allclose(
            subj_times, fit_full_times, atol=1e-9
        ):
            raise ValueError(f"{subject} {config.fit_lock} times do not match {first_subject}")
        if handle["power"].shape[0] != len(trials):
            raise ValueError(
                f"{subject} {config.fit_lock} power trial count ({handle['power'].shape[0]}) "
                f"!= trial table ({len(trials)})"
            )
        subj_means, subj_counts = _accumulate_group_means(
            handle["power"],
            band_idx=band_idx,
            cortex_mask=cortex_mask,
            time_mask=fit_crop,
            groups=groups,
            trial_ids=trials["trial_id"].astype(str).tolist(),
            measure=config.measure,
            log10_center=log10_center,
            go_baselines=go_base,
            run_keys=run_keys,
            run_baselines=run_baselines,
        )
    return {
        "subject": subject,
        "group_names": list(groups),
        "means": subj_means.astype(np.float32),
        "counts": subj_counts,
        "log10_center": log10_center,
        "go_baselines": go_base,
        "run_baselines": run_baselines,
        "run_records": run_records,
        "inputs": [trials_path, power_path, *extra_inputs],
    }


def _fit_band_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Run PCA fit, LOO stability, and split-half replication for one band."""
    clean_means = task["clean_means"]
    config: StateSpaceConfig = task["config"]
    n_subjects = clean_means.shape[0]
    reducer, summary = fit_pca(
        clean_means,
        fit_matrix=config.fit_matrix,
        n_components=config.n_components,
    )
    loo_res = loo_stability(
        clean_means,
        summary["components"],
        fit_matrix=config.fit_matrix,
        top_k=config.top_k_check,
        median_min=config.loo_median_min,
        min_min=config.loo_min_min,
    )
    if config.split_half_n > 0 and n_subjects >= 4:
        sh_res = split_half_replication(
            clean_means,
            fit_matrix=config.fit_matrix,
            top_k=config.top_k_check,
            n_splits=config.split_half_n,
            seed=config.split_half_seed,
        )
    else:
        k_chk = min(config.top_k_check, summary["components"].shape[0])
        sh_res = {
            "splits": np.empty((0, n_subjects), dtype=np.int32),
            "abs_cosines": np.empty((0, k_chk), dtype=np.float64),
            "matched_indices": np.empty((0, k_chk), dtype=np.int32),
            "rank_shifts": np.empty((0, k_chk), dtype=np.int32),
            "median_abs_cos": np.full(k_chk, np.nan),
            "q05_abs_cos": np.full(k_chk, np.nan),
            "min_abs_cos": np.full(k_chk, np.nan),
        }
    return {"reducer": reducer, "summary": summary, "loo": loo_res, "split_half": sh_res}


def _pass2_subject_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Stream one subject/lock power file, write single-trial scores, and return projected means."""
    s_idx = task["s_idx"]
    subject = task["subject"]
    lock = task["lock"]
    config: StateSpaceConfig = task["config"]
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)
    bands = task["bands"]
    band_idx = task["band_idx"]
    cortex_mask = task["cortex_mask"]
    all_sources = task["all_sources"]
    lock_times = task["lock_times"]
    first_subject = task["first_subject"]
    keep_regions_by_band = task["keep_regions_by_band"]
    components_by_band = task["components_by_band"]
    means_by_band = task["means_by_band"]
    k_single = task["k_single"]
    log10_center = task["log10_center"]
    go_base = task["go_baselines"]
    run_baselines = task["run_baselines"]

    n_bands = len(bands)
    n_t = lock_times.size
    has_quintiles = lock in ("go", "enter")

    trials = pd.read_csv(
        run_layout.trial_table(subject=subject, lock=lock), sep="\t", low_memory=False
    )
    tids = trials["trial_id"].astype(str).tolist()
    run_keys = _trial_run_keys(trials) if config.measure == "db_run" else None
    n_trials = len(trials)

    groups_fit = build_condition_groups(trials, config.condition_set)
    groups_12 = build_condition_groups(trials, "12classes")
    if has_quintiles:
        _, q_groups = _band_power_groups(trials)
        quintile_names = list(q_groups)
        q_dt = [
            float(trials.loc[rows, "dt_ms"].mean()) if rows.size else float("nan")
            for rows in q_groups.values()
        ]
    else:
        q_groups = {}
        quintile_names = []
        q_dt = []
    err_groups = build_error_groups(trials)
    class12_names = list(groups_12)
    err_ev_names = list(err_groups["by_evidence_side"])
    err_ch_names = list(err_groups["by_chosen_side"])

    combined_groups: dict[str, np.ndarray] = {}
    for k, v in groups_fit.items():
        combined_groups[f"fit::{k}"] = v
    for k, v in groups_12.items():
        combined_groups[f"c12::{k}"] = v
    for k, v in err_groups["by_evidence_side"].items():
        combined_groups[f"errev::{k}"] = v
    for k, v in err_groups["by_chosen_side"].items():
        combined_groups[f"errch::{k}"] = v
    for k, v in q_groups.items():
        combined_groups[f"q::{k}"] = v

    group_keys = list(combined_groups)
    group_rows = [np.sort(np.asarray(combined_groups[g_key], dtype=int)) for g_key in group_keys]
    g_counts = np.array([rows.size for rows in group_rows], dtype=np.int32)

    power_path = require_file(
        meg_layout.band_power(
            subject=subject,
            stream=config.stream,
            lock=lock,
            space=PARCELLATION,
            variant=config.source_variant,
        ),
        purpose=f"{subject} {config.stream} {lock} band power",
    )
    st_path = run_layout.pca_single_trials(subject=subject, lock=lock)
    st_path.parent.mkdir(parents=True, exist_ok=True)

    b_slc = _contiguous_slice(band_idx)
    c_slc = _contiguous_slice(cortex_mask)
    n_cortex = int(cortex_mask.sum())
    sums = np.zeros((n_bands, len(group_keys), n_cortex, n_t), dtype=np.float64)
    cnts = np.zeros((n_bands, len(group_keys), n_cortex, n_t), dtype=np.float64)
    comp_single_by_band = [c[:k_single] for c in components_by_band]

    with h5py.File(power_path, "r") as src, h5py.File(st_path, "w") as dst:
        src_times = src["times"][:]
        if src_times.shape != lock_times.shape or not np.allclose(
            src_times, lock_times, atol=1e-9
        ):
            raise ValueError(f"{subject} {lock} times do not match {first_subject}")
        if _decode_str(src["sources"][:]) != all_sources:
            raise ValueError(f"{subject} {lock} sources do not match {first_subject}")
        power_ds = src["power"]
        if power_ds.shape[0] != n_trials:
            raise ValueError(
                f"{subject} {lock} power trial count ({power_ds.shape[0]}) != trial table ({n_trials})"
            )
        st_ds = dst.create_dataset(
            "scores",
            shape=(n_bands, n_trials, n_t, k_single),
            dtype="float32",
            chunks=(1, min(n_trials, 32), n_t, k_single),
        )
        dst.create_dataset("bands", data=np.array(bands, dtype="S"))
        dst.create_dataset("times", data=lock_times)
        dst.create_dataset("trial_id", data=np.array(tids, dtype="S"))
        dst.attrs.update(
            {"subject": subject, "lock": lock, "stream": config.stream, "n_components": k_single}
        )

        for start in range(0, n_trials, TRIAL_BLOCK):
            stop = min(start + TRIAL_BLOCK, n_trials)
            raw_blk = _read_power_block(
                power_ds,
                start,
                stop,
                band_idx=band_idx,
                band_slice=b_slc,
                cortex_mask=cortex_mask,
                cortex_slice=c_slc,
            )
            trans = _transform_power_block(
                raw_blk,
                measure=config.measure,
                log10_center=log10_center,
                trial_ids=tids[start:stop],
                go_baselines=go_base,
                run_keys=run_keys[start:stop] if run_keys is not None else None,
                run_baselines=run_baselines,
            )
            for b_pos in range(n_bands):
                keep = keep_regions_by_band[b_pos]
                blk_b = np.swapaxes(trans[:, b_pos][:, keep, :], 1, 2).astype(np.float32)
                st_ds[b_pos, start:stop] = project_centered(
                    blk_b, comp_single_by_band[b_pos], means_by_band[b_pos]
                )

            _accumulate_block_into_sums(trans, start, stop, group_rows, sums, cnts)

    with np.errstate(divide="ignore", invalid="ignore"):
        g_means = np.swapaxes(sums / cnts, 2, 3)

    idx_fit_end = len(groups_fit)
    idx_c12_end = idx_fit_end + len(groups_12)
    idx_ev_end = idx_c12_end + len(err_ev_names)
    idx_ch_end = idx_ev_end + len(err_ch_names)

    band_results = []
    for b_pos in range(n_bands):
        keep = keep_regions_by_band[b_pos]
        comp = components_by_band[b_pos]
        mean = means_by_band[b_pos]
        fit_g = g_means[b_pos, :idx_fit_end][..., keep]
        fit_p = project_centered(fit_g, comp, mean).astype(np.float32)
        c12_p = project_centered(
            g_means[b_pos, idx_fit_end:idx_c12_end][..., keep], comp, mean
        ).astype(np.float32)
        ev_p = project_centered(
            g_means[b_pos, idx_c12_end:idx_ev_end][..., keep], comp, mean
        ).astype(np.float32)
        ch_p = project_centered(
            g_means[b_pos, idx_ev_end:idx_ch_end][..., keep], comp, mean
        ).astype(np.float32)
        q_p = (
            project_centered(g_means[b_pos, idx_ch_end:][..., keep], comp, mean).astype(np.float32)
            if has_quintiles
            else None
        )
        band_results.append(
            {
                "fit_g": fit_g.astype(np.float32),
                "fit_p": fit_p,
                "c12_p": c12_p,
                "ev_p": ev_p,
                "ch_p": ch_p,
                "q_p": q_p,
            }
        )

    return {
        "s_idx": s_idx,
        "st_path": st_path,
        "g_counts": g_counts,
        "idx_bounds": (idx_fit_end, idx_c12_end, idx_ev_end, idx_ch_end),
        "class12_names": class12_names,
        "err_ev_names": err_ev_names,
        "err_ch_names": err_ch_names,
        "quintile_names": quintile_names,
        "q_dt": q_dt,
        "band_results": band_results,
    }


def fit_state_space_pca(
    config: StateSpaceConfig,
    *,
    config_path: str | Path | None = None,
) -> WorkflowResult:
    """Step 2: fit shared press-locked PCA, project all locks/splits, run replication checks."""
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    git_at_start = _collect_git_info()
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)
    variant = config.source_variant
    subjects = _discover_subjects(config, meg_layout)
    n_subjects = len(subjects)
    bands = list(config.bands)
    n_bands = len(bands)

    # Inspect first subject's fit-lock power file for cortical mask, band indices, and times.
    first_path = require_file(
        meg_layout.band_power(
            subject=subjects[0],
            stream=config.stream,
            lock=config.fit_lock,
            space=PARCELLATION,
            variant=variant,
        ),
        purpose=f"{subjects[0]} {config.stream} {config.fit_lock} band power",
    )
    with h5py.File(first_path, "r") as handle:
        all_sources = _decode_str(handle["sources"][:])
        file_bands = _decode_str(handle["bands"][:])
        fit_full_times = handle["times"][:]
    cortex_mask = ~np.isin(all_sources, VOLUME_LABELS)
    cortex_sources = np.array(all_sources)[cortex_mask]
    band_idx = _band_indices(file_bands, bands)
    fit_crop = window_mask(fit_full_times, config.fit_window_s)
    fit_times = fit_full_times[fit_crop]

    # Pass 1: accumulate per-subject fit-lock group means & cache baseline references.
    log10_centers: dict[str, np.ndarray | None] = {}
    go_baselines: dict[str, dict[str, np.ndarray] | None] = {}
    run_baselines: dict[str, dict[tuple[str, str], np.ndarray] | None] = {}
    all_run_records: list[dict[str, Any]] = []
    fit_group_names: list[str] | None = None
    fit_means_list: list[np.ndarray] = []
    fit_counts_list: list[np.ndarray] = []
    inputs: list[Path] = []

    p1_tasks = [
        {
            "subject": subject,
            "config": config,
            "band_idx": band_idx,
            "cortex_mask": cortex_mask,
            "all_sources": all_sources,
            "file_bands": file_bands,
            "fit_full_times": fit_full_times,
            "fit_crop": fit_crop,
            "first_subject": subjects[0],
        }
        for subject in subjects
    ]
    n_p1 = _n_workers(len(p1_tasks), cap=6)
    print(
        f"[pca] pass1: reading {n_subjects} subjects ({config.fit_lock}) with {n_p1} worker(s)",
        file=sys.stderr,
        flush=True,
    )
    if n_p1 > 1:
        with ProcessPoolExecutor(
            max_workers=n_p1, mp_context=_mp_context(), initializer=_init_worker
        ) as pool:
            p1_results = list(pool.map(_pass1_subject_worker, p1_tasks))
    else:
        p1_results = [_pass1_subject_worker(t) for t in p1_tasks]

    for res in p1_results:
        subj = res["subject"]
        if fit_group_names is None:
            fit_group_names = res["group_names"]
        elif res["group_names"] != fit_group_names:
            raise ValueError(
                f"{subj} fit groups {res['group_names']} disagree with {fit_group_names}"
            )
        log10_centers[subj] = res["log10_center"]
        go_baselines[subj] = res["go_baselines"]
        run_baselines[subj] = res["run_baselines"]
        all_run_records.extend(res["run_records"])
        fit_means_list.append(res["means"])
        fit_counts_list.append(res["counts"])
        inputs.extend(res["inputs"])

    if fit_group_names is None:
        raise ValueError("No participants were processed during PCA pass 1")

    # Shape: (n_bands, n_subjects, n_groups, n_fit_times, n_cortex)
    fit_means_all = np.stack(fit_means_list, axis=1)
    fit_counts_all = np.stack(fit_counts_list, axis=0)

    # Drop any cortical region with a non-finite entry in any participant/group/time.
    keep_regions_by_band: list[np.ndarray] = []
    band_tasks: list[dict[str, Any]] = []
    for b_pos in range(n_bands):
        band_means = fit_means_all[b_pos]
        # Classify all-NaN empty regions (allowed, dropped cleanly) vs sparse time-sample NaNs (error).
        finite_mask = np.isfinite(band_means)
        any_finite = finite_mask.any(axis=2)  # (n_sub, n_groups, n_cortex)
        all_finite = finite_mask.all(axis=2)  # (n_sub, n_groups, n_cortex)
        sparse_nan = any_finite & ~all_finite
        if np.any(sparse_nan):
            s_i, g_i, r_i = np.argwhere(sparse_nan)[0]
            n_bad = int((~finite_mask[s_i, g_i, :, r_i]).sum())
            raise ValueError(
                f"Band {bands[b_pos]!r} has sparse time-sample NaN(s) ({n_bad} samples) "
                f"in subject={subjects[int(s_i)]!r}, group={fit_group_names[int(g_i)]!r}, "
                f"region={cortex_sources[int(r_i)]!r}"
            )
        keep = all_finite.all(axis=(0, 1))
        if not np.any(keep):
            raise ValueError(f"Band {bands[b_pos]!r}: no finite cortical regions")
        keep_regions_by_band.append(keep)
        band_tasks.append({"clean_means": band_means[..., keep].copy(), "config": config})

    del fit_means_list, fit_means_all

    n_fb = _n_workers(n_bands, cap=5)
    print(
        f"[pca] fit+replication: {n_bands} bands (LOO + {config.split_half_n} split-halves) "
        f"with {n_fb} worker(s) [elapsed={time.perf_counter() - t0:.1f}s]",
        file=sys.stderr,
        flush=True,
    )
    if n_fb > 1:
        with ProcessPoolExecutor(
            max_workers=n_fb, mp_context=_mp_context(), initializer=_init_worker
        ) as pool:
            fit_band_res = list(pool.map(_fit_band_worker, band_tasks))
    else:
        fit_band_res = [_fit_band_worker(t) for t in band_tasks]
    del band_tasks

    reducers = [r["reducer"] for r in fit_band_res]
    fit_summaries = [r["summary"] for r in fit_band_res]
    loo_results = [r["loo"] for r in fit_band_res]
    sh_results = [r["split_half"] for r in fit_band_res]

    # Write run-level pre-go baseline & tonic Fast/Slow table (Step 2 output).
    outputs: list[Path] = []
    runs_below_10: list[dict[str, Any]] = []
    if all_run_records:
        rb_h5 = run_layout.pca_run_baselines()
        rb_h5.parent.mkdir(parents=True, exist_ok=True)
        r_subjects = [r["subject"] for r in all_run_records]
        r_conds = [r["condition"] for r in all_run_records]
        r_runs = [r["run"] for r in all_run_records]
        r_counts = np.array([r["n_go_trials"] for r in all_run_records], dtype=np.int32)
        r_b_lin = np.stack([r["b_run_linear"] for r in all_run_records], axis=0)
        r_mean_log10 = np.stack([r["mean_log10_power"] for r in all_run_records], axis=0)
        with h5py.File(rb_h5, "w") as handle:
            handle.create_dataset("subject", data=np.array(r_subjects, dtype="S"))
            handle.create_dataset("condition", data=np.array(r_conds, dtype="S"))
            handle.create_dataset("run", data=np.array(r_runs, dtype="S"))
            handle.create_dataset("n_go_trials", data=r_counts)
            handle.create_dataset("bands", data=np.array(bands, dtype="S"))
            handle.create_dataset("sources", data=np.array(cortex_sources, dtype="S"))
            handle.create_dataset("b_run_linear", data=r_b_lin)
            handle.create_dataset("mean_log10_power", data=r_mean_log10)
            handle.attrs.update(
                {
                    "stream": config.stream,
                    "source_method": config.source_method,
                    "space": PARCELLATION,
                    "baseline_window_s": list(DB_RUN_BASELINE_S),
                    "min_trials_flag": int(RUN_BASELINE_MIN_TRIALS),
                }
            )
        outputs.append(rb_h5)

        rb_counts_df = pd.DataFrame(
            [
                {
                    "subject": r["subject"],
                    "stream": config.stream,
                    "source_method": config.source_method,
                    "condition": r["condition"],
                    "run": r["run"],
                    "n_go_trials": int(r["n_go_trials"]),
                    "below_10_trials": bool(int(r["n_go_trials"]) < RUN_BASELINE_MIN_TRIALS),
                }
                for r in all_run_records
            ]
        )
        rb_tsv = run_layout.pca_run_baseline_counts()
        rb_counts_df.to_csv(rb_tsv, sep="\t", index=False)
        outputs.append(rb_tsv)
        runs_below_10 = [
            {
                "subject": row["subject"],
                "condition": row["condition"],
                "run": row["run"],
                "n_go_trials": int(row["n_go_trials"]),
            }
            for row in rb_counts_df.loc[rb_counts_df["below_10_trials"]].to_dict("records")
        ]

    # Write each band's basis & replication HDF5 immediately after fitting so Pass 2
    # streams projections directly into pre-allocated HDF5 datasets (low RAM).
    summary_rows: list[dict[str, Any]] = []
    for b_pos, band in enumerate(bands):
        keep = keep_regions_by_band[b_pos]
        kept_sources = cortex_sources[keep]
        dropped_sources = cortex_sources[~keep]
        summary = fit_summaries[b_pos]
        loo_res = loo_results[b_pos]
        sh_res = sh_results[b_pos]

        pca_path = run_layout.pca_band(band=band)
        pca_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(pca_path, "w") as handle:
            handle.create_dataset("components", data=summary["components"])
            handle.create_dataset("mean", data=summary["mean"])
            handle.create_dataset("explained_variance_ratio", data=summary["explained_variance_ratio"])
            handle.create_dataset("explained_variance", data=summary["explained_variance"])
            handle.create_dataset("participation_ratio", data=float(summary["participation_ratio"]))
            handle.create_dataset("reconstruction_error", data=summary["reconstruction_error"])
            handle.create_dataset("fit_counts", data=fit_counts_all)
            handle.create_dataset("subjects", data=np.array(subjects, dtype="S"))
            handle.create_dataset("fit_groups", data=np.array(fit_group_names, dtype="S"))
            handle.create_dataset("sources", data=np.array(kept_sources, dtype="S"))
            handle.create_dataset("dropped_sources", data=np.array(dropped_sources, dtype="S"))
            handle.create_dataset("fit_times", data=fit_times)
            handle.attrs.update(
                {
                    "band": band,
                    "stream": config.stream,
                    "source_method": config.source_method,
                    "fit_lock": config.fit_lock,
                    "fit_matrix": config.fit_matrix,
                    "condition_set": config.condition_set,
                    "measure": config.measure,
                    "projection": "centred",
                    "n_regions": int(kept_sources.size),
                    "n_components": int(summary["components"].shape[0]),
                }
            )
        outputs.append(pca_path)

        rep_path = run_layout.pca_replication(band=band)
        with h5py.File(rep_path, "w") as handle:
            loo_grp = handle.create_group("loo")
            for k, v in loo_res.items():
                loo_grp.create_dataset(k, data=v)
            sh_grp = handle.create_group("split_half")
            for k, v in sh_res.items():
                sh_grp.create_dataset(k, data=v)
            rep_attrs: dict[str, Any] = {
                "band": band,
                "top_k": int(config.top_k_check),
                "loo_median_min": float(config.loo_median_min),
                "loo_min_min": float(config.loo_min_min),
                "split_half_n": int(config.split_half_n),
                "split_half_seed": int(config.split_half_seed),
            }
            if config.split_half_median_min is not None and config.split_half_q05_min is not None:
                rep_attrs["split_half_median_min"] = float(config.split_half_median_min)
                rep_attrs["split_half_q05_min"] = float(config.split_half_q05_min)
            handle.attrs.update(rep_attrs)
        outputs.append(rep_path)

        k_chk = len(loo_res["median_abs_cos"])
        for pc_i in range(k_chk):
            sh_med = float(sh_res["median_abs_cos"][pc_i])
            sh_q05 = float(sh_res["q05_abs_cos"][pc_i])
            sh_min = float(sh_res["min_abs_cos"][pc_i])
            loo_pass = bool(loo_res["passed"][pc_i])
            if (
                config.split_half_median_min is not None
                and config.split_half_q05_min is not None
                and np.isfinite(sh_med)
                and np.isfinite(sh_q05)
            ):
                sh_pass: bool | None = bool(
                    sh_med >= config.split_half_median_min
                    and sh_q05 >= config.split_half_q05_min
                )
                named: bool | None = bool(loo_pass and sh_pass)
            else:
                sh_pass = None
                named = None
            summary_rows.append(
                {
                    "band": band,
                    "component": pc_i + 1,
                    "n_regions": int(kept_sources.size),
                    "n_components_stored": int(summary["components"].shape[0]),
                    "evr": float(summary["explained_variance_ratio"][pc_i]),
                    "participation_ratio": float(summary["participation_ratio"]),
                    "loo_median_abs_cos": float(loo_res["median_abs_cos"][pc_i]),
                    "loo_min_abs_cos": float(loo_res["min_abs_cos"][pc_i]),
                    "loo_n_rank_changed": int(np.sum(loo_res["rank_shifts"][:, pc_i] != 0)),
                    "loo_pass": loo_pass,
                    "split_half_median_abs_cos": sh_med,
                    "split_half_q05_abs_cos": sh_q05,
                    "split_half_min_abs_cos": sh_min,
                    "split_half_pass": sh_pass,
                    "named": named,
                }
            )

    # Pass 2: stream every projected lock one lock and one subject at a time,
    # writing directly into pre-allocated HDF5 datasets in band-<band>_pca.h5
    # and pca/single_trials/sub-*_lock-*_scores.h5.
    project_locks = list(dict.fromkeys([*config.project_locks, config.fit_lock]))
    nan_count_fit_lock: dict[str, int] = {b: 0 for b in bands}

    for lock in project_locks:
        first_lock_path = require_file(
            meg_layout.band_power(
                subject=subjects[0],
                stream=config.stream,
                lock=lock,
                space=PARCELLATION,
                variant=variant,
            ),
            purpose=f"{subjects[0]} {config.stream} {lock} band power",
        )
        with h5py.File(first_lock_path, "r") as handle:
            lock_times = handle["times"][:]
        n_t = lock_times.size
        has_quintiles = lock in ("go", "enter")

        # Derive every group dimension from the first subject's group dictionaries.
        first_trials = pd.read_csv(
            run_layout.trial_table(subject=subjects[0], lock=lock), sep="\t", low_memory=False
        )
        class12_names = list(build_condition_groups(first_trials, "12classes"))
        quintile_names = list(_band_power_groups(first_trials)[1]) if has_quintiles else []
        first_err = build_error_groups(first_trials)
        err_ev_names = list(first_err["by_evidence_side"])
        err_ch_names = list(first_err["by_chosen_side"])

        n_fit_g = len(fit_group_names)
        n_c12 = len(class12_names)
        n_ev = len(err_ev_names)
        n_ch = len(err_ch_names)
        n_q = len(quintile_names)

        # Open band PCA HDF5 handles for streaming appends on this lock.
        pca_handles = [h5py.File(run_layout.pca_band(band=band), "a") for band in bands]
        try:
            lock_groups = []
            grand_sums = []
            grand_ns = []
            for b_pos in range(n_bands):
                n_comp = reducers[b_pos].get_components().shape[0]
                grp = pca_handles[b_pos].create_group(f"projections/{lock}")
                grp.create_dataset("times", data=lock_times)
                grp.create_dataset(
                    "fit_scores",
                    shape=(n_subjects, n_fit_g, n_t, n_comp),
                    dtype="float32",
                    fillvalue=np.nan,
                )
                grp.create_dataset("fit_counts", shape=(n_subjects, n_fit_g), dtype="int32")
                grp.create_dataset(
                    "class12_scores",
                    shape=(n_subjects, n_c12, n_t, n_comp),
                    dtype="float32",
                    fillvalue=np.nan,
                )
                grp.create_dataset("class12_counts", shape=(n_subjects, n_c12), dtype="int32")
                grp.create_dataset(
                    "err_ev_scores",
                    shape=(n_subjects, n_ev, n_t, n_comp),
                    dtype="float32",
                    fillvalue=np.nan,
                )
                grp.create_dataset("err_ev_counts", shape=(n_subjects, n_ev), dtype="int32")
                grp.create_dataset(
                    "err_ch_scores",
                    shape=(n_subjects, n_ch, n_t, n_comp),
                    dtype="float32",
                    fillvalue=np.nan,
                )
                grp.create_dataset("err_ch_counts", shape=(n_subjects, n_ch), dtype="int32")
                if has_quintiles:
                    grp.create_dataset(
                        "quintile_scores",
                        shape=(n_subjects, n_q, n_t, n_comp),
                        dtype="float32",
                        fillvalue=np.nan,
                    )
                    grp.create_dataset("quintile_counts", shape=(n_subjects, n_q), dtype="int32")
                    grp.create_dataset(
                        "quintile_dt_ms", shape=(n_subjects, n_q), dtype="float64", fillvalue=np.nan
                    )
                lock_groups.append(grp)
                n_keep = int(keep_regions_by_band[b_pos].sum())
                grand_sums.append(np.zeros((n_fit_g, n_t, n_keep), dtype=np.float64))
                grand_ns.append(np.zeros((n_fit_g, n_t, n_keep), dtype=np.float64))

            k_single = min(
                config.single_trial_components,
                min(r.get_components().shape[0] for r in reducers),
            )
            components_by_band = [s["components"] for s in fit_summaries]
            means_by_band = [s["mean"] for s in fit_summaries]
            p2_tasks = [
                {
                    "s_idx": s_idx,
                    "subject": subject,
                    "lock": lock,
                    "config": config,
                    "bands": bands,
                    "band_idx": band_idx,
                    "cortex_mask": cortex_mask,
                    "all_sources": all_sources,
                    "lock_times": lock_times,
                    "first_subject": subjects[0],
                    "keep_regions_by_band": keep_regions_by_band,
                    "components_by_band": components_by_band,
                    "means_by_band": means_by_band,
                    "k_single": k_single,
                    "log10_center": log10_centers[subject],
                    "go_baselines": go_baselines[subject],
                    "run_baselines": run_baselines[subject],
                }
                for s_idx, subject in enumerate(subjects)
            ]
            n_p2 = _n_workers(len(p2_tasks), cap=4)
            print(
                f"[pca] pass2 lock={lock}: {n_subjects} subjects with {n_p2} worker(s) "
                f"[elapsed={time.perf_counter() - t0:.1f}s]",
                file=sys.stderr,
                flush=True,
            )

            def _write_subject_lock_result(res: dict[str, Any]) -> None:
                s_idx = res["s_idx"]
                outputs.append(res["st_path"])
                if (
                    res["class12_names"] != class12_names
                    or res["err_ev_names"] != err_ev_names
                    or res["err_ch_names"] != err_ch_names
                    or res["quintile_names"] != quintile_names
                ):
                    raise ValueError(
                        f"Subject {subjects[s_idx]} {lock} group names disagree with {subjects[0]}"
                    )
                g_counts = res["g_counts"]
                idx_fit_end, idx_c12_end, idx_ev_end, idx_ch_end = res["idx_bounds"]
                for b_pos in range(n_bands):
                    grp = lock_groups[b_pos]
                    bres = res["band_results"][b_pos]
                    fit_g = bres["fit_g"].astype(np.float64)
                    fit_p = bres["fit_p"]
                    c12_p = bres["c12_p"]
                    grp["fit_scores"][s_idx] = fit_p
                    grp["fit_counts"][s_idx] = g_counts[:idx_fit_end]
                    if lock == config.fit_lock:
                        nan_count_fit_lock[bands[b_pos]] += int(np.isnan(fit_p).sum())
                    fin_fg = np.isfinite(fit_g)
                    grand_sums[b_pos] += np.where(fin_fg, fit_g, 0.0)
                    grand_ns[b_pos] += fin_fg

                    grp["class12_scores"][s_idx] = c12_p
                    grp["class12_counts"][s_idx] = g_counts[idx_fit_end:idx_c12_end]
                    grp["err_ev_scores"][s_idx] = bres["ev_p"]
                    grp["err_ev_counts"][s_idx] = g_counts[idx_c12_end:idx_ev_end]
                    grp["err_ch_scores"][s_idx] = bres["ch_p"]
                    grp["err_ch_counts"][s_idx] = g_counts[idx_ev_end:idx_ch_end]
                    if has_quintiles:
                        grp["quintile_scores"][s_idx] = bres["q_p"]
                        grp["quintile_counts"][s_idx] = g_counts[idx_ch_end:]
                        grp["quintile_dt_ms"][s_idx] = res["q_dt"]

            if n_p2 > 1:
                with ProcessPoolExecutor(
                    max_workers=n_p2, mp_context=_mp_context(), initializer=_init_worker
                ) as pool:
                    # Process in bounded batches so at most n_p2 subjects' projections sit in RAM.
                    for batch_start in range(0, len(p2_tasks), n_p2):
                        batch = p2_tasks[batch_start : batch_start + n_p2]
                        for res in pool.map(_pass2_subject_worker, batch):
                            _write_subject_lock_result(res)
            else:
                for task in p2_tasks:
                    _write_subject_lock_result(_pass2_subject_worker(task))

            # Finalize lock-level names and projected variance explained.
            for b_pos in range(n_bands):
                grp = lock_groups[b_pos]
                grp.create_dataset("class12_names", data=np.array(class12_names, dtype="S"))
                grp.create_dataset("err_ev_names", data=np.array(err_ev_names, dtype="S"))
                grp.create_dataset("err_ch_names", data=np.array(err_ch_names, dtype="S"))
                if has_quintiles:
                    grp.create_dataset("quintile_names", data=np.array(quintile_names, dtype="S"))
                with np.errstate(divide="ignore", invalid="ignore"):
                    ga_lock = grand_sums[b_pos] / grand_ns[b_pos]
                ve = projected_variance_explained(reducers[b_pos], ga_lock)
                grp.create_dataset("projected_variance_ratio", data=ve["component_variance_ratio"])
                grp.attrs["projected_total_variance_ratio"] = float(ve["total_variance_ratio"])
                grp.attrs["projected_reconstruction_error"] = float(ve["reconstruction_error"])
        finally:
            for handle in pca_handles:
                handle.close()

    summary_df = pd.DataFrame(summary_rows)
    summary_path = run_layout.pca_summary()
    summary_df.to_csv(summary_path, sep="\t", index=False)
    outputs.append(summary_path)

    prov = _write_provenance(
        run_layout,
        step="pca",
        config=config,
        config_path=config_path,
        elapsed_s=time.perf_counter() - t0,
        git_at_start=git_at_start,
        started_utc=started_utc,
        health={
            "n_subjects": n_subjects,
            "bands": bands,
            "project_locks": project_locks,
            "n_regions_by_band": {b: int(k.sum()) for b, k in zip(bands, keep_regions_by_band)},
            "n_components_by_band": {
                b: int(s["components"].shape[0]) for b, s in zip(bands, fit_summaries)
            },
            "nan_count_fit_scores_fit_lock": nan_count_fit_lock,
            "n_runs_total": len(all_run_records),
            "n_runs_below_10_go_trials": len(runs_below_10),
            "runs_below_10_go_trials": runs_below_10,
        },
    )
    outputs.append(prov)
    return WorkflowResult(
        stage="state_space_pca",
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        settings=config.to_dict(),
    )


__all__ = [
    "DB_RUN_BASELINE_S",
    "DB_TRIAL_BASELINE_S",
    "RUN_BASELINE_MIN_TRIALS",
    "fit_state_space_pca",
]
