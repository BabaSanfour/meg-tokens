"""Step 2 workflow: measure transform, group means, PCA fit, replication, projections, run baselines."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import sys
import time
from typing import Any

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
    _band_indices,
    _collect_git_info,
    _discover_subjects,
    _map_tasks,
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


def _require_power_path(
    meg_layout: DerivativeLayout, config: StateSpaceConfig, *, subject: str, lock: str
) -> Path:
    return require_file(
        meg_layout.band_power(
            subject=subject,
            stream=config.stream,
            lock=lock,
            space=PARCELLATION,
            variant=config.source_variant,
        ),
        purpose=f"{subject} {config.stream} {lock} band power",
    )


def _trial_run_keys(trials: pd.DataFrame) -> list[tuple[str, str]]:
    if "condition" not in trials.columns or "run" not in trials.columns:
        raise ValueError("Trial table requires 'condition' and 'run' columns for per-run baselines")
    return [
        (str(cond).strip().lower(), str(run).strip().removesuffix(".0"))
        for cond, run in zip(trials["condition"].tolist(), trials["run"].tolist(), strict=True)
    ]


def _iter_power_blocks(
    power_ds: h5py.Dataset,
    *,
    band_idx: Sequence[int],
    cortex_mask: np.ndarray,
    time_mask: np.ndarray | None = None,
    group_rows: Sequence[np.ndarray] | None = None,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Stream trial blocks using contiguous HDF5 hyperslab slices when possible."""
    # h5py disallows simultaneous fancy indexing on multiple axes, so convert contiguous selectors to slices.
    def _slice(selector: np.ndarray | Sequence[int] | None) -> slice | None:
        if selector is None:
            return None
        arr = np.asarray(selector)
        idx = np.flatnonzero(arr) if arr.dtype == bool else arr.astype(int)
        if idx.size and int(idx[-1]) - int(idx[0]) + 1 == int(idx.size) and np.all(np.diff(idx) == 1):
            return slice(int(idx[0]), int(idx[-1]) + 1)
        return None

    b_slc, c_slc, t_slc = _slice(band_idx), _slice(cortex_mask), _slice(time_mask)
    b_sel = b_slc if b_slc is not None else slice(None)
    c_sel = c_slc if c_slc is not None else slice(None)
    t_sel = t_slc if t_slc is not None else slice(None)
    n_trials = power_ds.shape[0]
    for start in range(0, n_trials, TRIAL_BLOCK):
        stop = min(start + TRIAL_BLOCK, n_trials)
        if group_rows is not None and not any(
            int(np.searchsorted(rows, stop, side="left")) > int(np.searchsorted(rows, start, side="left"))
            for rows in group_rows
            if rows.size
        ):
            continue
        blk = power_ds[start:stop, b_sel, c_sel, t_sel]
        if b_slc is None:
            blk = blk[:, band_idx]
        if c_slc is None:
            blk = blk[:, :, cortex_mask, :]
        if time_mask is not None and t_slc is None:
            blk = blk[..., time_mask]
        yield start, stop, blk


def _validate_power_handle(
    handle: h5py.File,
    *,
    label: str,
    expected_sources: Sequence[str],
    expected_bands: Sequence[str],
    n_trials: int,
    ref_label: str,
    expected_times: np.ndarray | None = None,
) -> h5py.Dataset:
    if handle["sources"].asstr()[:].tolist() != list(expected_sources):
        raise ValueError(f"{label} sources do not match {ref_label}")
    if handle["bands"].asstr()[:].tolist() != list(expected_bands):
        raise ValueError(f"{label} bands do not match {ref_label}")
    if expected_times is not None:
        times = handle["times"][:]
        if times.shape != expected_times.shape or not np.allclose(times, expected_times, atol=1e-9):
            raise ValueError(f"{label} times do not match {ref_label}")
    power = handle["power"]
    if power.shape[0] != n_trials:
        raise ValueError(f"{label} power trial count ({power.shape[0]}) != trial table ({n_trials})")
    return power


def _accumulate_group_means(
    power_ds: h5py.Dataset,
    *,
    band_idx: Sequence[int],
    cortex_mask: np.ndarray,
    time_mask: np.ndarray | None,
    groups: Mapping[str, np.ndarray],
    trial_ids: Sequence[str],
    measure: str,
    baseline_ref: Any,
    run_keys: Sequence[tuple[str, str]] | None = None,
    on_block: Callable[[int, int, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream ``power_ds`` in trial blocks to compute group means ``(n_bands, n_groups, n_times, n_cortex)``."""
    n_bands = len(band_idx)
    n_cortex = int(cortex_mask.sum())
    n_times = int(time_mask.sum()) if time_mask is not None else int(power_ds.shape[-1])
    group_rows = [np.sort(np.asarray(rows, dtype=int)) for rows in groups.values()]
    counts_trials = np.array([rows.size for rows in group_rows], dtype=np.int32)

    sums = np.zeros((n_bands, len(group_rows), n_cortex, n_times), dtype=np.float64)
    counts = np.zeros_like(sums)

    for start, stop, raw_blk in _iter_power_blocks(
        power_ds,
        band_idx=band_idx,
        cortex_mask=cortex_mask,
        time_mask=time_mask,
        group_rows=group_rows if on_block is None else None,
    ):
        trans = np.array(raw_blk, dtype=np.float64, copy=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            np.log10(trans, out=trans)
        if measure == "log10":
            if baseline_ref is None:
                raise ValueError("measure='log10' requires log10_center")
            trans -= baseline_ref[None, :, :, None]
        elif measure in ("db_run", "db_trial"):
            if baseline_ref is None:
                raise ValueError(f"measure={measure!r} requires baseline reference")
            if measure == "db_run":
                if run_keys is None:
                    raise ValueError("measure='db_run' requires run_keys")
                blk_keys = run_keys[start:stop]
                missing = sorted({rk for rk in blk_keys if rk not in baseline_ref})
                if missing:
                    raise ValueError(f"Missing go-lock B_run baseline for run(s): {missing}")
                base = np.stack([baseline_ref[rk] for rk in blk_keys], axis=0)
            else:
                base = np.full(raw_blk.shape[:3], np.nan, dtype=np.float64)
                for i, tid in enumerate(trial_ids[start:stop]):
                    if tid in baseline_ref:
                        base[i] = baseline_ref[tid]
            with np.errstate(divide="ignore", invalid="ignore"):
                trans -= np.log10(base)[..., None]
            trans *= 10.0
        else:
            raise ValueError(f"Unsupported measure: {measure!r}")

        if on_block is not None:
            on_block(start, stop, trans)

        # np.isfinite excludes -inf from log10(0) as well as NaN (np.nansum keeps -inf).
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

    with np.errstate(divide="ignore", invalid="ignore"):
        means = sums / counts
    return np.swapaxes(means, 2, 3), counts_trials


def _lock_projection_groups(
    trials: pd.DataFrame, condition_set: str, *, has_quintiles: bool
) -> tuple[dict[str, dict[str, np.ndarray]], list[float]]:
    """Return ordered ``{split_prefix: {group_name: rows}}`` and quintile mean DTs."""
    err = build_error_groups(trials)
    splits: dict[str, dict[str, np.ndarray]] = {
        "fit": build_condition_groups(trials, condition_set),
        "class12": build_condition_groups(trials, "12classes"),
        "err_ev": err["by_evidence_side"],
        "err_ch": err["by_chosen_side"],
    }
    q_dt: list[float] = []
    if has_quintiles:
        _, q_groups = _band_power_groups(trials)
        splits["quintile"] = q_groups
        q_dt = [
            float(trials.loc[rows, "dt_ms"].mean()) if rows.size else float("nan")
            for rows in q_groups.values()
        ]
    return splits, q_dt


def _pass1_subject_worker(
    subject: str,
    *,
    config: StateSpaceConfig,
    band_idx: list[int],
    cortex_mask: np.ndarray,
    all_sources: list[str],
    file_bands: list[str],
    fit_full_times: np.ndarray,
    fit_crop: np.ndarray,
    first_subject: str,
) -> dict[str, Any]:
    """Read one subject's fit-lock power file and accumulate condition means."""
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)
    variant = config.source_variant

    trials_path = require_file(
        run_layout.trial_table(subject=subject, lock=config.fit_lock),
        purpose=f"{subject} {config.fit_lock} joined trial table; run `state-space trial-tables` first",
    )
    trials = pd.read_csv(trials_path, sep="\t", low_memory=False)
    groups = build_condition_groups(trials, config.condition_set)
    empty = [g for g, rows in groups.items() if rows.size == 0]
    if empty:
        raise ValueError(f"{subject} {config.stream} {config.fit_lock}: empty fit group(s) {empty}")

    # Always compute the per-run pre-go (-0.5 to -0.2 s) baseline & tonic table when go exists
    # (required for db_run; also persisted in Step 2 for the run-level tonic test).
    go_power_path = meg_layout.band_power(
        subject=subject, stream=config.stream, lock="go", space=PARCELLATION, variant=variant
    )
    go_trials_path = run_layout.trial_table(subject=subject, lock="go")
    extra_inputs: list[Path] = []
    run_baselines: dict[tuple[str, str], np.ndarray] | None = None
    run_records: list[dict[str, Any]] = []
    go_base: dict[str, np.ndarray] | None = None
    n_bands, n_cortex = len(band_idx), int(cortex_mask.sum())

    if config.measure in ("db_run", "db_trial") or (go_power_path.is_file() and go_trials_path.is_file()):
        go_trials = pd.read_csv(
            require_file(go_trials_path, purpose=f"{subject} go joined trial table (for per-run baseline)"),
            sep="\t",
            low_memory=False,
        )
        go_path = require_file(
            go_power_path, purpose=f"{subject} {config.stream} go band power (for per-run baseline)"
        )
        go_run_keys = _trial_run_keys(go_trials)
        unique_runs = sorted(set(go_run_keys))
        run_rows = [np.flatnonzero([rk == target for rk in go_run_keys]) for target in unique_runs]
        n_runs = len(unique_runs)

        with h5py.File(go_path, "r") as handle:
            go_power = _validate_power_handle(
                handle,
                label=f"{subject} go",
                expected_sources=all_sources,
                expected_bands=file_bands,
                n_trials=len(go_trials),
                ref_label="fit lock",
            )
            go_times = handle["times"][:]
            span_run = window_mask(go_times, DB_RUN_BASELINE_S)
            if not np.any(span_run):
                raise ValueError(
                    f"{subject} go times [{go_times[0]}, {go_times[-1]}] contain no samples in {DB_RUN_BASELINE_S}"
                )
            lin_sums = np.zeros((n_runs, n_bands, n_cortex), dtype=np.float64)
            lin_cnts = np.zeros_like(lin_sums)
            log_sums = np.zeros_like(lin_sums)
            log_cnts = np.zeros_like(lin_sums)
            for start, stop, raw_blk in _iter_power_blocks(
                go_power, band_idx=band_idx, cortex_mask=cortex_mask, time_mask=span_run
            ):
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

            if config.measure == "db_trial":
                span_trial = window_mask(go_times, DB_TRIAL_BASELINE_S)
                if not np.any(span_trial):
                    raise ValueError(
                        f"{subject} go times [{go_times[0]}, {go_times[-1]}] contain no samples in {DB_TRIAL_BASELINE_S}"
                    )
                chunks = []
                for _, _, blk in _iter_power_blocks(
                    go_power, band_idx=band_idx, cortex_mask=cortex_mask, time_mask=span_trial
                ):
                    arr = blk.astype(np.float64, copy=False)
                    fin = np.isfinite(arr)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        chunks.append(np.where(fin, arr, 0.0).sum(axis=-1) / fin.sum(axis=-1))
                base = np.concatenate(chunks, axis=0)
                go_base = {tid: base[i] for i, tid in enumerate(go_trials["trial_id"].astype(str))}

        with np.errstate(divide="ignore", invalid="ignore"):
            b_run_all = lin_sums / lin_cnts
            mean_log10_all = log_sums / log_cnts
        run_baselines = {rk: b_run_all[r_pos] for r_pos, rk in enumerate(unique_runs)}
        run_records = [
            {
                "subject": subject,
                "condition": rk[0],
                "run": rk[1],
                "n_go_trials": int(run_rows[r_pos].size),
                "b_run_linear": b_run_all[r_pos],
                "mean_log10_power": mean_log10_all[r_pos],
            }
            for r_pos, rk in enumerate(unique_runs)
        ]
        extra_inputs.append(go_path)

    power_path = _require_power_path(meg_layout, config, subject=subject, lock=config.fit_lock)
    run_keys = _trial_run_keys(trials) if config.measure == "db_run" else None
    log10_center: np.ndarray | None = None
    with h5py.File(power_path, "r") as handle:
        power_ds = _validate_power_handle(
            handle,
            label=f"{subject} {config.fit_lock}",
            expected_sources=all_sources,
            expected_bands=file_bands,
            n_trials=len(trials),
            expected_times=fit_full_times,
            ref_label=first_subject,
        )
        if config.measure == "log10":
            total = np.zeros((n_bands, n_cortex), dtype=np.float64)
            count = np.zeros_like(total)
            for _, _, blk in _iter_power_blocks(power_ds, band_idx=band_idx, cortex_mask=cortex_mask):
                with np.errstate(divide="ignore", invalid="ignore"):
                    logged = np.log10(blk.astype(np.float64, copy=False))
                fin = np.isfinite(logged)
                total += np.where(fin, logged, 0.0).sum(axis=(0, -1))
                count += fin.sum(axis=(0, -1))
            with np.errstate(divide="ignore", invalid="ignore"):
                log10_center = total / count

        baseline_ref = (
            run_baselines if config.measure == "db_run" else log10_center if config.measure == "log10" else go_base
        )
        subj_means, subj_counts = _accumulate_group_means(
            power_ds,
            band_idx=band_idx,
            cortex_mask=cortex_mask,
            time_mask=fit_crop,
            groups=groups,
            trial_ids=trials["trial_id"].astype(str).tolist(),
            measure=config.measure,
            baseline_ref=baseline_ref,
            run_keys=run_keys,
        )
    return {
        "subject": subject,
        "group_names": list(groups),
        "means": subj_means.astype(np.float32),
        "counts": subj_counts,
        "baseline_ref": baseline_ref,
        "run_records": run_records,
        "inputs": [trials_path, power_path, *extra_inputs],
    }


def _fit_band_worker(clean_means: np.ndarray, *, config: StateSpaceConfig) -> dict[str, Any]:
    """Run PCA fit, LOO stability, and split-half replication for one band."""
    n_subjects = clean_means.shape[0]
    reducer, summary = fit_pca(
        clean_means, fit_matrix=config.fit_matrix, n_components=config.n_components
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


def _pass2_subject_worker(
    item: tuple[int, str, Any],
    *,
    lock: str,
    config: StateSpaceConfig,
    bands: list[str],
    band_idx: list[int],
    cortex_mask: np.ndarray,
    all_sources: list[str],
    file_bands: list[str],
    lock_times: np.ndarray,
    first_subject: str,
    keep_regions_by_band: list[np.ndarray],
    components_by_band: list[np.ndarray],
    means_by_band: list[np.ndarray],
    k_single: int,
) -> dict[str, Any]:
    """Stream one subject/lock power file, write single-trial scores, and return projected means."""
    s_idx, subject, baseline_ref = item
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)
    n_bands, n_t = len(bands), lock_times.size
    has_quintiles = lock in ("go", "enter")

    trials = pd.read_csv(
        run_layout.trial_table(subject=subject, lock=lock), sep="\t", low_memory=False
    )
    tids = trials["trial_id"].astype(str).tolist()
    run_keys = _trial_run_keys(trials) if config.measure == "db_run" else None
    n_trials = len(trials)

    splits, q_dt = _lock_projection_groups(trials, config.condition_set, has_quintiles=has_quintiles)
    split_names = {prefix: list(grp_map) for prefix, grp_map in splits.items()}
    combined_groups: dict[str, np.ndarray] = {}
    split_slices: dict[str, slice] = {}
    offset = 0
    for prefix, grp_map in splits.items():
        for name, rows in grp_map.items():
            combined_groups[f"{prefix}::{name}"] = rows
        split_slices[prefix] = slice(offset, offset + len(grp_map))
        offset += len(grp_map)

    power_path = _require_power_path(meg_layout, config, subject=subject, lock=lock)
    st_path = run_layout.pca_single_trials(subject=subject, lock=lock)
    st_path.parent.mkdir(parents=True, exist_ok=True)
    comp_single_by_band = [c[:k_single] for c in components_by_band]

    with h5py.File(power_path, "r") as src, h5py.File(st_path, "w") as dst:
        power_ds = _validate_power_handle(
            src,
            label=f"{subject} {lock}",
            expected_sources=all_sources,
            expected_bands=file_bands,
            n_trials=n_trials,
            expected_times=lock_times,
            ref_label=first_subject,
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

        def _write_single_trial_block(start: int, stop: int, trans: np.ndarray) -> None:
            for b_pos in range(n_bands):
                keep = keep_regions_by_band[b_pos]
                blk_b = np.swapaxes(trans[:, b_pos][:, keep, :], 1, 2).astype(np.float32)
                st_ds[b_pos, start:stop] = project_centered(
                    blk_b, comp_single_by_band[b_pos], means_by_band[b_pos]
                )

        g_means, g_counts = _accumulate_group_means(
            power_ds,
            band_idx=band_idx,
            cortex_mask=cortex_mask,
            time_mask=None,
            groups=combined_groups,
            trial_ids=tids,
            measure=config.measure,
            baseline_ref=baseline_ref,
            run_keys=run_keys,
            on_block=_write_single_trial_block,
        )

    band_results = []
    for b_pos in range(n_bands):
        keep = keep_regions_by_band[b_pos]
        comp, mean = components_by_band[b_pos], means_by_band[b_pos]
        fit_g = g_means[b_pos, split_slices["fit"]][..., keep]
        scores = {
            prefix: project_centered(g_means[b_pos, slc][..., keep], comp, mean).astype(np.float32)
            for prefix, slc in split_slices.items()
        }
        band_results.append({"fit_g": fit_g.astype(np.float32), "scores": scores})

    return {
        "s_idx": s_idx,
        "st_path": st_path,
        "split_names": split_names,
        "split_counts": {prefix: g_counts[slc] for prefix, slc in split_slices.items()},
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
    subjects = _discover_subjects(config, meg_layout)
    n_subjects = len(subjects)
    bands = list(config.bands)
    n_bands = len(bands)

    # Inspect first subject's fit-lock power file for cortical mask, band indices, and times.
    first_path = _require_power_path(meg_layout, config, subject=subjects[0], lock=config.fit_lock)
    with h5py.File(first_path, "r") as handle:
        all_sources = handle["sources"].asstr()[:].tolist()
        file_bands = handle["bands"].asstr()[:].tolist()
        fit_full_times = handle["times"][:]
    cortex_mask = ~np.isin(all_sources, VOLUME_LABELS)
    cortex_sources = np.array(all_sources)[cortex_mask]
    band_idx = _band_indices(file_bands, bands, context="power file")
    fit_crop = window_mask(fit_full_times, config.fit_window_s)
    fit_times = fit_full_times[fit_crop]

    # Pass 1: accumulate per-subject fit-lock group means & cache baseline references.
    n_p1 = _n_workers(n_subjects, cap=6)
    print(
        f"[pca] pass1: reading {n_subjects} subjects ({config.fit_lock}) with {n_p1} worker(s)",
        file=sys.stderr,
        flush=True,
    )
    p1_results = list(
        _map_tasks(
            partial(
                _pass1_subject_worker,
                config=config,
                band_idx=band_idx,
                cortex_mask=cortex_mask,
                all_sources=all_sources,
                file_bands=file_bands,
                fit_full_times=fit_full_times,
                fit_crop=fit_crop,
                first_subject=subjects[0],
            ),
            subjects,
            n_p1,
        )
    )

    baseline_refs: dict[str, Any] = {}
    all_run_records: list[dict[str, Any]] = []
    fit_group_names = p1_results[0]["group_names"]
    fit_means_list: list[np.ndarray] = []
    fit_counts_list: list[np.ndarray] = []
    inputs: list[Path] = []
    for res in p1_results:
        subj = res["subject"]
        if res["group_names"] != fit_group_names:
            raise ValueError(f"{subj} fit groups {res['group_names']} disagree with {fit_group_names}")
        baseline_refs[subj] = res["baseline_ref"]
        all_run_records.extend(res["run_records"])
        fit_means_list.append(res["means"])
        fit_counts_list.append(res["counts"])
        inputs.extend(res["inputs"])

    # Shape: (n_bands, n_subjects, n_groups, n_fit_times, n_cortex)
    fit_means_all = np.stack(fit_means_list, axis=1)
    fit_counts_all = np.stack(fit_counts_list, axis=0)

    # Drop any cortical region with a non-finite entry in any participant/group/time.
    keep_regions_by_band: list[np.ndarray] = []
    clean_band_means: list[np.ndarray] = []
    for b_pos in range(n_bands):
        band_means = fit_means_all[b_pos]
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
        clean_band_means.append(band_means[..., keep].copy())

    del fit_means_list, fit_means_all

    n_fb = _n_workers(n_bands, cap=5)
    print(
        f"[pca] fit+replication: {n_bands} bands (LOO + {config.split_half_n} split-halves) "
        f"with {n_fb} worker(s) [elapsed={time.perf_counter() - t0:.1f}s]",
        file=sys.stderr,
        flush=True,
    )
    fit_band_res = list(_map_tasks(partial(_fit_band_worker, config=config), clean_band_means, n_fb))
    del clean_band_means

    reducers = [r["reducer"] for r in fit_band_res]
    fit_summaries = [r["summary"] for r in fit_band_res]

    # Write run-level pre-go baseline & tonic Fast/Slow table (Step 2 output).
    outputs: list[Path] = []
    runs_below_10: list[dict[str, Any]] = []
    if all_run_records:
        rb_h5 = run_layout.pca_run_baselines()
        rb_h5.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(rb_h5, "w") as handle:
            for key in ("subject", "condition", "run"):
                handle.create_dataset(key, data=np.array([r[key] for r in all_run_records], dtype="S"))
            handle.create_dataset(
                "n_go_trials", data=np.array([r["n_go_trials"] for r in all_run_records], dtype=np.int32)
            )
            handle.create_dataset("bands", data=np.array(bands, dtype="S"))
            handle.create_dataset("sources", data=np.array(cortex_sources, dtype="S"))
            for key in ("b_run_linear", "mean_log10_power"):
                handle.create_dataset(key, data=np.stack([r[key] for r in all_run_records], axis=0))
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

        rb_tsv = run_layout.pca_run_baseline_counts()
        pd.DataFrame(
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
        ).to_csv(rb_tsv, sep="\t", index=False)
        outputs.append(rb_tsv)
        runs_below_10 = [
            {k: r[k] for k in ("subject", "condition", "run", "n_go_trials")}
            for r in all_run_records
            if r["n_go_trials"] < RUN_BASELINE_MIN_TRIALS
        ]

    # Write each band's basis & replication HDF5 immediately after fitting so Pass 2
    # streams projections directly into pre-allocated HDF5 datasets (low RAM).
    summary_rows: list[dict[str, Any]] = []
    for b_pos, band in enumerate(bands):
        keep = keep_regions_by_band[b_pos]
        kept_sources, dropped_sources = cortex_sources[keep], cortex_sources[~keep]
        summary = fit_summaries[b_pos]
        loo_res, sh_res = fit_band_res[b_pos]["loo"], fit_band_res[b_pos]["split_half"]

        pca_path = run_layout.pca_band(band=band)
        pca_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(pca_path, "w") as handle:
            for k, v in summary.items():
                handle.create_dataset(k, data=v)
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
            for grp_name, mapping in (("loo", loo_res), ("split_half", sh_res)):
                grp = handle.create_group(grp_name)
                for k, v in mapping.items():
                    grp.create_dataset(k, data=v)
            handle.attrs.update(
                {
                    "band": band,
                    "top_k": int(config.top_k_check),
                    "loo_median_min": float(config.loo_median_min),
                    "loo_min_min": float(config.loo_min_min),
                    "split_half_n": int(config.split_half_n),
                    "split_half_seed": int(config.split_half_seed),
                    "split_half_median_min": float(config.split_half_median_min),
                    "split_half_q05_min": float(config.split_half_q05_min),
                }
            )
        outputs.append(rep_path)

        for pc_i in range(len(loo_res["median_abs_cos"])):
            sh_med = float(sh_res["median_abs_cos"][pc_i])
            sh_q05 = float(sh_res["q05_abs_cos"][pc_i])
            sh_min = float(sh_res["min_abs_cos"][pc_i])
            loo_pass = bool(loo_res["passed"][pc_i])
            if np.isfinite(sh_med) and np.isfinite(sh_q05):
                sh_pass: bool | None = bool(
                    sh_med >= config.split_half_median_min and sh_q05 >= config.split_half_q05_min
                )
                named: bool | None = bool(loo_pass and sh_pass)
            else:
                sh_pass, named = None, None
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
    components_by_band = [s["components"] for s in fit_summaries]
    means_by_band = [s["mean"] for s in fit_summaries]
    k_single = min(config.single_trial_components, min(c.shape[0] for c in components_by_band))
    p2_items = [(s_idx, subject, baseline_refs[subject]) for s_idx, subject in enumerate(subjects)]
    n_p2 = _n_workers(len(p2_items), cap=4)

    for lock in project_locks:
        first_lock_path = _require_power_path(meg_layout, config, subject=subjects[0], lock=lock)
        with h5py.File(first_lock_path, "r") as handle:
            lock_times = handle["times"][:]
        n_t = lock_times.size
        has_quintiles = lock in ("go", "enter")

        first_trials = pd.read_csv(
            run_layout.trial_table(subject=subjects[0], lock=lock), sep="\t", low_memory=False
        )
        first_splits, _ = _lock_projection_groups(
            first_trials, config.condition_set, has_quintiles=has_quintiles
        )
        split_names = {prefix: list(grp_map) for prefix, grp_map in first_splits.items()}
        if split_names["fit"] != fit_group_names:
            raise ValueError(f"{subjects[0]} {lock} fit groups {split_names['fit']} disagree with {fit_group_names}")

        pca_handles = [h5py.File(run_layout.pca_band(band=band), "a") for band in bands]
        try:
            lock_groups, grand_sums, grand_ns = [], [], []
            for b_pos in range(n_bands):
                n_comp = components_by_band[b_pos].shape[0]
                grp = pca_handles[b_pos].create_group(f"projections/{lock}")
                grp.create_dataset("times", data=lock_times)
                for prefix, names in split_names.items():
                    grp.create_dataset(
                        f"{prefix}_scores",
                        shape=(n_subjects, len(names), n_t, n_comp),
                        dtype="float32",
                        fillvalue=np.nan,
                    )
                    grp.create_dataset(f"{prefix}_counts", shape=(n_subjects, len(names)), dtype="int32")
                if has_quintiles:
                    grp.create_dataset(
                        "quintile_dt_ms",
                        shape=(n_subjects, len(split_names["quintile"])),
                        dtype="float64",
                        fillvalue=np.nan,
                    )
                lock_groups.append(grp)
                n_keep = int(keep_regions_by_band[b_pos].sum())
                grand_sums.append(np.zeros((len(fit_group_names), n_t, n_keep), dtype=np.float64))
                grand_ns.append(np.zeros((len(fit_group_names), n_t, n_keep), dtype=np.float64))

            print(
                f"[pca] pass2 lock={lock}: {n_subjects} subjects with {n_p2} worker(s) "
                f"[elapsed={time.perf_counter() - t0:.1f}s]",
                file=sys.stderr,
                flush=True,
            )
            p2_worker = partial(
                _pass2_subject_worker,
                lock=lock,
                config=config,
                bands=bands,
                band_idx=band_idx,
                cortex_mask=cortex_mask,
                all_sources=all_sources,
                file_bands=file_bands,
                lock_times=lock_times,
                first_subject=subjects[0],
                keep_regions_by_band=keep_regions_by_band,
                components_by_band=components_by_band,
                means_by_band=means_by_band,
                k_single=k_single,
            )
            # Process in bounded batches so at most n_p2 subjects' projections sit in RAM.
            for res in _map_tasks(p2_worker, p2_items, n_p2, batch_size=n_p2):
                s_idx = res["s_idx"]
                outputs.append(res["st_path"])
                if res["split_names"] != split_names:
                    raise ValueError(
                        f"Subject {subjects[s_idx]} {lock} group names disagree with {subjects[0]}"
                    )
                for b_pos in range(n_bands):
                    grp = lock_groups[b_pos]
                    bres = res["band_results"][b_pos]
                    fit_g = bres["fit_g"].astype(np.float64)
                    if lock == config.fit_lock:
                        nan_count_fit_lock[bands[b_pos]] += int(np.isnan(bres["scores"]["fit"]).sum())
                    fin_fg = np.isfinite(fit_g)
                    grand_sums[b_pos] += np.where(fin_fg, fit_g, 0.0)
                    grand_ns[b_pos] += fin_fg
                    for prefix, arr in bres["scores"].items():
                        grp[f"{prefix}_scores"][s_idx] = arr
                        grp[f"{prefix}_counts"][s_idx] = res["split_counts"][prefix]
                    if has_quintiles:
                        grp["quintile_dt_ms"][s_idx] = res["q_dt"]

            # Finalize lock-level names and projected variance explained.
            for b_pos in range(n_bands):
                grp = lock_groups[b_pos]
                for prefix, names in split_names.items():
                    if prefix != "fit":
                        grp.create_dataset(f"{prefix}_names", data=np.array(names, dtype="S"))
                with np.errstate(divide="ignore", invalid="ignore"):
                    ga_lock = grand_sums[b_pos] / grand_ns[b_pos]
                ve = projected_variance_explained(reducers[b_pos], ga_lock)
                grp.create_dataset("projected_variance_ratio", data=ve["component_variance_ratio"])
                grp.attrs["projected_total_variance_ratio"] = float(ve["total_variance_ratio"])
                grp.attrs["projected_reconstruction_error"] = float(ve["reconstruction_error"])
        finally:
            for handle in pca_handles:
                handle.close()

    summary_path = run_layout.pca_summary()
    pd.DataFrame(summary_rows).to_csv(summary_path, sep="\t", index=False)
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
