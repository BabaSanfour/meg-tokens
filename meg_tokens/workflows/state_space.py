"""Step 2 workflow: measure transform, group means, PCA fit, replication, projections, run baselines."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import sys
import time
from typing import Any

from coco_pipe.dim_reduction import DimReduction, projected_explained_variance
from coco_pipe.utils import resolve_n_jobs, run_task_batch
import h5py
import numpy as np
import pandas as pd

from meg_tokens.analysis.pca import fit_pca, pca_replication, window_mask
from meg_tokens.core import StateSpaceConfig, WorkflowResult
from meg_tokens.core.constants import (
    DB_RUN_BASELINE_S,
    PARCELLATION,
    POWER_MEANS_TRIAL_BLOCK,
    QUINTILE_LOCKS,
    RUN_BASELINE_MIN_TRIALS,
    STATE_SPACE_TRIAL_BLOCK,
)
from meg_tokens.io import (
    DerivativeLayout,
    StateSpaceLayout,
    collect_step_git,
    require_file,
    write_step_provenance,
)
from meg_tokens.meg.evoked import build_condition_groups, build_error_groups
from meg_tokens.meg.sources import VOLUME_LABELS
from meg_tokens.workflows.band_power import _groups as _band_power_groups


@dataclass(frozen=True)
class _FitState:
    bands: list[str]
    band_idx: list[int]
    cortex_mask: np.ndarray
    fit_full_times: np.ndarray
    fit_group_names: list[str]
    baseline_refs: dict[str, Any]
    keep_regions_by_band: list[np.ndarray]
    reducers: list[DimReduction]
    fit_summaries: list[dict[str, np.ndarray | float]]
    outputs: list[Path]
    health: dict[str, Any]


def _run_pairs(trials: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [
            trials["condition"].astype(str).str.strip().str.lower().to_numpy(dtype=str),
            trials["run"].astype(str).str.strip().str.removesuffix(".0").to_numpy(dtype=str),
        ]
    )


def _iter_power_blocks(
    power_ds: h5py.Dataset,
    *,
    band_idx: Sequence[int],
    cortex_mask: np.ndarray,
    time_mask: np.ndarray | None = None,
    group_rows: Sequence[np.ndarray] | None = None,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Stream trial blocks using contiguous HDF5 hyperslab slices when possible."""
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
    for start in range(0, n_trials, STATE_SPACE_TRIAL_BLOCK):
        stop = min(start + STATE_SPACE_TRIAL_BLOCK, n_trials)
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


def _subject_run_baselines(
    go_power: h5py.Dataset,
    go_trials: pd.DataFrame,
    *,
    band_idx: Sequence[int],
    cortex_mask: np.ndarray,
    go_times: np.ndarray,
    subject: str,
) -> tuple[dict[tuple[str, str], np.ndarray], list[dict[str, Any]]]:
    """Compute per-run pre-go linear baseline and mean log10 power for one subject."""
    unique_runs, run_inv = np.unique(_run_pairs(go_trials), axis=0, return_inverse=True)
    n_runs = len(unique_runs)
    run_counts = np.bincount(run_inv, minlength=n_runs)
    span_run = window_mask(go_times, DB_RUN_BASELINE_S)
    n_bands, n_cortex = len(band_idx), int(cortex_mask.sum())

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
        blk_inv = run_inv[start:stop]
        for r_pos in np.unique(blk_inv):
            loc = blk_inv == r_pos
            lin_sums[r_pos] += clean_lin[loc].sum(axis=(0, -1))
            lin_cnts[r_pos] += fin_lin[loc].sum(axis=(0, -1))
            log_sums[r_pos] += clean_log[loc].sum(axis=(0, -1))
            log_cnts[r_pos] += fin_log[loc].sum(axis=(0, -1))

    with np.errstate(divide="ignore", invalid="ignore"):
        b_run_all = lin_sums / lin_cnts
        mean_log10_all = log_sums / log_cnts
    run_keys = [(str(r[0]), str(r[1])) for r in unique_runs]
    baselines = {rk: b_run_all[i] for i, rk in enumerate(run_keys)}
    records = [
        {
            "subject": subject,
            "condition": rk[0],
            "run": rk[1],
            "n_go_trials": int(run_counts[i]),
            "b_run_linear": b_run_all[i],
            "mean_log10_power": mean_log10_all[i],
        }
        for i, rk in enumerate(run_keys)
    ]
    return baselines, records


def _accumulate_group_means(
    power_ds: h5py.Dataset,
    *,
    band_idx: Sequence[int],
    cortex_mask: np.ndarray,
    time_mask: np.ndarray | None,
    groups: Mapping[str, np.ndarray],
    measure: str,
    baseline_ref: Any,
    run_keys: Sequence[tuple[str, str]] | None = None,
    on_block: Callable[[int, int, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Stream ``power_ds`` in trial blocks to compute group means ``(n_bands, n_groups, n_times, n_cortex)``.

    When ``measure == "log10"`` and ``baseline_ref is None``, computes the
    subject-wide ``log10_center`` and centred group means in a single pass.
    """
    n_bands = len(band_idx)
    n_cortex = int(cortex_mask.sum())
    n_times = int(time_mask.sum()) if time_mask is not None else int(power_ds.shape[-1])
    group_rows = [np.sort(np.asarray(rows, dtype=int)) for rows in groups.values()]
    counts_trials = np.array([rows.size for rows in group_rows], dtype=np.int32)

    single_pass_log10 = measure == "log10" and baseline_ref is None
    sums = np.zeros((n_bands, len(group_rows), n_cortex, n_times), dtype=np.float64)
    counts = np.zeros_like(sums)
    center_sum = np.zeros((n_bands, n_cortex), dtype=np.float64) if single_pass_log10 else None
    center_cnt = np.zeros((n_bands, n_cortex), dtype=np.float64) if single_pass_log10 else None

    for start, stop, raw_blk in _iter_power_blocks(
        power_ds,
        band_idx=band_idx,
        cortex_mask=cortex_mask,
        time_mask=None if single_pass_log10 else time_mask,
        group_rows=group_rows if (on_block is None and not single_pass_log10) else None,
    ):
        trans = np.array(raw_blk, dtype=np.float64, copy=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            np.log10(trans, out=trans)
        if single_pass_log10:
            fin_all = np.isfinite(trans)
            center_sum += np.where(fin_all, trans, 0.0).sum(axis=(0, -1))
            center_cnt += fin_all.sum(axis=(0, -1))
            if time_mask is not None:
                trans = trans[..., time_mask]
        elif measure == "log10":
            trans -= baseline_ref[None, :, :, None]
        else:
            base = np.stack([baseline_ref[rk] for rk in run_keys[start:stop]], axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                trans -= np.log10(base)[..., None]
            trans *= 10.0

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
        log10_center = (center_sum / center_cnt) if single_pass_log10 else None
    if log10_center is not None:
        means -= log10_center[:, None, :, None]
    return np.swapaxes(means, 2, 3), counts_trials, log10_center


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
    fit_crop: np.ndarray,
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
        raise ValueError(
            f"{subject} {config.stream} {config.fit_lock}: empty fit group(s) {empty}"
        )

    go_power_path = meg_layout.band_power(
        subject=subject, stream=config.stream, lock="go", space=PARCELLATION, variant=variant
    )
    go_trials_path = run_layout.trial_table(subject=subject, lock="go")
    fit_power_path = require_file(
        meg_layout.band_power(
            subject=subject,
            stream=config.stream,
            lock=config.fit_lock,
            space=PARCELLATION,
            variant=variant,
        ),
        purpose=f"{subject} {config.stream} {config.fit_lock} band power",
    )

    run_baselines: dict[tuple[str, str], np.ndarray] | None = None
    run_records: list[dict[str, Any]] = []
    run_keys = (
        [(str(r[0]), str(r[1])) for r in _run_pairs(trials)]
        if config.measure == "db_run"
        else None
    )

    need_go = config.measure == "db_run" or (go_power_path.is_file() and go_trials_path.is_file())
    if need_go and config.fit_lock == "go":
        with h5py.File(fit_power_path, "r") as handle:
            run_baselines, run_records = _subject_run_baselines(
                handle["power"],
                trials,
                band_idx=band_idx,
                cortex_mask=cortex_mask,
                go_times=handle["times"][:],
                subject=subject,
            )
            subj_means, subj_counts, log10_center = _accumulate_group_means(
                handle["power"],
                band_idx=band_idx,
                cortex_mask=cortex_mask,
                time_mask=fit_crop,
                groups=groups,
                measure=config.measure,
                baseline_ref=run_baselines if config.measure == "db_run" else None,
                run_keys=run_keys,
            )
    else:
        if need_go:
            go_trials = pd.read_csv(
                require_file(go_trials_path, purpose=f"{subject} go joined trial table"),
                sep="\t",
                low_memory=False,
            )
            with h5py.File(
                require_file(go_power_path, purpose=f"{subject} {config.stream} go band power"),
                "r",
            ) as go_handle:
                run_baselines, run_records = _subject_run_baselines(
                    go_handle["power"],
                    go_trials,
                    band_idx=band_idx,
                    cortex_mask=cortex_mask,
                    go_times=go_handle["times"][:],
                    subject=subject,
                )
        with h5py.File(fit_power_path, "r") as handle:
            subj_means, subj_counts, log10_center = _accumulate_group_means(
                handle["power"],
                band_idx=band_idx,
                cortex_mask=cortex_mask,
                time_mask=fit_crop,
                groups=groups,
                measure=config.measure,
                baseline_ref=run_baselines if config.measure == "db_run" else None,
                run_keys=run_keys,
            )

    baseline_ref = run_baselines if config.measure == "db_run" else log10_center
    return {
        "subject": subject,
        "group_names": list(groups),
        "means": subj_means.astype(np.float32),
        "counts": subj_counts,
        "baseline_ref": baseline_ref,
        "run_records": run_records,
    }


def _fit_band_worker(clean_means: np.ndarray, *, config: StateSpaceConfig) -> dict[str, Any]:
    """Run grand-average PCA fit and LOO / split-half replication for one band."""
    reducer, summary = fit_pca(clean_means, n_components=config.n_components)
    loo_res, sh_res = pca_replication(
        clean_means,
        summary["components"],
        top_k=config.top_k_check,
        loo_median_min=config.loo_median_min,
        loo_min_min=config.loo_min_min,
        n_splits=config.split_half_n,
        seed=config.split_half_seed,
    )
    return {"reducer": reducer, "summary": summary, "loo": loo_res, "split_half": sh_res}


def _pass2_subject_worker(
    item: tuple[int, str, Any],
    *,
    lock: str,
    config: StateSpaceConfig,
    bands: list[str],
    band_idx: list[int],
    cortex_mask: np.ndarray,
    lock_times: np.ndarray,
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
    has_quintiles = lock in QUINTILE_LOCKS

    trials = pd.read_csv(
        run_layout.trial_table(subject=subject, lock=lock), sep="\t", low_memory=False
    )
    tids = trials["trial_id"].astype(str).tolist()
    run_keys = (
        [(str(r[0]), str(r[1])) for r in _run_pairs(trials)]
        if config.measure == "db_run"
        else None
    )
    n_trials = len(trials)

    splits, q_dt = _lock_projection_groups(
        trials, config.condition_set, has_quintiles=has_quintiles
    )
    combined_groups: dict[str, np.ndarray] = {}
    split_slices: dict[str, slice] = {}
    offset = 0
    for prefix, grp_map in splits.items():
        for name, rows in grp_map.items():
            combined_groups[f"{prefix}::{name}"] = rows
        split_slices[prefix] = slice(offset, offset + len(grp_map))
        offset += len(grp_map)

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
    comp_single_t32 = [c[:k_single].T.astype(np.float32) for c in components_by_band]
    means_32 = [m.astype(np.float32) for m in means_by_band]

    with h5py.File(power_path, "r") as src, h5py.File(st_path, "w") as dst:
        st_ds = dst.create_dataset(
            "scores",
            shape=(n_bands, n_trials, n_t, k_single),
            dtype="float32",
            chunks=(1, min(n_trials, POWER_MEANS_TRIAL_BLOCK), n_t, k_single),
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
                st_ds[b_pos, start:stop] = (
                    (blk_b.reshape(-1, blk_b.shape[-1]) - means_32[b_pos])
                    @ comp_single_t32[b_pos]
                ).reshape(*blk_b.shape[:-1], k_single)

        g_means, g_counts, _ = _accumulate_group_means(
            src["power"],
            band_idx=band_idx,
            cortex_mask=cortex_mask,
            time_mask=None,
            groups=combined_groups,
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
        scores = {}
        for prefix, slc in split_slices.items():
            arr = g_means[b_pos, slc][..., keep]
            proj = ((arr.reshape(-1, arr.shape[-1]) - mean) @ comp.T).reshape(
                *arr.shape[:-1], comp.shape[0]
            )
            scores[prefix] = proj.astype(np.float32)
        band_results.append({"fit_g": fit_g.astype(np.float32), "scores": scores})

    return {
        "s_idx": s_idx,
        "st_path": st_path,
        "split_counts": {prefix: g_counts[slc] for prefix, slc in split_slices.items()},
        "q_dt": q_dt,
        "band_results": band_results,
    }


def _write_run_baselines(
    run_layout: StateSpaceLayout,
    config: StateSpaceConfig,
    bands: list[str],
    cortex_sources: np.ndarray,
    all_run_records: list[dict[str, Any]],
) -> tuple[list[Path], list[dict[str, Any]]]:
    """Write ``run_baselines.h5`` and ``run_baseline_counts.tsv``."""
    if not all_run_records:
        return [], []
    rb_h5 = run_layout.pca_run_baselines()
    rb_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(rb_h5, "w") as handle:
        for key in ("subject", "condition", "run"):
            handle.create_dataset(
                key, data=np.array([r[key] for r in all_run_records], dtype="S")
            )
        handle.create_dataset(
            "n_go_trials",
            data=np.array([r["n_go_trials"] for r in all_run_records], dtype=np.int32),
        )
        handle.create_dataset("bands", data=np.array(bands, dtype="S"))
        handle.create_dataset("sources", data=np.array(cortex_sources, dtype="S"))
        for key in ("b_run_linear", "mean_log10_power"):
            handle.create_dataset(
                key, data=np.stack([r[key] for r in all_run_records], axis=0)
            )
        handle.attrs.update(
            {
                "stream": config.stream,
                "source_method": config.source_method,
                "space": PARCELLATION,
                "baseline_window_s": list(DB_RUN_BASELINE_S),
                "min_trials_flag": int(RUN_BASELINE_MIN_TRIALS),
            }
        )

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
    runs_below_10 = [
        {k: r[k] for k in ("subject", "condition", "run", "n_go_trials")}
        for r in all_run_records
        if r["n_go_trials"] < RUN_BASELINE_MIN_TRIALS
    ]
    return [rb_h5, rb_tsv], runs_below_10


def fit_state_space_basis(
    config: StateSpaceConfig,
    meg_layout: DerivativeLayout,
    run_layout: StateSpaceLayout,
    subjects: list[str],
    *,
    workers: int,
    t0: float,
) -> _FitState:
    """Pass 1: accumulate fit-lock group means, fit PCA + replication, and write basis files."""
    bands = list(config.bands)
    n_bands = len(bands)

    first_path = require_file(
        meg_layout.band_power(
            subject=subjects[0],
            stream=config.stream,
            lock=config.fit_lock,
            space=PARCELLATION,
            variant=config.source_variant,
        ),
        purpose=f"{subjects[0]} {config.stream} {config.fit_lock} band power",
    )
    with h5py.File(first_path, "r") as handle:
        all_sources = handle["sources"].asstr()[:].tolist()
        file_bands = handle["bands"].asstr()[:].tolist()
        fit_full_times = handle["times"][:]
    cortex_mask = ~np.isin(all_sources, VOLUME_LABELS)
    cortex_sources = np.array(all_sources)[cortex_mask]
    band_idx = [file_bands.index(b) for b in bands]
    fit_crop = window_mask(fit_full_times, config.fit_window_s)
    fit_times = fit_full_times[fit_crop]

    print(
        f"[pca] pass1: reading {len(subjects)} subjects ({config.fit_lock}) "
        f"with {min(workers, len(subjects))} worker(s)",
        file=sys.stderr,
        flush=True,
    )
    p1_results = run_task_batch(
        subjects,
        partial(
            _pass1_subject_worker,
            config=config,
            band_idx=band_idx,
            cortex_mask=cortex_mask,
            fit_crop=fit_crop,
        ),
        workers,
    )

    baseline_refs: dict[str, Any] = {}
    all_run_records: list[dict[str, Any]] = []
    fit_group_names = p1_results[0]["group_names"]
    fit_means_list: list[np.ndarray] = []
    fit_counts_list: list[np.ndarray] = []
    for res in p1_results:
        baseline_refs[res["subject"]] = res["baseline_ref"]
        all_run_records.extend(res["run_records"])
        fit_means_list.append(res["means"])
        fit_counts_list.append(res["counts"])

    fit_means_all = np.stack(fit_means_list, axis=1)
    fit_counts_all = np.stack(fit_counts_list, axis=0)

    keep_regions_by_band: list[np.ndarray] = []
    clean_band_means: list[np.ndarray] = []
    for b_pos in range(n_bands):
        band_means = fit_means_all[b_pos]
        finite_mask = np.isfinite(band_means)
        any_finite = finite_mask.any(axis=2)
        all_finite = finite_mask.all(axis=2)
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

    print(
        f"[pca] fit+replication: {n_bands} bands (LOO + {config.split_half_n} split-halves) "
        f"with {min(workers, n_bands)} worker(s) [elapsed={time.perf_counter() - t0:.1f}s]",
        file=sys.stderr,
        flush=True,
    )
    fit_band_res = run_task_batch(
        clean_band_means, partial(_fit_band_worker, config=config), workers
    )
    del clean_band_means

    reducers = [r["reducer"] for r in fit_band_res]
    fit_summaries = [r["summary"] for r in fit_band_res]
    outputs, runs_below_10 = _write_run_baselines(
        run_layout, config, bands, cortex_sources, all_run_records
    )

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
                    sh_med >= config.split_half_median_min
                    and sh_q05 >= config.split_half_q05_min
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

    summary_path = run_layout.pca_summary()
    pd.DataFrame(summary_rows).to_csv(summary_path, sep="\t", index=False)
    outputs.append(summary_path)

    return _FitState(
        bands=bands,
        band_idx=band_idx,
        cortex_mask=cortex_mask,
        fit_full_times=fit_full_times,
        fit_group_names=fit_group_names,
        baseline_refs=baseline_refs,
        keep_regions_by_band=keep_regions_by_band,
        reducers=reducers,
        fit_summaries=fit_summaries,
        outputs=outputs,
        health={
            "n_regions_by_band": {b: int(k.sum()) for b, k in zip(bands, keep_regions_by_band)},
            "n_components_by_band": {
                b: int(s["components"].shape[0]) for b, s in zip(bands, fit_summaries)
            },
            "n_runs_total": len(all_run_records),
            "n_runs_below_10_go_trials": len(runs_below_10),
            "runs_below_10_go_trials": runs_below_10,
        },
    )


def project_state_space_locks(
    config: StateSpaceConfig,
    meg_layout: DerivativeLayout,
    run_layout: StateSpaceLayout,
    subjects: list[str],
    fit_state: _FitState,
    *,
    workers: int,
    t0: float,
) -> tuple[list[Path], list[str], dict[str, int]]:
    """Pass 2: stream all projected locks, write single-trial scores and lock projections."""
    bands = fit_state.bands
    n_bands, n_subjects = len(bands), len(subjects)
    project_locks = list(dict.fromkeys([*config.project_locks, config.fit_lock]))
    nan_count_fit_lock: dict[str, int] = {b: 0 for b in bands}
    components_by_band = [s["components"] for s in fit_state.fit_summaries]
    means_by_band = [s["mean"] for s in fit_state.fit_summaries]
    k_single = min(
        config.single_trial_components, min(c.shape[0] for c in components_by_band)
    )
    p2_items = [
        (s_idx, subject, fit_state.baseline_refs[subject])
        for s_idx, subject in enumerate(subjects)
    ]
    outputs: list[Path] = []

    for lock in project_locks:
        if lock == config.fit_lock:
            lock_times = fit_state.fit_full_times
        else:
            first_lock_path = require_file(
                meg_layout.band_power(
                    subject=subjects[0],
                    stream=config.stream,
                    lock=lock,
                    space=PARCELLATION,
                    variant=config.source_variant,
                ),
                purpose=f"{subjects[0]} {config.stream} {lock} band power",
            )
            with h5py.File(first_lock_path, "r") as handle:
                lock_times = handle["times"][:]
        n_t = lock_times.size
        has_quintiles = lock in QUINTILE_LOCKS

        first_trials = pd.read_csv(
            run_layout.trial_table(subject=subjects[0], lock=lock), sep="\t", low_memory=False
        )
        first_splits, _ = _lock_projection_groups(
            first_trials, config.condition_set, has_quintiles=has_quintiles
        )
        split_names = {prefix: list(grp_map) for prefix, grp_map in first_splits.items()}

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
                    grp.create_dataset(
                        f"{prefix}_counts", shape=(n_subjects, len(names)), dtype="int32"
                    )
                if has_quintiles:
                    grp.create_dataset(
                        "quintile_dt_ms",
                        shape=(n_subjects, len(split_names["quintile"])),
                        dtype="float64",
                        fillvalue=np.nan,
                    )
                lock_groups.append(grp)
                n_keep = int(fit_state.keep_regions_by_band[b_pos].sum())
                grand_sums.append(
                    np.zeros((len(fit_state.fit_group_names), n_t, n_keep), dtype=np.float64)
                )
                grand_ns.append(
                    np.zeros((len(fit_state.fit_group_names), n_t, n_keep), dtype=np.float64)
                )

            print(
                f"[pca] pass2 lock={lock}: {n_subjects} subjects with {min(workers, n_subjects)} worker(s) "
                f"[elapsed={time.perf_counter() - t0:.1f}s]",
                file=sys.stderr,
                flush=True,
            )
            p2_worker = partial(
                _pass2_subject_worker,
                lock=lock,
                config=config,
                bands=bands,
                band_idx=fit_state.band_idx,
                cortex_mask=fit_state.cortex_mask,
                lock_times=lock_times,
                keep_regions_by_band=fit_state.keep_regions_by_band,
                components_by_band=components_by_band,
                means_by_band=means_by_band,
                k_single=k_single,
            )
            # Chunk by workers so at most `workers` subjects' projections sit in RAM at once.
            for batch_start in range(0, len(p2_items), workers):
                batch_res = run_task_batch(
                    p2_items[batch_start : batch_start + workers], p2_worker, workers
                )
                for res in batch_res:
                    s_idx = res["s_idx"]
                    outputs.append(res["st_path"])
                    for b_pos in range(n_bands):
                        grp = lock_groups[b_pos]
                        bres = res["band_results"][b_pos]
                        fit_g = bres["fit_g"].astype(np.float64)
                        if lock == config.fit_lock:
                            nan_count_fit_lock[bands[b_pos]] += int(
                                np.isnan(bres["scores"]["fit"]).sum()
                            )
                        fin_fg = np.isfinite(fit_g)
                        grand_sums[b_pos] += np.where(fin_fg, fit_g, 0.0)
                        grand_ns[b_pos] += fin_fg
                        for prefix, arr in bres["scores"].items():
                            grp[f"{prefix}_scores"][s_idx] = arr
                            grp[f"{prefix}_counts"][s_idx] = res["split_counts"][prefix]
                        if has_quintiles:
                            grp["quintile_dt_ms"][s_idx] = res["q_dt"]

            for b_pos in range(n_bands):
                grp = lock_groups[b_pos]
                for prefix, names in split_names.items():
                    if prefix != "fit":
                        grp.create_dataset(f"{prefix}_names", data=np.array(names, dtype="S"))
                with np.errstate(divide="ignore", invalid="ignore"):
                    ga_lock = grand_sums[b_pos] / grand_ns[b_pos]
                ratios = projected_explained_variance(
                    ga_lock, components_by_band[b_pos], means_by_band[b_pos]
                )
                flat_ga = ga_lock.reshape(-1, ga_lock.shape[-1])
                valid_ga = flat_ga[np.all(np.isfinite(flat_ga), axis=1)]
                recon = (
                    float(fit_state.reducers[b_pos].reconstruction_error(valid_ga))
                    if valid_ga.size
                    else float("nan")
                )
                grp.create_dataset("projected_variance_ratio", data=ratios)
                grp.attrs["projected_total_variance_ratio"] = float(np.sum(ratios))
                grp.attrs["projected_reconstruction_error"] = recon
        finally:
            for handle in pca_handles:
                handle.close()

    return outputs, project_locks, nan_count_fit_lock


def fit_state_space_pca(
    config: StateSpaceConfig,
    *,
    config_path: str | Path | None = None,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Step 2: fit shared press-locked PCA, project all locks/splits, run replication checks."""
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    git_at_start = collect_step_git()
    workers = resolve_n_jobs(n_jobs)
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)

    subjects = (
        list(config.subjects)
        if config.subjects is not None
        else meg_layout.band_power_subjects(stream=config.stream, lock=config.fit_lock)
    )
    if not subjects:
        raise FileNotFoundError(
            f"No {config.stream} {config.fit_lock} band-power derivatives under {config.bids_root}"
        )

    fit_state = fit_state_space_basis(
        config, meg_layout, run_layout, subjects, workers=workers, t0=t0
    )
    proj_outputs, project_locks, nan_count_fit_lock = project_state_space_locks(
        config, meg_layout, run_layout, subjects, fit_state, workers=workers, t0=t0
    )
    outputs = [*fit_state.outputs, *proj_outputs]

    prov = write_step_provenance(
        run_layout,
        step="pca",
        config=config,
        config_path=config_path,
        elapsed_s=time.perf_counter() - t0,
        git_at_start=git_at_start,
        started_utc=started_utc,
        health={
            "n_subjects": len(subjects),
            "bands": fit_state.bands,
            "project_locks": project_locks,
            **fit_state.health,
            "nan_count_fit_scores_fit_lock": nan_count_fit_lock,
        },
    )
    outputs.append(prov)
    return WorkflowResult(
        stage="state_space_pca",
        outputs=tuple(outputs),
        settings=config.to_dict(),
    )


__all__ = [
    "DB_RUN_BASELINE_S",
    "RUN_BASELINE_MIN_TRIALS",
    "fit_state_space_basis",
    "fit_state_space_pca",
    "project_state_space_locks",
]
