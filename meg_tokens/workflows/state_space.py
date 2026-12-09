"""Step 2 workflow: measure transform, DataContainer group means, PCA fit, replication, projections."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import gc
from pathlib import Path
import shutil
import sys
import time
from typing import Any

from coco_pipe.dim_reduction import project_basis, projected_explained_variance, window_mask
from coco_pipe.io import DataContainer
from coco_pipe.utils import resolve_n_jobs, run_task_batch
import h5py
import numpy as np
import pandas as pd

from meg_tokens.analysis.pca import fit_pca, pca_replication
from meg_tokens.core import StateSpaceConfig, WorkflowResult
from meg_tokens.core.constants import (
    BASELINE_LOCK, DB_RUN_BASELINE_S, PARCELLATION, QUINTILE_LOCKS,
    RUN_BASELINE_MIN_TRIALS, STATE_SPACE_TRIAL_BLOCK,
)
from meg_tokens.io import DerivativeLayout, StateSpaceLayout, require_file
from meg_tokens.io.provenance import STATE_SPACE_PACKAGES, runtime_provenance, write_step_provenance
from meg_tokens.meg.evoked import build_condition_groups, build_error_groups, build_quintile_groups
from meg_tokens.meg.meg_bids import resolve_subjects
from meg_tokens.meg.sources import VOLUME_LABELS


@dataclass(frozen=True)
class _FitState:
    bands: list[str]
    band_idx: list[int]
    cortex_mask: np.ndarray
    cortex_sources: np.ndarray
    fit_full_times: np.ndarray
    fit_group_names: list[str]
    baseline_refs: dict[str, Any]
    keep_regions_by_band: list[np.ndarray]
    fit_summaries: list[dict[str, np.ndarray | float]]
    fit_cache_dir: Path
    outputs: list[Path]
    health: dict[str, Any]


def _band_power_path(meg_layout: DerivativeLayout, config: StateSpaceConfig, subject: str, lock: str) -> Path:
    return require_file(
        meg_layout.band_power(subject=subject, stream=config.stream, lock=lock, space=PARCELLATION, variant=config.source_variant),
        purpose=f"{subject} {config.stream} {lock} band power",
    )


def _read_trials(run_layout: StateSpaceLayout, subject: str, lock: str) -> pd.DataFrame:
    return pd.read_csv(
        require_file(run_layout.trial_table(subject=subject, lock=lock), purpose=f"{subject} {lock} trial table"),
        sep="\t", low_memory=False,
    )


def _write_h5(path: Path, datasets: Mapping[str, Any], attrs: Mapping[str, Any]) -> Path:
    """Write flat or one-level grouped HDF5 datasets and root attributes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        for key, val in datasets.items():
            if isinstance(val, Mapping):
                grp = handle.create_group(key)
                for sub_k, sub_v in val.items():
                    grp.create_dataset(sub_k, data=sub_v)
            else:
                handle.create_dataset(key, data=val)
        handle.attrs.update(attrs)
    return path


def _load_band_container(
    power_ds: h5py.Dataset, band_idx: int, cortex_mask: np.ndarray, trials: pd.DataFrame, *,
    sources: np.ndarray, times: np.ndarray, measure: str | None = None, baseline_ref: np.ndarray | None = None,
    time_mask: np.ndarray | None = None, splits: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    extra_coords: Mapping[str, np.ndarray] | None = None,
) -> tuple[DataContainer, np.ndarray | None]:
    """Read one cortical band into a ``DataContainer`` (validating trial count) and normalize in-place."""
    n_trials, n_cortex = int(power_ds.shape[0]), int(cortex_mask.sum())
    n_times = int(time_mask.sum()) if time_mask is not None else int(power_ds.shape[-1])
    arr = np.empty((n_trials, n_cortex, n_times), dtype=np.float64)
    for start in range(0, n_trials, STATE_SPACE_TRIAL_BLOCK):
        blk = power_ds[start : start + STATE_SPACE_TRIAL_BLOCK, band_idx][:, cortex_mask, :]
        arr[start : start + STATE_SPACE_TRIAL_BLOCK] = blk if time_mask is None else blk[..., time_mask]

    coords: dict[str, Any] = {
        "space": sources, "time": times,
        "condition": trials["condition"].astype(str).str.lower().to_numpy(dtype=object),
        "run": trials["run"].astype(str).to_numpy(dtype=object), **(extra_coords or {}),
    }
    if "primary_analysis_eligible" in trials.columns:
        coords["eligible"] = trials["primary_analysis_eligible"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    for prefix, grp_map in (splits or {}).items():
        labels = np.full(len(trials), "", dtype=object)
        for name, rows in grp_map.items():
            labels[rows] = name
        coords[prefix] = labels
    dc = DataContainer(arr, dims=("obs", "space", "time"), coords=coords, ids=trials["trial_id"].astype(str).to_numpy(dtype=object))
    if measure is None:
        return dc, None

    with np.errstate(divide="ignore", invalid="ignore"):
        np.log10(arr, out=arr)
        if measure == "db_run":
            arr -= np.log10(baseline_ref)[:, :, None]
            arr *= 10.0
        elif baseline_ref is not None:
            arr -= baseline_ref[None, :, None]
    arr[~np.isfinite(arr)] = np.nan
    if measure != "log10" or baseline_ref is not None:
        return dc, None
    sums, cnts = np.zeros(n_cortex), np.zeros(n_cortex)
    for start in range(0, n_trials, STATE_SPACE_TRIAL_BLOCK):
        blk = arr[start : start + STATE_SPACE_TRIAL_BLOCK]
        fin = np.isfinite(blk)
        sums += np.where(fin, blk, 0.0).sum(axis=(0, 2))
        cnts += fin.sum(axis=(0, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        center = sums / cnts
    arr -= center[None, :, None]
    return dc, center


def _align_agg_rows(agg: DataContainer, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Reorder ``agg`` rows to match ``names``, filling absent groups with NaN / 0."""
    out, counts = np.full((len(names), *agg.X.shape[1:]), np.nan, dtype=np.float64), np.zeros(len(names), dtype=np.int32)
    index, raw_counts = {str(gid): i for i, gid in enumerate(agg.ids)}, agg.coords["epoch_count"]
    for pos, name in enumerate(names):
        if (src := index.get(name)) is not None:
            out[pos], counts[pos] = agg.X[src], int(raw_counts[src])
    return out, counts


def _aggregate_split_means(
    container: DataContainer, split_col: str, group_names: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-group means ``(n_groups, n_times, n_cortex)`` and counts via ``DataContainer``."""
    valid = np.isin(container.coords[split_col], group_names)
    if not valid.any():
        return np.full((len(group_names), container.shape[2], container.shape[1]), np.nan), np.zeros(len(group_names), dtype=np.int32)
    sub = container.select(**{split_col: list(group_names)}) if valid.mean() < 0.5 else container
    means_ct, counts = _align_agg_rows(sub.aggregate(by=split_col, stats="mean", min_count=1, on_insufficient="collect"), group_names)
    return np.swapaxes(means_ct, 1, 2), counts


def _subject_run_baselines(
    go_power: h5py.Dataset, go_trials: pd.DataFrame, *, band_idx: Sequence[int],
    cortex_mask: np.ndarray, cortex_sources: np.ndarray, go_times: np.ndarray, subject: str,
) -> tuple[dict[tuple[str, str], np.ndarray], list[dict[str, Any]]]:
    """Compute per-run pre-go linear baseline and mean log10 power via ``DataContainer``."""
    pairs = list(zip(go_trials["condition"].astype(str).str.lower(), go_trials["run"].astype(str), strict=True))
    run_labels = np.array([f"{c}|{r}" for c, r in pairs], dtype=object)
    unique_pairs = sorted(set(pairs))
    unique_labels = [f"{c}|{r}" for c, r in unique_pairs]
    span = window_mask(go_times, DB_RUN_BASELINE_S, tol=1e-9)
    b_run = np.full((len(unique_pairs), len(band_idx), int(cortex_mask.sum())), np.nan)
    mean_log10 = np.full_like(b_run, np.nan)
    for b_pos, file_b in enumerate(band_idx):
        win_dc, _ = _load_band_container(
            go_power, file_b, cortex_mask, go_trials, sources=cortex_sources,
            times=go_times[span], time_mask=span, extra_coords={"run_key": run_labels},
        )
        lin_x = np.where(np.isfinite(win_dc.X), win_dc.X, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_x = np.where(np.isfinite(lg := np.log10(lin_x)), lg, np.nan)
        for dst, x in ((b_run, lin_x), (mean_log10, log_x)):
            agg = win_dc.replace(X=x).stack(("obs", "time"), new_dim="obs").aggregate(by="run_key", stats="mean", min_count=1, on_insufficient="collect")
            dst[:, b_pos] = _align_agg_rows(agg, unique_labels)[0]
    records = [
        {"subject": subject, "condition": c, "run": r, "n_go_trials": int(np.sum(run_labels == lbl)),
         "b_run_linear": b_run[i], "mean_log10_power": mean_log10[i]}
        for i, ((c, r), lbl) in enumerate(zip(unique_pairs, unique_labels, strict=True))
    ]
    return {rk: b_run[i] for i, rk in enumerate(unique_pairs)}, records


def _lock_projection_groups(
    trials: pd.DataFrame, condition_set: str, *, has_quintiles: bool
) -> tuple[dict[str, dict[str, np.ndarray]], list[float]]:
    """Return ordered ``{split_prefix: {group_name: rows}}`` and quintile mean DTs."""
    err = build_error_groups(trials)
    splits: dict[str, dict[str, np.ndarray]] = {
        "fit": build_condition_groups(trials, condition_set), "class12": build_condition_groups(trials, "12classes"),
        "err_ev": err["by_evidence_side"], "err_ch": err["by_chosen_side"],
    }
    if not has_quintiles:
        return splits, []
    q_groups, q_dt_map = build_quintile_groups(trials)
    splits["quintile"] = q_groups
    return splits, list(q_dt_map.values())


def _project_single_trials_band(
    power_band: np.ndarray | h5py.Dataset, out_ds: h5py.Dataset, *,
    b_pos: int, keep_regions: np.ndarray, components: np.ndarray, mean: np.ndarray, n_trials: int,
) -> None:
    """Project one band's single-trial power ``(n_trials, n_cortex, n_times)`` via ``project_basis``."""
    comp_32, mean_32 = np.asarray(components, dtype=np.float32), np.asarray(mean, dtype=np.float32)
    for start in range(0, n_trials, STATE_SPACE_TRIAL_BLOCK):
        stop = min(start + STATE_SPACE_TRIAL_BLOCK, n_trials)
        raw_blk = power_band[b_pos, start:stop] if isinstance(power_band, h5py.Dataset) else power_band[start:stop]
        blk = np.swapaxes(np.asarray(raw_blk, dtype=np.float32)[:, keep_regions, :], 1, 2)
        out_ds[b_pos, start:stop] = np.asarray(project_basis(blk, comp_32, mean_32), dtype=np.float32)


def _pass1_subject_worker(
    subject: str, *, config: StateSpaceConfig, band_idx: list[int], cortex_mask: np.ndarray,
    cortex_sources: np.ndarray, fit_full_times: np.ndarray, fit_crop: np.ndarray, cache_dir: Path,
) -> dict[str, Any]:
    """Read one subject's fit-lock power once, cache normalized trials/splits, and return fit means."""
    meg_layout, run_layout = DerivativeLayout(config.bids_root, task=config.task), StateSpaceLayout(config.output_root)
    trials = _read_trials(run_layout, subject, config.fit_lock)
    has_quintiles = config.fit_lock in QUINTILE_LOCKS
    splits, q_dt = _lock_projection_groups(trials, config.condition_set, has_quintiles=has_quintiles)
    if empty := [g for g, rows in splits["fit"].items() if rows.size == 0]:
        raise ValueError(f"{subject} {config.stream} {config.fit_lock}: empty fit group(s) {empty}")

    run_baselines, run_records = None, []
    run_keys = list(zip(trials["condition"].astype(str).str.lower(), trials["run"].astype(str), strict=True)) if config.measure == "db_run" else None
    n_bands, n_cortex, n_times = len(band_idx), int(cortex_mask.sum()), fit_full_times.size
    fit_means = np.empty((n_bands, len(splits["fit"]), int(fit_crop.sum()), n_cortex), dtype=np.float32)
    log10_center = np.empty((n_bands, n_cortex))

    with ExitStack() as stack:
        src = stack.enter_context(h5py.File(_band_power_path(meg_layout, config, subject, config.fit_lock), "r"))
        cache_h = stack.enter_context(h5py.File(cache_dir / f"sub-{subject}.h5", "w"))
        if config.measure == "db_run":
            go_is_fit = config.fit_lock == BASELINE_LOCK
            go_h = src if go_is_fit else stack.enter_context(h5py.File(_band_power_path(meg_layout, config, subject, BASELINE_LOCK), "r"))
            run_baselines, run_records = _subject_run_baselines(
                go_h["power"], trials if go_is_fit else _read_trials(run_layout, subject, BASELINE_LOCK),
                band_idx=band_idx, cortex_mask=cortex_mask, cortex_sources=cortex_sources, go_times=go_h["times"][:], subject=subject,
            )
        n_trials = int(src["power"].shape[0])
        cache_power = cache_h.create_dataset(
            "power", shape=(n_bands, n_trials, n_cortex, n_times), dtype="float32",
            chunks=(1, min(max(n_trials, 1), STATE_SPACE_TRIAL_BLOCK), n_cortex, n_times),
        )
        splits_grp, counts_grp = cache_h.create_group("splits"), cache_h.create_group("counts")
        for prefix, grp_map in splits.items():
            splits_grp.create_dataset(prefix, shape=(n_bands, len(grp_map), n_times, n_cortex), dtype="float64")
        cache_h.create_dataset("trial_id", data=np.array(trials["trial_id"].astype(str).tolist(), dtype="S"))
        if has_quintiles:
            cache_h.create_dataset("quintile_dt_ms", data=np.asarray(q_dt, dtype=np.float64))

        for b_pos, file_b in enumerate(band_idx):
            base_b = np.stack([run_baselines[rk][b_pos] for rk in run_keys], axis=0) if config.measure == "db_run" else None
            band_dc, center_b = _load_band_container(
                src["power"], file_b, cortex_mask, trials, sources=cortex_sources,
                times=fit_full_times, measure=config.measure, baseline_ref=base_b, splits=splits,
            )
            if center_b is not None:
                log10_center[b_pos] = center_b
            for start in range(0, n_trials, STATE_SPACE_TRIAL_BLOCK):
                cache_power[b_pos, start : start + STATE_SPACE_TRIAL_BLOCK] = band_dc.X[start : start + STATE_SPACE_TRIAL_BLOCK]
            for prefix, grp_map in splits.items():
                g_means, g_counts = _aggregate_split_means(band_dc, prefix, list(grp_map))
                splits_grp[prefix][b_pos] = g_means
                if b_pos == 0:
                    counts_grp.create_dataset(prefix, data=g_counts)
                if prefix == "fit":
                    fit_means[b_pos] = g_means[:, fit_crop, :].astype(np.float32)
            del band_dc
            gc.collect()
        fit_counts = counts_grp["fit"][:]

    n_inel = int((~trials["primary_analysis_eligible"].astype("boolean").fillna(False)).sum()) if "primary_analysis_eligible" in trials.columns else 0
    return {
        "subject": subject, "group_names": list(splits["fit"]), "means": fit_means, "counts": fit_counts,
        "baseline_ref": run_baselines if config.measure == "db_run" else log10_center,
        "run_records": run_records, "n_ineligible": n_inel,
    }


def _fit_band_worker(clean_means: np.ndarray, *, config: StateSpaceConfig) -> dict[str, Any]:
    """Run grand-average PCA fit and LOO / split-half replication for one band."""
    _, summary = fit_pca(clean_means, n_components=config.n_components)
    loo_res, sh_res = pca_replication(
        clean_means, summary["components"], top_k=config.top_k_check, loo_median_min=config.loo_median_min,
        loo_min_min=config.loo_min_min, n_splits=config.split_half_n, seed=config.split_half_seed,
    )
    return {"summary": summary, "loo": loo_res, "split_half": sh_res}


def _pass2_subject_worker(
    item: tuple[int, str, Any], *, lock: str, config: StateSpaceConfig, bands: list[str], band_idx: list[int],
    cortex_mask: np.ndarray, cortex_sources: np.ndarray, lock_times: np.ndarray,
    keep_regions_by_band: list[np.ndarray], components_by_band: list[np.ndarray], means_by_band: list[np.ndarray],
    split_prefixes: list[str], k_single: int, fit_cache_dir: Path,
) -> dict[str, Any]:
    """Project one subject/lock onto the fitted PCA basis using ``project_basis``."""
    s_idx, subject, baseline_ref = item
    meg_layout, run_layout = DerivativeLayout(config.bids_root, task=config.task), StateSpaceLayout(config.output_root)
    is_fit, has_quintiles = lock == config.fit_lock, lock in QUINTILE_LOCKS
    st_path = run_layout.pca_single_trials(subject=subject, lock=lock)
    st_path.parent.mkdir(parents=True, exist_ok=True)
    band_results, split_counts, n_inel = [], {}, 0
    src_path = fit_cache_dir / f"sub-{subject}.h5" if is_fit else _band_power_path(meg_layout, config, subject, lock)

    with h5py.File(src_path, "r") as src, h5py.File(st_path, "w") as dst:
        if is_fit:
            n_trials, tids = int(src["power"].shape[1]), src["trial_id"][:]
            q_dt = src["quintile_dt_ms"][:].tolist() if has_quintiles else []
            split_counts = {p: src["counts"][p][:] for p in split_prefixes}
        else:
            trials = _read_trials(run_layout, subject, lock)
            if "primary_analysis_eligible" in trials.columns:
                n_inel = int((~trials["primary_analysis_eligible"].astype("boolean").fillna(False)).sum())
            splits, q_dt = _lock_projection_groups(trials, config.condition_set, has_quintiles=has_quintiles)
            run_keys = list(zip(trials["condition"].astype(str).str.lower(), trials["run"].astype(str), strict=True)) if config.measure == "db_run" else None
            n_trials, tids = int(src["power"].shape[0]), np.array(trials["trial_id"].astype(str).tolist(), dtype="S")

        st_ds = dst.create_dataset(
            "scores", shape=(len(bands), tids.size, lock_times.size, k_single), dtype="float32",
            chunks=(1, min(max(int(tids.size), 1), STATE_SPACE_TRIAL_BLOCK), lock_times.size, k_single),
        )
        for k, v in (("bands", np.array(bands, dtype="S")), ("times", lock_times), ("trial_id", tids)):
            dst.create_dataset(k, data=v)
        dst.attrs.update({"subject": subject, "lock": lock, "stream": config.stream, "n_components": k_single})

        for b_pos, file_b in enumerate(band_idx):
            keep, comp, mean = keep_regions_by_band[b_pos], components_by_band[b_pos], means_by_band[b_pos]
            if is_fit:
                _project_single_trials_band(src["power"], st_ds, b_pos=b_pos, keep_regions=keep, components=comp[:k_single], mean=mean, n_trials=n_trials)
                split_means = {p: src["splits"][p][b_pos] for p in split_prefixes}
            else:
                base_b = np.stack([baseline_ref[rk][b_pos] for rk in run_keys], axis=0) if config.measure == "db_run" else baseline_ref[b_pos]
                band_dc, _ = _load_band_container(
                    src["power"], file_b, cortex_mask, trials, sources=cortex_sources,
                    times=lock_times, measure=config.measure, baseline_ref=base_b, splits=splits,
                )
                _project_single_trials_band(band_dc.X, st_ds, b_pos=b_pos, keep_regions=keep, components=comp[:k_single], mean=mean, n_trials=n_trials)
                split_means = {}
                for prefix, grp_map in splits.items():
                    split_means[prefix], g_counts = _aggregate_split_means(band_dc, prefix, list(grp_map))
                    if b_pos == 0:
                        split_counts[prefix] = g_counts
                del band_dc
                gc.collect()
            scores = {p: np.asarray(project_basis(arr[..., keep], comp, mean), dtype=np.float32) for p, arr in split_means.items()}
            band_results.append({"fit_g": split_means["fit"][..., keep].astype(np.float32), "scores": scores})

    return {
        "s_idx": s_idx, "subject": subject, "st_path": st_path, "q_dt": q_dt,
        "band_results": band_results, "split_counts": split_counts, "n_ineligible": n_inel,
    }


def _write_run_baselines(
    run_layout: StateSpaceLayout, config: StateSpaceConfig, bands: list[str],
    cortex_sources: np.ndarray, records: list[dict[str, Any]],
) -> tuple[list[Path], list[dict[str, Any]]]:
    """Write ``run_baselines.h5`` and ``run_baseline_counts.tsv`` for ``db_run``."""
    if not records:
        return [], []
    rb_h5 = _write_h5(
        run_layout.pca_run_baselines(),
        {
            **{k: np.array([r[k] for r in records], dtype="S") for k in ("subject", "condition", "run")},
            "n_go_trials": np.array([r["n_go_trials"] for r in records], dtype=np.int32),
            "bands": np.array(bands, dtype="S"), "sources": np.array(cortex_sources, dtype="S"),
            **{k: np.stack([r[k] for r in records], axis=0) for k in ("b_run_linear", "mean_log10_power")},
        },
        {"stream": config.stream, "source_method": config.source_method, "space": PARCELLATION,
         "baseline_window_s": list(DB_RUN_BASELINE_S), "min_trials_flag": int(RUN_BASELINE_MIN_TRIALS)},
    )
    rb_tsv = run_layout.pca_run_baseline_counts()
    pd.DataFrame([
        {"subject": r["subject"], "stream": config.stream, "source_method": config.source_method, "condition": r["condition"],
         "run": r["run"], "n_go_trials": int(r["n_go_trials"]), "below_10_trials": int(r["n_go_trials"]) < RUN_BASELINE_MIN_TRIALS}
        for r in records
    ]).to_csv(rb_tsv, sep="\t", index=False)
    below = [{k: r[k] for k in ("subject", "condition", "run", "n_go_trials")} for r in records if r["n_go_trials"] < RUN_BASELINE_MIN_TRIALS]
    return [rb_h5, rb_tsv], below


def fit_state_space_basis(
    config: StateSpaceConfig, meg_layout: DerivativeLayout, run_layout: StateSpaceLayout,
    subjects: list[str], *, workers: int, t0: float,
) -> _FitState:
    """Pass 1: read fit-lock once, compute group means via DataContainer, fit PCA + replication."""
    bands, n_bands = list(config.bands), len(config.bands)
    with h5py.File(_band_power_path(meg_layout, config, subjects[0], config.fit_lock), "r") as handle:
        all_sources, file_bands, fit_full_times = handle["sources"].asstr()[:].tolist(), handle["bands"].asstr()[:].tolist(), handle["times"][:]
    cortex_mask = ~np.isin(all_sources, VOLUME_LABELS)
    cortex_sources, band_idx = np.array(all_sources)[cortex_mask], [file_bands.index(b) for b in bands]
    fit_crop = window_mask(fit_full_times, config.fit_window_s, tol=1e-9)
    fit_times, cache_dir = fit_full_times[fit_crop], run_layout.output_root / "_tmp_fit_lock"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[pca] pass1: reading {len(subjects)} subjects ({config.fit_lock}) with {min(workers, len(subjects))} worker(s)", file=sys.stderr, flush=True)
    p1_results = run_task_batch(
        subjects,
        partial(_pass1_subject_worker, config=config, band_idx=band_idx, cortex_mask=cortex_mask,
                cortex_sources=cortex_sources, fit_full_times=fit_full_times, fit_crop=fit_crop, cache_dir=cache_dir),
        workers,
    )
    baseline_refs = {res["subject"]: res["baseline_ref"] for res in p1_results}
    all_run_records = [rec for res in p1_results for rec in res["run_records"]]
    fit_group_names = p1_results[0]["group_names"]
    fit_means_all, fit_counts_all = np.stack([r["means"] for r in p1_results], axis=1), np.stack([r["counts"] for r in p1_results], axis=0)

    keep_regions_by_band, clean_band_means = [], []
    for b_pos in range(n_bands):
        band_means = fit_means_all[b_pos]
        finite_mask = np.isfinite(band_means)
        all_finite = finite_mask.all(axis=2)
        if np.any(sparse := finite_mask.any(axis=2) & ~all_finite):
            s_i, g_i, r_i = np.argwhere(sparse)[0]
            raise ValueError(
                f"Band {bands[b_pos]!r} has sparse time-sample NaN(s) ({int((~finite_mask[s_i, g_i, :, r_i]).sum())} samples) "
                f"in subject={subjects[int(s_i)]!r}, group={fit_group_names[int(g_i)]!r}, region={cortex_sources[int(r_i)]!r}"
            )
        keep = all_finite.all(axis=(0, 1))
        if not np.any(keep):
            raise ValueError(f"Band {bands[b_pos]!r}: no finite cortical regions")
        keep_regions_by_band.append(keep)
        clean_band_means.append(band_means[..., keep].copy())
    del fit_means_all

    print(f"[pca] fit+replication: {n_bands} bands (LOO + {config.split_half_n} split-halves) with {min(workers, n_bands)} worker(s) [elapsed={time.perf_counter() - t0:.1f}s]", file=sys.stderr, flush=True)
    fit_band_res = run_task_batch(clean_band_means, partial(_fit_band_worker, config=config), workers)
    del clean_band_means

    fit_summaries = [r["summary"] for r in fit_band_res]
    outputs, runs_below_10 = _write_run_baselines(run_layout, config, bands, cortex_sources, all_run_records)
    summary_rows: list[dict[str, Any]] = []
    for b_pos, band in enumerate(bands):
        keep = keep_regions_by_band[b_pos]
        kept_sources, dropped_sources = cortex_sources[keep], cortex_sources[~keep]
        summary, loo_res, sh_res = fit_summaries[b_pos], fit_band_res[b_pos]["loo"], fit_band_res[b_pos]["split_half"]
        outputs.extend([
            _write_h5(
                run_layout.pca_band(band=band),
                {**summary, "fit_counts": fit_counts_all, "subjects": np.array(subjects, dtype="S"),
                 "fit_groups": np.array(fit_group_names, dtype="S"), "sources": np.array(kept_sources, dtype="S"),
                 "dropped_sources": np.array(dropped_sources, dtype="S"), "fit_times": fit_times},
                {"band": band, "stream": config.stream, "source_method": config.source_method, "fit_lock": config.fit_lock,
                 "condition_set": config.condition_set, "measure": config.measure, "projection": "centred",
                 "n_regions": int(kept_sources.size), "n_components": int(summary["components"].shape[0])},
            ),
            _write_h5(
                run_layout.pca_replication(band=band), {"loo": loo_res, "split_half": sh_res},
                {"band": band, "top_k": int(config.top_k_check), "loo_median_min": float(config.loo_median_min),
                 "loo_min_min": float(config.loo_min_min), "split_half_n": int(config.split_half_n),
                 "split_half_seed": int(config.split_half_seed), "split_half_median_min": float(config.split_half_median_min),
                 "split_half_q05_min": float(config.split_half_q05_min)},
            ),
        ])
        for pc_i in range(len(loo_res["median_abs_cos"])):
            sh_med, sh_q05, sh_min = float(sh_res["median_abs_cos"][pc_i]), float(sh_res["q05_abs_cos"][pc_i]), float(sh_res["min_abs_cos"][pc_i])
            loo_pass = bool(loo_res["passed"][pc_i])
            sh_pass = bool(sh_med >= config.split_half_median_min and sh_q05 >= config.split_half_q05_min) if np.isfinite(sh_med) and np.isfinite(sh_q05) else None
            summary_rows.append({
                "band": band, "component": pc_i + 1, "n_regions": int(kept_sources.size),
                "n_components_stored": int(summary["components"].shape[0]), "evr": float(summary["explained_variance_ratio"][pc_i]),
                "participation_ratio": float(summary["participation_ratio"]), "loo_median_abs_cos": float(loo_res["median_abs_cos"][pc_i]),
                "loo_min_abs_cos": float(loo_res["min_abs_cos"][pc_i]), "loo_n_rank_changed": int(np.sum(loo_res["rank_shifts"][:, pc_i] != 0)),
                "loo_pass": loo_pass, "split_half_median_abs_cos": sh_med, "split_half_q05_abs_cos": sh_q05,
                "split_half_min_abs_cos": sh_min, "split_half_pass": sh_pass, "named": bool(loo_pass and sh_pass) if sh_pass is not None else None,
            })

    summary_path = run_layout.pca_summary()
    pd.DataFrame(summary_rows).to_csv(summary_path, sep="\t", index=False)
    outputs.append(summary_path)
    return _FitState(
        bands=bands, band_idx=band_idx, cortex_mask=cortex_mask, cortex_sources=cortex_sources,
        fit_full_times=fit_full_times, fit_group_names=fit_group_names, baseline_refs=baseline_refs,
        keep_regions_by_band=keep_regions_by_band, fit_summaries=fit_summaries, fit_cache_dir=cache_dir, outputs=outputs,
        health={
            "n_regions_by_band": {b: int(k.sum()) for b, k in zip(bands, keep_regions_by_band)},
            "n_components_by_band": {b: int(s["components"].shape[0]) for b, s in zip(bands, fit_summaries)},
            "n_runs_total": len(all_run_records), "n_runs_below_10_go_trials": len(runs_below_10),
            "runs_below_10_go_trials": runs_below_10,
            "ineligible_trials_by_lock": {config.fit_lock: {r["subject"]: r["n_ineligible"] for r in p1_results}},
        },
    )


def project_state_space_locks(
    config: StateSpaceConfig, meg_layout: DerivativeLayout, run_layout: StateSpaceLayout,
    subjects: list[str], fit_state: _FitState, *, workers: int, t0: float,
) -> tuple[list[Path], list[str], dict[str, int]]:
    """Pass 2: project all locks onto the shared PCA basis, reusing the Pass 1 fit-lock cache."""
    bands, n_bands, n_subjects = fit_state.bands, len(fit_state.bands), len(subjects)
    project_locks = list(dict.fromkeys([*config.project_locks, config.fit_lock]))
    ordered_locks = [config.fit_lock, *(lk for lk in project_locks if lk != config.fit_lock)]
    nan_count_fit_lock = {b: 0 for b in bands}
    components_by_band, means_by_band = [s["components"] for s in fit_state.fit_summaries], [s["mean"] for s in fit_state.fit_summaries]
    k_single = min(config.single_trial_components, min(c.shape[0] for c in components_by_band))
    p2_items = [(s_idx, subject, fit_state.baseline_refs[subject]) for s_idx, subject in enumerate(subjects)]
    outputs: list[Path] = []

    for lock in ordered_locks:
        if lock == config.fit_lock:
            lock_times = fit_state.fit_full_times
        else:
            with h5py.File(_band_power_path(meg_layout, config, subjects[0], lock), "r") as handle:
                lock_times = handle["times"][:]
        n_t, has_quintiles = lock_times.size, lock in QUINTILE_LOCKS
        first_splits, _ = _lock_projection_groups(_read_trials(run_layout, subjects[0], lock), config.condition_set, has_quintiles=has_quintiles)
        split_names = {prefix: list(grp_map) for prefix, grp_map in first_splits.items()}

        with ExitStack() as stack:
            pca_handles = [stack.enter_context(h5py.File(run_layout.pca_band(band=band), "a")) for band in bands]
            lock_groups, grand_sums, grand_ns = [], [], []
            for b_pos in range(n_bands):
                n_comp, n_keep = components_by_band[b_pos].shape[0], int(fit_state.keep_regions_by_band[b_pos].sum())
                grp = pca_handles[b_pos].create_group(f"projections/{lock}")
                grp.create_dataset("times", data=lock_times)
                for prefix, names in split_names.items():
                    grp.create_dataset(f"{prefix}_scores", shape=(n_subjects, len(names), n_t, n_comp), dtype="float32", fillvalue=np.nan)
                    grp.create_dataset(f"{prefix}_counts", shape=(n_subjects, len(names)), dtype="int32")
                    if prefix != "fit":
                        grp.create_dataset(f"{prefix}_names", data=np.array(names, dtype="S"))
                if has_quintiles:
                    grp.create_dataset("quintile_dt_ms", shape=(n_subjects, len(split_names["quintile"])), dtype="float64", fillvalue=np.nan)
                lock_groups.append(grp)
                grand_sums.append(np.zeros((len(fit_state.fit_group_names), n_t, n_keep), dtype=np.float64))
                grand_ns.append(np.zeros((len(fit_state.fit_group_names), n_t, n_keep), dtype=np.float64))

            print(f"[pca] pass2 lock={lock}: {n_subjects} subjects with {min(workers, n_subjects)} worker(s) [elapsed={time.perf_counter() - t0:.1f}s]", file=sys.stderr, flush=True)
            p2_worker = partial(
                _pass2_subject_worker, lock=lock, config=config, bands=bands, band_idx=fit_state.band_idx,
                cortex_mask=fit_state.cortex_mask, cortex_sources=fit_state.cortex_sources, lock_times=lock_times,
                keep_regions_by_band=fit_state.keep_regions_by_band, components_by_band=components_by_band,
                means_by_band=means_by_band, split_prefixes=list(split_names), k_single=k_single, fit_cache_dir=fit_state.fit_cache_dir,
            )
            ineligible_lock: dict[str, int] = {}
            for batch_start in range(0, len(p2_items), workers):
                for res in run_task_batch(p2_items[batch_start : batch_start + workers], p2_worker, workers):
                    s_idx = res["s_idx"]
                    outputs.append(res["st_path"])
                    ineligible_lock[res["subject"]] = res["n_ineligible"]
                    for b_pos in range(n_bands):
                        grp, bres = lock_groups[b_pos], res["band_results"][b_pos]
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
            if lock != config.fit_lock:
                fit_state.health.setdefault("ineligible_trials_by_lock", {})[lock] = ineligible_lock
            for b_pos in range(n_bands):
                with np.errstate(divide="ignore", invalid="ignore"):
                    ga_lock = grand_sums[b_pos] / grand_ns[b_pos]
                lock_groups[b_pos].create_dataset("projected_variance_ratio", data=projected_explained_variance(ga_lock, components_by_band[b_pos], means_by_band[b_pos]))
        if lock == config.fit_lock:
            shutil.rmtree(fit_state.fit_cache_dir, ignore_errors=True)

    return outputs, project_locks, nan_count_fit_lock


def fit_state_space_pca(
    config: StateSpaceConfig, *, config_path: str | Path | None = None, n_jobs: int = 1
) -> WorkflowResult:
    """Step 2: fit shared press-locked PCA, project all locks/splits, run replication checks."""
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    env_at_start = runtime_provenance(packages=STATE_SPACE_PACKAGES)
    workers = resolve_n_jobs(n_jobs)
    meg_layout, run_layout = DerivativeLayout(config.bids_root, task=config.task), StateSpaceLayout(config.output_root)
    subjects = resolve_subjects(config.bids_root, config.subjects)

    cache_dir = run_layout.output_root / "_tmp_fit_lock"
    try:
        fit_state = fit_state_space_basis(config, meg_layout, run_layout, subjects, workers=workers, t0=t0)
        proj_outputs, project_locks, nan_count_fit_lock = project_state_space_locks(
            config, meg_layout, run_layout, subjects, fit_state, workers=workers, t0=t0
        )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    outputs = [*fit_state.outputs, *proj_outputs]
    prov = write_step_provenance(
        run_layout, step="pca", config=config, config_path=config_path,
        elapsed_s=time.perf_counter() - t0, started_utc=started_utc, env_at_start=env_at_start,
        health={
            "n_subjects": len(subjects), "bands": fit_state.bands, "project_locks": project_locks,
            **fit_state.health, "nan_count_fit_scores_fit_lock": nan_count_fit_lock,
        },
    )
    outputs.append(prov)
    return WorkflowResult(stage="state_space_pca", outputs=tuple(outputs), settings=config.to_dict())


__all__ = ["fit_state_space_basis", "fit_state_space_pca", "project_state_space_locks"]
