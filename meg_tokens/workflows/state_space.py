"""Step 2 workflow: measure transform, DataContainer group means, PCA fit, replication, projections."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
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
from meg_tokens.core import StateSpaceConfig, WorkflowResult, constants as const
from meg_tokens.io import DerivativeLayout, StateSpaceLayout, require_file
from meg_tokens.io.provenance import STATE_SPACE_PACKAGES, runtime_provenance, write_step_provenance
from meg_tokens.meg.evoked import build_condition_groups, build_error_groups, build_quintile_groups
from meg_tokens.meg.meg_bids import resolve_subjects
from meg_tokens.meg.sources import VOLUME_LABELS


def _band_power_path(meg_layout: DerivativeLayout, config: StateSpaceConfig, subject: str, lock: str) -> Path:
    path = meg_layout.band_power(subject=subject, stream=config.stream, lock=lock, space=const.PARCELLATION, variant=config.source_variant)
    return require_file(path, purpose=f"{subject} {config.stream} {lock} band power")


def _read_trials(run_layout: StateSpaceLayout, subject: str, lock: str) -> pd.DataFrame:
    path = require_file(run_layout.trial_table(subject=subject, lock=lock), purpose=f"{subject} {lock} trial table")
    return pd.read_csv(path, sep="\t", low_memory=False)


def _write_h5(path: Path, datasets: Mapping[str, Any], attrs: Mapping[str, Any]) -> Path:
    """Write flat or one-level grouped HDF5 datasets and root attributes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        for key, val in datasets.items():
            grp, items = (handle.create_group(key), val.items()) if isinstance(val, Mapping) else (handle, ((key, val),))
            for k, v in items:
                grp.create_dataset(k, data=v)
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
    arr = np.empty((n_trials, n_cortex, len(times)), dtype=np.float64)
    for start in range(0, n_trials, const.STATE_SPACE_TRIAL_BLOCK):
        blk = power_ds[start : start + const.STATE_SPACE_TRIAL_BLOCK, band_idx][:, cortex_mask, :]
        arr[start : start + const.STATE_SPACE_TRIAL_BLOCK] = blk if time_mask is None else blk[..., time_mask]
    coords: dict[str, Any] = {"space": sources, "time": times, **(extra_coords or {})}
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
    for start in range(0, n_trials, const.STATE_SPACE_TRIAL_BLOCK):
        blk = arr[start : start + const.STATE_SPACE_TRIAL_BLOCK]
        sums += np.nansum(blk, axis=(0, 2))
        cnts += np.isfinite(blk).sum(axis=(0, 2))
    center = np.divide(sums, cnts, out=np.full(n_cortex, np.nan), where=cnts > 0)
    arr -= center[None, :, None]
    return dc, center


def _aggregate_split_means(
    container: DataContainer, split_col: str, group_names: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-group means ``(n_groups, n_times, n_cortex)`` and counts via ``DataContainer``."""
    names = list(group_names)
    valid = np.isin(container.coords[split_col], names)
    if not valid.any():
        return np.full((len(names), container.shape[2], container.shape[1]), np.nan), np.zeros(len(names), dtype=np.int32)
    sub = container.select(**{split_col: names}) if valid.mean() < 0.5 else container
    agg = sub.aggregate(by=split_col, stats="mean", min_count=1, on_insufficient="collect")
    counts = agg.data.coords["epoch_count"].reindex(obs=names, fill_value=0).to_numpy().astype(np.int32)
    return np.swapaxes(agg.data.reindex(obs=names).to_numpy(), 1, 2), counts


def _subject_run_baselines(
    go_power: h5py.Dataset, go_trials: pd.DataFrame, *, band_idx: Sequence[int],
    cortex_mask: np.ndarray, cortex_sources: np.ndarray, go_times: np.ndarray, subject: str,
) -> tuple[dict[tuple[str, str], np.ndarray], list[dict[str, Any]]]:
    """Compute per-run pre-go linear baseline and mean log10 power via ``DataContainer``."""
    pairs = list(zip(go_trials["condition"].astype(str).str.lower(), go_trials["run"].astype(str), strict=True))
    run_labels, unique_pairs = np.array([f"{c}|{r}" for c, r in pairs], dtype=object), sorted(set(pairs))
    unique_labels, span = [f"{c}|{r}" for c, r in unique_pairs], window_mask(go_times, const.DB_RUN_BASELINE_S, tol=1e-9)
    b_run, mean_log10 = (np.full((len(unique_pairs), len(band_idx), int(cortex_mask.sum())), np.nan) for _ in range(2))
    for b_pos, file_b in enumerate(band_idx):
        stacked = _load_band_container(
            go_power, file_b, cortex_mask, go_trials, sources=cortex_sources,
            times=go_times[span], time_mask=span, extra_coords={"run_key": run_labels},
        )[0].stack(("obs", "time"), new_dim="obs")
        lin_x = np.where(np.isfinite(stacked.X), stacked.X, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_x = np.where(np.isfinite(lg := np.log10(lin_x)), lg, np.nan)
        for dst, x in ((b_run, lin_x), (mean_log10, log_x)):
            dst[:, b_pos] = stacked.replace(X=x).aggregate(by="run_key", stats="mean", min_count=1, on_insufficient="collect").data.reindex(obs=unique_labels).to_numpy()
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
    splits = {
        "fit": build_condition_groups(trials, condition_set), "class12": build_condition_groups(trials, "12classes"),
        "err_ev": err["by_evidence_side"], "err_ch": err["by_chosen_side"],
    }
    if not has_quintiles:
        return splits, []
    splits["quintile"], q_dt = build_quintile_groups(trials)
    return splits, list(q_dt.values())


def _project_single_trials_band(
    power_band: np.ndarray | h5py.Dataset, out_ds: h5py.Dataset, *,
    b_pos: int, keep_regions: np.ndarray, components: np.ndarray, mean: np.ndarray, n_trials: int,
) -> None:
    """Project one band's single-trial power ``(n_trials, n_cortex, n_times)`` via ``project_basis``."""
    comp_32, mean_32 = np.asarray(components, dtype=np.float32), np.asarray(mean, dtype=np.float32)
    for start in range(0, n_trials, const.STATE_SPACE_TRIAL_BLOCK):
        stop = min(start + const.STATE_SPACE_TRIAL_BLOCK, n_trials)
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
    splits, q_dt = _lock_projection_groups(trials, config.condition_set, has_quintiles=config.fit_lock in const.QUINTILE_LOCKS)
    if empty := [g for g, rows in splits["fit"].items() if rows.size == 0]:
        raise ValueError(f"{subject} {config.stream} {config.fit_lock}: empty fit group(s) {empty}")
    run_baselines, run_records, run_keys = None, [], None
    n_bands, n_cortex, n_times = len(band_idx), int(cortex_mask.sum()), fit_full_times.size
    fit_means = np.empty((n_bands, len(splits["fit"]), int(fit_crop.sum()), n_cortex), dtype=np.float32)
    log10_center = np.empty((n_bands, n_cortex))
    n_inel = int((~trials["primary_analysis_eligible"].astype("boolean").fillna(False)).sum()) if "primary_analysis_eligible" in trials.columns else 0

    with ExitStack() as stack:
        src = stack.enter_context(h5py.File(_band_power_path(meg_layout, config, subject, config.fit_lock), "r"))
        cache_h = stack.enter_context(h5py.File(cache_dir / f"sub-{subject}.h5", "w"))
        if config.measure == "db_run":
            run_keys = list(zip(trials["condition"].astype(str).str.lower(), trials["run"].astype(str), strict=True))
            go_is_fit = config.fit_lock == const.BASELINE_LOCK
            go_h = src if go_is_fit else stack.enter_context(h5py.File(_band_power_path(meg_layout, config, subject, const.BASELINE_LOCK), "r"))
            run_baselines, run_records = _subject_run_baselines(
                go_h["power"], trials if go_is_fit else _read_trials(run_layout, subject, const.BASELINE_LOCK),
                band_idx=band_idx, cortex_mask=cortex_mask, cortex_sources=cortex_sources, go_times=go_h["times"][:], subject=subject,
            )
        n_trials = int(src["power"].shape[0])
        cache_power = cache_h.create_dataset("power", shape=(n_bands, n_trials, n_cortex, n_times), dtype="float32",
                                             chunks=(1, min(max(n_trials, 1), const.STATE_SPACE_TRIAL_BLOCK), n_cortex, n_times))
        splits_grp, counts_grp = cache_h.create_group("splits"), cache_h.create_group("counts")
        cache_h.create_dataset("trial_id", data=np.array(trials["trial_id"].astype(str).tolist(), dtype="S"))
        if q_dt:
            cache_h.create_dataset("quintile_dt_ms", data=np.asarray(q_dt, dtype=np.float64))
        for b_pos, file_b in enumerate(band_idx):
            base_b = np.stack([run_baselines[rk][b_pos] for rk in run_keys]) if run_keys is not None else None
            band_dc, center_b = _load_band_container(
                src["power"], file_b, cortex_mask, trials, sources=cortex_sources,
                times=fit_full_times, measure=config.measure, baseline_ref=base_b, splits=splits,
            )
            if center_b is not None:
                log10_center[b_pos] = center_b
            for start in range(0, n_trials, const.STATE_SPACE_TRIAL_BLOCK):
                cache_power[b_pos, start : start + const.STATE_SPACE_TRIAL_BLOCK] = band_dc.X[start : start + const.STATE_SPACE_TRIAL_BLOCK]
            agg_res = {p: _aggregate_split_means(band_dc, p, list(m)) for p, m in splits.items()}
            for p, (g_means, g_counts) in agg_res.items():
                if b_pos == 0:
                    splits_grp.create_dataset(p, shape=(n_bands, *g_means.shape), dtype="float64")
                    counts_grp.create_dataset(p, data=g_counts)
                splits_grp[p][b_pos] = g_means
            fit_means[b_pos] = agg_res["fit"][0][:, fit_crop, :].astype(np.float32)
            del band_dc
            gc.collect()
        return {"subject": subject, "group_names": list(splits["fit"]), "means": fit_means, "counts": counts_grp["fit"][:],
                "baseline_ref": run_baselines if config.measure == "db_run" else log10_center,
                "run_records": run_records, "n_ineligible": n_inel}


def _fit_band_worker(clean_means: np.ndarray, *, config: StateSpaceConfig) -> dict[str, Any]:
    """Run grand-average PCA fit and LOO / split-half replication for one band."""
    _, summary = fit_pca(clean_means, n_components=config.n_components)
    loo_res, sh_res = pca_replication(
        clean_means, summary["components"], top_k=config.top_k_check, loo_median_min=config.loo_median_min,
        loo_min_min=config.loo_min_min, n_splits=config.split_half_n, seed=config.split_half_seed,
    )
    return {"summary": summary, "loo": loo_res, "split_half": sh_res}


def _pass2_subject_worker(
    item: tuple[int, str, Any], *, lock: str, config: StateSpaceConfig, bands: list[str], cortex_mask: np.ndarray,
    cortex_sources: np.ndarray, lock_times: np.ndarray, band_models: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    split_prefixes: list[str], k_single: int, fit_cache_dir: Path,
) -> dict[str, Any]:
    """Project one subject/lock onto the fitted PCA basis using ``project_basis``."""
    s_idx, subject, baseline_ref = item
    meg_layout, run_layout = DerivativeLayout(config.bids_root, task=config.task), StateSpaceLayout(config.output_root)
    is_fit, has_quintiles = lock == config.fit_lock, lock in const.QUINTILE_LOCKS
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
            n_inel = int((~trials["primary_analysis_eligible"].astype("boolean").fillna(False)).sum()) if "primary_analysis_eligible" in trials.columns else 0
            splits, q_dt = _lock_projection_groups(trials, config.condition_set, has_quintiles=has_quintiles)
            run_keys = list(zip(trials["condition"].astype(str).str.lower(), trials["run"].astype(str), strict=True)) if config.measure == "db_run" else None
            n_trials, tids = int(src["power"].shape[0]), np.array(trials["trial_id"].astype(str).tolist(), dtype="S")
        st_ds = dst.create_dataset("scores", shape=(len(bands), tids.size, lock_times.size, k_single), dtype="float32",
                                   chunks=(1, min(max(int(tids.size), 1), const.STATE_SPACE_TRIAL_BLOCK), lock_times.size, k_single))
        for k, v in (("bands", np.array(bands, dtype="S")), ("times", lock_times), ("trial_id", tids)):
            dst.create_dataset(k, data=v)
        dst.attrs.update({"subject": subject, "lock": lock, "stream": config.stream, "n_components": k_single})
        for b_pos, (file_b, keep, comp, mean) in enumerate(band_models):
            if is_fit:
                _project_single_trials_band(src["power"], st_ds, b_pos=b_pos, keep_regions=keep, components=comp[:k_single], mean=mean, n_trials=n_trials)
                split_means = {p: src["splits"][p][b_pos] for p in split_prefixes}
            else:
                base_b = np.stack([baseline_ref[rk][b_pos] for rk in run_keys]) if run_keys is not None else baseline_ref[b_pos]
                band_dc, _ = _load_band_container(
                    src["power"], file_b, cortex_mask, trials, sources=cortex_sources,
                    times=lock_times, measure=config.measure, baseline_ref=base_b, splits=splits,
                )
                _project_single_trials_band(band_dc.X, st_ds, b_pos=b_pos, keep_regions=keep, components=comp[:k_single], mean=mean, n_trials=n_trials)
                agg_res = {p: _aggregate_split_means(band_dc, p, list(m)) for p, m in splits.items()}
                split_means = {p: m for p, (m, _) in agg_res.items()}
                if b_pos == 0:
                    split_counts = {p: c for p, (_, c) in agg_res.items()}
                del band_dc
                gc.collect()
            scores = {p: np.asarray(project_basis(arr[..., keep], comp, mean), dtype=np.float32) for p, arr in split_means.items()}
            band_results.append({"fit_g": split_means["fit"][..., keep].astype(np.float32), "scores": scores})
    return {"s_idx": s_idx, "subject": subject, "st_path": st_path, "q_dt": q_dt,
            "band_results": band_results, "split_counts": split_counts, "n_ineligible": n_inel}


def fit_state_space_basis(
    config: StateSpaceConfig, meg_layout: DerivativeLayout, run_layout: StateSpaceLayout,
    subjects: list[str], *, workers: int, t0: float, cache_dir: Path,
) -> tuple[list[Path], dict[str, Any], dict[str, Any]]:
    """Pass 1: read fit-lock once, fit grand-average PCA and replication, write basis files."""
    bands, n_subjects, n_bands = list(config.bands), len(subjects), len(config.bands)
    with h5py.File(_band_power_path(meg_layout, config, subjects[0], config.fit_lock), "r") as handle:
        all_sources, file_bands, fit_full_times = handle["sources"].asstr()[:].tolist(), handle["bands"].asstr()[:].tolist(), handle["times"][:]
    cortex_mask = ~np.isin(all_sources, VOLUME_LABELS)
    cortex_sources, band_idx = np.array(all_sources)[cortex_mask], [file_bands.index(b) for b in bands]
    fit_crop = window_mask(fit_full_times, config.fit_window_s, tol=1e-9)
    fit_times = fit_full_times[fit_crop]
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[pca] pass1: reading {n_subjects} subjects ({config.fit_lock}) with {min(workers, n_subjects)} worker(s)", file=sys.stderr, flush=True)
    p1_results = run_task_batch(subjects, partial(_pass1_subject_worker, config=config, band_idx=band_idx, cortex_mask=cortex_mask,
                                                  cortex_sources=cortex_sources, fit_full_times=fit_full_times, fit_crop=fit_crop, cache_dir=cache_dir), workers)
    baseline_refs = {r["subject"]: r["baseline_ref"] for r in p1_results}
    all_run_records = [rec for r in p1_results for rec in r["run_records"]]
    fit_group_names = p1_results[0]["group_names"]
    fit_means_all, fit_counts_all = np.stack([r["means"] for r in p1_results], axis=1), np.stack([r["counts"] for r in p1_results], axis=0)
    keep_regions_by_band, clean_band_means = [], []
    for b_pos, band in enumerate(bands):
        fin = np.isfinite(fit_means_all[b_pos])
        all_fin = fin.all(axis=2)
        if np.any(sparse := fin.any(axis=2) & ~all_fin):
            s_i, g_i, r_i = (int(x) for x in np.argwhere(sparse)[0])
            raise ValueError(
                f"Band {band!r} has sparse time-sample NaN(s) ({int((~fin[s_i, g_i, :, r_i]).sum())} samples) "
                f"in subject={subjects[s_i]!r}, group={fit_group_names[g_i]!r}, region={cortex_sources[r_i]!r}"
            )
        if not np.any(keep := all_fin.all(axis=(0, 1))):
            raise ValueError(f"Band {band!r}: no finite cortical regions")
        keep_regions_by_band.append(keep)
        clean_band_means.append(fit_means_all[b_pos][..., keep].copy())
    del fit_means_all

    print(f"[pca] fit+replication: {n_bands} bands (LOO + {config.split_half_n} split-halves) with {min(workers, n_bands)} worker(s) [elapsed={time.perf_counter() - t0:.1f}s]", file=sys.stderr, flush=True)
    fit_band_res = run_task_batch(clean_band_means, partial(_fit_band_worker, config=config), workers)
    del clean_band_means

    outputs: list[Path] = []
    runs_below_10 = [{k: r[k] for k in ("subject", "condition", "run", "n_go_trials")} for r in all_run_records if r["n_go_trials"] < const.RUN_BASELINE_MIN_TRIALS]
    if all_run_records:
        outputs.append(_write_h5(run_layout.pca_run_baselines(), {
            **{k: np.array([r[k] for r in all_run_records], dtype="S") for k in ("subject", "condition", "run")},
            "n_go_trials": np.array([r["n_go_trials"] for r in all_run_records], dtype=np.int32),
            "bands": np.array(bands, dtype="S"), "sources": np.array(cortex_sources, dtype="S"),
            **{k: np.stack([r[k] for r in all_run_records]) for k in ("b_run_linear", "mean_log10_power")},
        }, {"stream": config.stream, "source_method": config.source_method, "space": const.PARCELLATION,
            "baseline_window_s": list(const.DB_RUN_BASELINE_S), "min_trials_flag": int(const.RUN_BASELINE_MIN_TRIALS)}))
        pd.DataFrame([
            {"subject": r["subject"], "stream": config.stream, "source_method": config.source_method, "condition": r["condition"],
             "run": r["run"], "n_go_trials": int(r["n_go_trials"]), "below_10_trials": int(r["n_go_trials"]) < const.RUN_BASELINE_MIN_TRIALS}
            for r in all_run_records
        ]).to_csv(rb_tsv := run_layout.pca_run_baseline_counts(), sep="\t", index=False)
        outputs.append(rb_tsv)

    summary_rows: list[dict[str, Any]] = []
    for band, keep, res in zip(bands, keep_regions_by_band, fit_band_res, strict=True):
        summary, loo_res, sh_res = res["summary"], res["loo"], res["split_half"]
        kept_sources, dropped_sources = cortex_sources[keep], cortex_sources[~keep]
        outputs.append(_write_h5(run_layout.pca_band(band=band), {
            **summary, "fit_counts": fit_counts_all, "subjects": np.array(subjects, dtype="S"),
            "fit_groups": np.array(fit_group_names, dtype="S"), "sources": np.array(kept_sources, dtype="S"),
            "dropped_sources": np.array(dropped_sources, dtype="S"), "fit_times": fit_times,
        }, {"band": band, "stream": config.stream, "source_method": config.source_method, "fit_lock": config.fit_lock,
            "condition_set": config.condition_set, "measure": config.measure, "projection": "centred",
            "n_regions": int(kept_sources.size), "n_components": int(summary["components"].shape[0])}))
        outputs.append(_write_h5(run_layout.pca_replication(band=band), {"loo": loo_res, "split_half": sh_res},
            {"band": band, "top_k": int(config.top_k_check), "loo_median_min": float(config.loo_median_min),
             "loo_min_min": float(config.loo_min_min), "split_half_n": int(config.split_half_n),
             "split_half_seed": int(config.split_half_seed), "split_half_median_min": float(config.split_half_median_min),
             "split_half_q05_min": float(config.split_half_q05_min)}))
        for pc_i, loo_pass in enumerate(map(bool, loo_res["passed"])):
            sh_med, sh_q05 = float(sh_res["median_abs_cos"][pc_i]), float(sh_res["q05_abs_cos"][pc_i])
            sh_pass = bool(sh_med >= config.split_half_median_min and sh_q05 >= config.split_half_q05_min) if np.isfinite(sh_med) and np.isfinite(sh_q05) else None
            summary_rows.append({
                "band": band, "component": pc_i + 1, "n_regions": int(kept_sources.size),
                "n_components_stored": int(summary["components"].shape[0]), "evr": float(summary["explained_variance_ratio"][pc_i]),
                "participation_ratio": float(summary["participation_ratio"]), "loo_median_abs_cos": float(loo_res["median_abs_cos"][pc_i]),
                "loo_min_abs_cos": float(loo_res["min_abs_cos"][pc_i]), "loo_n_rank_changed": int(np.sum(loo_res["rank_shifts"][:, pc_i] != 0)),
                "loo_pass": loo_pass, "split_half_median_abs_cos": sh_med, "split_half_q05_abs_cos": sh_q05,
                "split_half_min_abs_cos": float(sh_res["min_abs_cos"][pc_i]), "split_half_pass": sh_pass,
                "named": bool(loo_pass and sh_pass) if sh_pass is not None else None,
            })
    pd.DataFrame(summary_rows).to_csv(summary_path := run_layout.pca_summary(), sep="\t", index=False)
    outputs.append(summary_path)

    band_models = [(fb, k, r["summary"]["components"], r["summary"]["mean"]) for fb, k, r in zip(band_idx, keep_regions_by_band, fit_band_res, strict=True)]
    health = {
        "n_regions_by_band": {b: int(k.sum()) for b, k in zip(bands, keep_regions_by_band, strict=True)},
        "n_components_by_band": {b: int(c.shape[0]) for b, (_, _, c, _) in zip(bands, band_models, strict=True)},
        "n_runs_total": len(all_run_records), "n_runs_below_10_go_trials": len(runs_below_10), "runs_below_10_go_trials": runs_below_10,
        "ineligible_trials_by_lock": {config.fit_lock: {r["subject"]: r["n_ineligible"] for r in p1_results}},
    }
    return outputs, health, {
        "bands": bands, "cortex_mask": cortex_mask, "cortex_sources": cortex_sources, "fit_full_times": fit_full_times,
        "fit_group_names": fit_group_names, "baseline_refs": baseline_refs, "band_models": band_models,
    }


def project_state_space_locks(
    config: StateSpaceConfig, meg_layout: DerivativeLayout, run_layout: StateSpaceLayout, subjects: list[str], *,
    bands: list[str], cortex_mask: np.ndarray, cortex_sources: np.ndarray, fit_full_times: np.ndarray,
    fit_group_names: list[str], baseline_refs: dict[str, Any],
    band_models: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]], workers: int, t0: float, cache_dir: Path,
) -> tuple[list[Path], list[str], dict[str, dict[str, int]], dict[str, int]]:
    """Pass 2: project all locks and splits onto the fitted PCA basis, reusing the fit-lock cache."""
    n_subjects = len(subjects)
    project_locks = list(dict.fromkeys([*config.project_locks, config.fit_lock]))
    ordered_locks = [config.fit_lock, *(lk for lk in project_locks if lk != config.fit_lock)]
    k_single = min(config.single_trial_components, min(c.shape[0] for _, _, c, _ in band_models))
    nan_count_fit_lock, ineligible_by_lock, outputs = {b: 0 for b in bands}, {}, []
    p2_items = [(s_idx, s, baseline_refs[s]) for s_idx, s in enumerate(subjects)]
    for lock in ordered_locks:
        if lock == config.fit_lock:
            lock_times = fit_full_times
        else:
            with h5py.File(_band_power_path(meg_layout, config, subjects[0], lock), "r") as handle:
                lock_times = handle["times"][:]
        n_t, has_quintiles = lock_times.size, lock in const.QUINTILE_LOCKS
        split_names = {p: list(m) for p, m in _lock_projection_groups(_read_trials(run_layout, subjects[0], lock), config.condition_set, has_quintiles=has_quintiles)[0].items()}
        with ExitStack() as stack:
            lock_groups = [stack.enter_context(h5py.File(run_layout.pca_band(band=b), "a")).create_group(f"projections/{lock}") for b in bands]
            grand_sums = [np.zeros((len(fit_group_names), n_t, int(k.sum()))) for _, k, _, _ in band_models]
            grand_ns = [np.zeros_like(z) for z in grand_sums]
            for grp, (_, _, comp, _) in zip(lock_groups, band_models, strict=True):
                grp.create_dataset("times", data=lock_times)
                for prefix, names in split_names.items():
                    grp.create_dataset(f"{prefix}_scores", shape=(n_subjects, len(names), n_t, comp.shape[0]), dtype="float32", fillvalue=np.nan)
                    grp.create_dataset(f"{prefix}_counts", shape=(n_subjects, len(names)), dtype="int32")
                    if prefix != "fit":
                        grp.create_dataset(f"{prefix}_names", data=np.array(names, dtype="S"))
                if has_quintiles:
                    grp.create_dataset("quintile_dt_ms", shape=(n_subjects, len(split_names["quintile"])), dtype="float64", fillvalue=np.nan)
            print(f"[pca] pass2 lock={lock}: {n_subjects} subjects with {min(workers, n_subjects)} worker(s) [elapsed={time.perf_counter() - t0:.1f}s]", file=sys.stderr, flush=True)
            p2_worker = partial(_pass2_subject_worker, lock=lock, config=config, bands=bands, cortex_mask=cortex_mask, cortex_sources=cortex_sources,
                                lock_times=lock_times, band_models=band_models, split_prefixes=list(split_names), k_single=k_single, fit_cache_dir=cache_dir)
            ineligible_lock: dict[str, int] = {}
            for batch_start in range(0, n_subjects, workers):
                for res in run_task_batch(p2_items[batch_start : batch_start + workers], p2_worker, workers):
                    s_idx = res["s_idx"]
                    outputs.append(res["st_path"])
                    ineligible_lock[res["subject"]] = res["n_ineligible"]
                    for b_pos, (grp, bres) in enumerate(zip(lock_groups, res["band_results"], strict=True)):
                        fit_g = bres["fit_g"].astype(np.float64)
                        if lock == config.fit_lock:
                            nan_count_fit_lock[bands[b_pos]] += int(np.isnan(bres["scores"]["fit"]).sum())
                        grand_sums[b_pos] += np.nan_to_num(fit_g, nan=0.0, posinf=0.0, neginf=0.0)
                        grand_ns[b_pos] += np.isfinite(fit_g)
                        for prefix, arr in bres["scores"].items():
                            grp[f"{prefix}_scores"][s_idx] = arr
                            grp[f"{prefix}_counts"][s_idx] = res["split_counts"][prefix]
                        if has_quintiles:
                            grp["quintile_dt_ms"][s_idx] = res["q_dt"]
            if lock != config.fit_lock:
                ineligible_by_lock[lock] = ineligible_lock
            for grp, g_sum, g_n, (_, _, comp, mean) in zip(lock_groups, grand_sums, grand_ns, band_models, strict=True):
                ga_lock = np.divide(g_sum, g_n, out=np.full_like(g_sum, np.nan), where=g_n > 0)
                grp.create_dataset("projected_variance_ratio", data=projected_explained_variance(ga_lock, comp, mean))
        if lock == config.fit_lock:
            shutil.rmtree(cache_dir, ignore_errors=True)
    return outputs, project_locks, ineligible_by_lock, nan_count_fit_lock


def fit_state_space_pca(
    config: StateSpaceConfig, *, config_path: str | Path | None = None, n_jobs: int = 1
) -> WorkflowResult:
    """Step 2: fit shared press-locked PCA, project all locks/splits, run replication checks."""
    t0, started_utc = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    env_at_start, workers = runtime_provenance(packages=STATE_SPACE_PACKAGES), resolve_n_jobs(n_jobs)
    meg_layout, run_layout = DerivativeLayout(config.bids_root, task=config.task), StateSpaceLayout(config.output_root)
    subjects, cache_dir = resolve_subjects(config.bids_root, config.subjects), run_layout.output_root / "_tmp_fit_lock"
    try:
        basis_outputs, health, basis = fit_state_space_basis(config, meg_layout, run_layout, subjects, workers=workers, t0=t0, cache_dir=cache_dir)
        proj_outputs, project_locks, proj_ineligible, nan_count = project_state_space_locks(
            config, meg_layout, run_layout, subjects, **basis, workers=workers, t0=t0, cache_dir=cache_dir
        )
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
    health["ineligible_trials_by_lock"].update(proj_ineligible)
    outputs = [*basis_outputs, *proj_outputs, write_step_provenance(
        run_layout, step="pca", config=config, config_path=config_path, elapsed_s=time.perf_counter() - t0,
        started_utc=started_utc, env_at_start=env_at_start,
        health={"n_subjects": len(subjects), "bands": basis["bands"], "project_locks": project_locks,
                **health, "nan_count_fit_scores_fit_lock": nan_count},
    )]
    return WorkflowResult(stage="state_space_pca", outputs=tuple(outputs), settings=config.to_dict())


__all__ = ["fit_state_space_basis", "fit_state_space_pca", "project_state_space_locks"]
