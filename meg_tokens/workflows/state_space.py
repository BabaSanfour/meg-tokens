"""Step 2 workflow: measure transform, group means, PCA fit, replication, and projections."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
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
from meg_tokens.io.provenance import (
    STATE_SPACE_PACKAGES,
    runtime_provenance,
    write_step_provenance,
)
from meg_tokens.meg.evoked import build_quintile_groups
from meg_tokens.meg.meg_bids import resolve_subjects
from meg_tokens.meg.sources import VOLUME_LABELS


def _band_power_path(
    meg_layout: DerivativeLayout,
    config: StateSpaceConfig,
    subject: str,
    lock: str,
) -> Path:
    path = meg_layout.band_power(
        subject=subject,
        stream=config.stream,
        lock=lock,
        space=const.PARCELLATION,
        variant=config.source_variant,
    )
    return require_file(path, purpose=f"{subject} {config.stream} {lock} band power")


def _read_trials(run_layout: StateSpaceLayout, subject: str, lock: str) -> pd.DataFrame:
    path = require_file(
        run_layout.trial_table(subject=subject, lock=lock),
        purpose=f"{subject} {lock} trial table",
    )
    return pd.read_csv(path, sep="\t", low_memory=False)


def _write_h5(path: Path, datasets: Mapping[str, Any], attrs: Mapping[str, Any]) -> Path:
    """Write flat or one-level grouped HDF5 datasets and root attributes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        for key, val in datasets.items():
            if isinstance(val, Mapping):
                grp = handle.create_group(key)
                for sub_key, sub_val in val.items():
                    grp.create_dataset(sub_key, data=sub_val)
            else:
                handle.create_dataset(key, data=val)
        handle.attrs.update(attrs)
    return path


def _load_band_container(
    power_ds: h5py.Dataset,
    band_idx: int,
    cortex_mask: np.ndarray,
    trials: pd.DataFrame,
    *,
    measure: str | None = None,
    baseline_ref: np.ndarray | None = None,
    time_mask: np.ndarray | None = None,
) -> tuple[DataContainer, np.ndarray | None]:
    """Read one cortical band into a ``DataContainer`` and normalize."""
    raw = power_ds[:, band_idx, cortex_mask, :]
    if time_mask is not None:
        raw = raw[..., time_mask]
    if measure == "db_run":
        base = np.asarray(baseline_ref, dtype=np.float64)[:, :, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            arr = 10.0 * np.log10(raw / base)
    elif measure == "log10":
        with np.errstate(divide="ignore", invalid="ignore"):
            arr = np.log10(raw, dtype=np.float64)
    else:
        arr = np.asarray(raw, dtype=np.float64)
    del raw
    arr[~np.isfinite(arr)] = np.nan
    ids = trials["trial_id"].astype(str).to_numpy(dtype=object)
    dc = DataContainer(arr, dims=("obs", "space", "time"), ids=ids)
    if measure != "log10":
        return dc, None
    if baseline_ref is not None:
        dc.data -= np.asarray(baseline_ref, dtype=np.float64)[None, :, None]
        return dc, None
    center = dc.data.mean(dim=("obs", "time"))
    dc.data -= center
    return dc, center.to_numpy()


def _subject_run_baselines(
    subject: str,
    *,
    config: StateSpaceConfig,
    band_idx: Sequence[int],
    cortex_mask: np.ndarray,
) -> tuple[pd.Series, np.ndarray]:
    """Compute per-run pre-go linear baseline via ``DataContainer``."""
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)
    go_trials = _read_trials(run_layout, subject, const.BASELINE_LOCK)
    pairs = list(zip(go_trials["condition"], go_trials["run"], strict=True))
    run_counts = go_trials.groupby(["condition", "run"]).size()
    # xarray turns a list of tuples into a 2-D string array.
    obs_index = run_counts.index.to_flat_index()
    b_run = np.full((len(run_counts), len(band_idx), int(cortex_mask.sum())), np.nan)
    go_path = _band_power_path(meg_layout, config, subject, const.BASELINE_LOCK)
    with h5py.File(go_path, "r") as go_h:
        span = window_mask(go_h["times"][:], const.DB_RUN_BASELINE_S, tol=const.WINDOW_TOL_S)
        by_run = [pair for pair in pairs for _ in range(int(span.sum()))]
        for b_pos, file_b in enumerate(band_idx):
            dc, _ = _load_band_container(
                go_h["power"],
                file_b,
                cortex_mask,
                go_trials,
                time_mask=span,
            )
            agg = dc.stack(("obs", "time"), new_dim="obs").aggregate(
                by=by_run,
                stats="mean",
                min_count=1,
                on_insufficient="collect",
            )
            b_run[:, b_pos] = agg.data.reindex(obs=obs_index).to_numpy()
    return run_counts, b_run


def _subject_lock_means(
    subject: str,
    lock: str,
    *,
    config: StateSpaceConfig,
    band_idx: Sequence[int],
    cortex_mask: np.ndarray,
    bands: Sequence[str] | None = None,
    lock_times: np.ndarray | None = None,
    fit_crop: np.ndarray | None = None,
    baseline_refs: Mapping[str, Any] | None = None,
    basis: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Load one subject/lock, compute split means, and project when ``basis`` is provided."""
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)
    trials = _read_trials(run_layout, subject, lock)
    splits = {
        "fit": {
            name: trials.query(q).index.to_numpy(dtype=int)
            for name, q in const.FIT_GROUP_QUERIES.items()
        },
    }
    q_dt: list[float] = []
    if basis is not None:
        for prefix, queries in (
            ("class12", const.TWELVE_CONDITION_QUERIES),
            ("err_ev", const.ERROR_EVIDENCE_SIDE_QUERIES),
            ("err_ch", const.ERROR_CHOSEN_SIDE_QUERIES),
        ):
            splits[prefix] = {
                name: trials.query(q).index.to_numpy(dtype=int) for name, q in queries.items()
            }
        if lock in const.QUINTILE_LOCKS:
            splits["quintile"], q_dt_map = build_quintile_groups(trials)
            q_dt = list(q_dt_map.values())
    else:
        empty = [name for name, rows in splits["fit"].items() if rows.size == 0]
        if empty:
            raise ValueError(f"{subject} {config.stream} {lock}: empty fit group(s) {empty}")

    split_counts = {
        p: np.array([len(rows) for rows in groups.values()], dtype=np.int32)
        for p, groups in splits.items()
    }
    run_keys = (
        list(zip(trials["condition"], trials["run"], strict=True))
        if config.measure == "db_run"
        else None
    )
    baseline_ref = None if baseline_refs is None else baseline_refs[subject]
    fit_band_means: list[np.ndarray] = []
    log10_centers: list[np.ndarray] = []
    fit_g_by_band: list[np.ndarray] = []
    scores_by_band: list[dict[str, np.ndarray]] = []
    src_path = _band_power_path(meg_layout, config, subject, lock)
    st_path: Path | None = None

    with ExitStack() as stack:
        src = stack.enter_context(h5py.File(src_path, "r"))
        if basis is not None:
            st_path = run_layout.pca_single_trials(subject=subject, lock=lock)
            st_path.parent.mkdir(parents=True, exist_ok=True)
            dst = stack.enter_context(h5py.File(st_path, "w"))
            k_single = min(config.single_trial_components, min(c.shape[0] for _, c, _ in basis))
            tids = np.array(trials["trial_id"].astype(str).tolist(), dtype="S")
            chunk_t = min(tids.size, const.STATE_SPACE_TRIAL_BLOCK)
            st_ds = dst.create_dataset(
                "scores",
                shape=(len(band_idx), tids.size, lock_times.size, k_single),
                dtype="float32",
                chunks=(1, chunk_t, lock_times.size, k_single),
            )
            dst.create_dataset("bands", data=np.array(bands, dtype="S"))
            dst.create_dataset("times", data=lock_times)
            dst.create_dataset("trial_id", data=tids)
            dst.attrs.update(
                {
                    "subject": subject,
                    "lock": lock,
                    "stream": config.stream,
                    "n_components": k_single,
                }
            )
        for b_pos, file_b in enumerate(band_idx):
            if run_keys is not None:
                base_b = np.stack([baseline_ref[rk][b_pos] for rk in run_keys])
            else:
                base_b = None if baseline_ref is None else baseline_ref[b_pos]
            band_dc, center_b = _load_band_container(
                src["power"],
                file_b,
                cortex_mask,
                trials,
                measure=config.measure,
                baseline_ref=base_b,
            )
            if center_b is not None:
                log10_centers.append(center_b)
            split_means = {
                p: np.stack(
                    [
                        band_dc.data.isel(obs=rows)
                        .mean("obs")
                        .transpose("time", "space")
                        .to_numpy()
                        for rows in groups.values()
                    ]
                )
                for p, groups in splits.items()
            }
            if basis is None:
                fit_band_means.append(split_means["fit"][:, fit_crop, :])
                del band_dc
                continue
            keep, comp, mean = basis[b_pos]
            trials_kept = np.swapaxes(band_dc.X[:, keep, :], 1, 2).astype(np.float32, order="C")
            del band_dc
            st_ds[b_pos] = project_basis(trials_kept, comp[:k_single], mean)
            del trials_kept
            scores_by_band.append(
                {p: project_basis(means[..., keep], comp, mean) for p, means in split_means.items()}
            )
            fit_g_by_band.append(split_means["fit"][..., keep])

    if basis is None:
        return {
            "subject": subject,
            "group_names": list(splits["fit"]),
            "means": np.stack(fit_band_means, axis=0),
            "counts": split_counts["fit"],
            "log10_centers": np.stack(log10_centers, axis=0) if log10_centers else None,
        }
    return {
        "subject": subject,
        "st_path": st_path,
        "q_dt": q_dt,
        "fit_g": fit_g_by_band,
        "scores": scores_by_band,
        "split_names": {p: list(groups) for p, groups in splits.items()},
        "split_counts": split_counts,
    }


def _fit_band_worker(clean_means: np.ndarray, *, config: StateSpaceConfig) -> dict[str, Any]:
    """Run grand-average PCA fit and LOO / split-half replication for one band."""
    summary = fit_pca(clean_means, n_components=config.n_components)
    loo_res, sh_res = pca_replication(
        clean_means,
        summary["components"],
        top_k=config.top_k,
        loo_median_min=config.loo_median_min,
        loo_min_min=config.loo_min_min,
        n_splits=config.split_half_n,
        seed=config.split_half_seed,
        split_half_median_min=config.split_half_median_min,
        split_half_q05_min=config.split_half_q05_min,
    )
    return {"summary": summary, "loo": loo_res, "split_half": sh_res}


def fit_state_space_basis(
    config: StateSpaceConfig,
    meg_layout: DerivativeLayout,
    run_layout: StateSpaceLayout,
    subjects: list[str],
    *,
    workers: int,
) -> tuple[list[Path], dict[str, Any], dict[str, Any]]:
    """Load fit-lock group means, fit grand-average PCA and replication, write basis files."""
    bands = list(config.bands)
    first_path = _band_power_path(meg_layout, config, subjects[0], config.fit_lock)
    with h5py.File(first_path, "r") as handle:
        all_sources = handle["sources"].asstr()[:].tolist()
        file_bands = handle["bands"].asstr()[:].tolist()
        fit_full_times = handle["times"][:]
    cortex_mask = ~np.isin(all_sources, VOLUME_LABELS)
    cortex_sources = np.array(all_sources)[cortex_mask]
    band_idx = [file_bands.index(b) for b in bands]
    fit_crop = window_mask(fit_full_times, config.fit_window_s, tol=const.WINDOW_TOL_S)
    fit_times = fit_full_times[fit_crop]

    baseline_refs: dict[str, Any] | None = None
    rb_results: list[tuple[pd.Series, np.ndarray]] = []
    if config.measure == "db_run":
        rb_worker = partial(
            _subject_run_baselines,
            config=config,
            band_idx=band_idx,
            cortex_mask=cortex_mask,
        )
        rb_results = run_task_batch(subjects, rb_worker, workers)
        baseline_refs = {
            sub: dict(zip(counts.index, b_run, strict=True))
            for sub, (counts, b_run) in zip(subjects, rb_results, strict=True)
        }

    fit_worker = partial(
        _subject_lock_means,
        lock=config.fit_lock,
        config=config,
        band_idx=band_idx,
        cortex_mask=cortex_mask,
        fit_crop=fit_crop,
        baseline_refs=baseline_refs,
    )
    fit_results = run_task_batch(subjects, fit_worker, workers)
    if config.measure == "log10":
        baseline_refs = {r["subject"]: r["log10_centers"] for r in fit_results}
    fit_group_names = fit_results[0]["group_names"]
    fit_means_all = np.stack([r["means"] for r in fit_results], axis=1)
    fit_counts_all = np.stack([r["counts"] for r in fit_results], axis=0)

    keep_regions_by_band: list[np.ndarray] = []
    clean_band_means: list[np.ndarray] = []
    for b_pos, band in enumerate(bands):
        fin = np.isfinite(fit_means_all[b_pos])
        all_fin = fin.all(axis=2)
        sparse = fin.any(axis=2) & ~all_fin
        if np.any(sparse):
            s_i, g_i, r_i = (int(x) for x in np.argwhere(sparse)[0])
            n_bad = int((~fin[s_i, g_i, :, r_i]).sum())
            raise ValueError(
                f"Band {band!r} has sparse time-sample NaN(s) ({n_bad} samples) "
                f"in subject={subjects[s_i]!r}, group={fit_group_names[g_i]!r}, "
                f"region={cortex_sources[r_i]!r}"
            )
        keep = all_fin.all(axis=(0, 1))
        if not np.any(keep):
            raise ValueError(f"Band {band!r}: no finite cortical regions")
        keep_regions_by_band.append(keep)
        clean_band_means.append(fit_means_all[b_pos][..., keep].copy())
    del fit_means_all

    fit_band_res = run_task_batch(
        clean_band_means,
        partial(_fit_band_worker, config=config),
        workers,
    )
    del clean_band_means

    outputs: list[Path] = []
    n_runs_total = 0
    n_runs_below_min_trials = 0
    if config.measure == "db_run":
        all_counts = pd.concat([c for c, _ in rb_results], keys=subjects)
        n_runs_total = len(all_counts)
        n_runs_below_min_trials = int((all_counts < const.RUN_BASELINE_MIN_TRIALS).sum())
        idx = all_counts.index
        rb_datasets = {
            "subject": np.array(idx.get_level_values(0).tolist(), dtype="S"),
            "condition": np.array(idx.get_level_values(1).tolist(), dtype="S"),
            "run": np.array(idx.get_level_values(2).astype(str).tolist(), dtype="S"),
            "n_go_trials": all_counts.to_numpy(dtype=np.int32),
            "bands": np.array(bands, dtype="S"),
            "sources": np.array(cortex_sources, dtype="S"),
            "b_run_linear": np.concatenate([b for _, b in rb_results], axis=0),
        }
        rb_attrs = {
            "stream": config.stream,
            "source_method": config.source_method,
            "space": const.PARCELLATION,
            "baseline_window_s": list(const.DB_RUN_BASELINE_S),
            "min_trials_flag": int(const.RUN_BASELINE_MIN_TRIALS),
        }
        outputs.append(_write_h5(run_layout.pca_run_baselines(), rb_datasets, rb_attrs))

    summary_frames: list[pd.DataFrame] = []
    for band, keep, res in zip(bands, keep_regions_by_band, fit_band_res, strict=True):
        summary = res["summary"]
        loo_res = res["loo"]
        sh_res = res["split_half"]
        kept_sources = cortex_sources[keep]
        dropped_sources = cortex_sources[~keep]
        outputs.append(
            _write_h5(
                run_layout.pca_band(band=band),
                {
                    **summary,
                    "fit_counts": fit_counts_all,
                    "subjects": np.array(subjects, dtype="S"),
                    "fit_groups": np.array(fit_group_names, dtype="S"),
                    "sources": np.array(kept_sources, dtype="S"),
                    "dropped_sources": np.array(dropped_sources, dtype="S"),
                    "fit_times": fit_times,
                },
                {
                    "band": band,
                    "stream": config.stream,
                    "source_method": config.source_method,
                    "fit_lock": config.fit_lock,
                    "measure": config.measure,
                    "projection": "centred",
                    "n_regions": int(kept_sources.size),
                    "n_components": int(summary["components"].shape[0]),
                },
            )
        )
        outputs.append(
            _write_h5(
                run_layout.pca_replication(band=band),
                {"loo": loo_res, "split_half": sh_res},
                {"band": band},
            )
        )
        n_top = loo_res["passed"].size
        summary_frames.append(
            pd.DataFrame(
                {
                    "band": band,
                    "component": np.arange(1, n_top + 1),
                    "n_regions": kept_sources.size,
                    "n_components_stored": summary["components"].shape[0],
                    "evr": summary["explained_variance_ratio"][:n_top],
                    "participation_ratio": summary["participation_ratio"],
                    "loo_median_abs_cos": loo_res["median_abs_cos"],
                    "loo_min_abs_cos": loo_res["min_abs_cos"],
                    "loo_n_rank_changed": (loo_res["rank_shifts"] != 0).sum(axis=0),
                    "loo_pass": loo_res["passed"],
                    "split_half_median_abs_cos": sh_res["median_abs_cos"],
                    "split_half_q05_abs_cos": sh_res["q05_abs_cos"],
                    "split_half_min_abs_cos": sh_res["min_abs_cos"],
                    "split_half_pass": sh_res["passed"],
                    "named": loo_res["passed"] & sh_res["passed"],
                }
            )
        )
    summary_path = run_layout.pca_summary()
    pd.concat(summary_frames, ignore_index=True).to_csv(summary_path, sep="\t", index=False)
    outputs.append(summary_path)

    basis = [
        (keep, res["summary"]["components"], res["summary"]["mean"])
        for keep, res in zip(keep_regions_by_band, fit_band_res, strict=True)
    ]
    health = {
        "n_regions_by_band": {
            b: int(k.sum()) for b, k in zip(bands, keep_regions_by_band, strict=True)
        },
        "n_components_by_band": {
            b: int(c.shape[0]) for b, (_, c, _) in zip(bands, basis, strict=True)
        },
        "n_runs_total": n_runs_total,
        "n_runs_below_min_trials": n_runs_below_min_trials,
    }
    basis_info = {
        "bands": bands,
        "band_idx": band_idx,
        "cortex_mask": cortex_mask,
        "fit_full_times": fit_full_times,
        "baseline_refs": baseline_refs,
        "basis": basis,
    }
    return outputs, health, basis_info


def project_state_space_locks(
    config: StateSpaceConfig,
    meg_layout: DerivativeLayout,
    run_layout: StateSpaceLayout,
    subjects: list[str],
    *,
    bands: list[str],
    band_idx: list[int],
    cortex_mask: np.ndarray,
    fit_full_times: np.ndarray,
    baseline_refs: dict[str, Any],
    basis: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    workers: int,
) -> tuple[list[Path], list[str]]:
    """Project all locks and splits onto the fitted PCA basis and write scores."""
    project_locks = list(dict.fromkeys([*config.project_locks, config.fit_lock]))
    outputs: list[Path] = []
    for lock in project_locks:
        if lock == config.fit_lock:
            lock_times = fit_full_times
        else:
            path = _band_power_path(meg_layout, config, subjects[0], lock)
            with h5py.File(path, "r") as handle:
                lock_times = handle["times"][:]
        lock_worker = partial(
            _subject_lock_means,
            lock=lock,
            config=config,
            band_idx=band_idx,
            cortex_mask=cortex_mask,
            bands=bands,
            lock_times=lock_times,
            baseline_refs=baseline_refs,
            basis=basis,
        )
        results = run_task_batch(subjects, lock_worker, workers)
        outputs.extend(r["st_path"] for r in results)
        split_names = results[0]["split_names"]
        stacked_counts = {
            p: np.stack([r["split_counts"][p] for r in results], axis=0) for p in split_names
        }
        q_dt_arr = (
            np.asarray([r["q_dt"] for r in results], dtype=np.float64)
            if lock in const.QUINTILE_LOCKS
            else None
        )
        for b_pos, (band, (_, comp, mean)) in enumerate(zip(bands, basis, strict=True)):
            ga_lock = np.nanmean(np.stack([r["fit_g"][b_pos] for r in results]), axis=0)
            with h5py.File(run_layout.pca_band(band=band), "a") as handle:
                grp = handle.create_group(f"projections/{lock}")
                grp.create_dataset("times", data=lock_times)
                for prefix, names in split_names.items():
                    grp.create_dataset(
                        f"{prefix}_scores",
                        data=np.stack([r["scores"][b_pos][prefix] for r in results], axis=0),
                    )
                    grp.create_dataset(f"{prefix}_counts", data=stacked_counts[prefix])
                    if prefix != "fit":
                        grp.create_dataset(f"{prefix}_names", data=np.array(names, dtype="S"))
                if q_dt_arr is not None:
                    grp.create_dataset("quintile_dt_ms", data=q_dt_arr)
                grp.create_dataset(
                    "projected_variance_ratio",
                    data=projected_explained_variance(ga_lock, comp, mean),
                )
    return outputs, project_locks


def fit_state_space_pca(
    config: StateSpaceConfig,
    *,
    config_path: str | Path | None = None,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Step 2: fit shared PCA basis, project all locks and splits, run replication."""
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    env_at_start = runtime_provenance(packages=STATE_SPACE_PACKAGES)
    workers = resolve_n_jobs(n_jobs)
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)
    subjects = resolve_subjects(config.bids_root, config.subjects)
    basis_outputs, health, basis_info = fit_state_space_basis(
        config,
        meg_layout,
        run_layout,
        subjects,
        workers=workers,
    )
    proj_outputs, project_locks = project_state_space_locks(
        config,
        meg_layout,
        run_layout,
        subjects,
        **basis_info,
        workers=workers,
    )
    prov = write_step_provenance(
        run_layout,
        step="pca",
        config=config,
        config_path=config_path,
        elapsed_s=time.perf_counter() - t0,
        started_utc=started_utc,
        env_at_start=env_at_start,
        health={
            "n_subjects": len(subjects),
            "bands": basis_info["bands"],
            "project_locks": project_locks,
            **health,
        },
    )
    outputs = [*basis_outputs, *proj_outputs, prov]
    return WorkflowResult(
        stage="state_space_pca",
        outputs=tuple(outputs),
        settings=config.to_dict(),
    )


__all__ = ["fit_state_space_basis", "fit_state_space_pca", "project_state_space_locks"]
