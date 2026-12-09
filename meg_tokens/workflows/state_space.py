"""Step 2 workflow: measure transform, group means, PCA fit, replication, and projections."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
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

_TRIAL_COORD_COLS: tuple[str, ...] = (
    "condition", "run", "choice_side", "trial_class_name",
    "isCorrect", "primary_analysis_eligible", "evidence_side_at_decision",
)


def _band_power_path(
    meg_layout: DerivativeLayout, config: StateSpaceConfig, subject: str, lock: str,
) -> Path:
    path = meg_layout.band_power(
        subject=subject, stream=config.stream, lock=lock,
        space=const.PARCELLATION, variant=config.source_variant,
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
    power_ds: h5py.Dataset, band_idx: int, cortex_mask: np.ndarray, trials: pd.DataFrame, *,
    sources: np.ndarray, times: np.ndarray, measure: str | None = None,
    baseline_ref: np.ndarray | None = None, time_mask: np.ndarray | None = None,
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
    if measure is not None:
        arr[~np.isfinite(arr)] = np.nan
    coords = {
        "space": sources,
        "time": times,
        **{col: trials[col].to_numpy() for col in _TRIAL_COORD_COLS if col in trials.columns},
    }
    ids = trials["trial_id"].astype(str).to_numpy(dtype=object)
    dc = DataContainer(arr, dims=("obs", "space", "time"), coords=coords, ids=ids)
    if measure != "log10":
        return dc, None
    if baseline_ref is not None:
        dc.data -= np.asarray(baseline_ref, dtype=np.float64)[None, :, None]
        return dc, None
    center = dc.data.mean(dim=("obs", "time"))
    dc.data -= center
    return dc, center.to_numpy()


def _aggregate_split_means(
    container: DataContainer, groups: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-group means ``(n_groups, n_times, n_cortex)`` and counts."""
    names = list(groups)
    non_empty = [(name, rows) for name, rows in groups.items() if len(rows) > 0]
    if not non_empty:
        shape = (len(names), container.shape[2], container.shape[1])
        return np.full(shape, np.nan), np.zeros(len(names), dtype=np.int32)
    obs_idx = np.concatenate([rows for _, rows in non_empty])
    labels = [name for name, rows in non_empty for _ in range(len(rows))]
    agg = container.isel(obs=obs_idx).aggregate(
        by=labels, stats="mean", min_count=1, on_insufficient="collect",
    )
    means = np.swapaxes(agg.data.reindex(obs=names).to_numpy(), 1, 2)
    counts = np.array([len(rows) for rows in groups.values()], dtype=np.int32)
    return means, counts


def _subject_run_baselines(
    go_power: h5py.Dataset, go_trials: pd.DataFrame, *, band_idx: Sequence[int],
    cortex_mask: np.ndarray, cortex_sources: np.ndarray, go_times: np.ndarray, subject: str,
) -> tuple[dict[tuple[str, str], np.ndarray], list[dict[str, Any]]]:
    """Compute per-run pre-go linear baseline and mean log10 power via ``DataContainer``."""
    pairs = list(zip(
        go_trials["condition"].astype(str).str.lower(),
        go_trials["run"].astype(str),
        strict=True,
    ))
    unique_pairs = sorted(set(pairs))
    span = window_mask(go_times, const.DB_RUN_BASELINE_S, tol=const.WINDOW_TOL_S)
    shape = (len(unique_pairs), len(band_idx), int(cortex_mask.sum()))
    b_run = np.full(shape, np.nan)
    mean_log10 = np.full(shape, np.nan)
    for b_pos, file_b in enumerate(band_idx):
        dc, _ = _load_band_container(
            go_power, file_b, cortex_mask, go_trials,
            sources=cortex_sources, times=go_times[span], time_mask=span,
        )
        stacked = dc.stack(("obs", "time"), new_dim="obs")
        by_run = list(zip(
            (str(c).lower() for c in stacked.coords["condition"]),
            (str(r) for r in stacked.coords["run"]),
            strict=True,
        ))
        lin_x = np.where(np.isfinite(stacked.X), stacked.X, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_x = np.log10(lin_x)
        log_x = np.where(np.isfinite(log_x), log_x, np.nan)
        for dst, x in ((b_run, lin_x), (mean_log10, log_x)):
            agg = stacked.replace(X=x).aggregate(
                by=by_run, stats="mean", min_count=1, on_insufficient="collect",
            )
            dst[:, b_pos] = agg.data.reindex(obs=unique_pairs).to_numpy()
    records = [
        {
            "subject": subject, "condition": cond, "run": run,
            "n_go_trials": pairs.count((cond, run)),
            "b_run_linear": b_run[i], "mean_log10_power": mean_log10[i],
        }
        for i, (cond, run) in enumerate(unique_pairs)
    ]
    return {rk: b_run[i] for i, rk in enumerate(unique_pairs)}, records


def _subject_lock_means(
    subject: str, lock: str, *, config: StateSpaceConfig, bands: list[str],
    band_idx: Sequence[int], cortex_mask: np.ndarray, cortex_sources: np.ndarray,
    lock_times: np.ndarray, fit_crop: np.ndarray | None = None,
    baseline_refs: Mapping[str, Any] | None = None,
    basis: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    k_single: int = 0,
) -> dict[str, Any]:
    """Load one subject/lock, compute split means, and project when ``basis`` is provided."""
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)
    trials = _read_trials(run_layout, subject, lock)
    indexed = trials.reset_index(drop=True)
    query_splits: dict[str, Mapping[str, str]] = {
        "fit": const.CONDITION_GROUP_QUERIES[config.condition_set],
    }
    if basis is not None:
        query_splits.update({
            "class12": const.TWELVE_CONDITION_QUERIES,
            "err_ev": const.ERROR_EVIDENCE_SIDE_QUERIES,
            "err_ch": const.ERROR_CHOSEN_SIDE_QUERIES,
        })
    splits = {
        p: {name: indexed.query(q).index.to_numpy(dtype=int) for name, q in qs.items()}
        for p, qs in query_splits.items()
    }
    q_dt: list[float] = []
    if basis is not None and lock in const.QUINTILE_LOCKS:
        splits["quintile"], q_dt_map = build_quintile_groups(trials)
        q_dt = list(q_dt_map.values())
    if basis is None:
        empty = [name for name, rows in splits["fit"].items() if rows.size == 0]
        if empty:
            raise ValueError(f"{subject} {config.stream} {lock}: empty fit group(s) {empty}")

    run_keys = (
        list(zip(
            trials["condition"].astype(str).str.lower(),
            trials["run"].astype(str),
            strict=True,
        ))
        if config.measure == "db_run" else None
    )
    run_records: list[dict[str, Any]] = []
    baseline_ref = None if baseline_refs is None else baseline_refs[subject]
    fit_slice: Any = slice(None) if fit_crop is None else fit_crop
    fit_band_means: list[np.ndarray] = []
    log10_centers: list[np.ndarray] = []
    band_results: list[dict[str, Any]] = []
    split_counts: dict[str, np.ndarray] = {}
    st_path = (
        run_layout.pca_single_trials(subject=subject, lock=lock)
        if basis is not None else None
    )
    if st_path is not None:
        st_path.parent.mkdir(parents=True, exist_ok=True)
    src_path = _band_power_path(meg_layout, config, subject, lock)
    dst_ctx: Any = h5py.File(st_path, "w") if st_path is not None else nullcontext()

    with h5py.File(src_path, "r") as src, dst_ctx as dst:
        if basis is None and config.measure == "db_run":
            go_is_fit = lock == const.BASELINE_LOCK
            go_ctx: Any = (
                nullcontext(src) if go_is_fit
                else h5py.File(
                    _band_power_path(meg_layout, config, subject, const.BASELINE_LOCK), "r",
                )
            )
            go_trials = (
                trials if go_is_fit else _read_trials(run_layout, subject, const.BASELINE_LOCK)
            )
            with go_ctx as go_h:
                baseline_ref, run_records = _subject_run_baselines(
                    go_h["power"], go_trials, band_idx=band_idx, cortex_mask=cortex_mask,
                    cortex_sources=cortex_sources, go_times=go_h["times"][:], subject=subject,
                )
        if dst is not None:
            tids = np.array(trials["trial_id"].astype(str).tolist(), dtype="S")
            chunk_t = min(max(int(tids.size), 1), const.STATE_SPACE_TRIAL_BLOCK)
            st_ds = dst.create_dataset(
                "scores", shape=(len(band_idx), tids.size, lock_times.size, k_single),
                dtype="float32", chunks=(1, chunk_t, lock_times.size, k_single),
            )
            dst.create_dataset("bands", data=np.array(bands, dtype="S"))
            dst.create_dataset("times", data=lock_times)
            dst.create_dataset("trial_id", data=tids)
            dst.attrs.update({
                "subject": subject, "lock": lock, "stream": config.stream,
                "n_components": k_single,
            })
        for b_pos, file_b in enumerate(band_idx):
            if run_keys is not None:
                base_b = np.stack([baseline_ref[rk][b_pos] for rk in run_keys])
            else:
                base_b = None if baseline_ref is None else baseline_ref[b_pos]
            band_dc, center_b = _load_band_container(
                src["power"], file_b, cortex_mask, trials, sources=cortex_sources,
                times=lock_times, measure=config.measure, baseline_ref=base_b,
            )
            if center_b is not None:
                log10_centers.append(center_b)
            agg_res = {p: _aggregate_split_means(band_dc, rows) for p, rows in splits.items()}
            if b_pos == 0:
                split_counts = {p: c for p, (_, c) in agg_res.items()}
            if basis is None:
                fit_band_means.append(agg_res["fit"][0][:, fit_slice, :].astype(np.float32))
                del band_dc
                continue
            keep, comp, mean = basis[b_pos]
            trials_kept = np.ascontiguousarray(
                np.swapaxes(band_dc.X[:, keep, :], 1, 2), dtype=np.float32,
            )
            del band_dc
            st_ds[b_pos] = project_basis(trials_kept, comp[:k_single], mean)
            del trials_kept
            scores = {
                p: np.asarray(project_basis(m[..., keep], comp, mean), dtype=np.float32)
                for p, (m, _) in agg_res.items()
            }
            band_results.append({
                "fit_g": agg_res["fit"][0][..., keep].astype(np.float32), "scores": scores,
            })

    if basis is None:
        return {
            "subject": subject,
            "group_names": list(splits["fit"]),
            "means": np.stack(fit_band_means, axis=0),
            "counts": split_counts["fit"],
            "baseline_ref": (
                baseline_ref if config.measure == "db_run" else np.stack(log10_centers, axis=0)
            ),
            "run_records": run_records,
        }
    return {
        "subject": subject, "st_path": st_path, "q_dt": q_dt, "band_results": band_results,
        "split_names": {p: list(m) for p, m in splits.items()}, "split_counts": split_counts,
    }


def _fit_band_worker(clean_means: np.ndarray, *, config: StateSpaceConfig) -> dict[str, Any]:
    """Run grand-average PCA fit and LOO / split-half replication for one band."""
    _, summary = fit_pca(clean_means, n_components=config.n_components)
    loo_res, sh_res = pca_replication(
        clean_means, summary["components"], top_k=config.top_k_check,
        loo_median_min=config.loo_median_min, loo_min_min=config.loo_min_min,
        n_splits=config.split_half_n, seed=config.split_half_seed,
    )
    return {"summary": summary, "loo": loo_res, "split_half": sh_res}


def fit_state_space_basis(
    config: StateSpaceConfig, meg_layout: DerivativeLayout, run_layout: StateSpaceLayout,
    subjects: list[str], *, workers: int,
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

    fit_worker = partial(
        _subject_lock_means, lock=config.fit_lock, config=config, bands=bands,
        band_idx=band_idx, cortex_mask=cortex_mask, cortex_sources=cortex_sources,
        lock_times=fit_full_times, fit_crop=fit_crop,
    )
    fit_results = run_task_batch(subjects, fit_worker, workers)
    baseline_refs = {r["subject"]: r["baseline_ref"] for r in fit_results}
    all_run_records = [rec for r in fit_results for rec in r["run_records"]]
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
        clean_band_means, partial(_fit_band_worker, config=config), workers,
    )
    del clean_band_means

    outputs: list[Path] = []
    runs_below_10 = [
        {k: r[k] for k in ("subject", "condition", "run", "n_go_trials")}
        for r in all_run_records
        if r["n_go_trials"] < const.RUN_BASELINE_MIN_TRIALS
    ]
    if all_run_records:
        rb_datasets = {
            **{k: np.array([r[k] for r in all_run_records], dtype="S")
               for k in ("subject", "condition", "run")},
            "n_go_trials": np.array([r["n_go_trials"] for r in all_run_records], dtype=np.int32),
            "bands": np.array(bands, dtype="S"),
            "sources": np.array(cortex_sources, dtype="S"),
            **{k: np.stack([r[k] for r in all_run_records])
               for k in ("b_run_linear", "mean_log10_power")},
        }
        rb_attrs = {
            "stream": config.stream, "source_method": config.source_method,
            "space": const.PARCELLATION, "baseline_window_s": list(const.DB_RUN_BASELINE_S),
            "min_trials_flag": int(const.RUN_BASELINE_MIN_TRIALS),
        }
        outputs.append(_write_h5(run_layout.pca_run_baselines(), rb_datasets, rb_attrs))
        rb_rows = [
            {
                "subject": r["subject"], "stream": config.stream,
                "source_method": config.source_method, "condition": r["condition"],
                "run": r["run"], "n_go_trials": int(r["n_go_trials"]),
                "below_10_trials": int(r["n_go_trials"]) < const.RUN_BASELINE_MIN_TRIALS,
            }
            for r in all_run_records
        ]
        rb_tsv = run_layout.pca_run_baseline_counts()
        pd.DataFrame(rb_rows).to_csv(rb_tsv, sep="\t", index=False)
        outputs.append(rb_tsv)

    summary_rows: list[dict[str, Any]] = []
    for band, keep, res in zip(bands, keep_regions_by_band, fit_band_res, strict=True):
        summary = res["summary"]
        loo_res = res["loo"]
        sh_res = res["split_half"]
        kept_sources = cortex_sources[keep]
        dropped_sources = cortex_sources[~keep]
        outputs.append(_write_h5(
            run_layout.pca_band(band=band),
            {
                **summary, "fit_counts": fit_counts_all,
                "subjects": np.array(subjects, dtype="S"),
                "fit_groups": np.array(fit_group_names, dtype="S"),
                "sources": np.array(kept_sources, dtype="S"),
                "dropped_sources": np.array(dropped_sources, dtype="S"),
                "fit_times": fit_times,
            },
            {
                "band": band, "stream": config.stream, "source_method": config.source_method,
                "fit_lock": config.fit_lock, "condition_set": config.condition_set,
                "measure": config.measure, "projection": "centred",
                "n_regions": int(kept_sources.size),
                "n_components": int(summary["components"].shape[0]),
            },
        ))
        outputs.append(_write_h5(
            run_layout.pca_replication(band=band),
            {"loo": loo_res, "split_half": sh_res},
            {
                "band": band, "top_k": int(config.top_k_check),
                "loo_median_min": float(config.loo_median_min),
                "loo_min_min": float(config.loo_min_min),
                "split_half_n": int(config.split_half_n),
                "split_half_seed": int(config.split_half_seed),
                "split_half_median_min": float(config.split_half_median_min),
                "split_half_q05_min": float(config.split_half_q05_min),
            },
        ))
        for pc_i, loo_pass in enumerate(map(bool, loo_res["passed"])):
            sh_med = float(sh_res["median_abs_cos"][pc_i])
            sh_q05 = float(sh_res["q05_abs_cos"][pc_i])
            if np.isfinite(sh_med) and np.isfinite(sh_q05):
                sh_pass = bool(
                    sh_med >= config.split_half_median_min
                    and sh_q05 >= config.split_half_q05_min
                )
            else:
                sh_pass = None
            summary_rows.append({
                "band": band, "component": pc_i + 1, "n_regions": int(kept_sources.size),
                "n_components_stored": int(summary["components"].shape[0]),
                "evr": float(summary["explained_variance_ratio"][pc_i]),
                "participation_ratio": float(summary["participation_ratio"]),
                "loo_median_abs_cos": float(loo_res["median_abs_cos"][pc_i]),
                "loo_min_abs_cos": float(loo_res["min_abs_cos"][pc_i]),
                "loo_n_rank_changed": int(np.sum(loo_res["rank_shifts"][:, pc_i] != 0)),
                "loo_pass": loo_pass, "split_half_median_abs_cos": sh_med,
                "split_half_q05_abs_cos": sh_q05,
                "split_half_min_abs_cos": float(sh_res["min_abs_cos"][pc_i]),
                "split_half_pass": sh_pass,
                "named": bool(loo_pass and sh_pass) if sh_pass is not None else None,
            })
    summary_path = run_layout.pca_summary()
    pd.DataFrame(summary_rows).to_csv(summary_path, sep="\t", index=False)
    outputs.append(summary_path)

    band_models = [
        (fb, k, r["summary"]["components"], r["summary"]["mean"])
        for fb, k, r in zip(band_idx, keep_regions_by_band, fit_band_res, strict=True)
    ]
    health = {
        "n_regions_by_band": {
            b: int(k.sum()) for b, k in zip(bands, keep_regions_by_band, strict=True)
        },
        "n_components_by_band": {
            b: int(c.shape[0]) for b, (_, _, c, _) in zip(bands, band_models, strict=True)
        },
        "n_runs_total": len(all_run_records),
        "n_runs_below_10_go_trials": len(runs_below_10),
        "runs_below_10_go_trials": runs_below_10,
    }
    basis_info = {
        "bands": bands, "cortex_mask": cortex_mask, "cortex_sources": cortex_sources,
        "fit_full_times": fit_full_times, "fit_group_names": fit_group_names,
        "baseline_refs": baseline_refs, "band_models": band_models,
    }
    return outputs, health, basis_info


def project_state_space_locks(
    config: StateSpaceConfig, meg_layout: DerivativeLayout, run_layout: StateSpaceLayout,
    subjects: list[str], *, bands: list[str], cortex_mask: np.ndarray,
    cortex_sources: np.ndarray, fit_full_times: np.ndarray, fit_group_names: list[str],
    baseline_refs: dict[str, Any],
    band_models: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]], workers: int,
) -> tuple[list[Path], list[str], dict[str, int]]:
    """Project all locks and splits onto the fitted PCA basis and write scores."""
    n_subjects = len(subjects)
    project_locks = list(dict.fromkeys([*config.project_locks, config.fit_lock]))
    band_idx = [fb for fb, _, _, _ in band_models]
    lock_basis = [(keep, comp, mean) for _, keep, comp, mean in band_models]
    k_single = min(config.single_trial_components, min(c.shape[0] for _, _, c, _ in band_models))
    nan_count_fit_lock = {b: 0 for b in bands}
    outputs: list[Path] = []
    for lock in project_locks:
        if lock == config.fit_lock:
            lock_times = fit_full_times
        else:
            path = _band_power_path(meg_layout, config, subjects[0], lock)
            with h5py.File(path, "r") as handle:
                lock_times = handle["times"][:]
        has_quintiles = lock in const.QUINTILE_LOCKS
        grand_sums = [
            np.zeros((len(fit_group_names), lock_times.size, int(k.sum())))
            for _, k, _, _ in band_models
        ]
        grand_ns = [np.zeros_like(z) for z in grand_sums]
        scores_by_band: list[list[dict[str, np.ndarray]]] = [[] for _ in bands]
        counts_list: list[dict[str, np.ndarray]] = []
        q_dt_list: list[list[float]] = []
        split_names: dict[str, list[str]] | None = None
        lock_worker = partial(
            _subject_lock_means, lock=lock, config=config, bands=bands, band_idx=band_idx,
            cortex_mask=cortex_mask, cortex_sources=cortex_sources, lock_times=lock_times,
            baseline_refs=baseline_refs, basis=lock_basis, k_single=k_single,
        )
        for batch_start in range(0, n_subjects, workers):
            batch_subjects = subjects[batch_start : batch_start + workers]
            for res in run_task_batch(batch_subjects, lock_worker, workers):
                outputs.append(res["st_path"])
                split_names = res["split_names"]
                counts_list.append(res["split_counts"])
                if has_quintiles:
                    q_dt_list.append(res["q_dt"])
                for b_pos, bres in enumerate(res["band_results"]):
                    fit_g = bres["fit_g"].astype(np.float64)
                    if lock == config.fit_lock:
                        n_nan = int(np.isnan(bres["scores"]["fit"]).sum())
                        nan_count_fit_lock[bands[b_pos]] += n_nan
                    grand_sums[b_pos] += np.nan_to_num(fit_g, nan=0.0, posinf=0.0, neginf=0.0)
                    grand_ns[b_pos] += np.isfinite(fit_g)
                    scores_by_band[b_pos].append(bres["scores"])
        assert split_names is not None
        stacked_counts = {
            p: np.stack([c[p] for c in counts_list], axis=0) for p in split_names
        }
        for b_pos, (band, (_, _, comp, mean)) in enumerate(zip(bands, band_models, strict=True)):
            ga_lock = np.divide(
                grand_sums[b_pos], grand_ns[b_pos],
                out=np.full_like(grand_sums[b_pos], np.nan), where=grand_ns[b_pos] > 0,
            )
            with h5py.File(run_layout.pca_band(band=band), "a") as handle:
                grp = handle.create_group(f"projections/{lock}")
                grp.create_dataset("times", data=lock_times)
                for prefix, names in split_names.items():
                    grp.create_dataset(
                        f"{prefix}_scores",
                        data=np.stack([s[prefix] for s in scores_by_band[b_pos]], axis=0),
                    )
                    grp.create_dataset(f"{prefix}_counts", data=stacked_counts[prefix])
                    if prefix != "fit":
                        grp.create_dataset(f"{prefix}_names", data=np.array(names, dtype="S"))
                if has_quintiles:
                    q_dt_arr = np.asarray(q_dt_list, dtype=np.float64)
                    grp.create_dataset("quintile_dt_ms", data=q_dt_arr)
                grp.create_dataset(
                    "projected_variance_ratio",
                    data=projected_explained_variance(ga_lock, comp, mean),
                )
    return outputs, project_locks, nan_count_fit_lock


def fit_state_space_pca(
    config: StateSpaceConfig, *, config_path: str | Path | None = None, n_jobs: int = 1,
) -> WorkflowResult:
    """Step 2: fit shared PCA basis, project all locks and splits, run replication."""
    t0 = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    env_at_start = runtime_provenance(packages=STATE_SPACE_PACKAGES)
    workers = resolve_n_jobs(n_jobs)
    meg_layout = DerivativeLayout(config.bids_root, task=config.task)
    run_layout = StateSpaceLayout(config.output_root)
    subjects = resolve_subjects(config.bids_root, config.subjects)
    basis_outputs, health, basis = fit_state_space_basis(
        config, meg_layout, run_layout, subjects, workers=workers,
    )
    proj_outputs, project_locks, nan_count = project_state_space_locks(
        config, meg_layout, run_layout, subjects, **basis, workers=workers,
    )
    prov = write_step_provenance(
        run_layout, step="pca", config=config, config_path=config_path,
        elapsed_s=time.perf_counter() - t0, started_utc=started_utc, env_at_start=env_at_start,
        health={
            "n_subjects": len(subjects), "bands": basis["bands"],
            "project_locks": project_locks, **health,
            "nan_count_fit_scores_fit_lock": nan_count,
        },
    )
    outputs = [*basis_outputs, *proj_outputs, prov]
    return WorkflowResult(
        stage="state_space_pca", outputs=tuple(outputs), settings=config.to_dict(),
    )


__all__ = ["fit_state_space_basis", "fit_state_space_pca", "project_state_space_locks"]
