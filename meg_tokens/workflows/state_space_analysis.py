"""Workflow orchestrating state-space statistical analyses (PR-A)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any

from coco_pipe.utils import resolve_n_jobs
import h5py
from mne_bids import make_dataset_description
import numpy as np
import pandas as pd

from meg_tokens import __version__
from meg_tokens.analysis import state_space_stats as stats
from meg_tokens.core import StateSpaceAnalysisConfig, WorkflowResult, constants as const
from meg_tokens.io import (
    STATE_SPACE_PACKAGES,
    DerivativeLayout,
    StateSpaceAnalysisLayout,
    StateSpaceLayout,
    load_table,
    require_file,
    runtime_provenance,
    save_table,
    write_step_provenance,
)
from meg_tokens.workflows.state_space import _write_h5


def _seed(key: str) -> int:
    return const.STATE_SPACE_STATS_SEED_BASE + const.STATS_SEED_OFFSETS[key]


def _write_dataset_description(analysis_root: Path) -> Path:
    analysis_root.mkdir(parents=True, exist_ok=True)
    make_dataset_description(
        path=analysis_root,
        name="MEG Tokens state-space analysis derivatives",
        dataset_type="derivative",
        overwrite=True,
        generated_by=[
            {
                "Name": "meg-tokens",
                "Version": __version__,
                "Description": "State-space and cortical time-frequency analyses.",
            }
        ],
    )
    return analysis_root / "dataset_description.json"


def _read_strs(ds: h5py.Dataset) -> list[str]:
    return [str(s) for s in ds.asstr()[:].tolist()]


def _read_st_h5(
    path: Path, top_k: int, *, with_bands: bool = False, with_ids: bool = False
) -> dict[str, Any]:
    with h5py.File(path, "r") as h:
        out: dict[str, Any] = {"times": h["times"][:], "scores": h["scores"][..., :top_k]}
        if with_bands:
            out["bands"] = _read_strs(h["bands"])
        if with_ids:
            out["trial_ids"] = _read_strs(h["trial_id"])
    return out


def _split_view(
    proj_lock: Mapping[str, Mapping[str, Any]],
    bands: list[str],
    prefix: str,
    *,
    extra: tuple[str, ...] = ("counts",),
) -> dict[str, dict[str, Any]]:
    """Build ``{band: {times, scores, names, *extra}}`` for one projection split."""
    return {
        b: {
            "times": d["times"],
            "scores": d[f"{prefix}_scores"],
            "names": d[f"{prefix}_names"],
            **{k: d[f"{prefix}_{k}"] for k in extra},
        }
        for b, d in ((band, proj_lock[band]) for band in bands)
    }


def _load_step2_cell_bundle(
    steps: StateSpaceLayout, bands: list[str], locks: list[str]
) -> dict[str, Any]:
    """Load Step 2 PCA bases, replication arrays, and lock projections for one cell."""
    summary_df = load_table(require_file(steps.pca_summary(), purpose="Step 2 pca/summary.tsv"))
    summary_df = summary_df.loc[summary_df["band"].isin(bands)].reset_index(drop=True)
    projections: dict[str, dict[str, dict[str, Any]]] = {}
    bundle: dict[str, Any] = {
        "summary": summary_df,
        "components": {},
        "sources": {},
        "subjects": [],
        "replication": {},
        "projections": projections,
        "variance": {},
    }
    for band in bands:
        pca_path = require_file(steps.pca_band(band=band), purpose=f"Step 2 {band} pca.h5")
        with h5py.File(pca_path, "r") as h:
            bundle["components"][band] = h["components"][:]
            bundle["sources"][band] = _read_strs(h["sources"])
            fit_names = _read_strs(h["fit_groups"])
            band_subjects = _read_strs(h["subjects"])
            if bundle["subjects"] and band_subjects != bundle["subjects"]:
                raise ValueError(f"{pca_path}: subjects differ from the other bands")
            bundle["subjects"] = band_subjects
            pvr_by_lock: dict[str, np.ndarray] = {}
            for lock in locks:
                if f"projections/{lock}" not in h:
                    raise KeyError(f"{pca_path}: no projections for lock {lock!r}")
                grp = h[f"projections/{lock}"]
                entry: dict[str, Any] = {
                    "times": grp["times"][:],
                    "fit_scores": grp["fit_scores"][:],
                    "fit_counts": grp["fit_counts"][:],
                    "fit_names": fit_names,
                }
                splits = ("class12", "err_ev", "err_ch")
                if lock in const.QUINTILE_LOCKS:
                    splits += ("quintile",)
                    entry["quintile_dt_ms"] = grp["quintile_dt_ms"][:]
                for pfx in splits:
                    entry[f"{pfx}_scores"] = grp[f"{pfx}_scores"][:]
                    entry[f"{pfx}_counts"] = grp[f"{pfx}_counts"][:]
                    entry[f"{pfx}_names"] = _read_strs(grp[f"{pfx}_names"])
                pvr_by_lock[lock] = grp["projected_variance_ratio"][:]
                projections.setdefault(lock, {})[band] = entry
            band_sum = summary_df.loc[summary_df["band"] == band].sort_values("component")
            bundle["variance"][band] = {
                "fit_evr": h["explained_variance_ratio"][:],
                "participation_ratio": float(h["participation_ratio"][()]),
                "replicated_mask": band_sum["named"].to_numpy(dtype=bool),
                "projected_variance_ratio": pvr_by_lock,
            }
        rep_path = require_file(
            steps.pca_replication(band=band), purpose=f"Step 2 {band} replication.h5"
        )
        with h5py.File(rep_path, "r") as h:
            bundle["replication"][band] = {
                "split_half_abs_cosines": h["split_half/abs_cosines"][:],
            }
    return bundle


def _iter_single_trial_lock(
    steps: StateSpaceLayout, subjects: list[str], lock: str, top_k: int
) -> Iterator[dict[str, Any]]:
    """Yield one subject's trial table and top-K single-trial scores for one lock."""
    for sub in subjects:
        tr = require_file(steps.trial_table(subject=sub, lock=lock), purpose="Step 1 trial table")
        st = require_file(
            steps.pca_single_trials(subject=sub, lock=lock), purpose="Step 2 single trials"
        )
        yield {
            **_read_st_h5(st, top_k, with_bands=True),
            "subject": sub,
            "trials": load_table(tr),
        }


def _iter_commitment_dt_subjects(
    steps: StateSpaceLayout, subjects: list[str], top_k: int, *, include_enter: bool
) -> Iterator[dict[str, Any]]:
    """Yield one subject's decision, go, and optional enter single-trial scores."""
    for sub in subjects:
        dec_tr = require_file(
            steps.trial_table(subject=sub, lock="decision"), purpose="Step 1 trial table"
        )
        dec_st = require_file(
            steps.pca_single_trials(subject=sub, lock="decision"), purpose="Step 2 single trials"
        )
        go_st = require_file(
            steps.pca_single_trials(subject=sub, lock="go"), purpose="Step 2 single trials"
        )
        go_tr = require_file(
            steps.trial_table(subject=sub, lock="go"), purpose="Step 1 trial table"
        )
        dec = _read_st_h5(dec_st, top_k, with_bands=True)
        go = _read_st_h5(go_st, top_k, with_ids=True)
        bands = dec.pop("bands")
        rec: dict[str, Any] = {
            "subject": sub,
            "bands": bands,
            "decision_trials": load_table(dec_tr),
            "go_trials": load_table(go_tr),
            **{f"decision_{k}": v for k, v in dec.items()},
            **{f"go_{k}": v for k, v in go.items()},
        }
        if include_enter:
            ent_tr = require_file(
                steps.trial_table(subject=sub, lock="enter"), purpose="Step 1 trial table"
            )
            ent_st = require_file(
                steps.pca_single_trials(subject=sub, lock="enter"), purpose="Step 2 single trials"
            )
            rec["enter_trials"] = load_table(ent_tr)
            rec.update({f"enter_{k}": v for k, v in _read_st_h5(ent_st, top_k).items()})
        yield rec


def _load_trials_by_lock(
    steps: StateSpaceLayout, subjects: list[str], locks: list[str]
) -> dict[str, list[pd.DataFrame]]:
    return {
        lk: [
            load_table(
                require_file(steps.trial_table(subject=s, lock=lk), purpose="Step 1 trial table")
            )
            for s in subjects
        ]
        for lk in locks
    }


def _run_pr_a_cell(
    config: StateSpaceAnalysisConfig,
    layout: StateSpaceAnalysisLayout,
    cell: str,
    *,
    ref_components: Mapping[str, np.ndarray] | None,
    ref_sources: Mapping[str, list[str]] | None,
    workers: int,
) -> tuple[list[Path], dict[str, Any]]:
    ss = config.state_space
    steps = layout.steps_layout(cell, base_steps_root=ss.output_root)
    include_st = cell in const.FULL_STATE_SPACE_CELLS
    shift_s, bands = config.shift_s, list(ss.bands)
    locks = (
        ["decision"] if shift_s != 0.0 else list(dict.fromkeys([*ss.project_locks, ss.fit_lock]))
    )
    bundle = _load_step2_cell_bundle(steps, bands, locks)
    projs, seed_a2 = bundle["projections"], _seed("A2")
    subjects = bundle["subjects"]
    if ss.subjects and list(ss.subjects) != subjects:
        raise ValueError(f"config subjects {list(ss.subjects)} differ from Step 2 {subjects}")
    outputs: list[Path] = []
    unavailable_cluster_tests: dict[str, int] = {}
    dec_enter = ["decision"] if shift_s != 0.0 else ["decision", "enter"]

    def emit(subdir: str, name: str, df: pd.DataFrame | list[pd.DataFrame]) -> None:
        if isinstance(df, list) and not df:
            return
        frame = pd.concat(df, ignore_index=True) if isinstance(df, list) else df
        if "cluster_idx" in frame:
            unavailable_cluster_tests[name] = int(frame["n_subjects"].lt(2).sum())
        outputs.append(save_table(layout.table(subdir, name, cell, shift_s=shift_s), frame))

    if shift_s == 0.0:
        rep_df = stats.summarize_replication(
            cell,
            bundle["summary"],
            bundle["components"],
            bundle["sources"],
            bundle["replication"],
            reference_components_by_band=ref_components,
            reference_sources_by_band=ref_sources,
            seed=_seed("A1"),
        )
        nm = rep_df.loc[rep_df["named"]]
        replicated = {b: nm.loc[nm["band"] == b, "component"].astype(int).tolist() for b in bands}
        ep = projs["enter"]
        urg_df = stats.evaluate_urgency_gate(
            cell,
            _split_view(ep, bands, "class12"),
            _iter_single_trial_lock(steps, subjects, "enter", ss.top_k),
            replicated,
        )
        choice_df = stats.evaluate_choice_gate_terms(
            _split_view(ep, bands, "fit", extra=()), _split_view(ep, bands, "err_ch"), replicated
        )
        signs = stats.compute_display_signs(urg_df, choice_df)
        anat_df, parcel_df = stats.compute_anatomical_loadings(
            cell, bundle["components"], bundle["sources"], replicated, display_signs=signs
        )
        naming_df = stats.build_naming_criteria(cell, rep_df, anat_df, urg_df, choice_df)
        for fname, frame in (
            ("replication_summary.tsv", rep_df),
            ("anatomical_loadings.tsv", anat_df),
            ("parcel_loadings.tsv", parcel_df),
            ("urgency_gate_slopes.tsv", urg_df),
            ("naming_criteria.tsv", naming_df),
        ):
            emit("components", fname, frame)
        emit(
            "variance",
            "projected_variance_by_lock.tsv",
            stats.summarize_projected_variance(
                {cell: bundle["variance"]},
                locks=locks,
                top_k=ss.top_k,
            ),
        )
    else:
        naming_df = load_table(
            require_file(
                layout.table("components", "naming_criteria.tsv", cell, shift_s=0.0),
                purpose=f"{cell} unshifted naming_criteria.tsv; run PR-A with shift_s=0 first",
            )
        )
        naming_df = naming_df.loc[naming_df["band"].isin(bands)].reset_index(drop=True)
        rr = naming_df.loc[naming_df["replicated"].fillna(False).astype(bool)]
        replicated = {
            b: sorted(map(int, rr.loc[rr["band"] == b, "component"].unique())) for b in bands
        }
        signs = {
            (str(r.band), int(r.component)): float(r.display_sign)
            for r in naming_df.drop_duplicates(["band", "component"]).itertuples(index=False)
        }

    labels: dict[tuple[str, int], str] = {}
    for row in naming_df.loc[naming_df["gate_status"] == "primary"].itertuples(index=False):
        k, lbl = (str(row.band), int(row.component)), str(row.assigned_quoted_label)
        labels[k] = f"{labels[k]}+{lbl}" if k in labels else lbl
    is_urg = (naming_df["candidate_label"] == "urgency") & (naming_df["gate_status"] == "primary")
    urgency_named = {
        b: naming_df.loc[is_urg & (naming_df["band"] == b), "component"].astype(int).tolist()
        for b in bands
    }

    scalar_frames: list[pd.DataFrame] = []
    for lock_pos, lock in ((i, lk) for i, lk in enumerate(locks) if lk in projs):
        lk_shift = shift_s if lock == "decision" else 0.0
        eval_wins = const.SCORE_EVAL_WINDOWS_S if (lock == "enter" and shift_s == 0.0) else None
        emit(
            "timecourses",
            f"lock-{lock}_clusters.tsv",
            stats.compute_lock_timecourse_clusters(
                lock,
                projs[lock],
                replicated,
                labels,
                display_signs=signs,
                time_shift_s=lk_shift,
                eval_windows_s=eval_wins,
                seed=seed_a2 + lock_pos * 10,
                n_jobs=workers,
            ),
        )
        sc_df = stats.compute_lock_scalar_windows(
            lock, projs[lock], replicated, labels, display_signs=signs, time_shift_s=lk_shift
        )
        if not sc_df.empty:
            scalar_frames.append(sc_df)
    emit("timecourses", "lock_scalar_windows.tsv", scalar_frames)
    if shift_s == 0.0:
        emit(
            "timecourses",
            "quintile_slopes.tsv",
            [
                stats.compute_quintile_slopes(lk, qd, replicated, labels, display_signs=signs)
                for lk in const.QUINTILE_LOCKS
                if lk in projs
                and (qd := _split_view(projs[lk], bands, "quintile", extra=("dt_ms",)))
            ],
        )
    error_frames: list[pd.DataFrame] = []
    error_samples: dict[str, Any] = {}
    for idx_e, lk in enumerate(dec_enter):
        table, samples = stats.compute_error_decoupling(
            lk,
            _split_view(projs[lk], bands, "err_ev"),
            _split_view(projs[lk], bands, "err_ch"),
            replicated,
            labels,
            display_signs=signs,
            n_jobs=workers,
            unchosen_subject_records=_iter_single_trial_lock(steps, subjects, lk, ss.top_k)
            if include_st
            else None,
            time_shift_s=shift_s if lk == "decision" else 0.0,
            seed=seed_a2 + 50 + idx_e * 10,
        )
        error_frames.append(table)
        error_samples.update(samples)
    emit("timecourses", "error_decoupling.tsv", error_frames)
    outputs.append(
        _write_h5(
            layout.table("timecourses", "error_decoupling_curves.h5", cell, shift_s=shift_s),
            error_samples,
            {"cell": cell, "time_shift_s": shift_s},
        )
    )
    traj_locks = ["decision"] if shift_s != 0.0 else list(const.TRAJECTORY_LOCKS)
    traj_c12 = {lk: _split_view(projs[lk], bands, "class12") for lk in traj_locks if lk in projs}
    if traj_c12:
        traj_ds, traj_attrs, landmarks_df = stats.build_class_trajectories(
            cell,
            traj_c12,
            _load_trials_by_lock(steps, subjects, list(traj_c12)),
            naming_df,
            locks=list(traj_c12),
            time_shift_s=shift_s,
        )
        p = layout.table("trajectories", "class12_trajectory_curves.h5", cell, shift_s=shift_s)
        outputs.append(_write_h5(p, traj_ds, traj_attrs))
        emit("trajectories", "class12_landmarks.tsv", landmarks_df)
    if include_st:
        emit(
            "timecourses",
            "shared_quintile_fast_vs_slow.tsv",
            [
                stats.compute_shared_quintile_fast_vs_slow(
                    lk,
                    _iter_single_trial_lock(steps, subjects, lk, ss.top_k),
                    urgency_named,
                    labels,
                    display_signs=signs,
                    time_shift_s=shift_s if lk == "decision" else 0.0,
                )
                for lk in dec_enter
            ],
        )
        if any(urgency_named.values()):
            order_path = DerivativeLayout(ss.behavior_root, task=ss.task).behavior_analysis(
                "conditionorder"
            )
            order_df = load_table(require_file(order_path, purpose="behaviour block order"))
            first_condition = dict(zip(order_df["subject"], order_df["first_condition"]))
            emit(
                "timecourses",
                "shared_quintile_fast_vs_slow_checks.tsv",
                [
                    stats.compute_fast_slow_checks(
                        lk,
                        _iter_single_trial_lock(steps, subjects, lk, ss.top_k),
                        urgency_named,
                        labels,
                        first_condition,
                        display_signs=signs,
                        time_shift_s=shift_s if lk == "decision" else 0.0,
                    )
                    for lk in dec_enter
                ],
            )
            emit(
                "timecourses",
                "shared_quintile_fast_vs_slow_bins.tsv",
                stats.compute_fast_slow_bins(
                    "decision",
                    _iter_single_trial_lock(steps, subjects, "decision", ss.top_k),
                    urgency_named,
                    labels,
                    display_signs=signs,
                    time_shift_s=shift_s,
                ),
            )
        reg_df, q_df = stats.compute_commitment_dt_regression(
            cell,
            _iter_commitment_dt_subjects(steps, subjects, ss.top_k, include_enter=shift_s == 0.0),
            replicated,
            labels,
            display_signs=signs,
            time_shift_s=shift_s,
            seed=seed_a2 + 75,
        )
        emit("timecourses", "commit_level_vs_dt.tsv", reg_df)
        emit("timecourses", "commit_level_dt_quintiles.tsv", q_df)

    return outputs, {
        "include_single_trials": include_st,
        "n_replicated": sum(len(v) for v in replicated.values()),
        "n_urgency_primary": int(is_urg.sum()),
        "untestable_cluster_tests": unavailable_cluster_tests,
        "n_outputs": len(outputs),
    }


def run_pr_a(
    config: StateSpaceAnalysisConfig, *, config_path: str | Path | None = None, n_jobs: int = 1
) -> WorkflowResult:
    """Run PR-A statistical analyses (A1-A3, loading tables, trajectories, commit-DT)."""
    t0, started_utc = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    env_at_start = runtime_provenance(packages=STATE_SPACE_PACKAGES)
    workers = resolve_n_jobs(n_jobs)
    layout = StateSpaceAnalysisLayout(config.resolved_analysis_root)
    ss = config.state_space

    target_cells = list(config.cells)
    if config.shift_s != 0.0:
        target_cells = [c for c in target_cells if c in const.FULL_STATE_SPACE_CELLS]
        if not target_cells:
            raise ValueError(
                f"Non-zero shift_s={config.shift_s} applies only to "
                f"{const.FULL_STATE_SPACE_CELLS}, got cells={config.cells}"
            )

    default_cell = const.DEFAULT_STATE_SPACE_CELL
    ref_comp: dict[str, np.ndarray] | None = None
    ref_src: dict[str, list[str]] | None = None
    if any(c != default_cell for c in target_cells) and config.shift_s == 0.0:
        ref_steps = StateSpaceLayout(ss.output_root)
        ref_comp, ref_src = {}, {}
        for band in ss.bands:
            ref_path = require_file(
                ref_steps.pca_band(band=band), purpose=f"Reference {default_cell} {band} pca.h5"
            )
            with h5py.File(ref_path, "r") as h:
                ref_comp[band] = h["components"][:]
                ref_src[band] = _read_strs(h["sources"])

    outputs: list[Path] = [_write_dataset_description(layout.output_root)]
    health_by_cell: dict[str, dict[str, Any]] = {}
    for cell in target_cells:
        is_ref = cell == default_cell
        cell_out, health_by_cell[cell] = _run_pr_a_cell(
            config,
            layout,
            cell,
            ref_components=None if is_ref else ref_comp,
            ref_sources=None if is_ref else ref_src,
            workers=workers,
        )
        outputs.extend(cell_out)

    outputs.append(
        write_step_provenance(
            layout.provenance_layout(target_cells, shift_s=config.shift_s),
            step="pr_a",
            config=config,
            config_path=config_path,
            elapsed_s=time.perf_counter() - t0,
            started_utc=started_utc,
            env_at_start=env_at_start,
            health={
                "stage": "pr-a",
                "cells": target_cells,
                "shift_s": config.shift_s,
                "n_jobs": workers,
                "seeds": {"a1": _seed("A1"), "a2": _seed("A2")},
                "by_cell": health_by_cell,
            },
        )
    )
    return WorkflowResult(
        stage="state_space_analysis_pr_a", outputs=tuple(outputs), settings=config.to_dict()
    )


def run_state_space_analysis(
    config: StateSpaceAnalysisConfig,
    *,
    stage: str = "pr-a",
    config_path: str | Path | None = None,
    n_jobs: int = 1,
) -> WorkflowResult:
    """Dispatch one state-space statistical analysis stage."""
    if stage == "pr-a":
        return run_pr_a(config, config_path=config_path, n_jobs=n_jobs)
    raise ValueError(f"Unknown state-space analysis stage: {stage!r}")


__all__ = ["run_pr_a", "run_state_space_analysis"]
