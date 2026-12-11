"""Workflow of the state-space statistical analyses (stages pr-a and pr-b)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import time
from typing import Any

from coco_pipe.dim_reduction import window_mask
from coco_pipe.utils import resolve_n_jobs, run_task_batch
import h5py
from mne_bids import make_dataset_description
import numpy as np
import pandas as pd
from scipy import signal

from meg_tokens import __version__
from meg_tokens.analysis import state_space_stats as stats
from meg_tokens.analysis.adjacency import build_hcpmmp1_adjacency
from meg_tokens.analysis.evidence_regressors import (
    commit_scalars,
    comparison_table,
    decile_table,
    lagged_samples,
    partial_beta_table,
    regional_cluster_table,
    single_regressor_table,
    spatial_regressors,
    subject_evidence_fit,
    vif_table,
)
from meg_tokens.analysis.lateralization import (
    commit_dt_tables,
    error_cluster_table,
    finalize_naming,
    frame_cluster_table,
    hemisphere_lateralization,
    hemisphere_measures,
    pair_difference,
    pc_alignment_table,
    peri_token_epochs,
    roi_columns,
    roi_curve_table,
    roi_summary_table,
    token_sides,
)
from meg_tokens.analysis.trials import trial_latent_time_courses
from meg_tokens.behavior.analyses.sequential_sampling.models import SOLVER_STEP_S
from meg_tokens.core import (
    StateSpaceAnalysisConfig,
    StateSpaceConfig,
    WorkflowResult,
    constants as const,
)
from meg_tokens.io import (
    STATE_SPACE_PACKAGES,
    DerivativeLayout,
    StateSpaceAnalysisLayout,
    StateSpaceLayout,
    index_by_name,
    load_table,
    require_file,
    runtime_provenance,
    save_table,
    write_step_provenance,
)
from meg_tokens.meg.sources import VOLUME_LABELS
from meg_tokens.workflows.state_space import _band_power_path, _load_band_container, _write_h5
from meg_tokens.workflows.trial_tables import read_ssm_fits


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
                splits = ("class12", "err_ch")
                if lock in const.QUINTILE_LOCKS:
                    splits += ("quintile",)
                for pfx in splits:
                    entry[f"{pfx}_scores"] = grp[f"{pfx}_scores"][:]
                    entry[f"{pfx}_counts"] = grp[f"{pfx}_counts"][:]
                    entry[f"{pfx}_names"] = _read_strs(grp[f"{pfx}_names"])
                pvr_by_lock[lock] = grp["projected_variance_ratio"][:]
                projections.setdefault(lock, {})[band] = entry
            band_sum = summary_df.loc[summary_df["band"] == band].sort_values("component")
            bundle["variance"][band] = {
                "fit_evr": h["explained_variance_ratio"][:],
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
    steps: StateSpaceLayout, subjects: list[str], top_k: int
) -> Iterator[dict[str, Any]]:
    """Yield one subject's decision, go and enter single-trial scores."""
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
        ent_tr = require_file(
            steps.trial_table(subject=sub, lock="enter"), purpose="Step 1 trial table"
        )
        ent_st = require_file(
            steps.pca_single_trials(subject=sub, lock="enter"), purpose="Step 2 single trials"
        )
        rec["enter_trials"] = load_table(ent_tr)
        rec.update({f"enter_{k}": v for k, v in _read_st_h5(ent_st, top_k).items()})
        yield rec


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
            stats.summarize_projected_variance({cell: bundle["variance"]}, top_k=ss.top_k),
        )
    else:
        naming_df = load_table(
            require_file(
                layout.table("components", "naming_criteria.tsv", cell, shift_s=0.0),
                purpose=f"{cell} unshifted naming_criteria.tsv; run stage pr-a at shift_s=0 first",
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
    if cell in const.FAST_SLOW_CELLS:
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
        reg_df, slopes_df, level_bins_df = stats.compute_commitment_dt_regression(
            cell,
            _iter_commitment_dt_subjects(steps, subjects, ss.top_k),
            urgency_named,
            labels,
            display_signs=signs,
            time_shift_s=shift_s,
            seed=seed_a2 + 75,
        )
        emit("timecourses", "commit_level_vs_dt.tsv", reg_df)
        emit("timecourses", "commit_level_vs_dt_slopes.tsv", slopes_df)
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
                [
                    stats.compute_fast_slow_bins(
                        "decision",
                        _iter_single_trial_lock(steps, subjects, "decision", ss.top_k),
                        urgency_named,
                        labels,
                        display_signs=signs,
                        time_shift_s=shift_s,
                    ),
                    level_bins_df,
                ],
            )

    return outputs, {
        "n_replicated": sum(len(v) for v in replicated.values()),
        "n_urgency_primary": int(is_urg.sum()),
        "untestable_cluster_tests": unavailable_cluster_tests,
        "n_outputs": len(outputs),
    }


def _write_stage_provenance(
    config: StateSpaceAnalysisConfig,
    layout: StateSpaceAnalysisLayout,
    cells: list[str],
    step: str,
    *,
    t0: float,
    started_utc: str,
    env_at_start: Mapping[str, Any],
    health: Mapping[str, Any],
) -> list[Path]:
    """Write the resolved run (CLI overrides applied) as TOML, then the provenance JSON."""
    run_layout = layout.provenance_layout(cells, shift_s=config.shift_s)
    run_layout.output_root.mkdir(parents=True, exist_ok=True)
    run_layout.config_copy().write_text(config.to_toml(), encoding="utf-8")
    prov = write_step_provenance(
        run_layout,
        step=step,
        config=config,
        config_path=None,
        elapsed_s=time.perf_counter() - t0,
        started_utc=started_utc,
        env_at_start=env_at_start,
        health=health,
    )
    return [run_layout.config_copy(), prov]


def run_pr_a(config: StateSpaceAnalysisConfig, *, n_jobs: int = 1) -> WorkflowResult:
    """Run analyses A1 and A2: loading, variance, time-course and decision-time tables."""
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

    outputs += _write_stage_provenance(
        config,
        layout,
        target_cells,
        "pr_a",
        t0=t0,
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
    return WorkflowResult(
        stage="state_space_analysis_pr_a", outputs=tuple(outputs), settings=config.to_dict()
    )


# Saved PR-B tables and their columns, in order (plan sections 5, 7 and 7.1); "pairs" and
# "units" list cluster members so maps are drawn from saved tables.
_CL = "n_subjects cluster_forming_p cluster_forming_t cluster_idx"
_PAIR = f"{_CL} n_pairs peak_pair roi_tags pairs t_start_s t_end_s"
_EFFECT = "ci95_low ci95_high cohens_dz cluster_mass p_cluster q_fdr"
_K_CELLS = (
    "gate_status urgency_component choice_component lock window n_subjects mean_slope "
    "ci95_low ci95_high t p q_fdr cohens_dz"
)
PR_B_TABLES: dict[str, list[str]] = {
    name: cols.split()
    for name, cols in {
        "single_regressor_cv_r2.tsv": "cell band component lock window regressor lag_mode lag_ms "
        "n_subjects mean_cv_r2 sem ci95_low ci95_high bca_low bca_high t p_gt0 p_wilcoxon_gt0 "
        "q_fdr_t q_fdr_wilcoxon cohens_dz passed",
        "single_regressor_decile_profiles.tsv": "cell band component regressor decile_idx "
        "mean_regressor_val mean_score sem_score n_subjects",
        "cv_r2_comparison.tsv": "band target target_type roi_group assigned_label lock model_a "
        "model_b lag_ms n_subjects mean_r2_a mean_r2_b mean_delta_r2 ci95_low ci95_high bca_low "
        "bca_high t p p_wilcoxon q_fdr cohens_dz",
        "regional_180pair_clusters.tsv": f"band lock model_contrast lag_ms {_PAIR} peak_t_s "
        f"mean_delta_r2 {_EFFECT}",
        "partial_beta_timecourses.tsv": f"band target assigned_label lock predictor lag_ms {_CL} "
        f"t_start_s t_end_s peak_t_s mean_beta {_EFFECT}",
        "collinearity_vif.tsv": "lock condition trial_class lag_ms n_subjects mean_r_efilt_spd "
        "mean_vif_efilt max_vif_efilt",
        "frame_choice_clusters.tsv": f"band lock contrast {_PAIR} peak_t_s mean_diff_db {_EFFECT} "
        "onset_s",
        "frame_stimulus_clusters.tsv": f"band lock stimulus_mode contrast {_PAIR} peak_t_s "
        f"mean_diff_db {_EFFECT} onset_s",
        "planned_roi_summary.tsv": "band frame roi_group lock contrast n_subjects t_start_s "
        "t_end_s mean_diff_db ci95_low ci95_high cohens_dz p_cluster q_fdr "
        "half_peak_dt_spearman_r half_peak_dt_p",
        "planned_roi_curves.tsv": "band frame roi_group lock time_s n_subjects mean_diff_db "
        "sem_diff_db",
        "lateralization_vs_pc_corr.tsv": "roi_band roi_group frame pc_band component "
        "assigned_label lock n_subjects mean_r ci95_low ci95_high t p q_fdr cohens_dz",
        "error_decoupling_180pairs.tsv": f"band lock subset frame contrast {_PAIR} mean_diff_db "
        f"{_EFFECT}",
        "commit_power_vs_dt_rois.tsv": "cell band roi_group hemisphere_measure lock window_s "
        "shift_s n_subjects mean_slope sem ci95_low ci95_high bca_low bca_high t p p_wilcoxon "
        "q_fdr cohens_dz n_positive",
        "commit_power_vs_dt_quintiles.tsv": "cell band roi_group hemisphere_measure lock shift_s "
        "speed quintile n_subjects mean_dt_s sem_dt_s mean_power_db sem_power_db "
        "within_sem_power_db ci95_low ci95_high",
        "commit_power_vs_dt_clusters.tsv": f"cell band map_space hemisphere_measure lock shift_s "
        f"{_CL} n_units peak_unit roi_tags units mean_slope {_EFFECT}",
        "commit_power_vs_dt_maps.tsv": "cell band map_space hemisphere_measure lock shift_s "
        "unit_name mean_slope t p q_fdr cluster_p",
        "k_cells_scaling.tsv": _K_CELLS,
        "k_cells_named_pair.tsv": _K_CELLS,
        "toward_chosen_errors.tsv": "band component assigned_label lock window set_or_contrast "
        "n_subjects n_subjects_excluded mean ci95_low ci95_high t p p_holm median_dt_s",
        "toward_chosen_commit_vs_dt.tsv": "cell band component assigned_label display_sign "
        "outcome lock window_s shift_s speed_scope n_subjects mean_n_trials n_subjects_excluded "
        "mean_beta_log_dt ci95_low ci95_high bca_low bca_high t p p_wilcoxon cohens_dz n_positive "
        "p_holm",
        "toward_chosen_commit_vs_dt_slopes.tsv": "cell band component assigned_label display_sign "
        "outcome lock window_s shift_s speed_scope subject beta_log_dt n_trials",
        "toward_chosen_commit_dt_fifths.tsv": "band component assigned_label lock window subject "
        "bin speed mean_score n_trials mean_dt_s",
        "class_paths_3d_axes.tsv": "cell band urgency_component choice_component third_component "
        "third_cluster_time_s window_start_s window_end_s",
        # Datasets in each <band> group of the class paths file.
        "class_paths_3d.h5": "times class_names components n_subjects t_first_token_s t_press_s "
        "paths",
        # Datasets in each <band>/pc<k> group of the curves file.
        "toward_chosen_error_curves.h5": "times subjects "
        + " ".join(
            f"{kind}_{name}"
            for name in const.TOWARD_CHOSEN_SET_QUERIES
            for kind in ("window", "curve", "median_dt_s", "n_trials")
        ),
    }.items()
}


def _cell_state_space(
    config: StateSpaceAnalysisConfig, layout: StateSpaceAnalysisLayout, cell: str
) -> StateSpaceConfig:
    """Steps configuration of ``cell``: the main configuration, or the cell's steps TOML."""
    if cell == const.DEFAULT_STATE_SPACE_CELL:
        return config.state_space
    path = require_file(layout.steps_config(cell), purpose=f"{cell} steps_config.toml")
    return StateSpaceConfig.from_toml(path)


def _decimate(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    q = const.TRAJECTORY_DECIMATE_FACTOR
    return signal.decimate(arr, q, axis=axis, zero_phase=True).astype(np.float32)


def _side_codes(labels: pd.Series) -> np.ndarray:
    return labels.map(const.SIDE_CODE_BY_LABEL).fillna(0).to_numpy(dtype=int)


def _subject_baselines(ss: StateSpaceConfig, steps: StateSpaceLayout, subject: str) -> Any:
    """Per-(condition, run) linear baselines (``db_run``) or enter-lock centers (``log10``)."""
    if ss.measure == "db_run":
        with h5py.File(require_file(steps.pca_run_baselines(), purpose="run_baselines.h5")) as h:
            mine = np.array(_read_strs(h["subject"])) == subject
            keys = zip(_read_strs(h["condition"]), _read_strs(h["run"]), strict=True)
            b_run = h["b_run_linear"][:]
            bands = _read_strs(h["bands"])
            by_run = {k: b_run[i] for i, k in enumerate(keys) if mine[i]}
        return {"bands": bands, "by_run": by_run}
    layout = DerivativeLayout(ss.bids_root, task=ss.task)
    trials = load_table(steps.trial_table(subject=subject, lock=ss.fit_lock))
    centers = {}
    with h5py.File(_band_power_path(layout, ss, subject, ss.fit_lock)) as h:
        crop = window_mask(h["times"][:], ss.fit_window_s, tol=const.WINDOW_TOL_S)
        file_bands = _read_strs(h["bands"])
        cortex = ~np.isin(_read_strs(h["sources"]), VOLUME_LABELS)
        for band in ss.bands:
            idx = file_bands.index(band)
            centers[band] = _load_band_container(
                h["power"], idx, cortex, trials, measure="log10", time_mask=crop
            )[1]
    return {"centers": centers}


def _band_power(h: h5py.File, ss: StateSpaceConfig, band: str, trials: pd.DataFrame, base: Any):
    """One band of one lock, normalized as in Step 2 and decimated to 100 Hz: ``(n, 360, T)``."""
    cortex = ~np.isin(_read_strs(h["sources"]), VOLUME_LABELS)
    if ss.measure == "db_run":
        b_pos = base["bands"].index(band)
        runs = zip(trials["condition"], trials["run"].astype(str), strict=True)
        ref = np.stack([base["by_run"][k][b_pos] for k in runs])
    else:
        ref = base["centers"][band]
    idx = _read_strs(h["bands"]).index(band)
    dc, _ = _load_band_container(
        h["power"], idx, cortex, trials, measure=ss.measure, baseline_ref=ref
    )
    return _decimate(dc.data.to_numpy())


def _subject_latents(
    ss: StateSpaceConfig,
    steps: StateSpaceLayout,
    subject: str,
    trials: pd.DataFrame,
    shift_s: float,
) -> dict[str, np.ndarray]:
    """Decision-lock latents; the shifted pass recomputes them masked past commitment + shift."""
    if shift_s == 0.0:
        path = require_file(
            steps.trial_latents(subject=subject, lock="decision"), purpose="latents"
        )
        with h5py.File(path) as h:
            return {k: h[k][:] for k in h if k != "trial_id"}
    fits = read_ssm_fits(DerivativeLayout(ss.behavior_root, task=ss.task), subject)
    extra = int(round(shift_s / SOLVER_STEP_S))
    return trial_latent_time_courses(trials, fits, extra_samples=extra)


def _pr_b_subject(subject: str, *, ctx: Mapping[str, Any]) -> dict[str, Any]:
    """One participant's A5, A7 and Addition 3 inputs to the group tests."""
    ss, steps, shift = ctx["ss"], ctx["steps"], ctx["shift_s"]
    meg = DerivativeLayout(ss.bids_root, task=ss.task)
    conv = {"token_directions": str}
    trials = {
        lk: load_table(steps.trial_table(subject=subject, lock=lk), converters=conv)
        for lk in dict.fromkeys([*ctx["locks"], "enter"])
    }
    press = trials["enter"].set_index("trial_id")["model_time_at_lock_zero_s"]
    base = _subject_baselines(ss, steps, subject)
    rois = roi_columns(ctx["stems"])
    motor = {r: rois[r] for r in const.MOTOR_BETA_ROIS}
    out: dict[str, Any] = {"lat": {}, "err": {}, "slopes": {}, "quint": {}, "times": {}, "a5_y": {}}
    for lock in ctx["locks"]:
        tr = trials[lock]
        elig = tr.eval(const.ELIGIBLE_QUERY).to_numpy(dtype=bool)
        cond = tr["condition"].to_numpy()
        groups = np.where(elig & (cond == const.FAST_CONDITION), 0, np.where(elig, 1, -1))
        groups[~np.isin(cond, const.TASK_CONDITIONS)] = -1
        choice = np.where(elig, tr["choice_side"].fillna(0).to_numpy(dtype=int), 0)
        ev_side = np.where(elig, _side_codes(tr["evidence_side_at_decision"]), 0)
        press_s = tr["trial_id"].map(press).to_numpy(dtype=float)
        with h5py.File(_band_power_path(meg, ss, subject, lock)) as h:
            times = h["times"][:][:: const.TRAJECTORY_DECIMATE_FACTOR]
            rel, keep = stats.shifted_time_mask(times, shift if lock == "decision" else 0.0)
            out["times"][lock] = rel
            sides = {"choice": choice}
            if lock != "feedback":
                sides["evidence_window"] = ev_side
                rows = np.flatnonzero(elig)
                for mode, arr in token_sides(tr.iloc[rows], times[keep], press_s[rows]).items():
                    sides[mode] = np.zeros((len(tr), keep.sum()), dtype=int)
                    sides[mode][rows] = arr
            for band in ss.bands:
                power = _band_power(h, ss, band, tr, base)
                diff = pair_difference(power)
                for frame, side in sides.items():
                    lat = hemisphere_lateralization(diff[:, keep], side, groups, 2)
                    out["lat"][(band, lock, frame)] = lat.astype(np.float32)
                if lock == "go" and shift == 0.0:
                    rows = np.flatnonzero(elig)
                    ep, sd, gr, ep_t = peri_token_epochs(
                        diff[rows], tr.iloc[rows], times, press_s[rows], groups[rows]
                    )
                    out["lat"][(band, lock, "peri_token")] = hemisphere_lateralization(
                        ep, sd, gr, 2
                    ).astype(np.float32)
                    out["times"]["peri_token"] = ep_t
                if lock in ("go", "decision", "enter"):
                    _error_frames(out["err"], diff[:, keep], tr, elig, choice, ev_side, band, lock)
                if lock in ctx["commit_locks"]:
                    win = window_mask(rel, const.COMMITMENT_WINDOW_S, tol=const.WINDOW_TOL_S)
                    _commit_slopes(out, power[..., keep][..., win].mean(-1), tr, band, lock, motor)
                if lock == "decision" and ctx["full"]:
                    a5_win = window_mask(rel, const.EVIDENCE_WINDOW_S, tol=const.WINDOW_TOL_S)
                    pairs = diff[:, keep][:, a5_win]
                    roi_y = np.stack([np.nanmean(pairs[..., c], -1) for c in rois.values()], -1)
                    out["a5_y"][band] = (pairs, roi_y)
                    out["a5_times"] = (rel[a5_win], times[keep][a5_win])
                    out["a5_idx"] = np.flatnonzero(keep)[a5_win]
    if ctx["full"]:
        _subject_single_trials(out, ctx, subject, trials, rois)
    dec = trials["decision"]
    out["dt_s"] = float(dec.loc[stats.commitment_eligible(dec), "dt_ms"].mean() / 1000.0)
    out.pop("a5_y")
    return out


def _error_frames(err, diff, tr, elig, choice, ev_side, band, lock) -> None:
    """Lateralization on unchosen-lead errors (chosen side) and on all errors (chosen - evidence)."""
    one = np.zeros(len(tr), dtype=int)
    unchosen = tr.eval(const.UNCHOSEN_LEAD_ERROR_QUERY).to_numpy(dtype=bool)
    counts = np.bincount(choice[unchosen], minlength=3)[1:]
    nan = np.full(diff.shape[1:], np.nan, dtype=np.float32)
    lat = hemisphere_lateralization(diff, np.where(unchosen, choice, 0), one, 1)[0]
    ok = counts.min() >= const.MIN_ERROR_TRIALS_PER_SIDE
    err[(band, lock, "unchosen_lead_errors", "choice")] = lat.astype(np.float32) if ok else nan
    errors = elig & ~tr["isCorrect"].astype("boolean").fillna(True).to_numpy(dtype=bool)
    lat_ch = hemisphere_lateralization(diff, np.where(errors, choice, 0), one, 1)[0]
    lat_ev = hemisphere_lateralization(diff, np.where(errors, ev_side, 0), one, 1)[0]
    key = (band, lock, "all_errors", "choice_minus_evidence_window")
    err[key] = (lat_ch - lat_ev).astype(np.float32)


def _commit_slopes(out, win_power, tr, band, lock, motor) -> None:
    """Addition 3: per-unit log-DT slopes and motor-region DT-quintile means for one band."""
    elig = stats.commitment_eligible(tr)
    meta = tr.loc[elig]
    side = tr["choice_side"].to_numpy()
    slope = stats.fit_log_dt_slope
    out["slopes"][(band, "region_360", "unflipped", lock)] = slope(
        win_power[elig], meta, include_speed=True, include_side=True
    )
    measures = hemisphere_measures(win_power, side)
    bins = stats.dt_quintile_bins(tr, elig)
    dt_s = tr["dt_ms"].to_numpy(dtype=float) / 1000.0
    for measure, vals in measures.items():
        out["slopes"][(band, "pair_180", measure, lock)] = slope(
            vals[elig], meta, include_speed=True
        )
        roi_vals = np.stack([np.nanmean(vals[:, c], -1) for c in motor.values()], -1)
        out["slopes"][(band, "roi", measure, lock)] = slope(
            roi_vals[elig], meta, include_speed=True
        )
        if measure not in ("contra", "ipsi"):
            continue
        for j, roi in enumerate(motor):
            for speed, groups in bins.items():
                pairs = [(dt_s[g].mean(), np.nanmean(roi_vals[g, j])) for g in groups]
                out["quint"][(band, roi, measure, lock, speed)] = np.array(pairs)


def _subject_single_trials(out, ctx, subject, trials, rois) -> None:
    """A5 fit and the single-trial PC evidence-side and token-side curves (full cells)."""
    ss, steps, shift = ctx["ss"], ctx["steps"], ctx["shift_s"]
    dec = trials["decision"]
    rel_t, meg_t = out["a5_times"]
    st = _read_st_h5(
        steps.pca_single_trials(subject=subject, lock="decision"), ss.top_k, with_bands=True
    )
    pcs = _decimate(st["scores"], axis=2)[:, :, out.pop("a5_idx")]
    blocks, meta = [], []
    for band in ss.bands:
        pairs, roi_y = out["a5_y"][band]
        blocks += [pcs[st["bands"].index(band)], pairs, roi_y]
        meta += [(band, "component", k + 1) for k in range(pcs.shape[-1])]
        meta += [(band, "pair", s) for s in ctx["stems"]]
        meta += [(band, "roi", r) for r in rois]
    targets = pd.DataFrame(meta, columns=["band", "target_type", "target"])
    rows = stats.commitment_eligible(dec)
    tr = dec.loc[rows].reset_index(drop=True)
    y = np.concatenate(blocks, axis=-1)[rows].astype(float)
    latents = _subject_latents(ss, steps, subject, dec, shift)
    zero = tr["model_time_at_lock_zero_s"].to_numpy(dtype=float)
    lags_s = np.asarray(const.EVIDENCE_LAGS_MS, dtype=float) / 1000.0
    regs = {
        name: lagged_samples(reg[rows], zero, meg_t, lags_s)
        for name, reg in spatial_regressors(dec, latents).items()
    }
    commit = window_mask(rel_t, const.COMMITMENT_WINDOW_S, tol=const.WINDOW_TOL_S)
    fits = read_ssm_fits(DerivativeLayout(ss.behavior_root, task=ss.task), subject)
    urg = fits.loc[fits["model"].eq(const.URGENCY_MODEL) & fits["converged"].astype(bool)]
    urg = urg.set_index("condition")["drift_scale"]
    drift = tr["condition"].map(const.CONDITION_KEYS).map(urg).to_numpy(dtype=float)
    out["a5"] = subject_evidence_fit(
        y, targets, regs, tr, (y[:, commit].mean(1), commit_scalars(tr)), drift, _seed("A5")
    )
    out["a5"]["r2"]["subject"] = subject
    out["a5_targets"], out["a5_times"] = targets, rel_t
    if shift != 0.0:
        return
    out["pc_lat"] = {}
    for lock in ("decision", "enter"):
        tr_l = trials[lock]
        sc = (
            st
            if lock == "decision"
            else _read_st_h5(
                steps.pca_single_trials(subject=subject, lock=lock), ss.top_k, with_bands=True
            )
        )
        scores = _decimate(sc["scores"], axis=2)
        elig = tr_l.eval(const.ELIGIBLE_QUERY).to_numpy(dtype=bool)
        cond = tr_l["condition"].to_numpy()
        groups = np.where(elig & (cond == const.FAST_CONDITION), 0, np.where(elig, 1, -1))
        times = sc["times"][:: const.TRAJECTORY_DECIMATE_FACTOR]
        press_s = (
            tr_l["trial_id"]
            .map(trials["enter"].set_index("trial_id")["model_time_at_lock_zero_s"])
            .to_numpy(dtype=float)
        )
        rows_l = np.flatnonzero(elig)
        tok = np.zeros((len(tr_l), times.size), dtype=int)
        tok[rows_l] = token_sides(tr_l.iloc[rows_l], times, press_s[rows_l])["token_by_token"]
        sides = {
            "evidence_window": np.where(elig, _side_codes(tr_l["evidence_side_at_decision"]), 0),
            "token_by_token": tok,
        }
        for band in ss.bands:
            for frame, side in sides.items():
                out["pc_lat"][(band, lock, frame)] = hemisphere_lateralization(
                    scores[sc["bands"].index(band)], side, groups, 2
                ).astype(np.float32)


def _speed_first(curves: Mapping[str, np.ndarray]) -> np.ndarray:
    """Concatenate ``(n, 2, T, ...)`` lock curves along time: Fast then Slow, locks in order."""
    return np.concatenate([c[:, sp] for sp in range(2) for c in curves.values()], axis=1)


def _fit_rl(entry: Mapping[str, Any]) -> np.ndarray:
    """Right - left group-mean PC scores per speed (Fast, Slow) at 100 Hz: ``(n, 2, T, K)``."""
    idx = index_by_name(entry["fit_names"])
    sc = entry["fit_scores"]
    speeds = [const.CONDITION_KEYS[c] for c in _SPEEDS]
    rl = np.stack([sc[:, idx[f"{k}-right"]] - sc[:, idx[f"{k}-left"]] for k in speeds], axis=1)
    return _decimate(rl, axis=2)


_SPEEDS = [
    const.FAST_CONDITION,
    *(c for c in const.TASK_CONDITIONS if c != const.FAST_CONDITION),
]
_PR_B_LOCKS = ("decision", "enter")


def _with_labels(df: pd.DataFrame, labels: Mapping[tuple[str, int], str], band: str, comp: str):
    """Fill ``assigned_label`` from the final names for component rows (``PC<k>`` or integer)."""
    keys = zip(df[band], df[comp].astype(str).str.removeprefix("PC"), strict=True)
    names = [labels.get((b, int(c)), "") if c.isdigit() else "" for b, c in keys]
    return df.assign(assigned_label=names)


def _run_pr_b_cell(
    config: StateSpaceAnalysisConfig,
    layout: StateSpaceAnalysisLayout,
    cell: str,
    workers: int,
) -> tuple[list[Path], dict[str, Any]]:
    ss = _cell_state_space(config, layout, cell)
    steps = layout.steps_layout(cell, base_steps_root=config.state_space.output_root)
    shift, full, bands = config.shift_s, cell in const.FULL_STATE_SPACE_CELLS, list(ss.bands)
    outputs: list[Path] = []

    def emit(subdir: str, name: str, frame: pd.DataFrame) -> None:
        path = layout.table(subdir, name, cell, shift_s=shift)
        outputs.append(save_table(path, frame[PR_B_TABLES[name]]))

    naming = load_table(
        require_file(
            layout.table("components", "naming_criteria.tsv", cell),
            purpose=f"{cell} naming_criteria.tsv; run PR-A first",
        )
    )
    naming = naming.loc[naming["band"].isin(bands)].reset_index(drop=True)
    rep = naming.loc[naming["replicated"].astype(bool)]
    replicated = {
        b: sorted(map(int, rep.loc[rep["band"] == b, "component"].unique())) for b in bands
    }
    signs = {
        (str(r.band), int(r.component)): float(r.display_sign)
        for r in naming.drop_duplicates(["band", "component"]).itertuples(index=False)
    }
    locks = ["decision"] if shift else list(const.PROJECT_LOCKS)
    bundle = _load_step2_cell_bundle(steps, bands, ["decision"] if shift else list(_PR_B_LOCKS))
    projs, subjects = bundle["projections"], bundle["subjects"]
    meg = DerivativeLayout(ss.bids_root, task=ss.task)
    with h5py.File(_band_power_path(meg, ss, subjects[0], "decision")) as h:
        sources = [x for x in _read_strs(h["sources"]) if x not in VOLUME_LABELS]
    adj_360, adj_180, stems = build_hcpmmp1_adjacency(config.subjects_dir, sources)
    ctx = {
        "ss": ss,
        "steps": steps,
        "shift_s": shift,
        "locks": locks,
        "commit_locks": ("decision",) if shift else _PR_B_LOCKS,
        "full": full,
        "stems": stems,
    }
    res = run_task_batch(subjects, partial(_pr_b_subject, ctx=ctx), workers)

    def stack(key: str) -> dict[Any, np.ndarray]:
        return {k: np.stack([r[key][k] for r in res]) for k in res[0][key]}

    lat, times, rois = stack("lat"), res[0]["times"], roi_columns(stems)
    seq = np.random.SeedSequence(_seed("A7"))
    lat_tables = {
        "frame_choice_clusters.tsv": frame_cluster_table(
            {k: v for k, v in lat.items() if k[2] == "choice"},
            times,
            "frame",
            adj_180,
            stems,
            seq,
            workers,
        ),
        "frame_stimulus_clusters.tsv": frame_cluster_table(
            {k: v for k, v in lat.items() if k[2] != "choice"},
            times,
            "stimulus_mode",
            adj_180,
            stems,
            seq,
            workers,
        ),
        "planned_roi_summary.tsv": roi_summary_table(
            lat, times, rois, np.array([r["dt_s"] for r in res]), seq, workers
        ),
        "planned_roi_curves.tsv": roi_curve_table(lat, times, rois),
        "error_decoupling_180pairs.tsv": error_cluster_table(
            stack("err"), times, adj_180, stems, seq, workers
        ),
    }
    add3 = commit_dt_tables(
        stack("slopes"),
        stack("quint"),
        {"region_360": sources, "pair_180": stems, "roi": list(const.MOTOR_BETA_ROIS)},
        {"region_360": adj_360, "pair_180": adj_180},
        {"cell": cell, "shift_s": shift},
        _seed("A7_B2"),
        workers,
    )
    add3["rois"]["window_s"] = "{:+.1f},{:+.1f}".format(*const.COMMITMENT_WINDOW_S)
    for name, frame in add3.items():
        lat_tables[f"commit_power_vs_dt_{name}.tsv"] = frame

    a5_tables: dict[str, pd.DataFrame] = {}
    if full:
        targets, a5_t = res[0]["a5_targets"], res[0]["a5_times"]
        r2 = pd.concat([r["a5"]["r2"] for r in res], ignore_index=True)
        named = targets.loc[targets["target_type"].ne("pair")].reset_index(drop=True)
        keep = [
            tt == "roi" or int(t) in replicated.get(b, ())
            for b, tt, t in zip(named["band"], named["target_type"], named["target"])
        ]
        a5_seed = _seed("A5")
        a5_tables = {
            "single_regressor_cv_r2.tsv": single_regressor_table(r2, cell, replicated, a5_seed),
            "single_regressor_decile_profiles.tsv": decile_table(
                [r["a5"]["deciles"] for r in res], targets
            ).assign(cell=cell),
            "cv_r2_comparison.tsv": comparison_table(r2, replicated, a5_seed),
            "regional_180pair_clusters.tsv": regional_cluster_table(
                [r["a5"]["delta"] for r in res], targets, a5_t, adj_180, stems, a5_seed, workers
            ),
            "partial_beta_timecourses.tsv": partial_beta_table(
                [r["a5"]["beta"] for r in res], named, np.array(keep), a5_t, a5_seed, workers
            ),
            "collinearity_vif.tsv": vif_table([row for r in res for row in r["a5"]["vif"]]),
        }

    if shift == 0.0:
        roi_curves = {
            (frame, band, roi): _speed_first(
                {lk: np.nanmean(lat[(band, lk, frame)][..., rois[roi]], -1) for lk in _PR_B_LOCKS}
            )
            for frame, band, roi in const.ALIGNMENT_ROIS
        }
        pc_curves = {
            ("choice", b): _speed_first({lk: _fit_rl(projs[lk][b]) for lk in _PR_B_LOCKS})
            for b in bands
        }
        if full:
            pc_lat = stack("pc_lat")
            for frame in ("evidence_window", "token_by_token"):
                for b in bands:
                    by_lock = {lk: pc_lat[(b, lk, frame)] for lk in _PR_B_LOCKS}
                    pc_curves[(frame, b)] = _speed_first(by_lock)
        align = pc_alignment_table(roi_curves, pc_curves, replicated, signs)
        gate_frame, gate_band, gate_roi = const.ALIGNMENT_ROIS[0]
        gate = align.loc[
            align["frame"].eq(gate_frame)
            & align["roi_band"].eq(gate_band)
            & align["roi_group"].eq(gate_roi)
        ]
        if full:
            single = a5_tables["single_regressor_cv_r2.tsv"]
            naming = finalize_naming(naming, single.loc[single["lag_mode"].eq("nested")], gate)
        else:
            main = load_table(
                require_file(
                    layout.table("components", "naming_criteria.tsv"),
                    purpose="main-cell naming_criteria.tsv",
                )
            )
            if main["gate_status"].eq("provisional_pending_a5_a7").any():
                raise ValueError(f"{cell}: run PR-B on {const.DEFAULT_STATE_SPACE_CELL} first")
            ev = main.loc[
                main["candidate_label"].eq("evidence") & main["gate_status"].eq("primary")
            ]
            repl = load_table(layout.table("components", "replication_summary.tsv", cell))
            naming = finalize_naming(
                naming,
                None,
                gate,
                main_evidence=dict(zip(ev["band"], ev["component"].astype(int))),
                matched_local={
                    (b, int(c)): int(m)
                    for b, c, m in zip(repl["band"], repl["component"], repl["matched_idx"])
                },
            )
        outputs.append(save_table(layout.table("components", "naming_criteria.tsv", cell), naming))
        lat_tables["lateralization_vs_pc_corr.tsv"] = align
    elif naming["gate_status"].eq("provisional_pending_a5_a7").any():
        raise ValueError(f"{cell}: run PR-B with shift_s=0 before the shifted pass")

    labels: dict[tuple[str, int], str] = {}
    for row in naming.loc[naming["gate_status"] == "primary"].itertuples(index=False):
        k, lbl = (str(row.band), int(row.component)), str(row.assigned_quoted_label)
        labels[k] = f"{labels[k]}+{lbl}" if k in labels else lbl
    if "lateralization_vs_pc_corr.tsv" in lat_tables:
        lat_tables["lateralization_vs_pc_corr.tsv"] = _with_labels(
            lat_tables["lateralization_vs_pc_corr.tsv"], labels, "pc_band", "component"
        )
    for name in ("cv_r2_comparison.tsv", "partial_beta_timecourses.tsv"):
        if name in a5_tables:
            a5_tables[name] = _with_labels(a5_tables[name], labels, "band", "target")
    if full:
        is_choice = naming["candidate_label"].eq("choice") & naming["gate_status"].eq("primary")
        choice_named = {
            b: sorted(map(int, naming.loc[is_choice & naming["band"].eq(b), "component"]))
            for b in bands
        }
        toward_df, toward_curves = stats.compute_toward_chosen_errors(
            _iter_single_trial_lock(steps, subjects, "decision", ss.top_k),
            choice_named,
            labels,
            display_signs=signs,
            time_shift_s=shift,
        )
        emit("timecourses", "toward_chosen_errors.tsv", toward_df)
        curves_path = layout.table(
            "timecourses", "toward_chosen_error_curves.h5", cell, shift_s=shift
        )
        outputs.append(_write_h5(curves_path, toward_curves, {"cell": cell, "time_shift_s": shift}))
        choice_tables = stats.compute_commitment_dt_regression(
            cell,
            _iter_commitment_dt_subjects(steps, subjects, ss.top_k),
            choice_named,
            labels,
            display_signs=signs,
            time_shift_s=shift,
            toward_chosen=True,
        )
        for name, frame in zip(
            (
                "toward_chosen_commit_vs_dt.tsv",
                "toward_chosen_commit_vs_dt_slopes.tsv",
                "toward_chosen_commit_dt_fifths.tsv",
            ),
            choice_tables,
            strict=True,
        ):
            emit("timecourses", name, frame)
    if full and shift == 0.0:
        clusters = load_table(
            require_file(
                layout.table("timecourses", "lock-decision_clusters.tsv", cell),
                purpose=f"{cell} lock-decision_clusters.tsv (A2a)",
            )
        )
        trials = [
            load_table(
                require_file(steps.trial_table(subject=s, lock="decision"), purpose="trial table")
            )
            for s in subjects
        ]
        paths, axes_df = stats.build_class_paths_3d(
            cell, _split_view(projs["decision"], bands, "class12"), trials, naming, clusters
        )
        emit("trajectories", "class_paths_3d_axes.tsv", axes_df)
        paths_file = layout.table("trajectories", "class_paths_3d.h5", cell)
        outputs.append(_write_h5(paths_file, paths, {"cell": cell}))
    for name, frame in a5_tables.items():
        emit("evidence_regressors", name, frame)
    for name, frame in lat_tables.items():
        emit("lateralization", name, frame)

    pairs, named_pairs = stats.compute_k_cells_scaling(
        _split_view(projs["decision"], bands, "class12"), naming, time_shift_s=shift
    )
    emit("timecourses", "k_cells_scaling.tsv", pairs)
    emit("timecourses", "k_cells_named_pair.tsv", named_pairs)
    primary = naming.loc[naming["gate_status"].eq("primary"), "candidate_label"]
    return outputs, {
        "n_subjects": len(subjects),
        "include_single_trials": full,
        "n_primary_by_label": primary.value_counts().to_dict(),
        "n_outputs": len(outputs),
    }


def run_pr_b(config: StateSpaceAnalysisConfig, *, n_jobs: int = 1) -> WorkflowResult:
    """Run PR-B (A5, A7, Addition 3) and write the final naming table."""
    t0, started_utc = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    env_at_start = runtime_provenance(packages=STATE_SPACE_PACKAGES)
    workers = resolve_n_jobs(n_jobs)
    layout = StateSpaceAnalysisLayout(config.resolved_analysis_root)
    cells = sorted(config.cells, key=lambda c: c != const.DEFAULT_STATE_SPACE_CELL)
    if config.shift_s != 0.0:
        cells = [c for c in cells if c in const.FULL_STATE_SPACE_CELLS]
        if not cells:
            raise ValueError(
                f"shift_s={config.shift_s} applies only to {const.FULL_STATE_SPACE_CELLS}"
            )
    outputs: list[Path] = [_write_dataset_description(layout.output_root)]
    by_cell: dict[str, dict[str, Any]] = {}
    for cell in cells:
        cell_out, by_cell[cell] = _run_pr_b_cell(config, layout, cell, workers)
        outputs.extend(cell_out)
    outputs += _write_stage_provenance(
        config,
        layout,
        cells,
        "pr_b",
        t0=t0,
        started_utc=started_utc,
        env_at_start=env_at_start,
        health={
            "stage": "pr-b",
            "cells": cells,
            "shift_s": config.shift_s,
            "n_jobs": workers,
            "seeds": {k.lower(): _seed(k) for k in ("A5", "A7", "A7_B2")},
            "by_cell": by_cell,
        },
    )
    return WorkflowResult(
        stage="state_space_analysis_pr_b", outputs=tuple(outputs), settings=config.to_dict()
    )


def run_state_space_analysis(
    config: StateSpaceAnalysisConfig,
    *,
    stage: str = "pr-a",
    n_jobs: int = 1,
) -> WorkflowResult:
    """Dispatch one state-space statistical analysis stage."""
    if stage == "pr-a":
        return run_pr_a(config, n_jobs=n_jobs)
    if stage == "pr-b":
        return run_pr_b(config, n_jobs=n_jobs)
    raise ValueError(f"Unknown state-space analysis stage: {stage!r}")


__all__ = ["PR_B_TABLES", "run_pr_a", "run_pr_b", "run_state_space_analysis"]
