"""Workflow of the state-space statistics: naming, time courses, decision-time slopes, variance."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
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
from meg_tokens.analysis import evidence_regressors as evidence
from meg_tokens.analysis import lateralization, state_space_regional as regional
from meg_tokens.analysis import state_space_stats as stats
from meg_tokens.analysis.adjacency import build_hcpmmp1_adjacency
from meg_tokens.analysis.trials import spd_at_shift, trial_latent_time_courses
from meg_tokens.behavior.analyses.sequential_sampling.models import SOLVER_STEP_S
from meg_tokens.behavior.tables import read_behavior_table
from meg_tokens.core import (
    ProjectConfig,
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
from meg_tokens.meg.sentinels import load_sentinel_signals
from meg_tokens.meg.sources import VOLUME_LABELS
from meg_tokens.workflows.state_space import _band_power_path, _load_band_container, _write_h5
from meg_tokens.workflows.trial_tables import read_ssm_fits

LEVEL_LOCKS = ("decision", "enter")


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


def _load_step2_cell_bundle(
    steps: StateSpaceLayout, bands: list[str], locks: list[str]
) -> dict[str, Any]:
    """Load Step 2 PCA bases and lock projections for one cell."""
    summary_df = load_table(require_file(steps.pca_summary(), purpose="Step 2 pca/summary.tsv"))
    summary_df = summary_df.loc[summary_df["band"].isin(bands)].reset_index(drop=True)
    projections: dict[str, dict[str, dict[str, Any]]] = {}
    bundle: dict[str, Any] = {
        "summary": summary_df,
        "components": {},
        "mean": {},
        "sources": {},
        "subjects": [],
        "projections": projections,
        "variance": {},
    }
    for band in bands:
        pca_path = require_file(steps.pca_band(band=band), purpose=f"Step 2 {band} pca.h5")
        with h5py.File(pca_path, "r") as h:
            bundle["components"][band] = h["components"][:]
            bundle["mean"][band] = h["mean"][:]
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
                    "fit_names": fit_names,
                }
                splits = ("class12", "quintile") if lock in const.QUINTILE_LOCKS else ("class12",)
                if lock == "enter":
                    splits += ("err_ch",)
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
    return bundle


def _h5_tree(node: h5py.Group | h5py.Dataset) -> Any:
    return {k: _h5_tree(v) for k, v in node.items()} if isinstance(node, h5py.Group) else node[:]


def _load_geometry_bundle(steps: StateSpaceLayout, bands: Sequence[str]) -> dict[str, Any]:
    """Load Step 3 per-band geometry metrics HDF5 files."""
    attrs = ("smooth_sigmas_ms", "turn_window_s", "turn_wide_window_s", "turn_margin_s")
    out: dict[str, Any] = {}
    for band in bands:
        path = require_file(steps.geometry_band(band=band), purpose=f"Step 3 {band} geometry.h5")
        with h5py.File(path, "r") as h:
            out[band] = {
                **{k: _read_strs(h[k]) for k in ("subjects", "groups")},
                **{
                    k: _h5_tree(h[k])
                    for k in ("times", "speed_times", "condition_metrics", "pair_metrics")
                },
                **{k: h.attrs[k] for k in attrs if k in h.attrs},
            }
    return out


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


def _load_stage1_behavior(
    beh: DerivativeLayout,
    subject: str,
    trial_tables: Sequence[pd.DataFrame],
    conditions: Sequence[str],
) -> dict[tuple[str, int], pd.DataFrame]:
    """Read Stage 1 behaviour run tables for only the ``(condition, run)`` pairs present."""
    pairs: set[tuple[str, int]] = set()
    for table in trial_tables:
        present = table.loc[table["condition"].isin(conditions), ["condition", "run"]].dropna()
        for cond, run in present.itertuples(index=False):
            pairs.add((str(cond), int(run)))
    return {
        (cond, run): read_behavior_table(
            beh.behavior(subject=subject, run=f"{run:02d}", condition=const.CONDITION_KEYS[cond])
        )
        for cond, run in sorted(pairs)
    }


def _subject_power(
    subject: str,
    *,
    config: StateSpaceConfig,
    steps: StateSpaceLayout,
    sentinels_root: Path,
    shift_s: float,
    locks: Sequence[str],
    rois: Mapping[str, np.ndarray],
    rois_fb: Mapping[str, np.ndarray],
    stems: Sequence[str],
    single_trials: bool,
    feedback_basis: Mapping[str, tuple[np.ndarray, np.ndarray, Sequence[int]]] | None = None,
) -> dict[str, Any]:
    """Participant-level cortical power curves, slopes and evidence-signal fits."""
    q = const.LATERALIZATION_DECIMATE_FACTOR
    decimate = partial(signal.decimate, q=q, zero_phase=True)
    meg = DerivativeLayout(config.bids_root, task=config.task)
    beh = DerivativeLayout(config.behavior_root, task=config.task)
    power_locks = tuple(dict.fromkeys((*locks, "feedback"))) if shift_s else tuple(locks)
    trials = {
        lock: load_table(
            steps.trial_table(subject=subject, lock=lock), converters={"token_directions": str}
        )
        for lock in dict.fromkeys((*power_locks, "enter", config.fit_lock))
    }
    press = trials["enter"].set_index("trial_id")["model_time_at_lock_zero_s"]
    motor_ms = float(trials["enter"]["motor_baseline_ms"].dropna().iloc[0])
    refs = {}
    if config.measure == "db_run":
        with h5py.File(require_file(steps.pca_run_baselines(), purpose="run baselines")) as h:
            rows = np.flatnonzero(h["subject"].asstr()[:] == subject)
            keys = zip(h["condition"].asstr()[rows], h["run"].asstr()[rows], strict=True)
            runs = dict(zip(keys, h["b_run_linear"][rows], strict=True))
            bands = _read_strs(h["bands"])
        refs = {
            lock: np.stack([runs[key] for key in zip(tr["condition"], tr["run"].astype(str))])
            for lock, tr in trials.items()
            if lock in power_locks
        }
    else:
        lock = config.fit_lock
        with h5py.File(_band_power_path(meg, config, subject, lock)) as h:
            bands = _read_strs(h["bands"])
            cortex = ~np.isin(_read_strs(h["sources"]), VOLUME_LABELS)
            fit = window_mask(h["times"][:], config.fit_window_s, tol=const.WINDOW_TOL_S)
            centers = {
                band: _load_band_container(
                    h["power"],
                    bands.index(band),
                    cortex,
                    trials[lock],
                    measure="log10",
                    time_mask=fit,
                )[1]
                for band in config.bands
            }

    lat, pc_lat, times, slopes, quintiles = {}, {}, {}, {}, {}
    fb_out, prepress_dt, decisive, fb_sent, dec_meta = {}, {}, {}, {}, {}
    targets, evidence_scores = [], []
    motor = {name: rois[name] for name in const.MOTOR_BETA_ROIS}
    rois_enter = {k: v for k, v in rois_fb.items() if k != "frontal_theta"}
    sent_path = StateSpaceLayout(sentinels_root).sentinels(subject=subject, stream=config.stream)
    beh_by_run = (
        _load_stage1_behavior(
            beh, subject, [trials[lk] for lk in power_locks], const.TASK_CONDITIONS
        )
        if shift_s
        else _load_stage1_behavior(beh, subject, [trials["enter"]], (const.SLOW_CONDITION,))
    )
    for lock in power_locks:
        tr, in_locks = trials[lock], lock in locks
        fit_level = in_locks and lock in LEVEL_LOCKS
        fit_evidence = single_trials and in_locks and lock == "decision"
        align_evidence = single_trials and not shift_s and fit_level
        eligible = tr.eval(const.ELIGIBLE_QUERY) & tr["condition"].isin(const.TASK_CONDITIONS)
        rows = np.flatnonzero(eligible)
        groups = pd.Categorical(tr.loc[eligible, "condition"], const.TASK_CONDITIONS).codes
        sides = {"choice": tr.loc[eligible, "choice_side"].fillna(0).to_numpy(dtype=int)}
        press_s = tr.loc[eligible, "trial_id"].map(press).to_numpy(dtype=float)
        if fit_level:
            meta = tr.query(stats.SLOPE_TRIAL_QUERY)
            fifth = stats.dt_quintile_bins(meta, pooled=True)
            dt = meta["dt_ms"] / 1000.0
        with h5py.File(_band_power_path(meg, config, subject, lock)) as h:
            dec_times = h["times"][:][::q]
            relative = dec_times - shift_s if lock == "decision" else dec_times
            keep = (
                window_mask(relative, const.COMMITMENT_SHIFT_WINDOW_S, tol=const.WINDOW_TOL_S)
                if shift_s and lock == "decision"
                else np.ones(relative.size, dtype=bool)
            )
            times[lock] = relative[keep]
            if lock == "feedback":
                spd = (
                    spd_at_shift(tr, beh_by_run, shift_s=shift_s)
                    if shift_s
                    else tr["spd"].to_numpy(dtype=float)
                )
                s_fb = load_sentinel_signals(sent_path, "feedback", tr["trial_id"].astype(str))
                fb_prep = regional.subject_feedback_prep(tr, dec_times, s_fb, spd, shift_s=shift_s)
                times["feedback_curve"], fb_sent = fb_prep["t_cv"], fb_prep["sentinels"]
            if lock == "enter" and not shift_s:
                w_dt = window_mask(dec_times, const.PREPRESS_DT_WINDOW_S, tol=const.WINDOW_TOL_S)
                times["prepress_dt"] = dec_times[w_dt]
                s_en = load_sentinel_signals(sent_path, "enter", tr["trial_id"].astype(str))
                dec_prep = regional.subject_decisive_prep(tr, dec_times, s_en, beh_by_run)
                times["decisive"] = dec_prep["t_dec"]
                dec_meta = {
                    k: dec_prep[k] for k in ("usable", "n_err", "n_cor", "settled_excluded")
                }
            if lock != "feedback":
                sides["evidence_window"] = (
                    tr.loc[eligible, "evidence_side_at_decision"]
                    .map(const.SIDE_CODE_BY_LABEL)
                    .fillna(0)
                    .to_numpy(dtype=int)
                )
                sides.update(lateralization.token_sides(tr.iloc[rows], dec_times[keep], press_s))
            band_pos = index_by_name(_read_strs(h["bands"]))
            cortex = ~np.isin(_read_strs(h["sources"]), VOLUME_LABELS)
            if fit_level:
                level = window_mask(relative, const.LEVEL_WINDOW_S, tol=const.WINDOW_TOL_S)
            if fit_evidence or align_evidence:
                scores = _read_st_h5(
                    steps.pca_single_trials(subject=subject, lock=lock),
                    config.top_k,
                    with_bands=True,
                )
                pc = decimate(scores["scores"], axis=2)
                pc_bands = index_by_name(scores["bands"])
            if fit_evidence:
                window = window_mask(relative, const.EVIDENCE_WINDOW_S, tol=const.WINDOW_TOL_S)
                evidence_times, model_times = relative[window], dec_times[window]
            for band in config.bands:
                ref = refs[lock][:, bands.index(band)] if refs else centers[band]
                dc, _ = _load_band_container(
                    h["power"], band_pos[band], cortex, tr, measure=config.measure, baseline_ref=ref
                )
                power = decimate(dc.data.to_numpy()).astype(np.float32)
                del dc
                if lock == "feedback":
                    bas = feedback_basis.get(band) if feedback_basis else None
                    fb_out[band] = regional.subject_feedback_band(power, fb_prep, rois_fb, bas)
                if lock == "enter" and not shift_s:
                    prepress_dt[band] = regional.subject_prepress_dt_band(power, dec_times, meta)
                    decisive[band] = regional.subject_decisive_band(
                        power, dec_times, dec_prep, rois_enter
                    )
                if not in_locks:
                    del power
                    continue
                diff = lateralization.pair_difference(power)
                selected = diff[rows][:, keep]
                for frame, side in sides.items():
                    lat[band, lock, frame] = lateralization.hemisphere_lateralization(
                        selected, side, groups, len(const.TASK_CONDITIONS)
                    ).astype(np.float32)
                del selected
                if fit_level:
                    values = power[..., level].mean(-1)[meta.index]
                    slopes[band, "region_360", "unflipped", lock] = stats.fit_log_dt_slope(
                        values, meta, include_speed=True, include_side=True
                    )
                    for measure, vals in lateralization.hemisphere_measures(
                        values, meta["choice_side"].to_numpy()
                    ).items():
                        slopes[band, "pair_180", measure, lock] = stats.fit_log_dt_slope(
                            vals, meta, include_speed=True
                        )
                        roi_vals = pd.DataFrame(
                            {name: np.nanmean(vals[:, cols], -1) for name, cols in motor.items()},
                            index=meta.index,
                        )
                        slopes[band, "roi", measure, lock] = stats.fit_log_dt_slope(
                            roi_vals.to_numpy(), meta, include_speed=True
                        )
                        if band != "beta" or measure not in ("contra", "ipsi"):
                            continue
                        bins = (
                            roi_vals.assign(dt=dt)
                            .groupby(fifth)
                            .mean()
                            .reindex(range(1, const.QUINTILE_COUNT + 1))
                        )
                        for roi in motor:
                            quintiles[band, roi, measure, lock, "pooled"] = bins[
                                ["dt", roi]
                            ].to_numpy()
                if fit_evidence:
                    pair = diff[meta.index][:, window]
                    pc_y = pc[pc_bands[band], meta.index][:, window]
                    roi_y = np.stack([np.nanmean(pair[..., c], -1) for c in rois.values()], -1)
                    evidence_scores.extend([pc_y, pair, roi_y])
                    targets.extend((band, "component", k + 1) for k in range(pc_y.shape[-1]))
                    targets.extend((band, "pair", name) for name in stems)
                    targets.extend((band, "roi", name) for name in rois)
                if align_evidence:
                    for frame in ("evidence_window", "token_by_token"):
                        pc_lat[band, lock, frame] = lateralization.hemisphere_lateralization(
                            pc[pc_bands[band], rows],
                            sides[frame],
                            groups,
                            len(const.TASK_CONDITIONS),
                        ).astype(np.float32)
                del power, diff
    decision = trials["decision"].query(stats.SLOPE_TRIAL_QUERY)
    fit, target_table = {}, pd.DataFrame()
    if single_trials:
        fits = read_ssm_fits(beh, subject)
        if shift_s:
            latents = trial_latent_time_courses(
                trials["decision"], fits, extra_samples=round(shift_s / SOLVER_STEP_S)
            )
        else:
            with h5py.File(steps.trial_latents(subject=subject, lock="decision")) as h:
                latents = {key: h[key][:] for key in h if key != "trial_id"}
        lags = np.asarray(const.EVIDENCE_LAGS_MS, dtype=float) / 1000.0
        zero = decision["model_time_at_lock_zero_s"].to_numpy(dtype=float)
        regressors = {
            name: evidence.lagged_samples(reg[decision.index], zero, model_times, lags)
            for name, reg in evidence.spatial_regressors(trials["decision"], latents).items()
        }
        urgency = fits.loc[fits["model"].eq(const.URGENCY_MODEL) & fits["converged"].astype(bool)]
        scale = urgency.set_index("condition")["drift_scale"]
        drift = decision["condition"].map(const.CONDITION_KEYS).map(scale).to_numpy(float)
        y = np.concatenate(evidence_scores, axis=-1).astype(float)
        target_table = pd.DataFrame(targets, columns=["band", "target_type", "target"])
        level = window_mask(evidence_times, const.LEVEL_WINDOW_S, tol=const.WINDOW_TOL_S)
        dec_latents = (
            {key: latents[key][decision.index] for key in evidence.COMMIT_LATENT_KEYS}
            if shift_s
            else None
        )
        fit = evidence.subject_evidence_fit(
            y,
            target_table,
            regressors,
            decision.reset_index(drop=True),
            level,
            evidence.commit_scalars(
                decision,
                latents=dec_latents,
                behavior_by_run=beh_by_run if shift_s else None,
                shift_s=shift_s,
            ),
            drift,
            const.EVIDENCE_SEED,
        )
        fit["r2"] = fit["r2"].assign(subject=subject)
        times["evidence"] = evidence_times
    return {
        "lat": lat,
        "pc_lat": pc_lat,
        "times": times,
        "slopes": slopes,
        "quintiles": quintiles,
        "dt_s": decision["dt_ms"].mean() / 1000.0,
        "fit": fit,
        "targets": target_table,
        "motor_baseline_ms": motor_ms,
        "feedback": fb_out,
        "feedback_sentinels": fb_sent,
        "prepress_dt": prepress_dt,
        "decisive": decisive,
        "decisive_meta": dec_meta,
    }


def _run_cell(
    config: StateSpaceAnalysisConfig,
    layout: StateSpaceAnalysisLayout,
    cell: str,
    *,
    ref_components: Mapping[str, np.ndarray] | None,
    ref_sources: Mapping[str, list[str]] | None,
    workers: int,
) -> tuple[list[Path], dict[str, Any]]:
    ss = config.state_space
    base_steps_root = ss.output_root
    steps = layout.steps_layout(cell, base_steps_root=base_steps_root)
    if cell != const.DEFAULT_STATE_SPACE_CELL:
        ss = StateSpaceConfig.from_toml(steps.config_copy())
    shift_s, bands = config.shift_s, list(ss.bands)
    full = cell in const.FULL_STATE_SPACE_CELLS
    locks = (
        ["decision"] if shift_s != 0.0 else list(dict.fromkeys([*ss.project_locks, ss.fit_lock]))
    )
    bundle = _load_step2_cell_bundle(steps, bands, locks)
    projs = bundle["projections"]
    subjects = bundle["subjects"]
    if ss.subjects and list(ss.subjects) != subjects:
        raise ValueError(f"config subjects {list(ss.subjects)} differ from Step 2 {subjects}")
    outputs: list[Path] = []
    unavailable_cluster_tests: dict[str, int] = {}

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
            reference_components_by_band=ref_components,
            reference_sources_by_band=ref_sources,
        )
        nm = rep_df.loc[rep_df["named"]]
        replicated = {b: nm.loc[nm["band"] == b, "component"].astype(int).tolist() for b in bands}
        anat_df, parcel_df = stats.compute_anatomical_loadings(
            cell, bundle["components"], bundle["sources"], replicated
        )
        urg_df = stats.evaluate_urgency_gate(
            cell,
            {
                band: {
                    "times": d["times"],
                    "scores": d["class12_scores"],
                    "names": d["class12_names"],
                    "counts": d["class12_counts"],
                }
                for band, d in projs["enter"].items()
            },
            _iter_single_trial_lock(steps, subjects, "enter", ss.top_k),
            replicated,
        )
        choice_df = stats.evaluate_choice_gate_terms(projs["enter"], replicated)
        signs = stats.compute_display_signs(urg_df, choice_df)
        for fname, frame in (
            ("replication_summary.tsv", rep_df),
            ("anatomical_loadings.tsv", anat_df),
            ("parcel_loadings.tsv", parcel_df),
            ("urgency_gate_slopes.tsv", urg_df),
            ("choice_gate_terms.tsv", choice_df),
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
                purpose=f"{cell} naming criteria from the analysis at shift_s=0",
            )
        )
        naming_df = naming_df.loc[naming_df["band"].isin(bands)].reset_index(drop=True)
        rr = naming_df.loc[naming_df["replicated"]].drop_duplicates(["band", "component"])
        replicated = {b: sorted(map(int, rr.loc[rr["band"] == b, "component"])) for b in bands}
        signs = {(r.band, int(r.component)): float(r.display_sign) for r in rr.itertuples()}

    meg = DerivativeLayout(ss.bids_root, task=ss.task)
    with h5py.File(_band_power_path(meg, ss, subjects[0], "decision")) as h:
        sources = [s for s in _read_strs(h["sources"]) if s not in VOLUME_LABELS]
    subjects_dir = ProjectConfig(ss.bids_root.parent).subjects_dir
    adj_360, adj_180, stems = build_hcpmmp1_adjacency(subjects_dir, sources)
    rois = lateralization.roi_columns(stems)
    rois_fb, src_pos = regional.rois_360(sources, frontal_theta=True), index_by_name(sources)
    fb_basis = None
    if not shift_s:
        idx_b = {b: [src_pos[s] for s in bundle["sources"][b]] for b in bands}
        fb_basis = {b: (bundle["components"][b], bundle["mean"][b], idx_b[b]) for b in bands}
    results = run_task_batch(
        subjects,
        partial(
            _subject_power,
            config=ss,
            steps=steps,
            sentinels_root=base_steps_root,
            shift_s=shift_s,
            rois=rois,
            rois_fb=rois_fb,
            stems=stems,
            locks=("decision",) if shift_s else ss.project_locks,
            single_trials=full,
            feedback_basis=fb_basis,
        ),
        workers,
    )

    def _stk(items: list[Any]) -> Any:
        if isinstance(items[0], dict):
            return {k: _stk([x[k] for x in items]) for k in items[0]}
        return np.stack(items)

    def stack(key: str) -> dict[Any, Any]:
        return _stk([r[key] for r in results])

    lat, times = stack("lat"), results[0]["times"]
    seq = np.random.SeedSequence(const.LATERALIZATION_SEED)
    choice_lat = {k: v for k, v in lat.items() if k[2] == "choice"}
    dt_s = pd.Series([r["dt_s"] for r in results], index=subjects)
    emit(
        "lateralization",
        "frame_choice_clusters.tsv",
        lateralization.frame_cluster_table(choice_lat, times, adj_180, stems, seq, workers),
    )
    roi_summary, half_peak = lateralization.roi_summary_table(lat, times, rois, dt_s, seq, workers)
    emit("lateralization", "planned_roi_summary.tsv", roi_summary)
    emit("lateralization", "planned_roi_half_peak_subjects.tsv", half_peak)
    emit(
        "lateralization", "planned_roi_curves.tsv", lateralization.roi_curve_table(lat, times, rois)
    )

    if not shift_s:

        def across_locks(curves: Sequence[np.ndarray]) -> np.ndarray:
            return np.concatenate(
                [c[:, sp] for sp in range(len(const.TASK_CONDITIONS)) for c in curves], axis=1
            )

        roi_curves = {
            (frame, band, roi): across_locks(
                [np.nanmean(lat[band, lock, frame][..., rois[roi]], -1) for lock in LEVEL_LOCKS]
            )
            for frame, band, roi in const.ALIGNMENT_ROIS
            if band in bands and (full or frame == "choice")
        }
        pc_curves = {}
        for band in bands:
            right_left = []
            for lock in LEVEL_LOCKS:
                entry = projs[lock][band]
                sc, idx = entry["fit_scores"], index_by_name(entry["fit_names"])
                rl = np.stack(
                    [
                        sc[:, idx[f"{s}-right"]] - sc[:, idx[f"{s}-left"]]
                        for s in const.TASK_CONDITION_KEYS
                    ],
                    axis=1,
                )
                right_left.append(signal.decimate(rl, const.LATERALIZATION_DECIMATE_FACTOR, axis=2))
            pc_curves["choice", band] = across_locks(right_left)
        if full:
            pc_lat = stack("pc_lat")
            for frame in ("evidence_window", "token_by_token"):
                for band in bands:
                    pc_curves[frame, band] = across_locks(
                        [pc_lat[band, lock, frame] for lock in LEVEL_LOCKS]
                    )
        alignment = lateralization.pc_alignment_table(roi_curves, pc_curves, replicated, signs)
        emit("lateralization", "lateralization_vs_pc_corr.tsv", alignment)

    evidence_cv = None
    if full:
        targets = results[0]["targets"]
        r2 = pd.concat([r["fit"]["r2"] for r in results], ignore_index=True)
        evidence_cv = evidence.single_regressor_table(r2, cell, replicated)
        emit("evidence_regressors", "single_regressor_cv_r2.tsv", evidence_cv)
        emit(
            "evidence_regressors",
            "single_regressor_decile_profiles.tsv",
            evidence.decile_table([r["fit"]["deciles"] for r in results], targets),
        )
        emit(
            "evidence_regressors", "cv_r2_comparison.tsv", evidence.comparison_table(r2, replicated)
        )
        emit(
            "evidence_regressors",
            "regional_180pair_clusters.tsv",
            evidence.regional_cluster_table(
                [r["fit"]["delta"] for r in results],
                targets,
                times["evidence"],
                adj_180,
                stems,
                const.EVIDENCE_SEED,
                workers,
            ),
        )
        emit(
            "evidence_regressors",
            "collinearity_vif.tsv",
            evidence.vif_table([row for r in results for row in r["fit"]["vif"]]),
        )

    if not shift_s:
        frame, band, roi = const.ALIGNMENT_ROIS[0]
        gate = alignment.query("frame == @frame and roi_band == @band and roi_group == @roi")
        ref_path = layout.table("components", "naming_criteria.tsv")
        reference_naming = (
            None
            if full
            else load_table(
                require_file(ref_path, purpose=f"{const.DEFAULT_STATE_SPACE_CELL} naming")
            )
        )
        naming_df = stats.build_naming_criteria(
            cell,
            rep_df,
            anat_df,
            parcel_df,
            urg_df,
            choice_df,
            gate,
            evidence_cv,
            signs,
            reference_naming=reference_naming,
        )
        emit("components", "naming_criteria.tsv", naming_df)

    for lock_pos, lock in enumerate(locks):
        lk_shift = shift_s if lock == "decision" else 0.0
        eval_wins = const.SCORE_EVAL_WINDOWS_S if (lock == "enter" and not shift_s) else None
        clusters = stats.compute_lock_timecourse_clusters(
            lock,
            projs[lock],
            replicated,
            display_signs=signs,
            time_shift_s=lk_shift,
            eval_windows_s=eval_wins,
            seed=const.CLUSTER_PERMUTATION_SEED + lock_pos * 10,
            n_jobs=workers,
        )
        emit("timecourses", f"lock-{lock}_clusters.tsv", clusters)
        if lock == "decision":
            decision_clusters = clusters

    primary = naming_df.loc[naming_df["gate_status"].eq("primary")]
    by_lbl = primary.groupby(["candidate_label", "band"])["component"].apply(
        lambda s: list(map(int, s))
    )
    named = {lbl: {b: by_lbl.get((lbl, b), []) for b in bands} for lbl in ("urgency", "choice")}
    urgency_named = named["urgency"] if cell in const.FAST_SLOW_CELLS else {}
    choice_named = named["choice"] if full else {}
    trials = pd.DataFrame()
    if any(urgency_named.values()) or any(choice_named.values()):
        trials = stats.trial_scores(
            _iter_commitment_dt_subjects(steps, subjects, ss.top_k),
            urgency_named,
            signs,
            choice_components=choice_named,
            time_shift_s=shift_s,
        )
    first_condition: dict[str, str] = {}
    if any(urgency_named.values()) or (not shift_s and ss.measure == "db_run"):
        order_path = DerivativeLayout(ss.behavior_root, task=ss.task).behavior_analysis(
            "conditionorder"
        )
        order_df = load_table(require_file(order_path, purpose="behaviour block order"))
        first_condition = dict(zip(order_df["subject"], order_df["first_condition"]))
    if any(urgency_named.values()):
        urgency_trials = trials.loc[trials["urgency"]]
        reg_df, slopes_df = stats.compute_commitment_dt_regression(
            cell, urgency_trials, time_shift_s=shift_s
        )
        emit(
            "timecourses",
            "shared_quintile_fast_vs_slow.tsv",
            stats.compute_shared_quintile_fast_vs_slow(urgency_trials),
        )
        emit(
            "timecourses",
            "shared_quintile_fast_vs_slow_checks.tsv",
            stats.compute_fast_slow_checks(urgency_trials, first_condition),
        )
        emit(
            "timecourses",
            "shared_quintile_fast_vs_slow_bins.tsv",
            stats.compute_fast_slow_bins(urgency_trials),
        )
        emit("timecourses", "commit_level_vs_dt.tsv", reg_df)
        emit("timecourses", "commit_level_vs_dt_slopes.tsv", slopes_df)
    if any(choice_named.values()):
        choice_trials = trials.loc[trials["choice"]]
        reg, slopes = stats.compute_commitment_dt_regression(
            cell, choice_trials, time_shift_s=shift_s, toward_chosen=True
        )
        errors, curves = stats.compute_toward_chosen_errors(
            choice_trials,
            _iter_single_trial_lock(steps, subjects, "decision", ss.top_k),
            signs,
            time_shift_s=shift_s,
        )
        emit("timecourses", "toward_chosen_errors.tsv", errors)
        emit("timecourses", "toward_chosen_commit_vs_dt.tsv", reg)
        emit("timecourses", "toward_chosen_commit_vs_dt_slopes.tsv", slopes)
        emit(
            "timecourses",
            "toward_chosen_commit_dt_fifths.tsv",
            stats.toward_chosen_fifths(choice_trials),
        )
        path = layout.table("timecourses", "toward_chosen_error_curves.h5", cell, shift_s=shift_s)
        outputs.append(_write_h5(path, curves, {"cell": cell, "time_shift_s": shift_s}))
    emit(
        "timecourses",
        "separation_scaling.tsv",
        stats.compute_separation_scaling(projs["decision"], naming_df, time_shift_s=shift_s),
    )
    if full and not shift_s:
        paths, axes = stats.build_class_paths_3d(
            cell,
            projs["decision"],
            [load_table(steps.trial_table(subject=s, lock="decision")) for s in subjects],
            naming_df,
            decision_clusters,
        )
        emit("trajectories", "class_paths_3d_axes.tsv", axes)
        path = layout.table("trajectories", "class_paths_3d.h5", cell)
        outputs.append(_write_h5(path, paths, {"cell": cell}))
    power_tables = lateralization.commit_dt_tables(
        stack("slopes"),
        stack("quintiles"),
        {"region_360": sources, "pair_180": stems, "roi": list(const.MOTOR_BETA_ROIS)},
        {"region_360": adj_360, "pair_180": adj_180},
        const.LATERALIZATION_DT_SEED,
        workers,
    )
    for name in ("maps", "rois", "quintiles"):
        emit("lateralization", f"commit_power_vs_dt_{name}.tsv", power_tables[name])

    if not shift_s:
        motor_ms = {s: r["motor_baseline_ms"] for s, r in zip(subjects, results)}
        geom = _load_geometry_bundle(steps, bands)
        geom_tables = stats.compute_geometry_stats(
            geom, replicated, motor_ms, naming=naming_df, n_jobs=workers
        )
        for name, df in geom_tables.items():
            emit("geometry_stats", f"{name}.tsv", df)
        if full:
            ent_it = _iter_single_trial_lock(steps, subjects, "enter", ss.top_k)
            fw = stats.compute_familywise_separation_auc(ent_it, bands, replicated, n_jobs=workers)
            emit("geometry_stats", "familywise_separation_auc.tsv", fw)
    if not shift_s and ss.measure == "db_run":
        with h5py.File(require_file(steps.pca_run_baselines(), purpose="run baselines")) as h:
            run_baselines = {
                key: _read_strs(h[key]) if h[key].dtype.kind in ("S", "O", "U") else h[key][:]
                for key in h
            }
        tonic_tables = regional.tonic_baseline_tables(
            run_baselines=run_baselines,
            components=bundle["components"],
            sources_by_band=bundle["sources"],
            replicated=replicated,
            display_signs=signs,
            first_condition=first_condition,
            adj_360=adj_360,
            n_jobs=workers,
        )
        for name, df in tonic_tables.items():
            emit("tonic", f"{name}.tsv", df)

    fb_tables = regional.feedback_tables(
        by_band=stack("feedback"),
        sentinels=stack("feedback_sentinels"),
        t_cv=times["feedback_curve"],
        sources=sources,
        replicated=replicated,
        display_signs=signs,
        adj_360=adj_360,
        stream=ss.stream,
        n_jobs=workers,
        shift_s=shift_s,
    )
    for name, df in fb_tables.items():
        emit("feedback", f"{name}.tsv", df)

    if not shift_s:
        dt_tables = regional.prepress_dt_tables(
            by_band=stack("prepress_dt"),
            times=times["prepress_dt"],
            sources=sources,
            adj_360=adj_360,
            n_jobs=workers,
        )
        for key, df in dt_tables.items():
            emit("prepress_dt", f"regional_logdt_{key}.tsv", df)

        decisive_counts = pd.DataFrame(
            [{"subject": sub, **res["decisive_meta"]} for sub, res in zip(subjects, results)]
        )
        dec_tables = regional.decisive_token_tables(
            by_band=stack("decisive"),
            counts=decisive_counts,
            t_dec=times["decisive"],
            sources=sources,
            adj_360=adj_360,
            n_jobs=workers,
        )
        for key, df in dec_tables.items():
            emit("prepress_dt", f"decisive_token_slow_errors_{key}.tsv", df)

    return outputs, {
        "n_replicated": sum(len(v) for v in replicated.values()),
        "n_primary_by_label": primary["candidate_label"].value_counts().to_dict(),
        "untestable_cluster_tests": unavailable_cluster_tests,
        "n_outputs": len(outputs),
    }


def run_state_space_analysis(
    config: StateSpaceAnalysisConfig, *, config_path: str | Path | None = None, n_jobs: int = 1
) -> WorkflowResult:
    """Write the loading, naming, variance, time-course and decision-time tables of each cell."""
    t0, started_utc = time.perf_counter(), datetime.now(timezone.utc).isoformat()
    env_at_start = runtime_provenance(packages=STATE_SPACE_PACKAGES)
    workers = resolve_n_jobs(n_jobs)
    layout = StateSpaceAnalysisLayout(config.resolved_analysis_root)
    ss = config.state_space

    shifted = config.shift_s != 0.0
    default_cell = const.DEFAULT_STATE_SPACE_CELL
    target_cells = sorted(
        (c for c in config.cells if not shifted or c in const.FULL_STATE_SPACE_CELLS),
        key=lambda c: c != default_cell,
    )
    ref_comp: dict[str, np.ndarray] | None = None
    ref_src: dict[str, list[str]] | None = None
    if any(c != default_cell for c in target_cells) and not shifted:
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
    for cell in target_cells:
        is_ref = cell == default_cell
        cell_out, health = _run_cell(
            config,
            layout,
            cell,
            ref_components=None if is_ref else ref_comp,
            ref_sources=None if is_ref else ref_src,
            workers=workers,
        )
        outputs += cell_out
        outputs.append(
            write_step_provenance(
                StateSpaceLayout(layout.cell_dir(cell, shift_s=config.shift_s)),
                step="state_space_analysis",
                config=config,
                config_path=config_path,
                elapsed_s=time.perf_counter() - t0,
                started_utc=started_utc,
                env_at_start=env_at_start,
                health={
                    "cell": cell,
                    "shift_s": config.shift_s,
                    "n_jobs": workers,
                    "seeds": {
                        "clusters": const.CLUSTER_PERMUTATION_SEED,
                        "evidence": const.EVIDENCE_SEED,
                        "lateralization": const.LATERALIZATION_SEED,
                        "lateralization_dt": const.LATERALIZATION_DT_SEED,
                        "geometry_stats": const.GEOMETRY_STATS_SEED,
                        "familywise_auc": const.FAMILYWISE_AUC_SEED,
                        "tonic": const.TONIC_SEED,
                        "feedback": const.FEEDBACK_SEED,
                        "prepress_dt": const.PREPRESS_DT_SEED,
                        "decisive_token": const.DECISIVE_TOKEN_SEED,
                    },
                    **health,
                },
            )
        )
    return WorkflowResult(
        stage="state_space_analysis", outputs=tuple(outputs), settings=config.to_dict()
    )


__all__ = ["run_state_space_analysis"]
