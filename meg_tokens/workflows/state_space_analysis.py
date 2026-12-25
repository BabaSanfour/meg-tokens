"""Workflow of the state-space statistics: naming, time courses, decision-time slopes, variance."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import time
from typing import Any

from coco_pipe.dim_reduction import window_mask
from coco_pipe.utils import resolve_n_jobs, run_task_batch
import numpy as np
import pandas as pd

from meg_tokens.analysis import (
    commitment_timing as timing,
    evidence_regressors as evidence,
    individual_diffs as ind,
    lateralization,
    pretrial_history as pretrial,
    state_space_regional as regional,
    state_space_stats as stats,
    token_kernels as kernels,
)
from meg_tokens.analysis.adjacency import build_hcpmmp1_adjacency
from meg_tokens.analysis.trials import (
    shift_time_window,
    spd_at_shift,
    trial_latent_time_courses,
)
from meg_tokens.behavior.analyses.sequential_sampling.models import SOLVER_STEP_S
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
    band_power_path,
    index_by_name,
    load_table,
    read_band_power,
    read_band_power_meta,
    read_geometry_band,
    read_individual_profile,
    read_participant_kernel_drop,
    read_pca_band,
    read_run_baselines,
    read_sentinel_signals,
    read_single_trial_scores,
    read_ssm_expanded_bounds,
    read_ssm_fits,
    read_stage1_behavior,
    read_subject_run_baselines,
    read_timing_reliability_mask,
    read_trial_features,
    read_trial_table,
    require_file,
    runtime_provenance,
    save_table,
    write_analysis_dataset_description,
    write_h5,
    write_step_provenance,
)
from meg_tokens.meg.band_power import band_measure, decimate_complete
from meg_tokens.meg.sources import VOLUME_LABELS


@dataclass(frozen=True)
class _SubjectContext:
    config: StateSpaceConfig
    steps: StateSpaceLayout
    sentinels_root: Path
    shift_s: float
    locks: Sequence[str]
    rois: Mapping[str, np.ndarray]
    rois_fb: Mapping[str, np.ndarray]
    single_trials: bool
    feedback_basis: Mapping[str, tuple[np.ndarray, np.ndarray, Sequence[int]]] | None
    pretrial_windows: tuple[tuple[float, float], ...] = ()
    trial_features: pd.DataFrame | None = None


@dataclass(frozen=True)
class _CellContext:
    config: StateSpaceAnalysisConfig
    ss: StateSpaceConfig
    layout: StateSpaceAnalysisLayout
    steps: StateSpaceLayout
    base_steps_root: Path
    cell: str
    shift_s: float
    full: bool
    locks: list[str]
    bands: list[str]
    workers: int
    bundle: dict[str, Any]
    subjects: list[str]
    ref_components: Mapping[str, np.ndarray] | None
    ref_sources: Mapping[str, list[str]] | None
    sources: list[str]
    adj_360: Any
    adj_180: Any
    stems: list[str]
    pretrial_windows: tuple[tuple[float, float], ...] = ()


@dataclass
class _TableEmitter:
    """Writes the tables of one cell; a step without any row or dataset writes no file."""

    layout: StateSpaceAnalysisLayout
    cell: str
    shift_s: float
    outputs: list[Path] = field(default_factory=list)
    unavailable_cluster_tests: dict[str, int] = field(default_factory=dict)
    empty_roi_curve_rows: dict[str, int] = field(default_factory=dict)
    fold_group_summary: dict[str, Any] = field(default_factory=dict)

    def emit(self, subdir: str, name: str, df: pd.DataFrame) -> None:
        if df.empty:
            return
        if "cluster_idx" in df:
            self.unavailable_cluster_tests[name] = int(df["n_subjects"].lt(2).sum())
        path = self.layout.table(subdir, name, self.cell, shift_s=self.shift_s)
        self.outputs.append(save_table(path, df))

    def emit_h5(
        self, subdir: str, name: str, datasets: Mapping[str, Any], attrs: Mapping[str, Any]
    ) -> None:
        if not datasets:
            return
        path = self.layout.table(subdir, name, self.cell, shift_s=self.shift_s)
        self.outputs.append(write_h5(path, datasets, attrs))


def _stack_nested(items: list[Any]) -> Any:
    if isinstance(items[0], dict):
        return {key: _stack_nested([item[key] for item in items]) for key in items[0]}
    return np.stack(items)


def _stack_results(results: list[dict[str, Any]], key: str) -> dict[Any, Any]:
    return _stack_nested([res[key] for res in results])


def _read_subject_lock(
    steps: StateSpaceLayout, subject: str, lock: str, top_k: int
) -> dict[str, Any]:
    """One participant's trial table and top-K single-trial scores for ``lock``."""
    trials = read_trial_table(steps, subject, lock)
    return {"trials": trials, **read_single_trial_scores(steps, subject, lock, top_k=top_k)}


def _read_step2_bundle(
    steps: StateSpaceLayout, bands: Sequence[str], locks: Sequence[str]
) -> dict[str, Any]:
    """Step 2 component summary, bases by band, and projections by lock and band."""
    summary = load_table(require_file(steps.pca_summary(), purpose="Step 2 pca/summary.tsv"))
    bases = {band: read_pca_band(steps, band, locks=locks) for band in bands}
    subjects = bases[bands[0]]["subjects"]
    if any(basis["subjects"] != subjects for basis in bases.values()):
        raise ValueError(f"{steps.output_root}: the bands do not hold the same subjects")
    fields = ("components", "mean", "sources", "explained_variance_ratio")
    return {
        "summary": summary.loc[summary["band"].isin(bands)].reset_index(drop=True),
        "subjects": subjects,
        "projections": {
            lock: {band: basis["projections"][lock] for band, basis in bases.items()}
            for lock in locks
        },
        **{name: {band: basis[name] for band, basis in bases.items()} for name in fields},
    }


def _iter_subject_locks(
    steps: StateSpaceLayout, subjects: list[str], locks: Sequence[str], top_k: int
) -> Iterator[dict[str, Any]]:
    """Yield one subject's trial tables and top-K single-trial scores for ``locks``."""
    for sub in subjects:
        if len(locks) == 1:
            yield {"subject": sub, **_read_subject_lock(steps, sub, locks[0], top_k)}
            continue
        rec: dict[str, Any] = {"subject": sub}
        for lock in locks:
            data = _read_subject_lock(steps, sub, lock, top_k)
            rec["bands"] = data.pop("bands")
            rec.update({f"{lock}_{key}": value for key, value in data.items()})
        yield rec


def _load_subject_inputs(subject: str, ctx: _SubjectContext) -> dict[str, Any]:
    """Load one participant's trial tables, baseline references, and Stage 1 behavior."""
    cfg = ctx.config
    meg = DerivativeLayout(cfg.bids_root, task=cfg.task)
    beh = DerivativeLayout(cfg.behavior_root, task=cfg.task)
    power_locks = (
        tuple(dict.fromkeys((*ctx.locks, "feedback", const.TOKEN_KERNEL_LOCK)))
        if ctx.shift_s
        else tuple(ctx.locks)
    )
    needed_locks = tuple(dict.fromkeys((*power_locks, "enter", cfg.fit_lock)))
    score_locks = (
        {lk for lk in power_locks if lk in const.LEVEL_LOCKS} if ctx.single_trials else set()
    )
    trials = {lock: read_trial_table(ctx.steps, subject, lock) for lock in needed_locks}
    scores = {
        lock: read_single_trial_scores(ctx.steps, subject, lock, top_k=cfg.top_k)
        for lock in score_locks
    }
    press = trials["enter"].set_index("trial_id")["model_time_at_lock_zero_s"]
    motor_ms = float(trials["enter"]["motor_baseline_ms"].dropna().iloc[0])
    hand_baselines_s = timing.hand_motor_baselines_s(trials["enter"])
    refs: dict[str, np.ndarray] = {}
    centers: dict[str, np.ndarray] = {}
    if cfg.measure == "db_run":
        bands, runs = read_subject_run_baselines(ctx.steps, subject)
        refs = {
            lock: np.stack([runs[key] for key in zip(tr["condition"], tr["run"].astype(str))])
            for lock, tr in trials.items()
            if lock in power_locks
        }
    else:
        path = band_power_path(meg, cfg, subject, cfg.fit_lock)
        info = read_band_power_meta(path)
        bands = info["bands"]
        cortex = ~np.isin(info["sources"], VOLUME_LABELS)
        fit = window_mask(info["times"], cfg.fit_window_s, tol=const.WINDOW_TOL_S)
        centers = {
            band: band_measure(
                read_band_power(path, bands.index(band), cortex, fit),
                trials[cfg.fit_lock]["trial_id"],
                measure="log10",
            )[1]
            for band in cfg.bands
        }
    beh_tables = [trials[lk] for lk in power_locks if lk in ("enter", "decision", "feedback")]
    beh_by_run = read_stage1_behavior(beh, subject, beh_tables, const.TASK_CONDITIONS)
    sent_path = StateSpaceLayout(ctx.sentinels_root).sentinels(subject=subject, stream=cfg.stream)
    return {
        "meg": meg,
        "beh": beh,
        "power_locks": power_locks,
        "scores": scores,
        "trials": trials,
        "press": press,
        "motor_ms": motor_ms,
        "hand_baselines_s": hand_baselines_s,
        "refs": refs,
        "centers": centers,
        "bands": bands,
        "beh_by_run": beh_by_run,
        "sent_path": sent_path,
    }


def _prepare_lock_context(
    subject: str,
    lock: str,
    dec_times: np.ndarray,
    inputs: dict[str, Any],
    ctx: _SubjectContext,
    acc: dict[str, Any],
) -> dict[str, Any]:
    """Prepare trial masks, side labels, and regional designs for one subject and lock."""
    tr = inputs["trials"][lock]
    in_locks = lock in ctx.locks
    fit_level = in_locks and lock in const.LEVEL_LOCKS
    eligible = tr.eval(const.ELIGIBLE_QUERY) & tr["condition"].isin(const.TASK_CONDITIONS)
    rows = np.flatnonzero(eligible)
    relative, keep = shift_time_window(dec_times, ctx.shift_s if lock == "decision" else 0.0)
    acc["times"][lock] = relative[keep]
    press_s = tr.loc[eligible, "trial_id"].map(inputs["press"]).to_numpy(dtype=float)
    sides = lateralization.trial_sides(
        tr.iloc[rows], dec_times[keep], press_s, evidence=lock != "feedback"
    )
    fb_prep = dec_prep = tk_events = tk_eye = pt_hist = pt_eye = None
    if lock == "go" and ctx.pretrial_windows:
        s_go = read_sentinel_signals(inputs["sent_path"], "go", tr["trial_id"].astype(str))
        pt_hist = pretrial.prepare_pretrial_history(tr, ctx.trial_features, subject)
        pt_eye, acc["pretrial_sentinels"] = pretrial.subject_pretrial_sentinels(
            s_go, pt_hist, dec_times, ctx.pretrial_windows
        )
    if lock == "feedback":
        spd = (
            spd_at_shift(tr, inputs["beh_by_run"], shift_s=ctx.shift_s)
            if ctx.shift_s
            else tr["spd"].to_numpy(dtype=float)
        )
        s_fb = read_sentinel_signals(inputs["sent_path"], "feedback", tr["trial_id"].astype(str))
        fb_prep = regional.subject_feedback_prep(tr, dec_times, s_fb, spd, shift_s=ctx.shift_s)
        acc["times"]["feedback_curve"] = fb_prep["times"]
        acc["feedback_sentinels"] = fb_prep["sentinels"]
    if lock == "enter":
        s_en = read_sentinel_signals(inputs["sent_path"], "enter", tr["trial_id"].astype(str))
        tk_events = kernels.prepare_token_events(
            tr, inputs["beh_by_run"], dec_times, shift_s=ctx.shift_s
        )
        tk_eye = kernels.prepare_eye_covariates(s_en, tr, tk_events)
        sent_arr = np.stack([s_en[name] for name in const.SENTINEL_NAMES], axis=-1)
        acc["kernel_sentinels"] = kernels.subject_token_kernels(sent_arr, tr, tk_events)
        acc["times"]["token_kernels"] = tk_events["lags"]
        if not ctx.shift_s:
            w_dt = window_mask(dec_times, const.PREPRESS_DT_WINDOW_S, tol=const.WINDOW_TOL_S)
            acc["times"]["prepress_dt"] = dec_times[w_dt]
            dec_prep = regional.subject_decisive_prep(tr, dec_times, s_en, inputs["beh_by_run"])
            acc["times"]["decisive"] = dec_prep["times"]
            acc["decisive_counts"] = dec_prep["counts"]
    meta = tr.query(const.SLOPE_TRIAL_QUERY) if fit_level else None
    return {
        "tr": tr,
        "in_locks": in_locks,
        "fit_level": fit_level,
        "fit_evidence": ctx.single_trials and in_locks and lock == "decision",
        "align_evidence": ctx.single_trials and not ctx.shift_s and fit_level,
        "rows": rows,
        "groups": pd.Categorical(tr.loc[eligible, "condition"], const.TASK_CONDITIONS).codes,
        "sides": sides,
        "relative": relative,
        "keep": keep,
        "meta": meta,
        "fifth": stats.dt_quintile_bins(meta, pooled=True) if meta is not None else None,
        "dt": meta["dt_ms"] / 1000.0 if meta is not None else None,
        "level": (
            window_mask(relative, const.LEVEL_WINDOW_S, tol=const.WINDOW_TOL_S)
            if fit_level
            else None
        ),
        "fb_prep": fb_prep,
        "dec_prep": dec_prep,
        "tk_events": tk_events,
        "tk_eye": tk_eye,
        "pt_hist": pt_hist,
        "pt_eye": pt_eye,
    }


def _subject_band_regional(
    power: np.ndarray,
    band: str,
    lock: str,
    dec_times: np.ndarray,
    lk: dict[str, Any],
    ctx: _SubjectContext,
    acc: dict[str, Any],
) -> None:
    """One band's feedback, pre-press, decisive-token, kernel, and timing effects."""
    if lock == "feedback":
        basis = ctx.feedback_basis.get(band) if ctx.feedback_basis else None
        acc["feedback"][band] = regional.subject_feedback_band(
            power, lk["fb_prep"], ctx.rois_fb, basis
        )
    if lock == "enter":
        acc["token_kernels"][band] = kernels.subject_token_kernels(
            np.swapaxes(power, 1, 2), lk["tr"], lk["tk_events"], eye_covariates=lk["tk_eye"]
        )
        if lk["pc"] is not None:
            acc["token_kernels_pc"][band] = kernels.subject_token_kernels(
                lk["pc"][lk["pc_bands"][band]],
                lk["tr"],
                lk["tk_events"],
                eye_covariates=lk["tk_eye"],
                include_lead=True,
            )
        if not ctx.shift_s:
            acc["prepress_dt"][band] = regional.subject_prepress_dt_band(
                power, dec_times, lk["meta"], lk["rois_enter"]
            )
            if lk["dec_prep"]["counts"]["usable"]:
                acc["decisive"][band] = regional.subject_decisive_band(
                    power, lk["dec_prep"], lk["rois_enter"]
                )
    if lock in const.COMMITMENT_TIMING_LOCKS and (not ctx.shift_s or lock == "decision"):
        acc["timing"][band, lock] = timing.participant_timing_curves(
            power[..., lk["keep"]], lk["tr"]
        )


def _subject_band_pretrial(
    linear: np.ndarray,
    band: str,
    dec_times: np.ndarray,
    lk: dict[str, Any],
    ctx: _SubjectContext,
    acc: dict[str, Any],
) -> None:
    """Compute raw 10*log10(power) pretrial post-error, carryover, and choice fits for one band."""
    raw_c, _ = band_measure(
        linear,
        lk["tr"]["trial_id"],
        measure="log10",
        reference=np.zeros(linear.shape[1], dtype=float),
    )
    raw_dec, _ = decimate_complete(raw_c.data.to_numpy())
    del raw_c
    raw_db = (10.0 * raw_dec).astype(np.float32)
    del raw_dec
    weights, _, col_order = ctx.feedback_basis[band]
    acc["pretrial"][band] = pretrial.subject_pretrial_band(
        raw_db,
        lk["pt_hist"],
        lk["pt_eye"],
        dec_times,
        ctx.pretrial_windows,
        ctx.rois,
        pca_weights=weights,
        pca_col_order=col_order,
        fit_choice=(band == "beta"),
    )


def _subject_band_power(
    subject: str,
    band: str,
    lock: str,
    path: Path,
    band_idx: int,
    cortex: np.ndarray,
    dec_times: np.ndarray,
    lk: dict[str, Any],
    inputs: dict[str, Any],
    ctx: _SubjectContext,
    acc: dict[str, Any],
) -> None:
    """Compute one band's decimated power, lateralization, slopes, and regional outputs."""
    ref = (
        inputs["refs"][lock][:, inputs["bands"].index(band)]
        if inputs["refs"]
        else inputs["centers"][band]
    )
    linear = read_band_power(path, band_idx, cortex)
    if lk["pt_hist"] is not None:
        _subject_band_pretrial(linear, band, dec_times, lk, ctx, acc)
    container, _ = band_measure(
        linear,
        lk["tr"]["trial_id"],
        measure=ctx.config.measure,
        reference=ref,
    )
    del linear
    power_dec, dropped = decimate_complete(container.data.to_numpy())
    power = power_dec.astype(np.float32)
    del container, power_dec
    score_dropped = (
        int(lk["pc_dropped"][lk["pc_bands"][band]].sum()) if lk["pc_dropped"] is not None else pd.NA
    )
    acc["dropped_trials"].append(
        {
            "subject": subject,
            "lock": lock,
            "band": band,
            "n_trials_total": int(dropped.size),
            "n_trials_dropped": int(dropped.sum()),
            "n_score_trials_dropped": score_dropped,
        }
    )
    _subject_band_regional(power, band, lock, dec_times, lk, ctx, acc)
    if not lk["in_locks"]:
        return
    diff = lateralization.pair_difference(power)
    selected = diff[lk["rows"]][:, lk["keep"]]
    for frame, side in lk["sides"].items():
        acc["lat"][band, lock, frame] = lateralization.hemisphere_lateralization(
            selected, side, lk["groups"], len(const.TASK_CONDITIONS)
        ).astype(np.float32)
    del selected
    if lk["fit_level"]:
        sl, qu = lateralization.subject_commit_dt_effects(
            power, lk["level"], lk["meta"], lk["motor"], lk["fifth"], lk["dt"], band, lock
        )
        acc["slopes"].update(sl)
        acc["quintiles"].update(qu)
    if lk["fit_evidence"]:
        arrays, tgts = evidence.evidence_target_slice(
            diff,
            lk["pc"][lk["pc_bands"][band]],
            lk["meta"].index,
            lk["window"],
            band,
            ctx.rois,
        )
        acc["evidence_scores"].extend(arrays)
        acc["targets"].extend(tgts)
    if lk["align_evidence"]:
        for frame in ("evidence_window", "token_by_token"):
            acc["pc_lat"][band, lock, frame] = lateralization.hemisphere_lateralization(
                lk["pc"][lk["pc_bands"][band], lk["rows"]],
                lk["sides"][frame],
                lk["groups"],
                len(const.TASK_CONDITIONS),
            ).astype(np.float32)


def _subject_lock_power(
    subject: str, lock: str, inputs: dict[str, Any], ctx: _SubjectContext, acc: dict[str, Any]
) -> None:
    """Process one lock's cortical power across bands for one participant."""
    path = band_power_path(inputs["meg"], ctx.config, subject, lock)
    info = read_band_power_meta(path)
    dec_times = info["times"][:: const.LATERALIZATION_DECIMATE_FACTOR]
    lk = _prepare_lock_context(subject, lock, dec_times, inputs, ctx, acc)
    lk["motor"] = {name: ctx.rois[name] for name in const.MOTOR_BETA_ROIS}
    lk["rois_enter"] = {k: v for k, v in ctx.rois_fb.items() if k != "frontal_theta"}
    band_pos = index_by_name(info["bands"])
    cortex = ~np.isin(info["sources"], VOLUME_LABELS)
    lk["pc"] = lk["pc_dropped"] = lk["pc_bands"] = lk["window"] = None
    need_pc = (
        lk["fit_evidence"]
        or lk["align_evidence"]
        or (ctx.single_trials and lock == const.TOKEN_KERNEL_LOCK)
    )
    if need_pc:
        scores = inputs["scores"][lock]
        lk["pc"], lk["pc_dropped"] = decimate_complete(scores["scores"], axis=2, item_axes=(0, 1))
        lk["pc_bands"] = index_by_name(scores["bands"])
    if ctx.single_trials and lock == const.CROSSING_LOCK and lk["pc"] is not None:
        acc["crossing"] = stats.subject_crossing_curves(
            lk["pc"],
            lk["pc_bands"],
            lk["tr"],
            inputs["beh_by_run"],
            dec_times,
            shift_s=ctx.shift_s,
        )
        acc["times"]["crossing"] = acc["crossing"]["times"]
    if lk["fit_evidence"]:
        lk["window"] = window_mask(lk["relative"], const.EVIDENCE_WINDOW_S, tol=const.WINDOW_TOL_S)
        acc["evidence_times"] = lk["relative"][lk["window"]]
        acc["model_times"] = dec_times[lk["window"]]
    for band in ctx.config.bands:
        _subject_band_power(
            subject, band, lock, path, band_pos[band], cortex, dec_times, lk, inputs, ctx, acc
        )


def _subject_evidence_fit(
    subject: str,
    decision: pd.DataFrame,
    inputs: dict[str, Any],
    ctx: _SubjectContext,
    acc: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fit single-trial evidence regressors for one participant."""
    fits = read_ssm_fits(inputs["beh"], subject)
    # Two extra 10 ms solver steps cover the model non-decision delay (<= 13 ms)
    # and floor-to-nearest rounding at the lock; model_times stops at shift_s.
    extra_samples = round(ctx.shift_s / SOLVER_STEP_S) + 2
    latents = trial_latent_time_courses(
        inputs["trials"]["decision"], fits, extra_samples=extra_samples
    )
    y = np.concatenate(acc["evidence_scores"], axis=-1).astype(float)
    target_table = pd.DataFrame(acc["targets"], columns=["band", "target_type", "target"])
    level = window_mask(acc["evidence_times"], const.LEVEL_WINDOW_S, tol=const.WINDOW_TOL_S)
    commit_latents = {
        key: latents[key][decision.index] for keys in const.COMMIT_LATENTS.values() for key in keys
    }
    fit = evidence.subject_evidence_fit(
        y,
        target_table,
        evidence.subject_regressors(
            inputs["trials"]["decision"], decision.index, latents, acc["model_times"]
        ),
        decision.reset_index(drop=True),
        level,
        evidence.commit_scalars(
            decision,
            latents=commit_latents,
            behavior_by_run=inputs["beh_by_run"],
            shift_s=ctx.shift_s,
        ),
        evidence.trial_drift_scale(decision, fits),
        const.EVIDENCE_SEED,
    )
    fit["r2"] = fit["r2"].assign(subject=subject)
    fit["fold_groups"] = [{"subject": subject, **row} for row in fit["fold_groups"]]
    acc["times"]["evidence"] = acc["evidence_times"]
    return fit, target_table


def _subject_power(subject: str, *, ctx: _SubjectContext) -> dict[str, Any]:
    """Participant-level cortical power curves, slopes and evidence-signal fits."""
    inputs = _load_subject_inputs(subject, ctx)
    acc: dict[str, Any] = {
        "lat": {},
        "pc_lat": {},
        "times": {},
        "slopes": {},
        "quintiles": {},
        "feedback": {},
        "feedback_sentinels": {},
        "prepress_dt": {},
        "decisive": {},
        "decisive_counts": {},
        "token_kernels": {},
        "token_kernels_pc": {},
        "kernel_sentinels": {},
        "crossing": {},
        "timing": {},
        "pretrial": {},
        "pretrial_sentinels": {},
        "dropped_trials": [],
        "targets": [],
        "evidence_scores": [],
    }
    for lock in inputs["power_locks"]:
        _subject_lock_power(subject, lock, inputs, ctx, acc)
    decision = inputs["trials"]["decision"].query(const.SLOPE_TRIAL_QUERY)
    fit, target_table = (
        _subject_evidence_fit(subject, decision, inputs, ctx, acc)
        if ctx.single_trials
        else ({}, pd.DataFrame())
    )
    return {
        "lat": acc["lat"],
        "pc_lat": acc["pc_lat"],
        "times": acc["times"],
        "slopes": acc["slopes"],
        "quintiles": acc["quintiles"],
        "dt_s": decision["dt_ms"].mean() / 1000.0,
        "fit": fit,
        "targets": target_table,
        "motor_baseline_ms": inputs["motor_ms"],
        "hand_baselines_s": inputs["hand_baselines_s"],
        "feedback": acc["feedback"],
        "feedback_sentinels": acc["feedback_sentinels"],
        "prepress_dt": acc["prepress_dt"],
        "decisive": acc["decisive"],
        "decisive_counts": acc["decisive_counts"],
        "token_kernels": acc["token_kernels"],
        "token_kernels_pc": acc["token_kernels_pc"],
        "kernel_sentinels": acc["kernel_sentinels"],
        "crossing": acc["crossing"],
        "timing": acc["timing"],
        "pretrial": acc["pretrial"],
        "pretrial_sentinels": acc["pretrial_sentinels"],
        "dropped_trials": acc["dropped_trials"],
    }


def _cell_component_gates(ctx: _CellContext, emitter: _TableEmitter) -> dict[str, Any]:
    """Compute shift-0 component gates and display signs, or load them for shifted runs."""
    projs = ctx.bundle["projections"]
    if ctx.shift_s != 0.0:
        naming_df = load_table(
            require_file(
                ctx.layout.table("components", "naming_criteria.tsv", ctx.cell, shift_s=0.0),
                purpose=f"{ctx.cell} naming criteria from the analysis at shift_s=0",
            )
        )
        naming_df = naming_df.loc[naming_df["band"].isin(ctx.bands)].reset_index(drop=True)
        rows = naming_df.loc[naming_df["replicated"]]
        replicated = stats.components_by_band(rows, ctx.bands)
        signs = dict(zip(zip(rows["band"], rows["component"]), rows["display_sign"]))
        return {"naming_df": naming_df, "replicated": replicated, "signs": signs}

    rep_df = stats.summarize_replication(
        ctx.cell,
        ctx.bundle["summary"],
        ctx.bundle["components"],
        ctx.bundle["sources"],
        reference_components_by_band=ctx.ref_components,
        reference_sources_by_band=ctx.ref_sources,
    )
    replicated = stats.components_by_band(rep_df.loc[rep_df["named"]], ctx.bands)
    anat_df, parcel_df = stats.compute_anatomical_loadings(
        ctx.cell, ctx.bundle["components"], ctx.bundle["sources"], replicated
    )
    urg_df = stats.evaluate_urgency_gate(
        ctx.cell,
        {
            band: {
                "times": d["times"],
                "scores": d["class12_scores"],
                "names": d["class12_names"],
                "counts": d["class12_counts"],
            }
            for band, d in projs["enter"].items()
        },
        _iter_subject_locks(ctx.steps, ctx.subjects, ("enter",), ctx.ss.top_k),
        replicated,
    )
    choice_df = stats.evaluate_choice_gate_terms(projs["enter"], replicated)
    choice_pre_df = stats.evaluate_choice_pre_movement_terms(
        projs["enter"], projs["decision"], replicated, choice_df
    )
    signs = stats.compute_display_signs(urg_df, choice_df)
    for fname, frame in (
        ("replication_summary.tsv", rep_df),
        ("anatomical_loadings.tsv", anat_df),
        ("parcel_loadings.tsv", parcel_df),
        ("urgency_gate_slopes.tsv", urg_df),
        ("choice_gate_terms.tsv", choice_df),
        ("choice_gate_pre_movement.tsv", choice_pre_df),
    ):
        emitter.emit("components", fname, frame)
    emitter.emit(
        "variance",
        "projected_variance_by_lock.tsv",
        stats.summarize_projected_variance(
            ctx.cell,
            ctx.bundle["summary"],
            ctx.bundle["explained_variance_ratio"],
            projs["decision"],
            top_k=ctx.ss.top_k,
        ),
    )
    return {
        "replicated": replicated,
        "signs": signs,
        "rep_df": rep_df,
        "anat_df": anat_df,
        "parcel_df": parcel_df,
        "urg_df": urg_df,
        "choice_df": choice_df,
        "choice_pre_df": choice_pre_df,
    }


def _cortical_parcels(ss: StateSpaceConfig, subject: str) -> dict[str, Any]:
    """Cortical parcel names, parcel and pair adjacency, and pair stems of the band-power files."""
    meg = DerivativeLayout(ss.bids_root, task=ss.task)
    names = read_band_power_meta(band_power_path(meg, ss, subject, "decision"))["sources"]
    sources = [name for name in names if name not in VOLUME_LABELS]
    subjects_dir = ProjectConfig(ss.bids_root.parent).subjects_dir
    adj_360, adj_180, stems = build_hcpmmp1_adjacency(subjects_dir, sources)
    return {"sources": sources, "adj_360": adj_360, "adj_180": adj_180, "stems": stems}


def _cell_power_batch(ctx: _CellContext) -> list[dict[str, Any]]:
    """Run the participant power analyses in parallel."""
    rois = lateralization.roi_columns(ctx.stems)
    rois_fb = regional.rois_360(ctx.sources, frontal_theta=True)
    src_pos = index_by_name(ctx.sources)
    fb_basis = None
    if not ctx.shift_s:
        idx_b = {b: [src_pos[s] for s in ctx.bundle["sources"][b]] for b in ctx.bands}
        fb_basis = {
            b: (ctx.bundle["components"][b], ctx.bundle["mean"][b], idx_b[b]) for b in ctx.bands
        }
    trial_features: pd.DataFrame | None = None
    if ctx.pretrial_windows:
        beh = DerivativeLayout(ctx.ss.behavior_root, task=ctx.ss.task)
        trial_features = read_trial_features(beh)
    sub_ctx = _SubjectContext(
        config=ctx.ss,
        steps=ctx.steps,
        sentinels_root=ctx.base_steps_root,
        shift_s=ctx.shift_s,
        locks=("decision",) if ctx.shift_s else ctx.ss.project_locks,
        rois=rois,
        rois_fb=rois_fb,
        single_trials=ctx.full,
        feedback_basis=fb_basis,
        pretrial_windows=ctx.pretrial_windows,
        trial_features=trial_features,
    )
    return run_task_batch(ctx.subjects, partial(_subject_power, ctx=sub_ctx), ctx.workers)


def _cell_lateralization(
    ctx: _CellContext,
    gates: dict[str, Any],
    results: list[dict[str, Any]],
    emitter: _TableEmitter,
) -> pd.DataFrame:
    """Emit hemisphere-lateralization cluster, ROI, curve, and PC-alignment tables."""
    lat, times = _stack_results(results, "lat"), results[0]["times"]
    rois = lateralization.roi_columns(ctx.stems)
    seq = np.random.SeedSequence(const.LATERALIZATION_SEED)
    choice_lat = {k: v for k, v in lat.items() if k[2] == "choice"}
    dt_s = pd.Series([r["dt_s"] for r in results], index=ctx.subjects)
    emitter.emit(
        "lateralization",
        "frame_choice_clusters.tsv",
        lateralization.frame_cluster_table(
            choice_lat, times, ctx.adj_180, ctx.stems, seq, ctx.workers
        ),
    )
    roi_summary, half_peak = lateralization.roi_summary_table(
        lat, times, rois, dt_s, seq, ctx.workers
    )
    emitter.emit("lateralization", "planned_roi_summary.tsv", roi_summary)
    emitter.emit("lateralization", "planned_roi_half_peak_subjects.tsv", half_peak)
    curves = lateralization.roi_curve_table(lat, times, rois)
    emitter.emit("lateralization", "planned_roi_curves.tsv", curves)
    empty_curves = curves.loc[curves["n_subjects"].eq(0)]
    emitter.empty_roi_curve_rows = {
        f"{lock}:{frame}": int(n)
        for (lock, frame), n in empty_curves.groupby(["lock", "frame"]).size().items()
    }
    if ctx.shift_s:
        return pd.DataFrame()
    level_tests, level_subjects = lateralization.motor_level_tables(lat, times, rois, ctx.subjects)
    emitter.emit("lateralization", "motor_pre_commitment_tests.tsv", level_tests)
    emitter.emit("lateralization", "motor_pre_commitment_subjects.tsv", level_subjects)
    pc_lat = _stack_results(results, "pc_lat") if ctx.full else None
    # The "choice" naming test uses both locks in full; the second table the time up to commitment.
    alignments = {}
    for name, lock, samples in (
        ("", "decision+enter", dict.fromkeys(const.LEVEL_LOCKS, slice(None))),
        ("_pre_commitment", "decision", {"decision": times["decision"] <= 0}),
    ):
        roi_curves, pc_curves = lateralization.alignment_curves(
            ctx.bundle["projections"], lat, pc_lat, rois, ctx.bands, samples, full=ctx.full
        )
        alignments[name] = lateralization.pc_alignment_table(
            roi_curves, pc_curves, gates["replicated"], gates["signs"], lock=lock
        )
        emitter.emit("lateralization", f"lateralization_vs_pc_corr{name}.tsv", alignments[name])
    return alignments[""]


def _emit_evidence_tables(
    ctx: _CellContext,
    gates: dict[str, Any],
    results: list[dict[str, Any]],
    emitter: _TableEmitter,
) -> pd.DataFrame:
    """Emit evidence OLS slope and CV R2 tables; return the slope cluster table."""
    times = results[0]["times"]
    targets = results[0]["targets"]
    level = window_mask(times["evidence"], const.LEVEL_WINDOW_S, tol=const.WINDOW_TOL_S)
    slope_clusters, slope_curves = evidence.evidence_slope_tables(
        [r["fit"]["slopes"] for r in results],
        targets,
        times["evidence"],
        level,
        gates["replicated"],
        gates["signs"],
        ctx.cell,
        seed=const.EVIDENCE_SLOPE_SEED,
        n_jobs=ctx.workers,
    )
    emitter.emit("evidence_regressors", "evidence_slope_clusters.tsv", slope_clusters)
    emitter.emit("evidence_regressors", "evidence_slope_curves.tsv", slope_curves)
    r2 = pd.concat([r["fit"]["r2"] for r in results], ignore_index=True)
    emitter.emit(
        "evidence_regressors",
        "single_regressor_cv_r2.tsv",
        evidence.single_regressor_table(r2, ctx.cell, gates["replicated"]),
    )
    emitter.emit(
        "evidence_regressors",
        "single_regressor_decile_profiles.tsv",
        evidence.decile_table([r["fit"]["deciles"] for r in results], targets),
    )
    emitter.emit(
        "evidence_regressors",
        "cv_r2_comparison.tsv",
        evidence.comparison_table(r2, gates["replicated"]),
    )
    emitter.emit(
        "evidence_regressors",
        "collinearity_vif.tsv",
        evidence.vif_table([row for r in results for row in r["fit"]["vif"]]),
    )
    fg_df = pd.DataFrame([row for r in results for row in r["fit"]["fold_groups"]])
    emitter.emit("evidence_regressors", "fold_group_sizes.tsv", fg_df)
    emitter.fold_group_summary = evidence.fold_group_summary(fg_df)
    return slope_clusters


def _cell_evidence_and_naming(
    ctx: _CellContext,
    gates: dict[str, Any],
    alignment: pd.DataFrame,
    results: list[dict[str, Any]],
    emitter: _TableEmitter,
) -> pd.DataFrame:
    """Emit evidence-regressor tables and build/emit naming_criteria.tsv."""
    evidence_slopes = _emit_evidence_tables(ctx, gates, results, emitter) if ctx.full else None
    if ctx.shift_s:
        return gates["naming_df"]
    frame, band, roi = const.ALIGNMENT_ROIS[0]
    gate = alignment.query("frame == @frame and roi_band == @band and roi_group == @roi")
    ref_path = ctx.layout.table("components", "naming_criteria.tsv")
    reference_naming = (
        None
        if ctx.full
        else load_table(require_file(ref_path, purpose=f"{const.DEFAULT_STATE_SPACE_CELL} naming"))
    )
    naming_df = stats.build_naming_criteria(
        ctx.cell,
        gates["rep_df"],
        gates["anat_df"],
        gates["parcel_df"],
        gates["urg_df"],
        gates["choice_df"],
        gate,
        evidence_slopes,
        gates["signs"],
        gates["choice_pre_df"],
        reference_naming=reference_naming,
    )
    emitter.emit("components", "naming_criteria.tsv", naming_df)
    return naming_df


def _cell_lock_clusters_and_paths(
    ctx: _CellContext,
    naming_df: pd.DataFrame,
    replicated: dict[str, list[int]],
    signs: dict[tuple[str, int], float],
    results: list[dict[str, Any]],
    emitter: _TableEmitter,
) -> None:
    """Emit lock timecourse clusters, separation scaling, 3D class paths, and commit power DT."""
    projs = ctx.bundle["projections"]
    decision_clusters = pd.DataFrame()
    for lock_pos, lock in enumerate(ctx.locks):
        lk_shift = ctx.shift_s if lock == "decision" else 0.0
        eval_wins = const.SCORE_EVAL_WINDOWS_S if (lock == "enter" and not ctx.shift_s) else None
        clusters = stats.compute_lock_timecourse_clusters(
            lock,
            projs[lock],
            replicated,
            display_signs=signs,
            time_shift_s=lk_shift,
            eval_windows_s=eval_wins,
            seed=const.CLUSTER_PERMUTATION_SEED + lock_pos * 10,
            n_jobs=ctx.workers,
        )
        emitter.emit("timecourses", f"lock-{lock}_clusters.tsv", clusters)
        if lock == "decision":
            decision_clusters = clusters
    emitter.emit(
        "timecourses",
        "separation_scaling.tsv",
        stats.compute_separation_scaling(projs["decision"], naming_df, time_shift_s=ctx.shift_s),
    )
    if ctx.full and not ctx.shift_s:
        paths, axes = stats.build_class_paths_3d(
            ctx.cell,
            projs["decision"],
            [read_trial_table(ctx.steps, s, "decision") for s in ctx.subjects],
            naming_df,
            decision_clusters,
        )
        emitter.emit("trajectories", "class_paths_3d_axes.tsv", axes)
        emitter.emit_h5("trajectories", "class_paths_3d.h5", paths, {"cell": ctx.cell})
    power_tables = lateralization.commit_dt_tables(
        _stack_results(results, "slopes"),
        _stack_results(results, "quintiles"),
        {
            "region_360": ctx.sources,
            "pair_180": ctx.stems,
            "roi": list(const.MOTOR_BETA_ROIS),
        },
        {"region_360": ctx.adj_360, "pair_180": ctx.adj_180},
        const.LATERALIZATION_DT_SEED,
        ctx.workers,
    )
    for name in ("maps", "rois", "quintiles"):
        emitter.emit("lateralization", f"commit_power_vs_dt_{name}.tsv", power_tables[name])


def _cell_commitment_dt(
    ctx: _CellContext,
    naming_df: pd.DataFrame,
    signs: dict[tuple[str, int], float],
    emitter: _TableEmitter,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Emit urgency Fast-vs-Slow and commitment-DT slope tables."""
    primary = naming_df.loc[naming_df["gate_status"].eq("primary")]
    urgency_named: dict[str, list[int]] = {}
    if ctx.cell in const.FAST_SLOW_CELLS:
        main_naming, matches = (
            load_table(require_file(ctx.layout.table("components", name, cell), purpose=name))
            for name, cell in (
                ("naming_criteria.tsv", const.DEFAULT_STATE_SPACE_CELL),
                ("replication_summary.tsv", ctx.cell),
            )
        )
        urgency_named = stats.components_by_band(
            stats.matched_components(main_naming, matches, "urgency"), ctx.bands
        )
    choice_named = (
        stats.components_by_band(primary.query("candidate_label == 'choice'"), ctx.bands)
        if ctx.full
        else {}
    )
    trials = pd.DataFrame()
    if any(urgency_named.values()) or any(choice_named.values()):
        trials = stats.trial_scores(
            _iter_subject_locks(ctx.steps, ctx.subjects, ("decision", "go", "enter"), ctx.ss.top_k),
            urgency_named,
            signs,
            choice_components=choice_named,
            time_shift_s=ctx.shift_s,
        )
    first_condition: dict[str, str] = {}
    if any(urgency_named.values()) or (not ctx.shift_s and ctx.ss.measure == "db_run"):
        order_path = DerivativeLayout(ctx.ss.behavior_root, task=ctx.ss.task).behavior_analysis(
            "conditionorder"
        )
        order_df = load_table(require_file(order_path, purpose="behaviour block order"))
        first_condition = dict(zip(order_df["subject"], order_df["first_condition"]))
    if any(urgency_named.values()):
        urgency_trials = trials.loc[trials["urgency"]]
        reg_df, slopes_df = stats.compute_commitment_dt_regression(
            ctx.cell, urgency_trials, time_shift_s=ctx.shift_s
        )
        emitter.emit(
            "timecourses",
            "shared_quintile_fast_vs_slow.tsv",
            stats.compute_shared_quintile_fast_vs_slow(urgency_trials),
        )
        emitter.emit(
            "timecourses",
            "shared_quintile_fast_vs_slow_checks.tsv",
            stats.compute_fast_slow_checks(urgency_trials, first_condition),
        )
        emitter.emit(
            "timecourses",
            "shared_quintile_fast_vs_slow_bins.tsv",
            stats.compute_fast_slow_bins(urgency_trials),
        )
        emitter.emit("timecourses", "commit_level_vs_dt.tsv", reg_df)
        emitter.emit("timecourses", "commit_level_vs_dt_slopes.tsv", slopes_df)
    if any(choice_named.values()):
        choice_trials = trials.loc[trials["choice"]]
        reg, slopes = stats.compute_commitment_dt_regression(
            ctx.cell, choice_trials, time_shift_s=ctx.shift_s, toward_chosen=True
        )
        emitter.emit("timecourses", "toward_chosen_commit_vs_dt.tsv", reg)
        emitter.emit("timecourses", "toward_chosen_commit_vs_dt_slopes.tsv", slopes)
        emitter.emit(
            "timecourses",
            "toward_chosen_commit_dt_fifths.tsv",
            stats.toward_chosen_fifths(choice_trials),
        )
    return primary, first_condition


def _cell_geometry_and_regional(
    ctx: _CellContext,
    naming_df: pd.DataFrame,
    replicated: dict[str, list[int]],
    signs: dict[tuple[str, int], float],
    first_condition: dict[str, str],
    results: list[dict[str, Any]],
    emitter: _TableEmitter,
) -> None:
    """Emit geometry, familywise AUC, tonic baseline and feedback tables."""
    times = results[0]["times"]
    if not ctx.shift_s:
        motor_ms = {s: r["motor_baseline_ms"] for s, r in zip(ctx.subjects, results)}
        geom = {band: read_geometry_band(ctx.steps, band) for band in ctx.bands}
        geom_tables = stats.compute_geometry_stats(
            geom, replicated, motor_ms, naming=naming_df, n_jobs=ctx.workers
        )
        for name, df in geom_tables.items():
            emitter.emit("geometry_stats", f"{name}.tsv", df)
        if ctx.full:
            ent_it = _iter_subject_locks(ctx.steps, ctx.subjects, ("enter",), ctx.ss.top_k)
            fw = stats.compute_familywise_separation_auc(ent_it, ctx.bands, replicated)
            emitter.emit("geometry_stats", "familywise_separation_auc.tsv", fw)
    if not ctx.shift_s and ctx.ss.measure == "db_run":
        tonic_tables = regional.tonic_baseline_tables(
            run_baselines=read_run_baselines(ctx.steps),
            components=ctx.bundle["components"],
            sources_by_band=ctx.bundle["sources"],
            replicated=replicated,
            display_signs=signs,
            first_condition=first_condition,
            adj_360=ctx.adj_360,
            n_jobs=ctx.workers,
        )
        for name, df in tonic_tables.items():
            emitter.emit("tonic", f"{name}.tsv", df)

    fb_tables = regional.feedback_tables(
        by_band=_stack_results(results, "feedback"),
        sentinels=_stack_results(results, "feedback_sentinels"),
        times=times["feedback_curve"],
        sources=ctx.sources,
        replicated=replicated,
        display_signs=signs,
        adj_360=ctx.adj_360,
        stream=ctx.ss.stream,
        n_jobs=ctx.workers,
    )
    for name, df in fb_tables.items():
        emitter.emit("feedback", f"{name}.tsv", df)


def _cell_prepress_and_decisive(
    ctx: _CellContext, results: list[dict[str, Any]], emitter: _TableEmitter
) -> None:
    """Emit the pre-press slope on log decision time and the decisive-token Slow-error tables."""
    times = results[0]["times"]
    regional_effect = partial(
        regional.regional_effect_tables,
        sources=ctx.sources,
        rois=list(regional.rois_360(ctx.sources)),
        adj_360=ctx.adj_360,
        n_jobs=ctx.workers,
    )
    slope_tables = regional_effect(
        _stack_results(results, "prepress_dt"),
        region_times=times["prepress_dt"],
        roi_times=times["prepress_dt"],
        window_s=const.LEVEL_WINDOW_S,
        prefix={},
        mean_col="mean_beta_logdt",
        seed_seq=np.random.SeedSequence(const.PREPRESS_DT_SEED),
    )
    for key, df in slope_tables.items():
        emitter.emit("prepress_dt", f"regional_logdt_{key}.tsv", df)
    counts = [{"subject": sub, **res["decisive_counts"]} for sub, res in zip(ctx.subjects, results)]
    emitter.emit("prepress_dt", "decisive_token_trial_counts.tsv", pd.DataFrame(counts))
    usable = [res for res in results if res["decisive"]]
    if not usable:
        return
    error_tables = regional_effect(
        _stack_results(usable, "decisive"),
        region_times=times["decisive"],
        roi_times=times["decisive"],
        window_s=const.DECISIVE_TOKEN_SCALAR_WINDOW_S,
        prefix={"contrast": "error_minus_correct"},
        mean_col="mean_diff_db",
        seed_seq=np.random.SeedSequence(const.DECISIVE_TOKEN_SEED),
    )
    for key, df in error_tables.items():
        emitter.emit("prepress_dt", f"decisive_token_slow_errors_{key}.tsv", df)


def _cell_kernels_and_timing(
    ctx: _CellContext,
    gates: dict[str, Any],
    results: list[dict[str, Any]],
    emitter: _TableEmitter,
) -> None:
    """Emit token-kernel, choice-vs-evidence, crossing, and commitment-timing tables."""
    times = results[0]["times"]
    tk_inputs = kernels.KernelInputs(
        subjects=ctx.subjects,
        sources=ctx.sources,
        stems=ctx.stems,
        adj_360=ctx.adj_360,
        adj_180=ctx.adj_180,
        stream=ctx.ss.stream,
        replicated=gates["replicated"] if ctx.full else {},
        display_signs=gates["signs"],
        n_jobs=ctx.workers,
    )
    tk_tables = kernels.token_kernel_tables(
        by_band=_stack_results(results, "token_kernels"),
        sentinel_res=_stack_results(results, "kernel_sentinels"),
        lags=times["token_kernels"],
        inputs=tk_inputs,
        pc_by_band=_stack_results(results, "token_kernels_pc") if ctx.full else None,
    )
    for name, df in tk_tables.items():
        emitter.emit("token_kernels", f"{name}.tsv", df)

    if ctx.full and "crossing" in times:
        cr_tables = stats.crossing_test_tables(
            [r["crossing"] for r in results],
            times["crossing"],
            gates["replicated"],
            gates["signs"],
            n_jobs=ctx.workers,
        )
        for name, df in cr_tables.items():
            emitter.emit("token_kernels", f"{name}.tsv", df)

    timing_locks = [
        lk
        for lk in const.COMMITMENT_TIMING_LOCKS
        if lk in times and (not ctx.shift_s or lk == "decision")
    ]
    pc_curves = timing.pc_timing_curves(
        ctx.bundle["projections"], ctx.bands, timing_locks, shift_s=ctx.shift_s
    )
    enter_rel = None
    pc_enter_rel = None
    if ctx.shift_s != 0.0:
        enter_rel = read_timing_reliability_mask(
            ctx.layout.table(
                "commitment_timing", "lag_regression_regional.tsv", ctx.cell, shift_s=0.0
            ),
            ("band", "representation", "target", "hand"),
        )
        if any(gates["replicated"].values()):
            pc_enter_rel = read_timing_reliability_mask(
                ctx.layout.table(
                    "commitment_timing", "lag_regression_pcs.tsv", ctx.cell, shift_s=0.0
                ),
                ("band", "component", "hand"),
            )
    ct_inputs = timing.TimingInputs(
        subjects=ctx.subjects,
        sources=ctx.sources,
        stems=ctx.stems,
        adj_360=ctx.adj_360,
        adj_180=ctx.adj_180,
        replicated=gates["replicated"],
        display_signs=gates["signs"],
        enter_reliability=enter_rel,
        pc_enter_reliability=pc_enter_rel,
    )
    ct_tables = timing.commitment_timing_tables(
        regional_curves=_stack_results(results, "timing"),
        times=times,
        baselines_s=np.stack([r["hand_baselines_s"] for r in results]),
        inputs=ct_inputs,
        pc_curves=pc_curves,
    )
    for name, df in ct_tables.items():
        emitter.emit("commitment_timing", f"{name}.tsv", df)


def _cell_pretrial_and_individual_diffs(
    ctx: _CellContext,
    naming_df: pd.DataFrame,
    gates: dict[str, Any],
    results: list[dict[str, Any]],
    emitter: _TableEmitter,
) -> None:
    """Emit pretrial post-error/carryover/choice tables and individual-difference tables."""
    if ctx.pretrial_windows:
        pt_inputs = pretrial.PretrialInputs(
            sources=ctx.sources,
            stems=ctx.stems,
            adj_360=ctx.adj_360,
            adj_180=ctx.adj_180,
            windows=ctx.pretrial_windows,
            replicated=gates["replicated"],
            display_signs=gates["signs"],
            n_jobs=ctx.workers,
        )
        by_band = {band: [r["pretrial"][band] for r in results] for band in ctx.bands}
        pt_tables = pretrial.pretrial_history_tables(
            by_band, [r["pretrial_sentinels"] for r in results], pt_inputs
        )
        for name, df in pt_tables.items():
            emitter.emit("post_error_pretrial", f"{name}.tsv", df)

    beh = DerivativeLayout(ctx.ss.behavior_root, task=ctx.ss.task)
    profile_beh = read_individual_profile(beh)
    ssm_fits = {sub: read_ssm_fits(beh, sub) for sub in ctx.subjects}
    ssm_expanded = {sub: read_ssm_expanded_bounds(beh, sub) for sub in ctx.subjects}
    run_baselines = read_run_baselines(ctx.steps) if ctx.ss.measure == "db_run" else None
    drop_path = ctx.layout.table(
        "token_kernels", "participant_kernel_drop.tsv", ctx.cell, shift_s=ctx.shift_s
    )
    kernel_drops = read_participant_kernel_drop(drop_path)
    ind_inputs = ind.IndividualDiffsInputs(
        subjects=ctx.subjects,
        sources=ctx.sources,
        stems=ctx.stems,
        adj_360=ctx.adj_360,
        adj_180=ctx.adj_180,
        measure=ctx.ss.measure,
        shift_s=ctx.shift_s,
        include_alpha_exploratory=(
            ctx.cell == const.DEFAULT_STATE_SPACE_CELL and ctx.shift_s == 0.0
        ),
    )
    ind_tables = ind.individual_diffs_tables(
        profile_beh,
        ssm_fits,
        ssm_expanded,
        naming_df,
        ctx.bundle["projections"]["decision"],
        run_baselines,
        kernel_drops,
        ctx.bands,
        ind_inputs,
    )
    for name, df in ind_tables.items():
        emitter.emit("individual_diffs", f"{name}.tsv", df)


def _emit_dropped_trials(results: list[dict[str, Any]], emitter: _TableEmitter) -> dict[str, Any]:
    dropped_df = pd.DataFrame([row for res in results for row in res["dropped_trials"]])
    emitter.emit("decimation", "dropped_trial_bands.tsv", dropped_df)
    return {
        "total_dropped": int(dropped_df["n_trials_dropped"].sum()),
        "total_pairs": int(dropped_df["n_trials_total"].sum()),
        "by_lock": dropped_df.groupby("lock")["n_trials_dropped"].sum().astype(int).to_dict(),
        "by_band": dropped_df.groupby("band")["n_trials_dropped"].sum().astype(int).to_dict(),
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
    bundle = _read_step2_bundle(steps, bands, locks)
    subjects = bundle["subjects"]
    if ss.subjects and list(ss.subjects) != subjects:
        raise ValueError(f"config subjects {list(ss.subjects)} differ from Step 2 {subjects}")
    pretrial_windows = (
        (const.PRETRIAL_PRIMARY_WINDOW_S, const.PRETRIAL_SUPP_WINDOW_S)
        if not shift_s and cell == const.DEFAULT_STATE_SPACE_CELL
        else (
            (const.PRETRIAL_PRIMARY_WINDOW_S,)
            if not shift_s and cell in const.PRETRIAL_CELLS
            else ()
        )
    )
    ctx = _CellContext(
        **_cortical_parcels(ss, subjects[0]),
        config=config,
        ss=ss,
        layout=layout,
        steps=steps,
        base_steps_root=base_steps_root,
        cell=cell,
        shift_s=shift_s,
        full=full,
        locks=locks,
        bands=bands,
        workers=workers,
        bundle=bundle,
        subjects=subjects,
        ref_components=ref_components,
        ref_sources=ref_sources,
        pretrial_windows=pretrial_windows,
    )
    emitter = _TableEmitter(layout=layout, cell=cell, shift_s=shift_s)
    gates = _cell_component_gates(ctx, emitter)
    results = _cell_power_batch(ctx)
    dropped_summary = _emit_dropped_trials(results, emitter)
    alignment = _cell_lateralization(ctx, gates, results, emitter)
    naming_df = _cell_evidence_and_naming(ctx, gates, alignment, results, emitter)
    _cell_lock_clusters_and_paths(
        ctx, naming_df, gates["replicated"], gates["signs"], results, emitter
    )
    primary, first_condition = _cell_commitment_dt(ctx, naming_df, gates["signs"], emitter)
    _cell_geometry_and_regional(
        ctx,
        naming_df,
        gates["replicated"],
        gates["signs"],
        first_condition,
        results,
        emitter,
    )
    if not ctx.shift_s:
        _cell_prepress_and_decisive(ctx, results, emitter)
    _cell_kernels_and_timing(ctx, gates, results, emitter)
    _cell_pretrial_and_individual_diffs(ctx, naming_df, gates, results, emitter)
    return emitter.outputs, {
        "n_replicated": sum(len(v) for v in gates["replicated"].values()),
        "n_primary_by_label": primary["candidate_label"].value_counts().to_dict(),
        "decimate_dropped_trials": dropped_summary,
        "token_frame_empty_curve_rows": emitter.empty_roi_curve_rows,
        "evidence_fold_group_sizes": emitter.fold_group_summary,
        "untestable_cluster_tests": emitter.unavailable_cluster_tests,
        "n_outputs": len(emitter.outputs),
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
            ref_band = read_pca_band(ref_steps, band, load_basis=True)
            ref_comp[band] = ref_band["components"]
            ref_src[band] = ref_band["sources"]

    outputs: list[Path] = [write_analysis_dataset_description(layout.output_root)]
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
                        "evidence_slopes": const.EVIDENCE_SLOPE_SEED,
                        "lateralization": const.LATERALIZATION_SEED,
                        "lateralization_dt": const.LATERALIZATION_DT_SEED,
                        "geometry_stats": const.GEOMETRY_STATS_SEED,
                        "familywise_auc": const.FAMILYWISE_AUC_SEED,
                        "tonic": const.TONIC_SEED,
                        "feedback": const.FEEDBACK_SEED,
                        "prepress_dt": const.PREPRESS_DT_SEED,
                        "decisive_token": const.DECISIVE_TOKEN_SEED,
                        "token_kernels": const.TOKEN_KERNEL_SEED,
                        "crossing": const.CROSSING_SEED,
                        "commitment_timing": const.COMMITMENT_TIMING_SEED,
                        "pretrial_history": const.PRETRIAL_HISTORY_SEED,
                        "individual_diffs": const.INDIVIDUAL_DIFFS_SEED,
                    },
                    **health,
                },
            )
        )
    return WorkflowResult(
        stage="state_space_analysis", outputs=tuple(outputs), settings=config.to_dict()
    )


__all__ = ["run_state_space_analysis"]
