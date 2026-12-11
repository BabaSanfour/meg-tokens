"""Out-of-sample fit of single-trial MEG activity by evidence-signal regressors.

Regressors are in the spatial right-minus-left frame. ``e_filt`` is the 200 ms low-pass
filtered token lead, ``spd`` the running success probability minus 0.5, ``e_logodds`` the
filtered log odds, ``u`` the urgency signal and ``dv`` the decision variable ``e_filt * u``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import cluster_p_adjust, grouped_p_adjust, nested_cv_ols_r2
import numpy as np
import pandas as pd
from scipy import stats

from meg_tokens.analysis.lateralization import (
    SPATIAL_RENAME,
    cluster_rows,
    curve_table,
    finite_mean,
    ols_beta,
)
from meg_tokens.analysis.trials import spd_at_shift
from meg_tokens.behavior.analyses.sequential_sampling.models import SOLVER_STEP_S
from meg_tokens.behavior.math.inference import one_sample_statistics, subject_summary_row
from meg_tokens.core import constants as const


def spatial_regressors(
    trials: pd.DataFrame, latents: Mapping[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """``(n_trials, n_model_times)`` regressors with right-target trials positive."""
    s_corr = np.where(trials["nCorrectChoice"].to_numpy() == 1, 1.0, -1.0)[:, None]
    return {
        "e_filt": s_corr * latents["urgency_filtered_evidence_correct"],
        "dv": s_corr * latents["urgency_decision_variable_correct"],
        "e_logodds": s_corr * latents["urgency_logodds_filtered_evidence_correct"],
        "spd": s_corr * (latents["success_probability_correct"] - 0.5),
        "u": np.asarray(latents["urgency_urgency"], dtype=float),
    }


_COMMIT_LATENT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("e_filt", "urgency_filtered_evidence_correct", "urgency_commit_index"),
    ("e_logodds", "urgency_logodds_filtered_evidence_correct", "urgency_logodds_commit_index"),
)
COMMIT_LATENT_KEYS: tuple[str, ...] = tuple(
    dict.fromkeys(key for _, arr_key, idx_key in _COMMIT_LATENT_SPECS for key in (arr_key, idx_key))
)


def commit_scalars(
    trials: pd.DataFrame,
    *,
    latents: Mapping[str, np.ndarray] | None = None,
    behavior_by_run: Mapping[tuple[str, int], pd.DataFrame] | None = None,
    shift_s: float = 0.0,
    spatial: bool = True,
) -> dict[str, np.ndarray]:
    """Values at estimated commitment (or ``shift_s`` later).

    At ``shift_s == 0.0``, reads the trial-table columns in ``const.COMMIT_SCALARS``.
    At ``shift_s != 0.0``, samples ``e_filt`` and ``e_logodds`` from ``latents`` at
    ``commit_index + round(shift_s / SOLVER_STEP_S)`` and computes ``spd`` on the logged
    token times via ``spd_at_shift(trials, behavior_by_run, shift_s=shift_s)``. When
    ``spatial=True`` (default), projects values into the right-minus-left frame; when
    ``spatial=False``, returns raw trial/latent values (so ``spd`` stays in ``[0, 1]``).
    """
    if shift_s == 0.0:
        raw = {
            name: trials[col].to_numpy(dtype=float) for name, col in const.COMMIT_SCALARS.items()
        }
    else:
        if latents is None or behavior_by_run is None:
            raise ValueError(
                "commit_scalars with shift_s != 0 requires `latents` and `behavior_by_run`."
            )
        extra = round(float(shift_s) / SOLVER_STEP_S)
        rows = np.arange(len(trials))
        raw = {}
        for name, arr_key, idx_key in _COMMIT_LATENT_SPECS:
            arr = np.asarray(latents[arr_key], dtype=float)
            base_idx = np.asarray(latents[idx_key], dtype=int)
            idx = base_idx + extra
            ok = (base_idx >= 0) & (idx >= 0) & (idx < arr.shape[1])
            raw[name] = np.where(ok, arr[rows, np.where(ok, idx, 0)], np.nan)
        raw["spd"] = spd_at_shift(trials, behavior_by_run, shift_s=shift_s)
    if not spatial:
        return raw
    s_corr = np.where(trials["nCorrectChoice"].to_numpy() == 1, 1.0, -1.0)
    s_ch = np.where(trials["choice_side"].to_numpy() == 1, 1.0, -1.0)
    sign = {"e_filt": s_corr, "e_logodds": s_corr, "spd": s_ch}
    offset = {"spd": 0.5}
    return {name: sign[name] * (vals - offset.get(name, 0.0)) for name, vals in raw.items()}


def lagged_samples(
    reg: np.ndarray, lock_zero_s: np.ndarray, meg_times: np.ndarray, lags_s: np.ndarray
) -> np.ndarray:
    """Sample ``reg`` at ``t_model = lock_zero + t_meg - lag``: ``(n_lags, n_trials, n_times)``."""
    t_model = lock_zero_s[None, :, None] + meg_times[None, None, :] - lags_s[:, None, None]
    idx = np.rint(t_model / SOLVER_STEP_S)
    ok = np.isfinite(idx) & (idx >= 0) & (idx < reg.shape[1])
    rows = np.arange(reg.shape[0])[None, :, None]
    return np.where(ok, reg[rows, np.where(ok, idx, 0).astype(int)], np.nan)


def collinearity_rows(
    x: np.ndarray, trials: pd.DataFrame, lags_ms: Sequence[int]
) -> list[dict[str, Any]]:
    """Pearson r of ``e_filt`` and ``spd`` and their VIF per speed, trial class and lag.

    ``x`` is ``(n_lags, n, T, 2)`` holding ``e_filt`` then ``spd`` in the window.
    """
    rows = []
    for (cond, cls), grp in trials.groupby(["condition", "trial_class_name"]):
        pos = trials.index.get_indexer(grp.index)
        for lg, lag in enumerate(lags_ms):
            pts = x[lg, pos].reshape(-1, 2)
            pts = pts[np.isfinite(pts).all(axis=1)]
            r = np.corrcoef(pts.T)[0, 1] if len(pts) > 2 else np.nan
            with np.errstate(divide="ignore", invalid="ignore"):
                # With two regressors, 1 / (1 - r^2) equals statsmodels' variance_inflation_factor.
                vif = 1.0 / (1.0 - r**2)
            rows.append({"condition": cond, "trial_class": cls, "lag_ms": lag, "r": r, "vif": vif})
    return rows


def decile_profile(reg: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean regressor and mean ``y`` per decile: ``(10, 1 + q)`` from ``(n, T)``, ``(n, T, q)``."""
    ok = np.isfinite(reg) & np.isfinite(y).all(axis=2)
    vals, ys = reg[ok], y[ok]
    if vals.size < const.DECILE_COUNT:
        return np.full((const.DECILE_COUNT, 1 + y.shape[2]), np.nan)
    dec = pd.qcut(pd.Series(vals).rank(method="first"), const.DECILE_COUNT, labels=False)
    frame = pd.DataFrame(np.column_stack([vals, ys])).groupby(dec.to_numpy()).mean()
    return frame.to_numpy()


def _deciles_by_side(
    regs: Mapping[str, np.ndarray], y_pcs: np.ndarray, trials: pd.DataFrame
) -> dict[tuple[str, str], np.ndarray]:
    """Lag-0 decile curves of component scores within each chosen side."""
    side_codes = trials["choice_side"].to_numpy()
    masks = {"right": side_codes == 1, "left": side_codes == 2}
    return {
        (reg, side): decile_profile(regs[reg][0][mask], y_pcs[mask])
        for reg in const.EVIDENCE_GATE_MODELS
        for side, mask in masks.items()
    }


def subject_evidence_slopes(
    y_pcs: np.ndarray,
    pc_bands: np.ndarray,
    regs_lag0: Mapping[str, np.ndarray],
    trials: pd.DataFrame,
) -> dict[tuple[str, str], np.ndarray]:
    """Per-sample OLS evidence slopes on component scores, choice-adjusted and within side.

    Fits ``score ~ 1 + signal + chosen_side + speed`` across all trials (``scope="all"``) and
    ``score ~ 1 + signal + speed`` within each chosen side (``chosen_right``, ``chosen_left``),
    per band so a dropped trial in one band does not drop trials from another band.
    """
    n_trials, n_times, n_pcs = y_pcs.shape
    side_codes = trials["choice_side"].to_numpy()
    chosen = trials["choice_side"].map({1: 1.0, 2: 0.0}).to_numpy(dtype=float)
    speed = (
        trials["condition"]
        .map({const.FAST_CONDITION: 1.0, const.SLOW_CONDITION: 0.0})
        .to_numpy(dtype=float)
    )
    chosen_t = np.broadcast_to(chosen[:, None], (n_trials, n_times))
    speed_t = np.broadcast_to(speed[:, None], (n_trials, n_times))
    scope_specs: tuple[tuple[str, np.ndarray, tuple[np.ndarray, ...]], ...] = (
        ("all", np.arange(n_trials), (chosen_t, speed_t)),
        ("chosen_right", np.flatnonzero(side_codes == 1), (speed_t,)),
        ("chosen_left", np.flatnonzero(side_codes == 2), (speed_t,)),
    )
    band_cols = [np.flatnonzero(pc_bands == b) for b in dict.fromkeys(pc_bands)]
    out: dict[tuple[str, str], np.ndarray] = {}
    for scope, rows, covs in scope_specs:
        for reg in const.EVIDENCE_GATE_MODELS:
            slopes = np.full((n_times, n_pcs), np.nan)
            if rows.size:
                design = np.stack([regs_lag0[reg][rows], *(c[rows] for c in covs)], axis=-1)
                y_sub = y_pcs[rows]
                for cols in band_cols:
                    slopes[:, cols] = ols_beta(y_sub[:, :, cols], design)
            out[(scope, reg)] = slopes
    return out


def _strata_labels(trials: pd.DataFrame, *, pooled: bool = False) -> np.ndarray:
    """Stratification labels matching ``cv_r2_by_speed`` fold groups."""
    cols = ["choice_side", "trial_class_name", *(["condition"] if pooled else [])]
    return trials[cols].astype(str).agg("_".join, axis=1).to_numpy()


def fold_group_sizes(trials: pd.DataFrame) -> list[dict[str, Any]]:
    """Smallest CV stratification group size per speed (and pooled across speeds)."""
    rows: list[dict[str, Any]] = []
    speeds = trials["condition"].to_numpy()
    groups: list[tuple[str, pd.DataFrame, bool]] = [
        *((cond, trials.loc[speeds == cond], False) for cond in const.TASK_CONDITIONS),
        ("pooled", trials, True),
    ]
    for speed, sub, pooled in groups:
        if sub.empty:
            rows.append(
                {
                    "speed": speed,
                    "n_trials": 0,
                    "n_strata": 0,
                    "min_stratum_n": 0,
                    "min_stratum": "",
                    "n_strata_lt_outer": 0,
                    "n_strata_lt_inner": 0,
                }
            )
            continue
        counts = pd.Series(_strata_labels(sub, pooled=pooled)).value_counts()
        rows.append(
            {
                "speed": speed,
                "n_trials": int(len(sub)),
                "n_strata": int(len(counts)),
                "min_stratum_n": int(counts.min()),
                "min_stratum": str(counts.idxmin()),
                "n_strata_lt_outer": int((counts < const.EVIDENCE_OUTER_FOLDS).sum()),
                "n_strata_lt_inner": int((counts < const.EVIDENCE_INNER_FOLDS).sum()),
            }
        )
    return rows


def cv_r2_by_speed(
    y: np.ndarray,
    models: Mapping[str, np.ndarray],
    trials: pd.DataFrame,
    seed: int,
    *,
    pooled: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Nested and fixed-lag CV R2 per model, Fast and Slow fitted apart and averaged.

    ``models`` maps a name to ``(n_lags, n, T, p)``; ``pooled`` fits both speeds together.
    Samples with fewer than ``EVIDENCE_MIN_TRIALS`` usable trials (lag 0, every model) are NaN.
    """
    strata = _strata_labels(trials, pooled=pooled)
    usable = np.isfinite(y).all(axis=2)
    for x in models.values():
        usable &= np.isfinite(x[0]).all(axis=2)
    speeds = trials["condition"].to_numpy()
    groups = (
        [np.arange(len(trials))]
        if pooled
        else [np.flatnonzero(speeds == cond) for cond in const.TASK_CONDITIONS]
    )
    out: dict[str, dict[str, list[np.ndarray]]] = {n: {"nested": [], "fixed": []} for n in models}
    for rows in groups:
        valid = usable[rows].sum(0) >= const.EVIDENCE_MIN_TRIALS
        if not valid.any():
            continue
        for name, x in models.items():
            fit = nested_cv_ols_r2(
                x[:, rows],
                y[rows],
                strata=strata[rows],
                n_outer_splits=const.EVIDENCE_OUTER_FOLDS,
                n_inner_splits=const.EVIDENCE_INNER_FOLDS,
                selection_mask=valid,
                random_state=seed,
            )
            out[name]["nested"].append(np.where(valid[:, None], fit["nested"], np.nan))
            out[name]["fixed"].append(np.where(valid[None, :, None], fit["fixed"], np.nan))
    # At long lags, both speeds can have fewer than EVIDENCE_MIN_TRIALS usable trials at early samples.
    return {
        name: {k: finite_mean(np.stack(v), axis=0) for k, v in d.items()}
        for name, d in out.items()
        if d["nested"]
    }


def evidence_target_slice(
    diff: np.ndarray,
    pc_band: np.ndarray,
    meta_index: Any,
    window: np.ndarray,
    band: str,
    stems: Sequence[str],
    rois: Mapping[str, np.ndarray],
) -> tuple[list[np.ndarray], list[tuple[str, str, Any]]]:
    """Extract component, 180-pair, and ROI target arrays and labels for one band."""
    pair = diff[meta_index][:, window]
    pc_y = pc_band[meta_index][:, window]
    # All pairs are missing together on dropped trials, so plain mean avoids empty-slice warnings.
    roi_y = np.stack([pair[..., cols].mean(axis=-1) for cols in rois.values()], -1)
    targets: list[tuple[str, str, Any]] = [
        *((band, "component", k + 1) for k in range(pc_y.shape[-1])),
        *((band, "pair", name) for name in stems),
        *((band, "roi", name) for name in rois),
    ]
    return [pc_y, pair, roi_y], targets


def subject_evidence_fit(
    y: np.ndarray,
    targets: pd.DataFrame,
    regs: Mapping[str, np.ndarray],
    trials: pd.DataFrame,
    level: np.ndarray,
    scalars: Mapping[str, np.ndarray],
    drift_scale: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """One participant's evidence-regressor results on the window samples.

    ``y`` is ``(n, T, q)`` with one column per row of ``targets`` (``band, target_type, target``;
    target types ``component``, ``pair`` and ``roi``); ``regs`` maps regressor names to
    ``(n_lags, n, T)``; ``level`` marks the samples of the 0.5 s window; ``scalars`` are the
    trial-table values at commitment; ``drift_scale`` ``(n,)`` is each trial's fitted Fast or Slow
    ``drift_scale``. R2 is averaged over the planned window and over the 0.5 s window.
    """
    models = {
        name: np.stack([regs[p] for p in preds], axis=3)
        for name, preds in const.EVIDENCE_MODELS.items()
    }
    r2 = cv_r2_by_speed(y, models, trials, seed)
    r2_commit = cv_r2_by_speed(
        y[:, level].mean(1)[:, None],
        {f"{k}_at_commit": v[None, :, None, None] for k, v in scalars.items()},
        trials,
        seed,
    )
    unit_gain = {
        "e_filt_unit_gain": (regs["e_filt"] / drift_scale[None, :, None])[..., None],
        "spd_pooled": regs["spd"][..., None],
    }
    r2_pooled = cv_r2_by_speed(y, unit_gain, trials, seed, pooled=True)
    pcs = targets["target_type"].eq("component").to_numpy()
    pc_targets = targets.loc[pcs]
    frames = []
    windows = {const.EVIDENCE_MAIN_WINDOW: slice(None), const.EVIDENCE_LEVEL_WINDOW: level}
    for name, fit in {**r2, **r2_pooled}.items():
        for label, sel in windows.items():
            r2_w = finite_mean(fit["nested"][sel], axis=0)
            frames.append(targets.assign(model=name, window=label, lag_ms=np.nan, r2=r2_w))
        if name in const.EVIDENCE_GATE_MODELS and name in r2:
            for lg, lag in enumerate(const.EVIDENCE_LAGS_MS):
                vals = finite_mean(fit["fixed"][lg][:, pcs], axis=0)
                frames.append(
                    pc_targets.assign(
                        model=name,
                        window=const.EVIDENCE_MAIN_WINDOW,
                        lag_ms=float(lag),
                        r2=vals,
                    )
                )
    for name, fit in r2_commit.items():
        r2_c = finite_mean(fit["nested"], axis=0)
        frames.append(
            targets.assign(model=name, window=const.EVIDENCE_LEVEL_WINDOW, lag_ms=np.nan, r2=r2_c)
        )
    pairs = targets["target_type"].eq("pair").to_numpy()
    joint = np.stack([regs["e_filt"], regs["spd"]], axis=3)
    return {
        "r2": pd.concat(frames, ignore_index=True),
        "delta": {
            f"{a}_vs_{b}": r2[a]["nested"][:, pairs] - r2[b]["nested"][:, pairs]
            for a, b in const.EVIDENCE_CONTRASTS
        }
        if r2
        else {},
        "vif": collinearity_rows(joint, trials, const.EVIDENCE_LAGS_MS),
        "fold_groups": fold_group_sizes(trials),
        "slopes": subject_evidence_slopes(
            y[..., pcs],
            pc_targets["band"].to_numpy(),
            {r: regs[r][0] for r in const.EVIDENCE_GATE_MODELS},
            trials,
        ),
        "deciles": _deciles_by_side(regs, y[..., pcs], trials),
    }


def single_regressor_table(
    r2: pd.DataFrame, cell: str, replicated: Mapping[str, Sequence[int]]
) -> pd.DataFrame:
    """Supplemental one-sided CV R2 > 0 summary for ``spd`` alone and ``e_filt`` alone.

    ``r2`` holds every participant's ``subject_evidence_fit`` rows. BH runs over replicated
    components x 2 regressors, nested rows of each window as one family and each fixed lag as its
    own.
    """
    pcs = r2.loc[r2["target_type"].eq("component") & r2["model"].isin(const.EVIDENCE_GATE_MODELS)]
    keep = [int(t) in replicated.get(b, ()) for b, t in zip(pcs["band"], pcs["target"])]
    rows = []
    for (band, comp, model, window, lag), grp in pcs.loc[keep].groupby(
        ["band", "target", "model", "window", "lag_ms"], dropna=False, sort=True
    ):
        vals = grp["r2"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        st = one_sample_statistics(vals)
        p_gt0 = (
            float(stats.ttest_1samp(vals, 0.0, alternative="greater").pvalue)
            if np.isfinite(st["t"])
            else np.nan
        )
        wilcoxon = (
            stats.wilcoxon(vals, alternative="greater").pvalue
            if len(vals) >= 2 and vals.any()
            else np.nan
        )
        rows.append(
            {
                "cell": cell,
                "band": band,
                "component": int(comp),
                "lock": "decision",
                "window": window,
                "regressor": f"{model}_spatial",
                "lag_mode": "nested" if np.isnan(lag) else "fixed",
                "lag_ms": lag,
                "n_subjects": st["n_subjects"],
                "mean_cv_r2": st["mean"],
                "ci95_low": st["ci95_low"],
                "ci95_high": st["ci95_high"],
                "t": st["t"],
                "p_gt0": p_gt0,
                "p_wilcoxon_gt0": float(wilcoxon),
                "cohens_dz": st["cohens_dz"],
            }
        )
    columns = [
        "cell",
        "band",
        "component",
        "lock",
        "window",
        "regressor",
        "lag_mode",
        "lag_ms",
        "n_subjects",
        "mean_cv_r2",
        "ci95_low",
        "ci95_high",
        "t",
        "p_gt0",
        "p_wilcoxon_gt0",
        "cohens_dz",
    ]
    out = pd.DataFrame(rows, columns=columns)
    out["family"] = out["lag_mode"] + out["lag_ms"].astype(str) + out["window"]
    out = grouped_p_adjust(out, ["family"], p_col="p_gt0", q_col="q_fdr_t")
    out = grouped_p_adjust(out, ["family"], p_col="p_wilcoxon_gt0", q_col="q_fdr_wilcoxon")
    passed = out["mean_cv_r2"].gt(0) & out["q_fdr_t"].lt(const.FDR_ALPHA)
    out["passed"] = passed & out["q_fdr_wilcoxon"].lt(const.FDR_ALPHA)
    return out.drop(columns="family")


def comparison_table(r2: pd.DataFrame, replicated: Mapping[str, Sequence[int]]) -> pd.DataFrame:
    """Paired CV R2 contrasts on replicated components and cortical regions (nested lags).

    BH families: components over replicated x the three model contrasts; each cortical region
    over bands x those contrasts; the commitment-window and unit-gain contrasts apart; each
    averaging window apart.
    """
    sets = {
        "model": const.EVIDENCE_CONTRASTS,
        "commit_scalar": (
            ("e_filt_at_commit", "spd_at_commit"),
            ("e_filt_at_commit", "e_logodds_at_commit"),
        ),
        "unit_gain": (("e_filt_unit_gain", "spd_pooled"),),
    }
    nested = r2.loc[r2["lag_ms"].isna() & r2["target_type"].ne("pair")]
    nested = nested.assign(target=nested["target"].astype(str))
    is_rep = [
        tt == "roi" or int(t) in replicated.get(b, ())
        for b, tt, t in zip(nested["band"], nested["target_type"], nested["target"])
    ]
    wide = nested.loc[is_rep].pivot_table(
        index=["band", "target_type", "target", "window", "subject"], columns="model", values="r2"
    )
    rows = []
    for (band, ttype, target, window), grp in wide.groupby(level=[0, 1, 2, 3]):
        for kind, pairs in sets.items():
            for a, b in pairs:
                if grp[[a, b]].isna().all().any():
                    continue
                row = subject_summary_row(
                    grp[a].to_numpy(),
                    grp[b].to_numpy(),
                    mean_key="mean_delta_r2",
                    include_q_fdr=False,
                )
                rows.append(
                    {
                        "band": band,
                        "target": f"PC{int(target)}" if ttype == "component" else target,
                        "target_type": ttype,
                        "lock": "decision",
                        "window": window,
                        "model_a": a,
                        "model_b": b,
                        "mean_r2_a": float(finite_mean(grp[a].to_numpy())),
                        "mean_r2_b": float(finite_mean(grp[b].to_numpy())),
                        "family": f"{kind}:{window}:{'' if ttype == 'component' else target}",
                        **row,
                    }
                )
    out = grouped_p_adjust(pd.DataFrame(rows), ["family", "target_type"], q_col="q_fdr")
    return out.drop(columns="family")


_SLOPE_CLUSTER_COLUMNS: tuple[str, ...] = (
    "cell",
    "band",
    "component",
    "lock",
    "window",
    "scope",
    "regressor",
    "n_subjects",
    "cluster_forming_p",
    "cluster_forming_t",
    "cluster_idx",
    "t_start_s",
    "t_end_s",
    "peak_t_s",
    "mean_slope",
    "ci95_low",
    "ci95_high",
    "cohens_dz",
    "cluster_mass",
    "p_cluster",
    "q_fdr",
    "passed",
)
_SLOPE_CURVE_COLUMNS: tuple[str, ...] = (
    "cell",
    "band",
    "component",
    "lock",
    "window",
    "scope",
    "regressor",
    "time_s",
    "n_subjects",
    "mean_slope",
    "ci95_low",
    "ci95_high",
)


def evidence_slope_tables(
    subject_slopes: Sequence[Mapping[tuple[str, str], np.ndarray]],
    targets: pd.DataFrame,
    times: np.ndarray,
    level: np.ndarray,
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    cell: str,
    *,
    seed: int = const.EVIDENCE_SLOPE_SEED,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two-sided sign-flip cluster test and mean/95% CI curves for OLS evidence slopes.

    Slopes are oriented by ``display_signs`` and tested two-sided (``tail=0``), preserving
    the sign of each cluster in ``mean_slope`` and ``cluster_mass``. BH adjustment runs across
    replicated components x the two evidence signals within each ``(window, scope)`` family.
    """
    pcs = targets.loc[targets["target_type"].eq("component")].reset_index(drop=True)
    col_by_key = {(str(r.band), int(r.target)): idx for idx, r in enumerate(pcs.itertuples())}
    seed_seq = np.random.SeedSequence(seed)
    windows = ((const.EVIDENCE_MAIN_WINDOW, slice(None)), (const.EVIDENCE_LEVEL_WINDOW, level))
    cl_rows: list[dict[str, Any]] = []
    curve_frames: list[pd.DataFrame] = []
    for window_name, t_sel in windows:
        times_w = times[t_sel]
        for scope in const.EVIDENCE_SLOPE_SCOPES:
            for band, comps in replicated.items():
                for comp in comps:
                    col = col_by_key[(band, int(comp))]
                    sign = float(display_signs.get((band, int(comp)), 1.0))
                    for reg in const.EVIDENCE_GATE_MODELS:
                        arr = sign * np.stack([s[(scope, reg)][t_sel, col] for s in subject_slopes])
                        prefix = {
                            "cell": cell,
                            "band": band,
                            "component": int(comp),
                            "lock": "decision",
                            "window": window_name,
                            "scope": scope,
                            "regressor": f"{reg}_spatial",
                        }
                        cl_rows += cluster_rows(arr, times_w, prefix, seed_seq, n_jobs, tail=0)
                        curve_frames.append(curve_table(arr, times_w, prefix, "mean_slope"))
    if cl_rows:
        clusters = pd.DataFrame(cl_rows).rename(columns={"mean_diff": "mean_slope"})
        clusters = cluster_p_adjust(
            clusters, ["band", "component", "regressor"], ["window", "scope"]
        )
        clusters["passed"] = (
            clusters["cluster_idx"].gt(0)
            & clusters["p_cluster"].lt(const.FDR_ALPHA)
            & clusters["q_fdr"].lt(const.FDR_ALPHA)
        )
    else:
        clusters = pd.DataFrame(columns=list(_SLOPE_CLUSTER_COLUMNS))
    curves = (
        pd.concat(curve_frames, ignore_index=True)
        if curve_frames
        else pd.DataFrame(columns=list(_SLOPE_CURVE_COLUMNS))
    )
    return clusters, curves


def decile_table(
    subject_deciles: Sequence[Mapping[tuple[str, str], np.ndarray]], targets: pd.DataFrame
) -> pd.DataFrame:
    """Group decile curves of each component against ``spd`` and ``e_filt`` within chosen side."""
    pcs = targets.loc[targets["target_type"].eq("component")].reset_index(drop=True)
    rows = []
    for reg in const.EVIDENCE_GATE_MODELS:
        for side in const.SIDE_LABELS:
            arr = np.stack([d[(reg, side)] for d in subject_deciles])
            for j, tgt in pcs.iterrows():
                for dec in range(const.DECILE_COUNT):
                    st = one_sample_statistics(arr[:, dec, 1 + j])
                    rows.append(
                        {
                            "band": tgt["band"],
                            "component": int(tgt["target"]),
                            "regressor": f"{reg}_spatial",
                            "choice_side": side,
                            "decile_idx": dec + 1,
                            "mean_regressor_val": float(finite_mean(arr[:, dec, 0])),
                            "mean_score": st["mean"],
                            "ci95_low": st["ci95_low"],
                            "ci95_high": st["ci95_high"],
                            "n_subjects": st["n_subjects"],
                        }
                    )
    columns = [
        "band",
        "component",
        "regressor",
        "choice_side",
        "decile_idx",
        "mean_regressor_val",
        "mean_score",
        "ci95_low",
        "ci95_high",
        "n_subjects",
    ]
    return pd.DataFrame(rows, columns=columns)


def vif_table(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Participant mean of the e_filt-spd correlation and VIF, plus the largest VIF."""
    grp = pd.DataFrame(rows).groupby(["condition", "trial_class", "lag_ms"], as_index=False)
    out = grp.agg(
        n_subjects=("r", "count"),
        mean_r_efilt_spd=("r", "mean"),
        mean_vif_efilt=("vif", "mean"),
        max_vif_efilt=("vif", "max"),
    )
    return out.assign(lock="decision")


def regional_cluster_table(
    deltas: Sequence[Mapping[str, np.ndarray]],
    targets: pd.DataFrame,
    times: np.ndarray,
    adj_180: Any,
    stems: Sequence[str],
    seed: int,
    n_jobs: int,
) -> pd.DataFrame:
    """Spatiotemporal clusters of 180-pair delta R2 per band and contrast; BH over both."""
    pair_bands = targets.loc[targets["target_type"].eq("pair"), "band"].to_numpy()
    seed_seq, rows = np.random.SeedSequence(seed), []
    for contrast in deltas[0]:
        for band in dict.fromkeys(pair_bands):
            data = np.stack([d[contrast][:, pair_bands == band] for d in deltas])
            prefix = {"band": band, "lock": "decision", "model_contrast": contrast}
            rows += cluster_rows(
                data, times, prefix, seed_seq, n_jobs, adjacency=adj_180, space_labels=stems
            )
    table = pd.DataFrame(rows).rename(columns={**SPATIAL_RENAME, "mean_diff": "mean_delta_r2"})
    return cluster_p_adjust(table, ["band", "model_contrast"])


__all__ = [
    "COMMIT_LATENT_KEYS",
    "collinearity_rows",
    "commit_scalars",
    "comparison_table",
    "cv_r2_by_speed",
    "decile_profile",
    "decile_table",
    "evidence_slope_tables",
    "evidence_target_slice",
    "fold_group_sizes",
    "lagged_samples",
    "regional_cluster_table",
    "single_regressor_table",
    "spatial_regressors",
    "subject_evidence_fit",
    "subject_evidence_slopes",
    "vif_table",
]
