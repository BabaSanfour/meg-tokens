"""Out-of-sample fit of single-trial MEG activity by evidence-signal regressors.

Regressors are in the spatial right-minus-left frame. ``e_filt`` is the 200 ms low-pass
filtered token lead, ``spd`` the running success probability minus 0.5, ``e_logodds`` the
filtered log odds, ``u`` the urgency signal and ``dv`` the decision variable ``e_filt * u``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import cluster_p_adjust, grouped_p_adjust
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.model_selection import StratifiedKFold

from meg_tokens.analysis.lateralization import SPATIAL_RENAME, cluster_rows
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


def commit_scalars(trials: pd.DataFrame) -> dict[str, np.ndarray]:
    """Trial-table values at estimated commitment, in the same right-minus-left frame."""
    s_corr = np.where(trials["nCorrectChoice"].to_numpy() == 1, 1.0, -1.0)
    s_ch = np.where(trials["choice_side"].to_numpy() == 1, 1.0, -1.0)
    sign = {"e_filt": s_corr, "e_logodds": s_corr, "spd": s_ch}
    shift = {"spd": 0.5}
    return {
        name: sign[name] * (trials[col].to_numpy(dtype=float) - shift.get(name, 0.0))
        for name, col in const.COMMIT_SCALARS.items()
    }


def lagged_samples(
    reg: np.ndarray, lock_zero_s: np.ndarray, meg_times: np.ndarray, lags_s: np.ndarray
) -> np.ndarray:
    """Sample ``reg`` at ``t_model = lock_zero + t_meg - lag``: ``(n_lags, n_trials, n_times)``."""
    t_model = lock_zero_s[None, :, None] + meg_times[None, None, :] - lags_s[:, None, None]
    idx = np.rint(t_model / SOLVER_STEP_S)
    ok = np.isfinite(idx) & (idx >= 0) & (idx < reg.shape[1])
    rows = np.arange(reg.shape[0])[None, :, None]
    return np.where(ok, reg[rows, np.where(ok, idx, 0).astype(int)], np.nan)


def _fit_predict(
    x: np.ndarray, y: np.ndarray, m: np.ndarray, train: np.ndarray, test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample OLS on ``train``; squared test residuals and squared deviations from train mean.

    ``x`` is ``(n, T, p)``, ``y`` ``(n, T, q)`` with zeros where ``m`` (``(n, T)``) is False.
    """
    xd = np.concatenate([np.ones(x.shape[:2] + (1,)), np.nan_to_num(x)], axis=2)
    mt = m[train][..., None]
    xt = xd[train] * mt
    beta = np.linalg.pinv(np.einsum("ntp,ntr->tpr", xt, xt)) @ np.einsum(
        "ntp,ntq->tpq", xt, y[train]
    )
    y_bar = (y[train] * mt).sum(0) / np.maximum(mt.sum(0), 1)
    resid = (y[test] - np.einsum("ntp,tpq->ntq", xd[test], beta)) * m[test][..., None]
    dev = (y[test] - y_bar) * m[test][..., None]
    return (resid**2).sum(0), (dev**2).sum(0)


def nested_cv_r2(
    y: np.ndarray, x: np.ndarray, strata: np.ndarray, seed: int, valid: np.ndarray
) -> dict[str, np.ndarray]:
    """Pooled out-of-fold R2 with an inner-CV lag choice per outer fold and target.

    ``x`` is ``(n_lags, n, T, p)``; ``y`` ``(n, T, q)``; ``valid`` marks the ``T`` samples used to
    rank lags. Returns ``nested`` ``(T, q)``, ``fixed`` ``(n_lags, T, q)`` and ``lag_idx``.
    """
    n_lag = x.shape[0]
    masks = np.isfinite(x).all(axis=3) & np.isfinite(y).all(axis=2)[None]
    y0 = np.nan_to_num(y)
    outer = StratifiedKFold(const.EVIDENCE_OUTER_FOLDS, shuffle=True, random_state=seed)
    ss = np.zeros((2, n_lag + 1) + y.shape[1:])
    lag_idx = []
    for train, test in outer.split(y, strata):
        inner = StratifiedKFold(const.EVIDENCE_INNER_FOLDS, shuffle=True, random_state=seed)
        inner_ss = np.zeros((2, n_lag) + y.shape[1:])
        for i_tr, i_te in inner.split(train, strata[train]):
            for lg in range(n_lag):
                fit = _fit_predict(x[lg], y0, masks[lg], train[i_tr], train[i_te])
                inner_ss[:, lg] += np.stack(fit)
        inner_r2 = 1.0 - inner_ss[0] / inner_ss[1]
        score = np.nanmean(np.where(valid[:, None], inner_r2, np.nan), axis=1)
        best = np.argmax(np.nan_to_num(score, nan=-np.inf), axis=0)
        lag_idx.append(best)
        fold = np.stack([_fit_predict(x[lg], y0, masks[lg], train, test) for lg in range(n_lag)])
        ss[:, :n_lag] += fold.transpose(1, 0, 2, 3)
        ss[:, n_lag] += np.take_along_axis(fold, best[None, None, None, :], axis=0)[0]
    r2 = 1.0 - ss[0] / ss[1]
    return {"nested": r2[n_lag], "fixed": r2[:n_lag], "lag_idx": np.asarray(lag_idx)}


def partial_betas(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Standardized joint OLS slopes per sample: ``(n_lags, T, q, p)`` from ``x`` ``(L, n, T, p)``."""
    out = []
    for x_l in x:
        m = np.isfinite(x_l).all(axis=2) & np.isfinite(y).all(axis=2)
        n = np.maximum(m.sum(0), 1)[:, None]
        xm, ym = np.where(m[..., None], x_l, 0.0), np.where(m[..., None], y, 0.0)
        xc = (xm - xm.sum(0) / n) * m[..., None]
        yc = (ym - ym.sum(0) / n) * m[..., None]
        beta = np.linalg.pinv(np.einsum("ntp,ntr->tpr", xc, xc)) @ np.einsum("ntp,ntq->tpq", xc, yc)
        sd_x = np.sqrt((xc**2).sum(0) / n)
        sd_y = np.sqrt((yc**2).sum(0) / n)
        out.append(np.swapaxes(beta, 1, 2) * sd_x[:, None, :] / sd_y[..., None])
    return np.stack(out)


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
            rows.append(
                {
                    "condition": cond,
                    "trial_class": cls,
                    "lag_ms": lag,
                    "r": r,
                    "vif": 1.0 / (1.0 - r**2),
                }
            )
    return rows


def decile_profile(reg: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean regressor and mean ``y`` per regressor decile: ``(10, 1 + q)`` from ``(n, T)``, ``(n, T, q)``."""
    ok = np.isfinite(reg) & np.isfinite(y).all(axis=2)
    vals, ys = reg[ok], y[ok]
    if vals.size < const.DECILE_COUNT:
        return np.full((const.DECILE_COUNT, 1 + y.shape[2]), np.nan)
    dec = pd.qcut(pd.Series(vals).rank(method="first"), const.DECILE_COUNT, labels=False)
    frame = pd.DataFrame(np.column_stack([vals, ys])).groupby(dec.to_numpy()).mean()
    return frame.to_numpy()


def _speed_groups(trials: pd.DataFrame, pooled: bool) -> list[np.ndarray]:
    if pooled:
        return [np.arange(len(trials))]
    speeds = trials["condition"].to_numpy()
    return [np.flatnonzero(speeds == cond) for cond in const.TASK_CONDITIONS]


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
    cols = ["choice_side", "trial_class_name", *(["condition"] if pooled else [])]
    strata = trials[cols].astype(str).agg("_".join, axis=1).to_numpy()
    usable = np.isfinite(y).all(axis=2)
    for x in models.values():
        usable &= np.isfinite(x[0]).all(axis=2)
    out: dict[str, dict[str, list[np.ndarray]]] = {n: {"nested": [], "fixed": []} for n in models}
    for rows in _speed_groups(trials, pooled):
        valid = usable[rows].sum(0) >= const.EVIDENCE_MIN_TRIALS
        if not valid.any():
            continue
        for name, x in models.items():
            fit = nested_cv_r2(y[rows], x[:, rows], strata[rows], seed, valid)
            out[name]["nested"].append(np.where(valid[:, None], fit["nested"], np.nan))
            out[name]["fixed"].append(np.where(valid[None, :, None], fit["fixed"], np.nan))
    return {
        name: {k: np.nanmean(np.stack(v), axis=0) for k, v in d.items()}
        for name, d in out.items()
        if d["nested"]
    }


def betas_by_speed(y: np.ndarray, joint: np.ndarray, trials: pd.DataFrame) -> np.ndarray:
    """Standardized joint slopes, Fast and Slow fitted apart and averaged: ``(L, T, q, p)``."""
    return np.nanmean(
        np.stack([partial_betas(y[rows], joint[:, rows]) for rows in _speed_groups(trials, False)]),
        axis=0,
    )


def subject_evidence_fit(
    y: np.ndarray,
    targets: pd.DataFrame,
    regs: Mapping[str, np.ndarray],
    trials: pd.DataFrame,
    commit: tuple[np.ndarray, Mapping[str, np.ndarray]],
    drift_scale: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    """One participant's evidence-regressor results on the window samples.

    ``y`` is ``(n, T, q)`` with one column per row of ``targets`` (``band, target_type, target``;
    target types ``component``, ``pair`` and ``roi``); ``regs`` maps regressor names to
    ``(n_lags, n, T)``; ``commit`` is the commitment-window mean ``(n, q)`` and the trial-table
    scalars; ``drift_scale`` ``(n,)`` is each trial's fitted Fast or Slow ``drift_scale``.
    """
    models = {
        name: np.stack([regs[p] for p in preds], axis=3)
        for name, preds in const.EVIDENCE_MODELS.items()
    }
    r2 = cv_r2_by_speed(y, models, trials, seed)
    y_commit, scalars = commit
    r2_commit = cv_r2_by_speed(
        y_commit[:, None],
        {f"{k}_at_commit": v[None, :, None, None] for k, v in scalars.items()},
        trials,
        seed,
    )
    unit_gain = {
        "e_filt_unit_gain": (regs["e_filt"] / drift_scale[None, :, None])[..., None],
        "spd_pooled": regs["spd"][..., None],
    }
    r2_pooled = cv_r2_by_speed(y, unit_gain, trials, seed, pooled=True)
    frames = []
    with np.errstate(invalid="ignore"):
        for name, fit in {**r2, **r2_commit, **r2_pooled}.items():
            frames.append(
                targets.assign(model=name, lag_ms=np.nan, r2=np.nanmean(fit["nested"], 0))
            )
            if name in r2:
                for lg, lag in enumerate(const.EVIDENCE_LAGS_MS):
                    vals = np.nanmean(fit["fixed"][lg], 0)
                    frames.append(targets.assign(model=name, lag_ms=float(lag), r2=vals))
    pairs = targets["target_type"].eq("pair").to_numpy()
    named = ~pairs
    joint = np.stack([regs["e_filt"], regs["spd"]], axis=3)
    pcs = targets["target_type"].eq("component").to_numpy()
    return {
        "r2": pd.concat(frames, ignore_index=True),
        "delta": {
            f"{a}_vs_{b}": r2[a]["nested"][:, pairs] - r2[b]["nested"][:, pairs]
            for a, b in const.EVIDENCE_CONTRASTS
            if a in r2 and b in r2
        },
        "beta": betas_by_speed(y[..., named], joint, trials),
        "vif": collinearity_rows(joint, trials, const.EVIDENCE_LAGS_MS),
        "deciles": {r: decile_profile(regs[r][0], y[..., pcs]) for r in const.EVIDENCE_GATE_MODELS},
    }


def _one_sided_row(vals: np.ndarray) -> dict[str, Any]:
    """Mean CV R2, its 95% CI, and one-sided t and Wilcoxon signed-rank p values for R2 > 0."""
    vals = vals[np.isfinite(vals)]
    st = one_sample_statistics(vals)
    wilcoxon = (
        stats.wilcoxon(vals, alternative="greater").pvalue
        if len(vals) >= 2 and vals.any()
        else np.nan
    )
    return {
        "n_subjects": st["n_subjects"],
        "mean_cv_r2": st["mean"],
        "ci95_low": st["ci95_low"],
        "ci95_high": st["ci95_high"],
        "t": st["t"],
        "p_gt0": float(stats.t.sf(st["t"], st["n_subjects"] - 1)),
        "p_wilcoxon_gt0": float(wilcoxon),
        "cohens_dz": st["cohens_dz"],
    }


def single_regressor_table(
    r2: pd.DataFrame, cell: str, replicated: Mapping[str, Sequence[int]]
) -> pd.DataFrame:
    """ "Evidence" naming-test rows: one-sided CV R2 > 0 for ``spd`` alone and ``e_filt`` alone.

    ``r2`` holds every participant's ``subject_evidence_fit`` rows. BH runs over replicated
    components x 2 regressors, nested rows as one family and each fixed lag as its own. A row
    passes when the mean is positive and both the t and the Wilcoxon q are below ``FDR_ALPHA``.
    """
    pcs = r2.loc[r2["target_type"].eq("component") & r2["model"].isin(const.EVIDENCE_GATE_MODELS)]
    keep = [int(t) in replicated.get(b, ()) for b, t in zip(pcs["band"], pcs["target"])]
    rows = []
    for (band, comp, model, lag), grp in pcs.loc[keep].groupby(
        ["band", "target", "model", "lag_ms"], dropna=False, sort=True
    ):
        rows.append(
            {
                "cell": cell,
                "band": band,
                "component": int(comp),
                "lock": "decision",
                "window": "{:+.1f},{:+.1f}".format(*const.EVIDENCE_WINDOW_S),
                "regressor": f"{model}_spatial",
                "lag_mode": "nested" if np.isnan(lag) else "fixed",
                "lag_ms": lag,
                **_one_sided_row(grp["r2"].to_numpy(dtype=float)),
            }
        )
    columns = (
        "cell band component lock window regressor lag_mode lag_ms n_subjects mean_cv_r2 "
        "ci95_low ci95_high t p_gt0 p_wilcoxon_gt0 cohens_dz"
    ).split()
    out = pd.DataFrame(rows, columns=columns)
    out["family"] = out["lag_mode"] + out["lag_ms"].astype(str)
    out = grouped_p_adjust(out, ["family"], p_col="p_gt0", q_col="q_fdr_t")
    out = grouped_p_adjust(out, ["family"], p_col="p_wilcoxon_gt0", q_col="q_fdr_wilcoxon")
    passed = out["mean_cv_r2"].gt(0) & out["q_fdr_t"].lt(const.FDR_ALPHA)
    out["passed"] = passed & out["q_fdr_wilcoxon"].lt(const.FDR_ALPHA)
    return out.drop(columns="family")


def comparison_table(r2: pd.DataFrame, replicated: Mapping[str, Sequence[int]]) -> pd.DataFrame:
    """Paired CV R2 contrasts on replicated components and planned regions (nested lags).

    BH families: components over replicated x the three model contrasts; each planned region
    over bands x those contrasts; the commitment-window and unit-gain contrasts apart.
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
        index=["band", "target_type", "target", "subject"], columns="model", values="r2"
    )
    rows = []
    for (band, ttype, target), grp in wide.groupby(level=[0, 1, 2]):
        for kind, pairs in sets.items():
            for a, b in pairs:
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
                        "roi_group": "" if ttype == "component" else target,
                        "lock": "decision",
                        "model_a": a,
                        "model_b": b,
                        "lag_ms": np.nan,
                        "mean_r2_a": float(np.nanmean(grp[a])),
                        "mean_r2_b": float(np.nanmean(grp[b])),
                        "family": f"{kind}:{'' if ttype == 'component' else target}",
                        **row,
                    }
                )
    out = grouped_p_adjust(pd.DataFrame(rows), ["family", "target_type"], q_col="q_fdr")
    return out.drop(columns="family")


def decile_table(
    subject_deciles: Sequence[Mapping[str, np.ndarray]], targets: pd.DataFrame
) -> pd.DataFrame:
    """Group decile curves of each component against ``spd`` and ``e_filt`` (lag 0)."""
    pcs = targets.loc[targets["target_type"].eq("component")].reset_index(drop=True)
    rows = []
    for reg in const.EVIDENCE_GATE_MODELS:
        arr = np.stack([d[reg] for d in subject_deciles])
        for j, tgt in pcs.iterrows():
            for dec in range(const.DECILE_COUNT):
                st = one_sample_statistics(arr[:, dec, 1 + j])
                rows.append(
                    {
                        "band": tgt["band"],
                        "component": int(tgt["target"]),
                        "regressor": f"{reg}_spatial",
                        "decile_idx": dec + 1,
                        "mean_regressor_val": float(np.nanmean(arr[:, dec, 0])),
                        "mean_score": st["mean"],
                        "ci95_low": st["ci95_low"],
                        "ci95_high": st["ci95_high"],
                        "n_subjects": st["n_subjects"],
                    }
                )
    columns = (
        "band component regressor decile_idx mean_regressor_val mean_score ci95_low ci95_high "
        "n_subjects"
    ).split()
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
            prefix = {
                "band": band,
                "lock": "decision",
                "model_contrast": contrast,
                "lag_ms": np.nan,
            }
            rows += cluster_rows(
                data, times, prefix, seed_seq, n_jobs, adjacency=adj_180, space_labels=stems
            )
    table = pd.DataFrame(rows).rename(columns={**SPATIAL_RENAME, "mean_diff": "mean_delta_r2"})
    return cluster_p_adjust(table, ["band", "model_contrast"])


def partial_beta_table(
    betas: Sequence[np.ndarray],
    named: pd.DataFrame,
    keep: np.ndarray,
    times: np.ndarray,
    seed: int,
    n_jobs: int,
) -> pd.DataFrame:
    """Time x lag clusters of the standardized partial slopes of ``e_filt`` and ``spd``.

    ``betas`` are participants' ``(n_lags, T, q_named, 2)`` arrays; ``keep`` selects the
    replicated components and planned regions among ``named``. BH within target type.
    """
    lags = [str(lag) for lag in const.EVIDENCE_LAGS_MS]
    lag_adj = sparse.diags([1, 1], [-1, 1], shape=(len(lags), len(lags)), format="csr")
    seed_seq, rows = np.random.SeedSequence(seed), []
    for j in np.flatnonzero(keep):
        tgt = named.iloc[j]
        name = f"PC{int(tgt['target'])}" if tgt["target_type"] == "component" else tgt["target"]
        for p_i, pred in enumerate(("e_filt|spd", "spd|e_filt")):
            data = np.stack([np.swapaxes(b[:, :, j, p_i], 0, 1) for b in betas])
            prefix = {
                "band": tgt["band"],
                "target": name,
                "target_type": tgt["target_type"],
                "lock": "decision",
                "predictor": pred,
            }
            rows += cluster_rows(
                data, times, prefix, seed_seq, n_jobs, adjacency=lag_adj, space_labels=lags
            )
    table = pd.DataFrame(rows).rename(columns={"mean_diff": "mean_beta"})
    table = table.assign(peak_lag_ms=pd.to_numeric(table.pop("peak_region")))
    table = table.drop(columns=["n_regions", "regions", "roi_tags"])
    return cluster_p_adjust(table, ["band", "target", "predictor"], ["target_type"])


__all__ = [
    "betas_by_speed",
    "collinearity_rows",
    "commit_scalars",
    "comparison_table",
    "cv_r2_by_speed",
    "decile_profile",
    "decile_table",
    "lagged_samples",
    "nested_cv_r2",
    "partial_beta_table",
    "partial_betas",
    "regional_cluster_table",
    "single_regressor_table",
    "spatial_regressors",
    "subject_evidence_fit",
    "vif_table",
]
