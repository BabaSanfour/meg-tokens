"""Individual-difference associations across behavioural profiles, neural targets, and maps."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from coco_pipe.dim_reduction import (
    attach_cluster_p,
    cluster_p_adjust,
    grouped_p_adjust,
    permutation_covariate_cluster_table,
    window_mask,
)
import numpy as np
import pandas as pd
import statsmodels.api as sm

from meg_tokens.analysis.lateralization import roi_tags
from meg_tokens.analysis.state_space_regional import rois_360
from meg_tokens.behavior.math.inference import ols_slope_summary, one_sample_statistics
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name


@dataclass(frozen=True)
class IndividualDiffsInputs:
    """Metadata and settings shared across individual-difference profiles, tests, and maps."""

    subjects: Sequence[str]
    sources: Sequence[str]
    stems: Sequence[str]
    adj_360: Any
    adj_180: Any
    measure: str
    shift_s: float = 0.0
    seed: int = const.INDIVIDUAL_DIFFS_SEED
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS


def _urgency_rates(
    subjects: Sequence[str],
    fits_by_subject: Mapping[str, pd.DataFrame],
    *,
    configuration: str | None = None,
) -> tuple[np.ndarray, int]:
    """Mean inverse positive ``urgency_scale`` across converged Fast and Slow urgency fits."""
    rates = np.full(len(subjects), np.nan, dtype=float)
    boundary_hits = 0
    for idx, sub in enumerate(subjects):
        df = fits_by_subject.get(sub)
        if df is None or df.empty:
            continue
        sub_df = df.loc[
            df["model"].eq(const.URGENCY_MODEL)
            & df["condition"].isin(const.TASK_CONDITION_KEYS)
            & df["converged"].astype(bool)
        ]
        if configuration is not None and "configuration" in sub_df:
            sub_df = sub_df.loc[sub_df["configuration"].eq(configuration)]
        if "boundary_parameters" in sub_df:
            hits = sub_df["boundary_parameters"].fillna("").astype(str)
            boundary_hits += int(hits.str.contains("urgency_scale").sum())
        scales = sub_df.set_index("condition")["urgency_scale"].astype(float)
        if all(sp in scales.index for sp in const.TASK_CONDITION_KEYS):
            pair = np.array([scales[sp] for sp in const.TASK_CONDITION_KEYS], dtype=float)
            if np.all(np.isfinite(pair) & (pair > 0.0)):
                rates[idx] = float(np.mean(1.0 / pair))
    return rates, boundary_hits


def _urgency_rise_values(
    proj: Mapping[str, Any], comp: int, sign: float, shift_s: float
) -> np.ndarray:
    """Participant linear rise of equally weighted 4-group scores over -0.5..0 s commitment."""
    times = np.asarray(proj["times"], dtype=float) - float(shift_s)
    w_mask = window_mask(times, const.INDIVIDUAL_DIFFS_WINDOW_S, tol=const.WINDOW_TOL_S)
    t_win = times[w_mask]
    f_idx = index_by_name(proj["fit_names"])
    cols = [f_idx[name] for name in const.FIT_GROUP_QUERIES]
    arr = sign * np.asarray(proj["fit_scores"], dtype=float)[:, cols, :, comp - 1][:, :, w_mask]
    out = np.full(arr.shape[0], np.nan, dtype=float)
    if t_win.size < 2:
        return out
    for i in range(arr.shape[0]):
        if np.isfinite(arr[i]).all():
            out[i] = float(np.polyfit(t_win, arr[i].mean(axis=0), 1)[0])
    return out


def _choice_sep_values(
    proj: Mapping[str, Any], comp: int, sign: float, shift_s: float
) -> np.ndarray:
    """Participant Right minus Left score over -0.5..0 s commitment, Fast and Slow equal."""
    times = np.asarray(proj["times"], dtype=float) - float(shift_s)
    w_mask = window_mask(times, const.INDIVIDUAL_DIFFS_WINDOW_S, tol=const.WINDOW_TOL_S)
    f_idx = index_by_name(proj["fit_names"])
    scores = sign * np.asarray(proj["fit_scores"], dtype=float)[:, :, w_mask, comp - 1]
    fr = scores[:, f_idx["fast-right"]]
    fl = scores[:, f_idx["fast-left"]]
    sr = scores[:, f_idx["slow-right"]]
    sl = scores[:, f_idx["slow-left"]]
    sep = 0.5 * ((fr - fl) + (sr - sl))
    complete = np.isfinite(scores[:, [f_idx[g] for g in const.FIT_GROUP_QUERIES]]).all(axis=(1, 2))
    return np.where(complete, np.mean(sep, axis=1), np.nan)


def _select_primary_target(
    naming_df: pd.DataFrame,
    projections: Mapping[str, Mapping[str, Any]],
    candidate_label: str,
    score_fn: Callable[[Mapping[str, Any], int, float, float], np.ndarray],
    shift_s: float,
) -> dict[str, Any] | None:
    """Select one primary component for ``candidate_label`` without hardcoding band or index."""
    if naming_df.empty:
        return None
    primary = naming_df.loc[
        naming_df["gate_status"].eq("primary") & naming_df["candidate_label"].eq(candidate_label)
    ]
    if primary.empty:
        return None
    band_order = {b: i for i, b in enumerate(const.BAND_NAMES)}
    best: tuple[tuple[float, int, int], dict[str, Any]] | None = None
    for row in primary.itertuples(index=False):
        band = str(row.band)
        comp = int(row.component)
        if band not in projections:
            continue
        sign = float(row.display_sign)
        vals = score_fn(projections[band], comp, sign, shift_s)
        t_abs = abs(one_sample_statistics(vals)["t"])
        rank_key = (
            -(t_abs if np.isfinite(t_abs) else -1.0),
            band_order.get(band, 99),
            comp,
        )
        payload = {
            "values": vals,
            "band": band,
            "component": comp,
            "source_label": candidate_label,
        }
        if best is None or rank_key < best[0]:
            best = (rank_key, payload)
    return None if best is None else best[1]


def _tonic_baseline_maps(
    run_baselines: Mapping[str, Any], subjects: Sequence[str], target_sources: Sequence[str]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Participant Fast/Slow-balanced log10 baseline maps (per band) and M1/S1 beta Fast-Slow T."""
    power = np.asarray(run_baselines["b_run_linear"], dtype=float)
    log_p = np.log10(np.where(power > 0.0, power, np.nan))
    sub_arr = np.asarray(run_baselines["subject"], dtype=str)
    cond_arr = np.asarray(run_baselines["condition"], dtype=str)
    bands = [str(b) for b in run_baselines["bands"]]
    sources = [str(s) for s in run_baselines["sources"]]
    src_pos = index_by_name(sources)
    col_order = [src_pos[s] for s in target_sources]
    log_p = log_p[:, :, col_order]
    n_sub = len(subjects)
    n_src = len(target_sources)
    mean_maps = {b: np.full((n_sub, n_src), np.nan, dtype=float) for b in bands}
    t_vals = np.full(n_sub, np.nan, dtype=float)
    beta_idx = (
        bands.index(const.INDIVIDUAL_DIFFS_T_BAND) if const.INDIVIDUAL_DIFFS_T_BAND in bands else -1
    )
    m1_cols = rois_360(target_sources).get(const.INDIVIDUAL_DIFFS_T_ROI, np.array([], dtype=int))
    for s_i, sub in enumerate(subjects):
        fast_m = (sub_arr == sub) & (cond_arr == const.FAST_CONDITION)
        slow_m = (sub_arr == sub) & (cond_arr == const.SLOW_CONDITION)
        if not (fast_m.any() and slow_m.any()):
            continue
        fast_mean = np.nanmean(log_p[fast_m], axis=0)
        slow_mean = np.nanmean(log_p[slow_m], axis=0)
        for b_i, band in enumerate(bands):
            mean_maps[band][s_i] = 0.5 * (fast_mean[b_i] + slow_mean[b_i])
        if beta_idx >= 0 and m1_cols.size:
            t_vals[s_i] = float(
                np.nanmean(fast_mean[beta_idx, m1_cols] - slow_mean[beta_idx, m1_cols])
            )
    return mean_maps, t_vals


def _kernel_drop_values(
    kernel_drops: pd.DataFrame | None,
    subjects: Sequence[str],
    *,
    band: str,
    representation: str,
    targets: Sequence[str],
) -> np.ndarray:
    """Extract participant x target array of 0-0.5 s C1 drops aligned to ``subjects``."""
    out = np.full((len(subjects), len(targets)), np.nan, dtype=float)
    if kernel_drops is None or kernel_drops.empty:
        return out
    sub = kernel_drops.loc[
        kernel_drops["band"].eq(band) & kernel_drops["representation"].eq(representation)
    ]
    if sub.empty:
        return out
    piv = sub.pivot(index="subject", columns="target", values="value")
    return piv.reindex(index=list(subjects), columns=list(targets)).to_numpy(dtype=float)


def _unavailable_target(
    n_sub: int,
    reason: str,
    *,
    band: str = "",
    source_label: str = "",
) -> dict[str, Any]:
    """Empty target specification when a neural target is unavailable for a cell."""
    return {
        "values": np.full(n_sub, np.nan),
        "band": band,
        "component": pd.NA,
        "source_label": source_label,
        "available": False,
        "reason": reason,
    }


def _assemble_targets(
    naming_df: pd.DataFrame,
    decision_projections: Mapping[str, Mapping[str, Any]],
    run_baselines: Mapping[str, Any] | None,
    kernel_drops: pd.DataFrame | None,
    inputs: IndividualDiffsInputs,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Build U, T, K, S participant target vectors and tonic 360-parcel baseline maps."""
    n_sub = len(inputs.subjects)
    targets: dict[str, dict[str, Any]] = {}
    baseline_maps: dict[str, np.ndarray] = {}
    t_meta = {"band": const.INDIVIDUAL_DIFFS_T_BAND, "source_label": const.INDIVIDUAL_DIFFS_T_ROI}
    if inputs.measure == "log10":
        targets["U"] = _unavailable_target(n_sub, "unavailable_in_log10_cell")
        targets["T"] = _unavailable_target(n_sub, "unavailable_in_log10_cell", **t_meta)
    else:
        u_sel = _select_primary_target(
            naming_df, decision_projections, "urgency", _urgency_rise_values, inputs.shift_s
        )
        targets["U"] = (
            {**u_sel, "available": True, "reason": ""}
            if u_sel is not None
            else _unavailable_target(n_sub, "no_primary_urgency_component")
        )
        if run_baselines is not None:
            baseline_maps, t_vec = _tonic_baseline_maps(
                run_baselines, inputs.subjects, inputs.sources
            )
            has_t = bool(np.isfinite(t_vec).sum() >= 3)
            targets["T"] = {
                "values": t_vec,
                **t_meta,
                "component": pd.NA,
                "available": has_t,
                "reason": "" if has_t else "insufficient_tonic_subjects",
            }
        else:
            targets["T"] = _unavailable_target(n_sub, "missing_run_baselines", **t_meta)

    k_vec = _kernel_drop_values(
        kernel_drops,
        inputs.subjects,
        band=const.INDIVIDUAL_DIFFS_K_BAND,
        representation=const.INDIVIDUAL_DIFFS_K_REP,
        targets=(const.INDIVIDUAL_DIFFS_K_TARGET,),
    )[:, 0]
    has_k = bool(np.isfinite(k_vec).sum() >= 3)
    targets["K"] = {
        "values": k_vec,
        "band": const.INDIVIDUAL_DIFFS_K_BAND,
        "component": pd.NA,
        "source_label": const.INDIVIDUAL_DIFFS_K_TARGET,
        "available": has_k,
        "reason": "" if has_k else "missing_kernel_drop",
    }
    s_sel = _select_primary_target(
        naming_df, decision_projections, "choice", _choice_sep_values, inputs.shift_s
    )
    if s_sel is None:
        s_sel = _select_primary_target(
            naming_df, decision_projections, "evidence", _choice_sep_values, inputs.shift_s
        )
    targets["S"] = (
        {**s_sel, "available": True, "reason": ""}
        if s_sel is not None
        else _unavailable_target(n_sub, "no_primary_choice_or_evidence_component")
    )
    return targets, baseline_maps


def _fit_association_with_influence(
    x: np.ndarray, y: np.ndarray, subjects: Sequence[str]
) -> dict[str, Any]:
    """Statsmodels OLS slope summary plus largest absolute leave-one-out slope change."""
    summary = ols_slope_summary(x, y, null_slope=0.0)
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    ok = np.isfinite(x_arr) & np.isfinite(y_arr)
    max_change = np.nan
    top_sub = ""
    if int(ok.sum()) >= 3 and np.ptp(x_arr[ok]) > 0.0:
        fit = sm.OLS(y_arr[ok], sm.add_constant(x_arr[ok])).fit()
        loo = np.abs(np.asarray(fit.get_influence().dfbeta[:, 1], dtype=float))
        if np.isfinite(loo).any():
            best_i = int(np.nanargmax(loo))
            max_change = float(loo[best_i])
            top_sub = str(np.asarray(subjects)[ok][best_i])
    return {
        **summary,
        "max_abs_loo_slope_change": max_change,
        "loo_influence_subject": top_sub,
    }


def _confirmatory_rows_for_config(
    fit_configuration: str,
    predictors: Mapping[str, np.ndarray],
    targets: Mapping[str, Mapping[str, Any]],
    subjects: Sequence[str],
    *,
    reused_rows: Mapping[tuple[str, str], dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Build all 12 predictor x target slots and apply BH across all 12 (unavailable -> p=1)."""
    w_map = {
        "U": const.INDIVIDUAL_DIFFS_WINDOW_S,
        "S": const.INDIVIDUAL_DIFFS_WINDOW_S,
        "K": const.TOKEN_KERNEL_DROP_WINDOW_S,
        "T": const.DB_RUN_BASELINE_S,
    }
    rows: list[dict[str, Any]] = []
    for pred in const.INDIVIDUAL_DIFFS_PREDICTORS:
        for tgt in const.INDIVIDUAL_DIFFS_TARGETS:
            if reused_rows is not None and (pred, tgt) in reused_rows:
                row = {**reused_rows[pred, tgt], "fit_configuration": fit_configuration}
                row["_p_bh"] = (
                    float(row["p"]) if row["available"] and np.isfinite(row["p"]) else 1.0
                )
                rows.append(row)
                continue
            info = targets[tgt]
            x = predictors[pred]
            y = info["values"]
            ok_pair = np.isfinite(x) & np.isfinite(y)
            available = (
                bool(info["available"]) and int(ok_pair.sum()) >= 3 and np.ptp(x[ok_pair]) > 0.0
            )
            reason = "" if available else (info["reason"] or "insufficient_valid_subjects")
            if available:
                fit = _fit_association_with_influence(x, y, subjects)
            else:
                fit = {
                    **ols_slope_summary(np.empty(0), np.empty(0), null_slope=0.0),
                    "n_subjects": int(ok_pair.sum()),
                    "max_abs_loo_slope_change": np.nan,
                    "loo_influence_subject": "",
                }
            w0 = w_map[tgt][0]
            w1 = w_map[tgt][1]
            rows.append(
                {
                    "fit_configuration": fit_configuration,
                    "predictor": pred,
                    "target": tgt,
                    "band": info["band"],
                    "component": info["component"],
                    "source_label": info["source_label"],
                    "available": available,
                    "unavailable_reason": reason,
                    **fit,
                    "window_start_s": w0,
                    "window_end_s": w1,
                    "_p_bh": float(fit["p"]) if available and np.isfinite(fit["p"]) else 1.0,
                }
            )
    df = pd.DataFrame(rows)
    df = grouped_p_adjust(df, ["fit_configuration"], p_col="_p_bh", q_col="q_fdr")
    unavail = ~df["available"].astype(bool)
    df.loc[unavail, ["p", "q_fdr"]] = np.nan
    return df.drop(columns=["_p_bh"])


def _responder_map_tables(
    predictors: Mapping[str, np.ndarray],
    baseline_maps: Mapping[str, np.ndarray],
    kernel_drops: pd.DataFrame | None,
    bands: Sequence[str],
    inputs: IndividualDiffsInputs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spatial covariate-cluster permutation maps for 360-parcel baselines and 180-pair C1 drops."""
    seed_seq = np.random.SeedSequence(inputs.seed)
    specs: list[tuple[str, Sequence[str], Any, tuple[float, float], Mapping[str, np.ndarray]]] = []
    if inputs.measure == "db_run" and inputs.shift_s == 0.0 and baseline_maps:
        specs.append(
            ("region_360", inputs.sources, inputs.adj_360, const.DB_RUN_BASELINE_S, baseline_maps)
        )
    if kernel_drops is not None and not kernel_drops.empty:
        drop_maps = {
            band: _kernel_drop_values(
                kernel_drops,
                inputs.subjects,
                band=band,
                representation="pair_180",
                targets=inputs.stems,
            )
            for band in bands
        }
        specs.append(
            ("pair_180", inputs.stems, inputs.adj_180, const.TOKEN_KERNEL_DROP_WINDOW_S, drop_maps)
        )
    map_rows: list[dict[str, Any]] = []
    cl_rows: list[dict[str, Any]] = []
    for rep, labels, adj, win, by_band in specs:
        for pred in const.INDIVIDUAL_DIFFS_PREDICTORS:
            x = predictors[pred]
            for band in bands:
                if band not in by_band:
                    continue
                y = by_band[band]
                for col_i, label in enumerate(labels):
                    fit = ols_slope_summary(x, y[:, col_i], null_slope=0.0)
                    map_rows.append(
                        {
                            "predictor": pred,
                            "representation": rep,
                            "band": band,
                            "target": label,
                            **fit,
                            "window_start_s": win[0],
                            "window_end_s": win[1],
                        }
                    )
                cl_df = permutation_covariate_cluster_table(
                    y,
                    x,
                    adjacency=adj,
                    space_labels=labels,
                    null_slope=0.0,
                    cluster_forming_p=const.CLUSTER_FORMING_ALPHA,
                    n_permutations=inputs.n_permutations,
                    random_state=int(seed_seq.spawn(1)[0].generate_state(1)[0]),
                )
                cl_df["roi_tags"] = roi_tags(cl_df["regions"])
                head = {
                    "predictor": pred,
                    "representation": rep,
                    "band": band,
                    "window_start_s": win[0],
                    "window_end_s": win[1],
                }
                cl_rows += [{**head, **r} for r in cl_df.to_dict("records")]
    if not map_rows:
        return pd.DataFrame(), pd.DataFrame()
    clusters_df = cluster_p_adjust(pd.DataFrame(cl_rows), ["band"], ["predictor", "representation"])
    maps_df = grouped_p_adjust(
        pd.DataFrame(map_rows), ["predictor", "representation", "band"], q_col="q_fdr"
    )
    maps_df = attach_cluster_p(
        maps_df, clusters_df, "target", ["predictor", "representation", "band"]
    )
    return maps_df, clusters_df


def _predictor_profile_rows(
    subjects: Sequence[str],
    fit_configuration: str,
    measure: str,
    values: np.ndarray,
    boundary_hits: int = 0,
) -> list[dict[str, Any]]:
    """Build tidy participant profile rows for one behavioural predictor."""
    return [
        {
            "subject": sub,
            "fit_configuration": fit_configuration,
            "measure_kind": "predictor",
            "measure": measure,
            "value": float(val),
            "band": "",
            "component": pd.NA,
            "source_label": "",
            "available": bool(np.isfinite(val)),
            "unavailable_reason": "" if np.isfinite(val) else "missing_predictor",
            "n_urgency_boundary_hits": boundary_hits,
        }
        for sub, val in zip(subjects, values, strict=True)
    ]


def _target_profile_rows(
    subjects: Sequence[str], targets: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Build tidy participant profile rows for the four neural targets U, T, K, S."""
    return [
        {
            "subject": sub,
            "fit_configuration": "original",
            "measure_kind": "target",
            "measure": tgt,
            "value": float(val),
            "band": info["band"],
            "component": info["component"],
            "source_label": info["source_label"],
            "available": bool(info["available"]),
            "unavailable_reason": info["reason"],
            "n_urgency_boundary_hits": 0,
        }
        for tgt, info in targets.items()
        for sub, val in zip(subjects, info["values"], strict=True)
    ]


def individual_diffs_tables(
    profile_beh: pd.DataFrame,
    ssm_fits: Mapping[str, pd.DataFrame],
    ssm_expanded: Mapping[str, pd.DataFrame] | None,
    naming_df: pd.DataFrame,
    decision_projections: Mapping[str, Mapping[str, Any]],
    run_baselines: Mapping[str, Any] | None,
    kernel_drops: pd.DataFrame | None,
    bands: Sequence[str],
    inputs: IndividualDiffsInputs,
) -> dict[str, pd.DataFrame]:
    """Assemble participant profiles, 12-slot confirmatory OLS, and covariate-cluster maps."""
    beh_idx = profile_beh.set_index("subject").reindex(list(inputs.subjects))
    rate_orig, hits_orig = _urgency_rates(inputs.subjects, ssm_fits)
    predictors_orig = {
        "mean_dt_ms": pd.to_numeric(beh_idx["mean_dt_ms"], errors="coerce").to_numpy(dtype=float),
        "sat_adjustment_ms": pd.to_numeric(beh_idx["sat_adjustment_ms"], errors="coerce").to_numpy(
            dtype=float
        ),
        "urgency_rate": rate_orig,
    }
    targets, baseline_maps = _assemble_targets(
        naming_df, decision_projections, run_baselines, kernel_drops, inputs
    )
    profile_rows: list[dict[str, Any]] = []
    for pred, vals in predictors_orig.items():
        hits = hits_orig if pred == "urgency_rate" else 0
        profile_rows += _predictor_profile_rows(inputs.subjects, "original", pred, vals, hits)
    profile_rows += _target_profile_rows(inputs.subjects, targets)

    orig_df = _confirmatory_rows_for_config("original", predictors_orig, targets, inputs.subjects)
    conf_parts = [orig_df]
    if ssm_expanded:
        exp_cfg = const.INDIVIDUAL_DIFFS_EXPANDED_CONFIG
        rate_exp, hits_exp = _urgency_rates(inputs.subjects, ssm_expanded, configuration=exp_cfg)
        profile_rows += _predictor_profile_rows(
            inputs.subjects, exp_cfg, "urgency_rate", rate_exp, hits_exp
        )
        reused = {
            (str(r["predictor"]), str(r["target"])): r
            for r in orig_df.to_dict("records")
            if r["predictor"] != "urgency_rate"
        }
        exp_preds = {**predictors_orig, "urgency_rate": rate_exp}
        conf_parts.append(
            _confirmatory_rows_for_config(
                exp_cfg, exp_preds, targets, inputs.subjects, reused_rows=reused
            )
        )

    profile_df = pd.DataFrame(profile_rows)
    if "component" in profile_df:
        profile_df["component"] = profile_df["component"].astype("Int64")
    conf_df = pd.concat(conf_parts, ignore_index=True)
    if "component" in conf_df:
        conf_df["component"] = conf_df["component"].astype("Int64")
    maps_df, clusters_df = _responder_map_tables(
        predictors_orig, baseline_maps, kernel_drops, bands, inputs
    )
    return {
        "individual_neural_profile": profile_df,
        "confirmatory_correlations": conf_df,
        "regional_pretrial_correlations": maps_df,
        "regional_pretrial_clusters": clusters_df,
    }


__all__ = [
    "IndividualDiffsInputs",
    "individual_diffs_tables",
]
