"""Whole-cortex regional power analyses: tonic baselines, feedback responses, and pre-press DT."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import cluster_p_adjust, grouped_p_adjust, project_basis, window_mask
import numpy as np
import pandas as pd
from scipy import stats

from meg_tokens.analysis.lateralization import cluster_rows, pc_alignment_table, roi_columns
from meg_tokens.analysis.state_space_stats import block_order_adjusted_summary, fit_log_dt_slope
from meg_tokens.behavior.math.inference import within_participant_ci95
from meg_tokens.behavior.math.probability import TOTAL_TOKENS, decisive_token_index
from meg_tokens.behavior.schema import parse_token_directions
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name

Arr, DF, Map = np.ndarray, pd.DataFrame, Mapping[str, Any]
_TOL, _OKS = const.WINDOW_TOL_S, ("mean", "ci95_low", "ci95_high", "t", "p")
_DEC_KEYS = (
    (False, "error_minus_correct_unadjusted"),
    (False, "error_minus_correct_adjusted"),
    (True, "error_minus_correct_adjusted"),
)
_ROI_GROUPS = {**const.PLANNED_ROI_STEMS, "operculum_control": const.OPERCULUM_CONTROL_STEMS}
_ROI_MAP = {st: nm for nm, sts in _ROI_GROUPS.items() for st in sts}


def rois_360(sources: Sequence[str], *, frontal_theta: bool = False) -> dict[str, Arr]:
    """Bilateral 360-parcel indices for planned cortical regions plus operculum control."""
    stems = [s.split("_")[1] for s in sources]
    out = {
        **roi_columns(stems),
        "operculum_control": np.flatnonzero(np.isin(stems, const.OPERCULUM_CONTROL_STEMS)),
    }
    return (
        {"frontal_theta": np.flatnonzero(np.isin(stems, const.FRONTAL_THETA_ROI_STEMS)), **out}
        if frontal_theta
        else out
    )


def _nm(arr: Arr, axis: int) -> Arr:
    cnt = np.isfinite(arr).sum(axis=axis)
    return np.nansum(arr, axis=axis) / np.where(cnt > 0, cnt, np.nan)


def _fdr(df: DF, g: Sequence[str] = (), p: str = "p", q: str = "q_fdr") -> DF:
    return grouped_p_adjust(df, g, p_col=p, q_col=q)


def _vci(arr: Arr) -> tuple[Arr, ...]:
    n = np.isfinite(arr).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean, sd = _nm(arr, 0), np.nanstd(arr, axis=0, ddof=1)
        tc = stats.t.ppf(0.975, np.where(n > 1, n - 1, np.nan))
        half = tc * sd / np.sqrt(np.where(n > 1, n, np.nan))
    return n.astype(int), mean, mean - half, mean + half, sd


def _ols_beta(y: Arr, x: Arr, *, min_grp: int = 0) -> Arr:
    is_2d, x2 = y.ndim == 2, x[:, None] if x.ndim == 1 else x
    y3, x_ok = (y[:, None, :] if is_2d else y), np.isfinite(x2).all(axis=1)
    des, rk = np.column_stack([np.ones(len(x2)), x2]), np.linalg.matrix_rank

    def _sol(m: Arr, tgt: Arr) -> Arr:
        n, d = int(m.sum()), des[m]
        bad_g = min_grp and min(int((x2[m, 0] == 0).sum()), int((x2[m, 0] == 1).sum())) < min_grp
        if n <= d.shape[1] + 1 or bad_g or rk(d) == rk(np.delete(d, 1, axis=1)):
            return np.full(tgt.shape[1:], np.nan)
        return np.linalg.lstsq(d, tgt.reshape(n, -1), rcond=None)[0][1].reshape(tgt.shape[1:])

    fin = x_ok & np.isfinite(y3).all(axis=(1, 2))
    if fin.sum() == x_ok.sum():
        out = _sol(fin, y3[fin])
    else:
        rows = [
            _sol(m := x_ok & np.isfinite(y3[:, t]).all(1), y3[m, t]) for t in range(y3.shape[1])
        ]
        out = np.stack(rows)
    return out[0] if is_2d else out


def _attach_cl(df: DF, cl: DF, keys: list[str], col: str) -> DF:
    out = df.assign(cluster_p=np.nan, cluster_q_fdr=np.nan)
    if cl.empty or not cl["cluster_idx"].gt(0).any():
        return out
    hit = cl.loc[cl["cluster_idx"] > 0, [*keys, "regions", "p_cluster", "q_fdr"]].copy()
    hit[col] = hit.pop("regions").str.split(";")
    hit = hit.explode(col).sort_values("p_cluster").drop_duplicates([*keys, col])
    m = out[[*keys, col]].merge(hit, on=[*keys, col], how="left")
    out[["cluster_p", "cluster_q_fdr"]] = m[["p_cluster", "q_fdr"]].to_numpy()
    return out


def _stats_df(arr: Arr, names, pfx: dict, mcol: str, ncol: str, ci=True, fdr=False) -> DF:
    n, mean, lo, hi, sd = _vci(arr)
    with np.errstate(invalid="ignore", divide="ignore"):
        res = stats.ttest_1samp(arr, 0.0, axis=0, nan_policy="omit")
        dz = np.where(sd > 0, mean / sd, np.nan)
    d: dict[str, Any] = {**pfx, ncol: list(names)}
    d.update({"n_subjects": n, mcol: mean, "ci95_low": lo, "ci95_high": hi} if ci else {mcol: mean})
    d.update(t=np.asarray(res.statistic, float), p=np.asarray(res.pvalue, float))
    if ci:
        d["cohens_dz"] = dz
    df = DF(d)
    return _fdr(df) if fdr else df


def _curve_df(arr: Arr, times: Arr, pfx: dict, mcol: str) -> DF:
    n, mean, lo, hi, _ = _vci(arr)
    d = {**pfx, "time_s": times, "n_subjects": n, mcol: mean, "ci95_low": lo, "ci95_high": hi}
    return DF(d)


def _st_cl(by_band: Map, times: Arr, extra: dict, mcol: str, sources, adj, seq, n_jobs: int) -> DF:
    kw, rows = {"adjacency": adj, "space_labels": sources}, []
    for b, a in by_band.items():
        rows += cluster_rows(a, times, {"band": b, **extra}, seq, n_jobs, **kw)
    df = DF(rows).rename(columns={"mean_diff": mcol})
    return cluster_p_adjust(df, ["band"]) if not df.empty else df


def tonic_baseline_tables(
    run_baselines: Map,
    components: Mapping[str, Arr],
    sources_by_band: Mapping[str, Sequence[str]],
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    first_condition: Mapping[str, str],
    adj_360: Any,
    seed: int = const.TONIC_SEED,
    n_jobs: int = 1,
) -> dict[str, DF]:
    """Run-level tonic Fast - Slow log10(B_run) on regions, ROIs, and replicated PCs."""
    b_lin = np.asarray(run_baselines["b_run_linear"], float)
    log_b = np.where(b_lin > 0, np.log10(np.where(b_lin > 0, b_lin, 1.0)), np.nan)
    sub_a = np.asarray(run_baselines["subject"], str)
    cond_a = np.asarray(run_baselines["condition"], str)
    n_go = np.asarray(run_baselines["n_go_trials"], int)
    bands = [str(b) for b in run_baselines["bands"]]
    sources = [str(s) for s in run_baselines["sources"]]
    src_pos, rois = index_by_name(sources), rois_360(sources)
    seq, n_below = np.random.SeedSequence(seed), int((n_go < const.RUN_BASELINE_MIN_TRIALS).sum())
    cl_r, reg_f, roi_f, pc_f, sub_f = ([] for _ in range(5))

    def _eval(y, splits, targets, pfx, tcol, mcol, add_rmap=False, stype=None):
        n_s, n_f, subs = len(splits), y.shape[1], [s for s, _, _ in splits]
        diffs, w_sd, w_pair = (np.full((n_s, n_f), np.nan) for _ in range(3))
        for i, (_, fi, si) in enumerate(splits):
            f, sl, df = y[fi], y[si], max(len(fi) - 1, 0) + max(len(si) - 1, 0)
            diffs[i] = f.mean(0) - sl.mean(0)
            if df > 0:
                ss = ((f - f.mean(0)) ** 2).sum(0) + ((sl - sl.mean(0)) ** 2).sum(0)
                w_sd[i] = np.sqrt(ss / df)
            ps = []
            for g in (f, sl):
                ps += [np.abs(g[a] - g[b]) for a in range(len(g)) for b in range(a + 1, len(g))]
            if ps:
                w_pair[i] = np.mean(ps, axis=0)
        excess, p_perm = np.abs(diffs) - w_pair, np.full(n_f, np.nan)
        if n_s >= 2:
            n_p, rng = const.CLUSTER_N_PERMUTATIONS, np.random.default_rng(seq.spawn(1)[0])
            s1, s2 = np.zeros((n_p, n_f)), np.zeros((n_p, n_f))
            for _, fi, si in splits:
                w = np.r_[np.full(len(fi), 1.0 / len(fi)), np.full(len(si), -1.0 / len(si))]
                d = rng.permuted(np.broadcast_to(w, (n_p, w.size)), axis=1) @ y[np.r_[fi, si]]
                s1, s2 = s1 + d, s2 + d * d
            with np.errstate(divide="ignore", invalid="ignore"):
                mp, vp = s1 / n_s, np.maximum((s2 - n_s * (s1 / n_s) ** 2) / (n_s - 1), 0.0)
                tp = np.where(vp > 0, mp / np.sqrt(vp / n_s), np.where(mp == 0, 0.0, np.inf))
                to = _nm(diffs, 0) / (np.nanstd(diffs, 0, ddof=1) / np.sqrt(n_s))
            hits = np.sum(np.abs(tp) >= np.abs(to) - 1e-12, axis=0)
            p_perm = np.where(np.isfinite(to), (1.0 + hits) / (n_p + 1.0), np.nan)
        df = _stats_df(diffs, targets, pfx, mcol, tcol).rename(
            columns={"t": "t_paired", "p": "p_paired"}
        )
        if add_rmap:
            rgs = [_ROI_MAP.get(str(t).split("_")[1], "") for t in targets]
            df.insert(df.columns.get_loc(tcol) + 1, "roi_group", rgs)
        with np.errstate(invalid="ignore", divide="ignore"):
            ex_t = stats.ttest_1samp(excess, 0.0, 0, "omit", alternative="greater")
        ord_df = DF(
            [block_order_adjusted_summary(diffs[:, j], subs, first_condition) for j in range(n_f)]
        )
        df["p_run_perm"], df["mean_within_speed_sd"] = p_perm, _nm(w_sd, 0)
        df["mean_abs_diff_minus_within_pair"] = _nm(excess, 0)
        df["p_exceeds_within"] = np.asarray(ex_t.pvalue, float)
        for k in _OKS:
            df[f"order_adj_{k}"] = ord_df[k].to_numpy(float)
        if stype is not None:
            fc = [first_condition[s] for s in subs]
            sd = {"band": pfx["band"], "target_type": stype, "filter_mode": pfx["filter_mode"]}
            sd.update(target=np.repeat([str(t) for t in targets], n_s), subject=np.tile(subs, n_f))
            sd.update(first_condition=np.tile(fc, n_f), diff=diffs.T.ravel())
            sd.update(within_speed_sd=w_sd.T.ravel(), within_pair_diff=w_pair.T.ravel())
            sd["abs_diff_minus_within_pair"] = excess.T.ravel()
            sub_f.append(DF(sd))
        return diffs, df

    def _adj(frames, gcols):
        if not frames:
            return DF()
        df = _fdr(pd.concat(frames, ignore_index=True), gcols, p="p_run_perm", q="q_fdr")
        return _fdr(df, gcols, p="order_adj_p", q="order_adj_q_fdr")

    kw = {"adjacency": adj_360, "space_labels": sources}
    for mode, min_go in (("all_runs", 0), ("min_10_go_trials", const.RUN_BASELINE_MIN_TRIALS)):
        keep = np.isin(cond_a, const.TASK_CONDITIONS) & (n_go >= min_go)
        splits = []
        for s in dict.fromkeys(sub_a[keep]):
            fi = np.flatnonzero(keep & (sub_a == s) & (cond_a == const.FAST_CONDITION))
            si = np.flatnonzero(keep & (sub_a == s) & (cond_a == const.SLOW_CONDITION))
            if fi.size and si.size:
                splits.append((s, fi, si))
        for b_i, band in enumerate(bands):
            pfx = {"band": band, "filter_mode": mode}
            pfx.update(n_runs_total=int(keep.sum()), n_runs_below_10=n_below)
            y_reg = log_b[:, b_i, :]
            diffs, rr = _eval(y_reg, splits, sources, pfx, "target", "mean_diff_log10", True)
            reg_f.append(rr)
            cl_r += cluster_rows(
                diffs, None, {"band": band, "filter_mode": mode}, seq, n_jobs, **kw
            )
            y_roi = np.column_stack([_nm(y_reg[:, c], 1) for c in rois.values()])
            _, rf = _eval(
                y_roi, splits, list(rois), pfx, "roi_group", "mean_diff_log10", False, "roi"
            )
            roi_f.append(rf)
            if comps := list(replicated.get(band, ())):
                idx = [src_pos[str(s)] for s in sources_by_band[band]]
                sg = np.array([display_signs.get((band, c), 1.0) for c in comps])
                w_pc = np.asarray(components[band], float)[[c - 1 for c in comps]]
                y_pc = project_basis(10.0 * y_reg[:, idx], w_pc, np.zeros(len(idx))) * sg
                _, pf = _eval(y_pc, splits, comps, pfx, "component", "mean_diff_db", False, "pc")
                pc_f.append(pf)
    cl = DF(cl_r).rename(columns={"mean_diff": "mean_diff_log10"})
    cl = cluster_p_adjust(cl, ["band"], ["filter_mode"]) if not cl.empty else cl
    regs = _attach_cl(_adj(reg_f, ["band", "filter_mode"]), cl, ["band", "filter_mode"], "target")
    subs_df = pd.concat(sub_f, ignore_index=True) if sub_f else DF()
    rois_df, pcs_df = _adj(roi_f, ["band", "filter_mode"]), _adj(pc_f, ["filter_mode"])
    return {"clusters": cl, "regions": regs, "rois": rois_df, "pcs": pcs_df, "subjects": subs_df}


def subject_feedback_prep(
    trials: DF, times: Arr, sentinels: Mapping[str, Arr], spd: Arr, *, shift_s: float = 0.0
) -> dict[str, Any]:
    """Trial masks, EOG covariates, and sentinel scalars/betas on the feedback lock."""
    w_cv = window_mask(times, const.FEEDBACK_CURVE_WINDOW_S, tol=_TOL)
    w_cl = window_mask(times, const.FEEDBACK_CLUSTER_WINDOW_S, tol=_TOL)
    w_sc = window_mask(times, const.FEEDBACK_SCALAR_WINDOW_S, tol=_TOL)
    eog = np.column_stack([np.sqrt(_nm(sentinels[k][:, w_cl] ** 2, 1)) for k in ("veog", "heog")])
    cond_ok = trials["condition"].isin(const.TASK_CONDITIONS).to_numpy(bool)
    el = trials.eval(const.ELIGIBLE_QUERY).to_numpy(bool) & cond_ok
    el = el & trials["isCorrect"].notna().to_numpy(bool)
    is_err = (~trials["isCorrect"].fillna(True).astype(bool)).to_numpy(bool)
    err_el = el & is_err & (trials["dt_ms"].to_numpy(float) > 0) & np.isfinite(spd)
    x6_b = is_err[el].astype(float)[:, None]
    ldt = np.log(trials.loc[err_el, "dt_ms"].to_numpy(float) / 1000.0)
    is_f = trials.loc[err_el, "condition"].eq(const.FAST_CONDITION).to_numpy(float)
    x2_b = np.column_stack([spd[err_el], ldt, is_f])
    eog_sc = [np.sqrt(_nm(sentinels[k][:, w_sc] ** 2, 1)) for k in ("veog", "heog")]
    rim_sc = [_nm(sentinels[k][:, w_sc], 1) for k in ("rim_65_100", "rim_110_140")]
    y_s = np.column_stack([*eog_sc, *rim_sc])
    sent_b = {"beta_spd": _ols_beta(y_s[err_el], x2_b)}
    if not shift_s:
        sent_b["error_minus_correct"] = _ols_beta(y_s[el], x6_b)
    x6_e, x2_e = np.column_stack([x6_b, eog[el]]), np.column_stack([x2_b, eog[err_el]])
    out = {"w_cv": w_cv, "t_cv": times[w_cv], "el": el, "err_el": err_el, "shift_s": float(shift_s)}
    out.update(el_err=el & is_err, el_cor=el & ~is_err, x6_base=x6_b, x6_eog=x6_e)
    out.update(x2_base=x2_b, x2_eog=x2_e, sentinels=sent_b)
    return out


def subject_feedback_band(
    power: Arr,
    prep: Map,
    rois_fb: Mapping[str, Arr],
    basis: tuple[Arr, Arr, Sequence[int]] | None = None,
) -> dict[str, Arr]:
    """One participant and band's feedback OLS betas, ROI curves, and Error/Correct PCs."""
    p_cv, t_cv, el, err_el = power[:, :, prep["w_cv"]], prep["t_cv"], prep["el"], prep["err_el"]
    w_cl = window_mask(t_cv, const.FEEDBACK_CLUSTER_WINDOW_S, tol=_TOL)
    p_cl = np.swapaxes(p_cv[:, :, w_cl], 1, 2)
    roi_cv = np.stack([_nm(p_cv[:, c], 1) for c in rois_fb.values()], axis=-1)
    out = {
        "x2_adj": _ols_beta(p_cl[err_el], prep["x2_eog"]).astype(np.float32),
        "roi_x2_unadj": _ols_beta(roi_cv[err_el], prep["x2_base"]).astype(np.float32),
        "roi_x2_adj": _ols_beta(roi_cv[err_el], prep["x2_eog"]).astype(np.float32),
    }
    if not prep["shift_s"]:
        out["x6_adj"] = _ols_beta(p_cl[el], prep["x6_eog"]).astype(np.float32)
        out["roi_x6_unadj"] = _ols_beta(roi_cv[el], prep["x6_base"]).astype(np.float32)
        out["roi_x6_adj"] = _ols_beta(roi_cv[el], prep["x6_eog"]).astype(np.float32)
        if basis is not None:
            comp, mean, idx = basis
            emp = np.full((t_cv.size, len(idx)), np.nan)
            ms = [
                _nm(p_cv[m], 0).T[:, idx] if m.any() else emp
                for m in (prep["el_err"], prep["el_cor"])
            ]
            out["pc_ec"] = project_basis(np.stack(ms), comp, mean).astype(np.float32)
    return out


def feedback_tables(
    by_band: Mapping[str, Mapping[str, Arr]],
    sentinels: Mapping[str, Arr],
    t_cv: Arr,
    sources: Sequence[str],
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    adj_360: Any,
    stream: str,
    seed: int = const.FEEDBACK_SEED,
    n_jobs: int = 1,
    *,
    shift_s: float = 0.0,
) -> dict[str, DF]:
    """Feedback PCs, 360-region EOG-adjusted clusters/maps, planned ROIs, PC corr, sentinels."""
    seq = np.random.SeedSequence(seed)
    cl_m = window_mask(t_cv, const.FEEDBACK_CLUSTER_WINDOW_S, tol=_TOL)
    sc_m = window_mask(t_cv, const.FEEDBACK_SCALAR_WINDOW_S, tol=_TOL)
    t_cl, rois_fb = t_cv[cl_m], list(rois_360(sources, frontal_theta=True))
    sc_cl = window_mask(t_cl, const.FEEDBACK_SCALAR_WINDOW_S, tol=_TOL)
    win_s = "{:.2f}_{:.2f}s".format(*const.FEEDBACK_SCALAR_WINDOW_S)
    tests = [("beta_spd", "x2", "mean_beta_spd", "regional_error_surprise_spd_clusters")]
    if not shift_s:
        tests.insert(
            0, ("error_minus_correct", "x6", "mean_diff_db", "regional_error_vs_correct_clusters")
        )
    out, map_f, roi_f, cv_f = {}, [], [], []
    for tn, k, cl_col, tk in tests:
        b_arr = {b: d[f"{k}_adj"] for b, d in by_band.items()}
        cl_df = _st_cl(b_arr, t_cl, {"eog_adjusted": True}, cl_col, sources, adj_360, seq, n_jobs)
        out[tk] = cl_df
        for band, d in by_band.items():
            mp = {"band": band, "test_name": tn, "eog_adjusted": True, "window_s": win_s}
            m_df = _stats_df(
                _nm(d[f"{k}_adj"][:, sc_cl, :], 1),
                sources,
                mp,
                "mean_val",
                "region_name",
                False,
                True,
            )
            map_f.append(_attach_cl(m_df, cl_df, ["band"], "region_name"))
            for ea, sf in ((False, "unadj"), (True, "adj")):
                arr, pfx = d[f"roi_{k}_{sf}"], {"band": band, "test_name": tn, "eog_adjusted": ea}
                rp = {**pfx, "window_s": win_s}
                roi_f.append(
                    _stats_df(_nm(arr[:, sc_m, :], 1), rois_fb, rp, "mean_val", "roi_group")
                )
                for j, r in enumerate(rois_fb):
                    cv_f.append(_curve_df(arr[..., j], t_cv, {**pfx, "roi_group": r}, "mean_val"))
    out["regional_feedback_maps"] = pd.concat(map_f, ignore_index=True)
    out["planned_roi_feedback_summary"] = _fdr(
        pd.concat(roi_f, ignore_index=True), ["test_name", "eog_adjusted"]
    )
    out["planned_roi_feedback_curves"] = pd.concat(cv_f, ignore_index=True)
    sent_f = []
    for tn, a in sentinels.items():
        sp = {"stream": stream, "window_s": win_s, "test_name": tn}
        sent_f.append(_stats_df(a, const.SENTINEL_NAMES, sp, "mean_val", "sentinel"))
    out["sentinel_feedback_summary"] = _fdr(pd.concat(sent_f, ignore_index=True), ["test_name"])
    if not shift_s:
        pc_cl, pc_cv, pc_diff = [], [], {}
        for band, comps in replicated.items():
            ec = by_band[band]["pc_ec"]
            pc_diff["error_minus_correct", band] = (ec[:, 0] - ec[:, 1])[:, cl_m, :]
            for comp in comps:
                s_ec = display_signs.get((band, comp), 1.0) * ec[..., comp - 1]
                diff, w_ci = s_ec[:, 0] - s_ec[:, 1], within_participant_ci95(s_ec)
                cp = {"band": band, "component": comp, "contrast": "error_minus_correct"}
                pc_cl += cluster_rows(diff[:, cl_m], t_cl, cp, seq, n_jobs)
                nan_w = np.full(t_cv.size, np.nan)
                tri = (
                    ("error", s_ec[:, 0], w_ci[0]),
                    ("correct", s_ec[:, 1], w_ci[1]),
                    ("error_minus_correct", diff, nan_w),
                )
                for lbl, a, w in tri:
                    cvp = {"band": band, "component": comp, "condition_label": lbl}
                    pc_cv.append(_curve_df(a, t_cv, cvp, "mean_score").assign(within_ci95_half=w))
        pc_df = DF(pc_cl)
        out["pc_error_vs_correct_clusters"] = (
            cluster_p_adjust(pc_df, ["band", "component"]) if not pc_df.empty else pc_df
        )
        out["pc_error_vs_correct_curves"] = pd.concat(pc_cv, ignore_index=True) if pc_cv else DF()
        ft = {}
        if "theta" in by_band:
            ft["error_minus_correct", "theta", "frontal_theta"] = by_band["theta"]["roi_x6_unadj"][
                :, cl_m, 0
            ]
        al = pc_alignment_table(ft, pc_diff, replicated, display_signs)
        out["frontal_theta_vs_pc_corr"] = al.assign(lock="feedback")
    return out


def subject_prepress_dt_band(power: Arr, times: Arr, meta: DF) -> Arr:
    """One participant and band's pre-press [-1, 0] s log(dt) slope across 360 regions."""
    w = window_mask(times, const.PREPRESS_DT_WINDOW_S, tol=_TOL)
    y = np.swapaxes(power[meta.index][:, :, w], 1, 2)
    ok = np.isfinite(y).all(axis=(1, 2))
    m_ok = meta.iloc[np.flatnonzero(ok)]
    slope = fit_log_dt_slope(
        y[ok].reshape(int(ok.sum()), -1), m_ok, include_speed=True, include_side=True
    )
    return np.asarray(slope, dtype=np.float32).reshape(y.shape[1:])


def prepress_dt_tables(
    by_band: Mapping[str, Arr],
    times: Arr,
    sources: Sequence[str],
    adj_360: Any,
    seed: int = const.PREPRESS_DT_SEED,
    n_jobs: int = 1,
) -> dict[str, DF]:
    """Pre-press [-1, 0] s log(dt) 3D clusters, [-0.5, 0] s ROI/region summary, and ROI curves."""
    seq = np.random.SeedSequence(seed)
    cl = _st_cl(by_band, times, {}, "mean_beta_logdt", sources, adj_360, seq, n_jobs)
    w_sc = window_mask(times, const.LEVEL_WINDOW_S, tol=_TOL)
    win_s, rois = "{:.2f}_{:.2f}s".format(*const.LEVEL_WINDOW_S), rois_360(sources)
    rgs, reg_f, roi_f, cv_f = [_ROI_MAP.get(s.split("_")[1], "") for s in sources], [], [], []
    for band, arr in by_band.items():
        sc = _nm(arr[:, w_sc, :], 1)
        rp = {"band": band, "target_type": "region", "window_s": win_s}
        r_df = _stats_df(sc, sources, rp, "mean_beta_logdt", "target", True, True)
        reg_f.append(_attach_cl(r_df.assign(roi_group=rgs), cl, ["band"], "target"))
        o_sc = np.column_stack([_nm(sc[:, c], 1) for c in rois.values()])
        op = {"band": band, "target_type": "roi", "window_s": win_s}
        roi_f.append(_stats_df(o_sc, list(rois), op, "mean_beta_logdt", "target"))
        for r, c in rois.items():
            cv_f.append(
                _curve_df(
                    _nm(arr[..., c], -1), times, {"band": band, "roi_group": r}, "mean_beta_logdt"
                )
            )
    roi_df = _fdr(pd.concat(roi_f, ignore_index=True))
    roi_df = roi_df.assign(roi_group=lambda d: d["target"], cluster_p=np.nan, cluster_q_fdr=np.nan)
    cols = (
        "band target target_type roi_group window_s n_subjects mean_beta_logdt "
        "ci95_low ci95_high t p q_fdr cohens_dz cluster_p cluster_q_fdr"
    ).split()
    summary = pd.concat([roi_df[cols], *(f[cols] for f in reg_f)], ignore_index=True)
    return {"clusters": cl, "summary": summary, "roi_curves": pd.concat(cv_f, ignore_index=True)}


def _retime(arr_nt: Arr, dec_t: Arr, delta_t: Arr, t_dec: Arr) -> Arr:
    step, t_in = float(np.median(np.diff(dec_t))), t_dec[None, :] + delta_t[:, None]
    ok = (t_in >= dec_t[0] - _TOL) & (t_in <= dec_t[-1] + _TOL)
    idx = np.clip(np.rint((t_in - dec_t[0]) / step).astype(int), 0, dec_t.size - 1)
    out = arr_nt[np.arange(len(delta_t))[:, None], idx]
    return np.where(ok if arr_nt.ndim == 2 else ok[..., None], out, np.nan)


def subject_decisive_prep(
    trials: DF, dec_times: Arr, sentinels: Mapping[str, Arr], slow_beh_by_run: Mapping[int, DF]
) -> dict[str, Any]:
    """Join Stage 1 slow ``tTime``/``tEnterTarget`` and build decisive-token unsettled-Slow designs."""
    t0, t1 = const.DECISIVE_TOKEN_WINDOW_S
    t_dec = np.round(np.arange(t0, t1 + 1e-9, 0.01), 6)
    w_post = window_mask(t_dec, const.DECISIVE_TOKEN_SCALAR_WINDOW_S, tol=_TOL)
    lookup = {}
    for run, tbl in slow_beh_by_run.items():
        for r in tbl[["nTrialIndex", "tTime", "tEnterTarget"]].itertuples(index=False):
            lookup[run, int(r.nTrialIndex)] = (r.tTime, float(r.tEnterTarget))
    slow = (
        trials.eval(const.ELIGIBLE_QUERY).to_numpy(bool)
        & trials["condition"].eq(const.SLOW_CONDITION).to_numpy(bool)
        & trials["design_time_alignment_valid"].astype(bool).to_numpy(bool)
        & (~trials["token_log_short"].astype(bool)).to_numpy(bool)
        & trials["isCorrect"].notna().to_numpy(bool)
        & (trials["dt_ms"].to_numpy(float) > 0)
        & trials["spd"].notna().to_numpy(bool)
    )
    rows, deltas, settled = [], [], 0
    for i in np.flatnonzero(slow):
        row = trials.iloc[i]
        key = (int(row["run"]), int(row["nTrialIndex"]))
        if key not in lookup or len(lookup[key][0]) != TOTAL_TOKENS:
            continue
        t_time, t_enter = lookup[key]
        k_dec = decisive_token_index(parse_token_directions(str(row["token_directions"])))
        dt_dec = (float(t_time[k_dec - 1]) - t_enter) / 1000.0
        if dt_dec <= 0.0:
            settled += 1
        else:
            rows.append(i)
            deltas.append(dt_dec)
    ra, da = np.asarray(rows, int), np.asarray(deltas, float)
    base = {
        "t_dec": t_dec,
        "w_post": w_post,
        "rows": ra,
        "delta_t": da,
        "settled_excluded": settled,
    }
    if not ra.size:
        return {**base, "usable": False, "n_err": 0, "n_cor": 0}
    sub_tr = trials.iloc[ra]
    is_err = (~sub_tr["isCorrect"].astype(bool)).to_numpy(float)
    eog_l = [
        np.sqrt(_nm(_retime(sentinels[k][ra], dec_times, da, t_dec)[:, w_post] ** 2, 1))
        for k in ("veog", "heog")
    ]
    eog = np.column_stack(eog_l)
    ok_post = np.isfinite(eog).all(axis=1)
    n_err, n_cor = int(((is_err == 1) & ok_post).sum()), int(((is_err == 0) & ok_post).sum())
    ldt = np.log(sub_tr["dt_ms"].to_numpy(float) / 1000.0)
    x_cov = np.column_stack([is_err, sub_tr["spd"].to_numpy(float), ldt])
    des = dict(zip(_DEC_KEYS, (is_err[:, None], x_cov, np.column_stack([x_cov, eog])), strict=True))
    usable = min(n_err, n_cor) >= const.DECISIVE_TOKEN_MIN_TRIALS
    return {**base, "usable": usable, "n_err": n_err, "n_cor": n_cor, "designs": des}


def subject_decisive_band(
    power: Arr, dec_times: Arr, prep: Map, rois: Mapping[str, Arr]
) -> dict[str, Any]:
    """One participant and band's decisive-token Slow-error 3D betas, maps, and ROI curves."""
    t_dec, w_post, m = prep["t_dec"], prep["w_post"], const.DECISIVE_TOKEN_MIN_TRIALS
    if not prep["usable"]:
        rc = {k: np.full((t_dec.size, len(rois)), np.nan, np.float32) for k in _DEC_KEYS}
        rs = {k: np.full(len(rois), np.nan, np.float32) for k in _DEC_KEYS}
        a3 = np.full((t_dec.size, power.shape[1]), np.nan, np.float32)
        am = np.full(power.shape[1], np.nan, np.float32)
        return {"adj_3d": a3, "adj_map": am, "roi_curves": rc, "roi_scalars": rs}
    p_dec = _retime(np.swapaxes(power[prep["rows"]], 1, 2), dec_times, prep["delta_t"], t_dec)
    roi_dec = np.stack([_nm(p_dec[..., c], -1) for c in rois.values()], axis=-1)
    p_post, roi_post = _nm(p_dec[:, w_post, :], 1), _nm(roi_dec[:, w_post, :], 1)
    x_eog = prep["designs"][True, "error_minus_correct_adjusted"]
    rc = {
        k: _ols_beta(roi_dec, x, min_grp=m).astype(np.float32) for k, x in prep["designs"].items()
    }
    rs = {
        k: _ols_beta(roi_post, x, min_grp=m).astype(np.float32) for k, x in prep["designs"].items()
    }
    a3 = _ols_beta(p_dec, x_eog, min_grp=m).astype(np.float32)
    am = _ols_beta(p_post, x_eog, min_grp=m).astype(np.float32)
    return {"adj_3d": a3, "adj_map": am, "roi_curves": rc, "roi_scalars": rs}


def decisive_token_tables(
    by_band: Mapping[str, Map],
    counts: DF,
    t_dec: Arr,
    sources: Sequence[str],
    adj_360: Any,
    seed: int = const.PREPRESS_DT_SEED + 1,
    n_jobs: int = 1,
) -> dict[str, DF]:
    """Decisive-token Slow-error 3D clusters, [0, +0.5] s maps and ROIs, and ROI curves."""
    inc = counts.loc[counts["usable"]]
    cs = (
        ("mean_unsettled_errors", "n_err"),
        ("mean_unsettled_correct", "n_cor"),
        ("mean_settled_excluded", "settled_excluded"),
    )
    meta_c = {k: (float(inc[c].mean()) if len(inc) else np.nan) for k, c in cs}
    adj_p = {"eog_adjusted": True, "contrast": "error_minus_correct_adjusted"}
    seq, b3d = np.random.SeedSequence(seed), {b: d["adj_3d"] for b, d in by_band.items()}
    cl = _st_cl(b3d, t_dec, {**adj_p, **meta_c}, "mean_diff_db", sources, adj_360, seq, n_jobs)
    win_s = "{:.2f}_{:.2f}s".format(*const.DECISIVE_TOKEN_SCALAR_WINDOW_S)
    rois, map_f, roi_f, cv_f = list(rois_360(sources)), [], [], []
    for band, d in by_band.items():
        mp = {"band": band, **adj_p, "window_s": win_s}
        m_df = _stats_df(d["adj_map"], sources, mp, "mean_diff_db", "region_name", False, True)
        map_f.append(_attach_cl(m_df, cl, ["band"], "region_name"))
        for (ea, ct), sc in d["roi_scalars"].items():
            pfx = {"band": band, "eog_adjusted": ea, "contrast": ct}
            rp = {**pfx, "window_s": win_s, **meta_c}
            roi_f.append(_stats_df(sc, rois, rp, "mean_diff_db", "roi_group"))
            for j, r in enumerate(rois):
                cv_a = d["roi_curves"][ea, ct][..., j]
                cv_f.append(_curve_df(cv_a, t_dec, {**pfx, "roi_group": r}, "mean_diff_db"))
    rois_df = _fdr(pd.concat(roi_f, ignore_index=True), ["eog_adjusted", "contrast"])
    maps_df, cv_df = pd.concat(map_f, ignore_index=True), pd.concat(cv_f, ignore_index=True)
    return {"clusters": cl, "maps": maps_df, "rois": rois_df, "roi_curves": cv_df}


__all__ = [
    "decisive_token_tables",
    "feedback_tables",
    "prepress_dt_tables",
    "rois_360",
    "subject_decisive_band",
    "subject_decisive_prep",
    "subject_feedback_band",
    "subject_feedback_prep",
    "subject_prepress_dt_band",
    "tonic_baseline_tables",
]
