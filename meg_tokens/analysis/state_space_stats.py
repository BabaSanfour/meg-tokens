"""State-space statistics: component naming, time-course tests, decision-time slopes, loadings."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import (
    cluster_p_adjust,
    grouped_p_adjust,
    match_components,
    permutation_cluster_1samp_table,
    window_mask,
)
from coco_pipe.dim_reduction.evaluation import (
    TrajectoryResult,
    permutation_familywise_separation_auc,
)
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from meg_tokens.analysis.lateralization import cluster_rows, fit_log_dt_slope
from meg_tokens.behavior.math.inference import (
    finite_mean,
    one_sample_statistics,
    paired_subject_statistics,
    subject_summary_row,
    t_confidence_interval,
)
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name

SLOPE_TRIAL_QUERY = (
    f"{const.ELIGIBLE_QUERY} and 0 < dt_ms <= {np.finfo(float).max} and condition in "
    f"{list(const.TASK_CONDITIONS)} and trial_class_name in {list(const.TRIAL_CLASSES)} "
    f"and choice_side in {list(const.SIDE_NAMES)}"
)


def summarize_replication(
    cell: str,
    summary_df: pd.DataFrame,
    components_by_band: Mapping[str, np.ndarray],
    sources_by_band: Mapping[str, Sequence[str]],
    *,
    reference_components_by_band: Mapping[str, np.ndarray] | None = None,
    reference_sources_by_band: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Summarize local replication and map each main PC rank to a local loading match."""
    rows: list[dict[str, Any]] = []
    for band in summary_df["band"].drop_duplicates().tolist():
        band_df = summary_df.loc[summary_df["band"] == band].sort_values("component")
        n_top = len(band_df)
        if reference_components_by_band is None:
            m_idx = np.arange(1, n_top + 1, dtype=int)
            m_abs = np.ones(n_top, dtype=float)
            m_sign = np.ones(n_top, dtype=float)
            r_shift = np.zeros(n_top, dtype=int)
        else:
            cell_src = [str(s) for s in sources_by_band[band]]
            ref_src = (
                cell_src
                if reference_sources_by_band is None
                else [str(s) for s in reference_sources_by_band[band]]
            )
            ref_pos = index_by_name(ref_src)
            c_idx = [i for i, name in enumerate(cell_src) if name in ref_pos]
            r_idx = [ref_pos[cell_src[i]] for i in c_idx]
            match = match_components(
                np.asarray(reference_components_by_band[band], dtype=float)[:, r_idx],
                np.asarray(components_by_band[band], dtype=float)[:, c_idx],
                n_reference=n_top,
            )
            m_idx = match["matched_indices"].astype(int) + 1
            m_abs = match["abs_cosines"].astype(float)
            m_sign = match["signs"].astype(float)
            r_shift = match["rank_shifts"].astype(int)
        for pos, row in enumerate(band_df.itertuples(index=False)):
            rows.append(
                {
                    "band": band,
                    "component": int(row.component),
                    "evr": float(row.evr),
                    "pr": float(row.participation_ratio),
                    "sh_med": float(row.split_half_median_abs_cos),
                    "sh_q05": float(row.split_half_q05_abs_cos),
                    "named": bool(row.named),
                    "cell": cell,
                    "matched_idx": int(m_idx[pos]),
                    "matched_abs_cos": float(m_abs[pos]),
                    "rank_shift": int(r_shift[pos]),
                    "matched_sign": float(m_sign[pos]),
                }
            )
    return pd.DataFrame(rows)


def compute_anatomical_loadings(
    cell: str,
    components_by_band: Mapping[str, np.ndarray],
    sources_by_band: Mapping[str, Sequence[str]],
    replicated_components: Mapping[str, Sequence[int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share of each component's squared weights in each Glasser section, and its parcel weights."""
    anat_frames: list[pd.DataFrame] = []
    parcel_frames: list[pd.DataFrame] = []
    for band, comps in replicated_components.items():
        sources = [str(s) for s in sources_by_band[band]]
        sections = [const.GLASSER_SECTION_BY_STEM[s.split("_")[1]] for s in sources]
        for comp in comps:
            w = np.asarray(components_by_band[band], dtype=float)[comp - 1]
            share = pd.Series(w * w / np.sum(w * w), index=sections).groupby(level=0).sum()
            share = share.reindex(list(const.GLASSER_SECTIONS), fill_value=0.0)
            anat_frames.append(
                pd.DataFrame(
                    {
                        "band": band,
                        "component": comp,
                        "region_group": share.index,
                        "weight_sq_share": share.to_numpy(),
                    }
                )
            )
            parcel_frames.append(
                pd.DataFrame(
                    {"cell": cell, "band": band, "component": comp, "source": sources, "weight": w}
                )
            )
    if not anat_frames:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(anat_frames, ignore_index=True), pd.concat(parcel_frames, ignore_index=True)


def _dt_overlap_bins(dt: np.ndarray, is_a: np.ndarray) -> np.ndarray:
    """Equal-count bin (0-based) of each trial in the decision-time range groups a and b share.

    Trials outside that range get -1; tied edges merge bins.
    """
    bins = np.full(dt.size, -1)
    if is_a.any() and (~is_a).any():
        lo = max(dt[is_a].min(), dt[~is_a].min())
        hi = min(dt[is_a].max(), dt[~is_a].max())
        in_overlap = (dt >= lo) & (dt <= hi)
        if hi > lo:
            bins[in_overlap] = pd.qcut(
                dt[in_overlap], const.QUINTILE_COUNT, labels=False, duplicates="drop"
            )
    return bins


def _matched_pairs(
    group: pd.DataFrame, is_a: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Per shared-decision-time bin: trial positions of groups a and b and min(n_a, n_b) >= 1."""
    bins = _dt_overlap_bins(group["dt_ms"].to_numpy(dtype=float), is_a)
    pos = group.index.to_numpy(dtype=int)
    pairs = []
    for b_id in np.unique(bins[bins >= 0]):
        pos_a = pos[(bins == b_id) & is_a]
        pos_b = pos[(bins == b_id) & ~is_a]
        k = min(pos_a.size, pos_b.size)
        if k:
            pairs.append((pos_a, pos_b, k))
    return pairs


def _matched_group_slopes(
    rng: np.random.Generator,
    strata_by_speed: Mapping[str, Sequence[list[tuple[np.ndarray, np.ndarray, int]]]],
    traj: np.ndarray,
    t_win: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Slopes of the mean trajectory of equal draws of groups a and b, per component.

    Each draw takes k trials of each group in every bin of every stratum; slopes are averaged
    over draws, then over speeds. A mean trajectory with a missing sample has no slope (NaN).
    None when a speed has no matched trials.
    """
    slopes_a, slopes_b, n_matched = [], [], 0
    for strata in strata_by_speed.values():
        pairs = [pair for stratum in strata for pair in stratum]
        if not pairs:
            return None
        draws_a, draws_b = [], []
        for _ in range(const.URGENCY_MATCH_DRAWS):
            pos_a = np.concatenate([rng.choice(x, k, replace=False) for x, _, k in pairs])
            pos_b = np.concatenate([rng.choice(y, k, replace=False) for _, y, k in pairs])
            for pos, draws in ((pos_a, draws_a), (pos_b, draws_b)):
                mean_traj = finite_mean(traj[pos], axis=0)
                complete = np.isfinite(mean_traj).all(axis=0)
                slopes = np.polyfit(t_win, np.where(complete, mean_traj, 0.0), 1)[0]
                draws.append(np.where(complete, slopes, np.nan))
        slopes_a.append(np.mean(draws_a, axis=0))
        slopes_b.append(np.mean(draws_b, axis=0))
        n_matched += sum(k for *_, k in pairs)
    return np.mean(slopes_a, axis=0), np.mean(slopes_b, axis=0), n_matched


_SAME_RISE_CONTRASTS: tuple[str, ...] = ("right_minus_left", "easy_minus_misleading")


def _urgency_row(
    cell: str,
    band: str,
    comp: int,
    test_type: str,
    label: str,
    vals_a: Sequence[float] | np.ndarray = (),
    **overrides: Any,
) -> dict[str, Any]:
    pre = {
        "cell": cell,
        "band": band,
        "component": int(comp),
        "test_type": test_type,
        "contrast_or_class": label,
    }
    row = {**pre, **subject_summary_row(vals_a, mean_key="mean_val"), "passed": False}
    row.update(overrides)
    return row


def _urgency_class_rise(
    cell: str,
    enter_class12_by_band: Mapping[str, Mapping[str, Any]],
    replicated_components: Mapping[str, Sequence[int]],
) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    rise_rows: list[dict[str, Any]] = []
    comp_keys: list[tuple[str, int]] = []
    for band, comps in replicated_components.items():
        payload = enter_class12_by_band[band]
        times = np.asarray(payload["times"], dtype=float)
        cond_map = index_by_name(payload["names"])
        cond_idx = [cond_map[c] for c in const.TWELVE_CONDITIONS]
        win = window_mask(times, const.URGENCY_SLOPE_WINDOW_S, tol=const.WINDOW_TOL_S)
        sub_scores = np.asarray(payload["scores"], dtype=float)[:, cond_idx][:, :, win]
        sub_counts = np.asarray(payload["counts"], dtype=int)[:, cond_idx]
        for comp in comps:
            comp_i = int(comp)
            series = sub_scores[..., comp_i - 1].reshape(-1, win.sum()).T
            complete = np.isfinite(series).all(axis=0)
            fitted = np.polyfit(times[win], np.where(complete, series, 0.0), 1)[0]
            slopes = np.where(complete, fitted, np.nan).reshape(sub_counts.shape)
            slopes = np.where(sub_counts >= 1, slopes, np.nan)
            comp_keys.append((band, comp_i))
            rise_rows.extend(
                _urgency_row(cell, band, comp_i, "class_rise", cname, slopes[:, c_pos])
                for c_pos, cname in enumerate(const.TWELVE_CONDITIONS)
            )
    if not rise_rows:
        return pd.DataFrame(), comp_keys
    rise_df = pd.DataFrame(rise_rows)
    mask = rise_df["test_type"] == "class_rise"
    rise_df.loc[mask, "q_fdr"] = grouped_p_adjust(rise_df.loc[mask], q_col="q_fdr")["q_fdr"]
    rise_df["passed"] = np.isfinite(rise_df["q_fdr"]) & (rise_df["q_fdr"] < const.FDR_ALPHA)
    return rise_df, comp_keys


def _urgency_same_rise_slopes(
    enter_subject_records: Iterable[Mapping[str, Any]],
    comp_keys: Sequence[tuple[str, int]],
) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    rngs = {
        label: np.random.default_rng(const.URGENCY_MATCH_SEED) for label in _SAME_RISE_CONTRASTS
    }
    side_query = f"{const.CORRECT_QUERY} and choice_side in {list(const.SIDE_NAMES)}"
    right_code = const.SIDE_CODE_BY_LABEL["right"]
    group_slopes: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {lbl: [] for lbl in rngs}
    nan_pair = (np.full(len(comp_keys), np.nan), np.full(len(comp_keys), np.nan))
    for rec in enter_subject_records:
        trials = rec["trials"].reset_index(drop=True).query(side_query).dropna(subset=["dt_ms"])
        times = np.asarray(rec["times"], dtype=float)
        win = window_mask(times, const.URGENCY_SLOPE_WINDOW_S, tol=const.WINDOW_TOL_S)
        scores = np.asarray(rec["scores"], dtype=float)
        band_pos = index_by_name(rec["bands"])
        traj = np.stack([scores[band_pos[b]][:, win, c - 1] for b, c in comp_keys], axis=-1)
        strata: dict[str, dict[str, list[Any]]] = {label: {} for label in rngs}
        for speed in const.TASK_CONDITIONS:
            in_speed = trials.loc[trials["condition"] == speed]
            em = in_speed.loc[in_speed["trial_class_name"].isin(("easy", "misleading"))]
            is_easy = em["trial_class_name"].eq("easy").to_numpy()
            strata["easy_minus_misleading"][speed] = [_matched_pairs(em, is_easy)]
            strata["right_minus_left"][speed] = [
                _matched_pairs(grp, grp["choice_side"].eq(right_code).to_numpy())
                for grp in (
                    in_speed.loc[in_speed["trial_class_name"] == cls] for cls in const.TRIAL_CLASSES
                )
            ]
        for label, rng in rngs.items():
            res = _matched_group_slopes(rng, strata[label], traj, times[win])
            ok = res is not None and res[2] >= const.URGENCY_MATCH_MIN_TRIALS
            group_slopes[label].append(res[:2] if ok else nan_pair)
    return group_slopes


def evaluate_urgency_gate(
    cell: str,
    enter_class12_by_band: Mapping[str, Mapping[str, Any]],
    enter_subject_records: Iterable[Mapping[str, Any]],
    replicated_components: Mapping[str, Sequence[int]],
) -> pd.DataFrame:
    """Evaluate the pre-press 12-class rise and the decision-time-matched "same rise" step.

    Same rise, on correct trials: Easy - Misleading matched on decision time within each speed
    (sides pooled) and Right - Left within each speed x trial type, 5 bins, equal draws per
    bin. D = largest absolute end of the 90% t interval of the contrast across participants,
    R = |mean of the 12 class slopes|; the step passes if D / R is below the limit on both.
    Slopes are least-squares fits over the window; a series with a missing sample has none.
    """
    rise_df, comp_keys = _urgency_class_rise(cell, enter_class12_by_band, replicated_components)
    if rise_df.empty:
        return rise_df
    group_slopes = _urgency_same_rise_slopes(enter_subject_records, comp_keys)
    extra_rows: list[dict[str, Any]] = []
    for j, (band, comp) in enumerate(comp_keys):
        sub = rise_df.loc[(rise_df["band"] == band) & (rise_df["component"] == comp)]
        means = sub["mean_val"].to_numpy(dtype=float)
        t_vals = np.abs(sub["t"].to_numpy(dtype=float))
        all_sig = bool(len(sub) == len(const.TWELVE_CONDITIONS) and sub["passed"].all())
        same_sign = bool(
            np.all(np.isfinite(means)) and (np.all(means > 0.0) or np.all(means < 0.0))
        )
        rise_pass = all_sig and same_sign
        min_t = float(np.min(t_vals)) if np.all(np.isfinite(t_vals)) else float("nan")
        mean_t = float(np.mean(t_vals)) if np.all(np.isfinite(t_vals)) else float("nan")
        mean_slope = float(np.nanmean(means)) if np.any(np.isfinite(means)) else float("nan")
        kw = {
            "n_subjects": int(sub["n_subjects"].min()),
            "mean_val": mean_slope,
            "passed": rise_pass,
        }
        for tag, stat_val in (("min_abs_t", min_t), ("mean_abs_t", mean_t)):
            extra_rows.append(_urgency_row(cell, band, comp, "rise_summary", tag, t=stat_val, **kw))
        rise = abs(mean_slope)
        for label in _SAME_RISE_CONTRASTS:
            diffs = np.array([a[j] - b[j] for a, b in group_slopes[label]], dtype=float)
            st = one_sample_statistics(diffs)
            lo, hi = t_confidence_interval(diffs, coverage=const.URGENCY_SAME_RISE_COVERAGE)
            d_max = max(abs(lo), abs(hi))
            ratio = d_max / rise if rise > 0.0 else float("nan")
            extra_rows.append(
                {
                    "cell": cell,
                    "band": band,
                    "component": comp,
                    "test_type": "same_rise",
                    "contrast_or_class": label,
                    "n_subjects": int(st["n_subjects"]),
                    "n_subjects_left_out": int(diffs.size - st["n_subjects"]),
                    "mean_val": float(st["mean"]),
                    "ci90_low": lo,
                    "ci90_high": hi,
                    "ci90_max_abs": d_max,
                    "rise_abs_mean_slope": rise,
                    "ci90_max_abs_over_rise": ratio,
                    "passed": bool(
                        np.isfinite(ratio) and ratio < const.URGENCY_SAME_RISE_MAX_RATIO
                    ),
                }
            )
    return pd.concat([rise_df, pd.DataFrame(extra_rows)], ignore_index=True)


def _choice_terms_for_window(
    lock_projs: Mapping[str, Mapping[str, Any]],
    replicated: Mapping[str, Sequence[int]],
    window_s: tuple[float, float],
) -> pd.DataFrame:
    """Test Right minus Left (overall and same-direction errors) over ``window_s``."""
    rows, terms = [], ("choice_rl", "choice_err_ch")
    for band, comps in replicated.items():
        proj = lock_projs[band]
        win = window_mask(proj["times"], window_s, tol=const.WINDOW_TOL_S)
        rl = fit_contrasts(proj["fit_scores"], proj["fit_names"])["right_minus_left"]
        idx = index_by_name(proj["err_ch_names"])
        r_i = [idx[f"{sp}-err-ch_right"] for sp in const.TASK_CONDITION_KEYS]
        l_i = [idx[f"{sp}-err-ch_left"] for sp in const.TASK_CONDITION_KEYS]
        cnt, sc = proj["err_ch_counts"], proj["err_ch_scores"]
        both = (cnt[:, r_i] > 0) & (cnt[:, l_i] > 0)
        ok = np.minimum((cnt[:, r_i] * both).sum(1), (cnt[:, l_i] * both).sum(1))
        denom = np.where(ok >= const.MIN_ERROR_TRIALS_PER_SIDE, both.sum(1), np.nan)[:, None, None]
        err = np.where(both[..., None, None], sc[:, r_i] - sc[:, l_i], 0).sum(1) / denom
        for comp in comps:
            row: dict[str, Any] = {"band": band, "component": comp}
            for term, scores in zip(terms, (rl, err)):
                st = subject_summary_row(
                    scores[:, win, comp - 1].mean(1), mean_key="mean", include_q_fdr=False
                )
                row.update({f"{term}_{k}": v for k, v in st.items()})
            rows.append(row)
    cols = subject_summary_row([], mean_key="mean", include_q_fdr=False)
    out = pd.DataFrame(
        rows, columns=["band", "component", *(f"{t}_{c}" for t in terms for c in cols)]
    )
    for term in terms:
        out = grouped_p_adjust(out, p_col=f"{term}_p", q_col=f"{term}_q_fdr")
        out[f"{term}_pass"] = out[f"{term}_q_fdr"].lt(const.FDR_ALPHA)
    out["choice_err_ch_pass"] &= (out["choice_rl_mean"] * out["choice_err_ch_mean"]).gt(0)
    return out


def evaluate_choice_gate_terms(
    enter: Mapping[str, Mapping[str, Any]], replicated: Mapping[str, Sequence[int]]
) -> pd.DataFrame:
    """Test pre-press Right minus Left, overall and on errors in the same direction."""
    return _choice_terms_for_window(enter, replicated, const.LEVEL_WINDOW_S)


def evaluate_choice_pre_movement_terms(
    enter: Mapping[str, Mapping[str, Any]],
    decision: Mapping[str, Mapping[str, Any]],
    replicated: Mapping[str, Sequence[int]],
    main_choice: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate the choice gate terms over pre-movement windows alongside main pass flags."""
    specs = (
        ("enter", enter, const.PRE_MOVEMENT_WINDOW_S),
        ("decision", decision, const.LEVEL_WINDOW_S),
    )
    frames = []
    for lock, lock_projs, win_s in specs:
        frame = _choice_terms_for_window(lock_projs, replicated, win_s)
        frame.insert(2, "lock", lock)
        frame.insert(3, "window_s", f"{win_s[0]:+.2f},{win_s[1]:+.2f}")
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    main_flags = main_choice[["band", "component", "choice_rl_pass", "choice_err_ch_pass"]].rename(
        columns={
            "choice_rl_pass": "main_choice_rl_pass",
            "choice_err_ch_pass": "main_choice_err_ch_pass",
        }
    )
    merged = combined.merge(main_flags, on=["band", "component"], how="left")
    head = [
        "band",
        "component",
        "lock",
        "window_s",
        "main_choice_rl_pass",
        "main_choice_err_ch_pass",
    ]
    return merged[[*head, *(c for c in merged.columns if c not in head)]]


def compute_display_signs(
    urgency: pd.DataFrame, choice: pd.DataFrame
) -> dict[tuple[str, int], float]:
    """Orient to a qualifying rise, a qualifying Right minus Left, or the mean rise."""
    if urgency.empty:
        return {}
    rise = urgency.query("test_type == 'rise_summary' and contrast_or_class == 'min_abs_t'")
    m = rise.merge(choice, on=["band", "component"], how="left")
    val = m["mean_val"].where(m["passed"] | ~m["choice_rl_pass"].eq(True), m["choice_rl_mean"])
    return dict(zip(zip(m["band"], m["component"]), np.where(val.lt(0), -1.0, 1.0)))


def _component_gate_flags(
    key: tuple[str, int],
    top3: set[str],
    parcels: pd.DataFrame,
    urg: pd.DataFrame,
    choice: pd.DataFrame,
    aligned: pd.Series,
    fitted: pd.DataFrame | None,
    matched: set[tuple[str, int]],
) -> tuple[dict[str, dict[str, bool]], dict[str, float], bool, bool]:
    vis = set(const.GLASSER_VISUAL_SECTIONS)
    order = np.argsort(-np.abs(parcels["weight"].to_numpy()), kind="mergesort")
    stems = parcels["source"].str.split("_").str[1].to_numpy()[order]
    n5 = max(1, int(round(const.INSULA_TOP_FRACTION * len(stems))))
    n10 = max(1, int(round(const.VISUAL_TOP_FRACTION * len(stems))))
    vis_f = bool(vis & top3) or any(const.GLASSER_SECTION_BY_STEM[s] in vis for s in stems[:n10])
    ins_f = bool(set(const.ANTERIOR_INSULA_STEMS) & set(stems[:n5]))
    rise, terms = urg.loc[(*key, "rise_summary", "min_abs_t")], choice.loc[key]
    flags: dict[str, dict[str, bool]] = {
        "urgency": {
            "anat_pass": bool(set(const.URGENCY_GATE_SECTIONS) & top3),
            "urgency_rise_pass": bool(rise["passed"]),
            "urgency_same_pass": bool(urg.loc[(*key, "same_rise"), "passed"].all()),
        },
        "choice": {
            "anat_pass": bool(set(const.CHOICE_GATE_SECTIONS) & top3),
            "choice_rl_pass": bool(terms["choice_rl_pass"]),
            "choice_err_ch_pass": bool(terms["choice_err_ch_pass"]),
            "choice_lateralization_pass": bool(aligned.get(key, False)),
        },
    }
    ranks: dict[str, float] = {"urgency": rise["t"], "choice": abs(terms["choice_rl_t"])}
    if fitted is None:
        flags["evidence"] = {"matched_evidence_pass": key in matched}
    else:
        ev_p = fitted.loc[fitted.index.isin([key])].query("passed")
        flags["evidence"] = {
            f"evidence_{r}_pass": ev_p["regressor"].eq(f"{r}_spatial").any()
            for r in const.EVIDENCE_GATE_MODELS
        }
        ranks["evidence"] = ev_p["cluster_mass"].abs().max()
    return flags, ranks, vis_f, ins_f


def build_naming_criteria(
    cell: str,
    replication_df: pd.DataFrame,
    anat_df: pd.DataFrame,
    parcel_df: pd.DataFrame,
    urgency_df: pd.DataFrame,
    choice_df: pd.DataFrame,
    alignment: pd.DataFrame,
    evidence: pd.DataFrame | None,
    display_signs: Mapping[tuple[str, int], float],
    *,
    reference_naming: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Name the highest-ranked passer of each test within each band."""
    anat_s = anat_df.sort_values(["weight_sq_share", "region_group"], ascending=[False, True])
    top3_by = anat_s.groupby(["band", "component"])["region_group"].apply(
        lambda s: set(s.head(const.TOP_ANAT_SECTIONS_K))
    )
    parcel_by = dict(tuple(parcel_df.groupby(["band", "component"])))
    urg = choice = fitted = None
    aligned = pd.Series(dtype=bool)
    matched: set[tuple[str, int]] = set()
    if display_signs:
        u_cols = ["band", "component", "test_type", "contrast_or_class"]
        urg = urgency_df.set_index(u_cols).sort_index()
        choice = choice_df.set_index(["band", "component"])
        aligned = alignment.set_index(["pc_band", "component"])["q_fdr"].lt(const.FDR_ALPHA)
        if evidence is not None:
            main = evidence["window"].eq(const.EVIDENCE_MAIN_WINDOW) & evidence["scope"].eq("all")
            fitted = evidence.loc[main].set_index(["band", "component"])
        else:
            ref = reference_naming.query(
                "candidate_label == 'evidence' and gate_status == 'primary'"
            )
            m = ref.merge(replication_df, on=["band", "component"])[["band", "matched_idx"]]
            matched = set(m.itertuples(index=False, name=None))
    rows: list[dict[str, Any]] = []
    for rep in replication_df.itertuples(index=False):
        key = (str(rep.band), int(rep.component))
        ok = bool(rep.named)
        if ok:
            flags, ranks, vis_f, ins_f = _component_gate_flags(
                key, top3_by[key], parcel_by[key], urg, choice, aligned, fitted, matched
            )
        else:
            flags, ranks, vis_f, ins_f = {}, {}, False, False
        base = {
            "cell": cell,
            "band": key[0],
            "component": key[1],
            "replicated": ok,
            "visual_cortex_flag": vis_f,
            "insula_top5_flag": ins_f,
            "display_sign": display_signs.get(key, 1.0),
            "evr": float(rep.evr),
        }
        for label in ("urgency", "choice", "evidence"):
            t = flags.get(label, {})
            gp = bool(t) and (any(t.values()) if label == "evidence" else all(t.values()))
            rows.append(
                {
                    **base,
                    **t,
                    "candidate_label": label,
                    "gate_pass": gp,
                    "rank_t": ranks.get(label, np.nan),
                }
            )
    df = pd.DataFrame(rows)
    df["rank_among_passers"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["gate_status"], df["assigned_quoted_label"] = "gate_unmet", ""
    for (_, label), passers in df.loc[df["gate_pass"]].groupby(["band", "candidate_label"]):
        rk = passers.sort_values(["rank_t", "evr", "component"], ascending=[False, False, True])
        df.loc[rk.index, "rank_among_passers"] = np.arange(1, len(rk) + 1)
        df.loc[rk.index, "gate_status"] = "secondary_passer"
        df.loc[rk.index[0], ["gate_status", "assigned_quoted_label"]] = ["primary", label]
    return df.drop(columns=["evr", "rank_t"])


_FIT_CONTRAST_GROUPS: tuple[tuple[str, tuple[str, str], tuple[str, str]], ...] = (
    ("fast_minus_slow", ("fast-right", "fast-left"), ("slow-right", "slow-left")),
    ("right_minus_left", ("fast-right", "slow-right"), ("fast-left", "slow-left")),
)


def _fit_contrast_arms(names: Sequence[str]) -> dict[str, tuple[list[int], list[int]]]:
    idx = index_by_name(names)
    return {
        name: ([idx[g] for g in grp_a], [idx[g] for g in grp_b])
        for name, grp_a, grp_b in _FIT_CONTRAST_GROUPS
    }


def fit_contrasts(scores: np.ndarray, names: Sequence[str]) -> dict[str, np.ndarray]:
    """Compute Fast - Slow, Right - Left, and speed x side contrasts from 4-group scores."""
    idx = index_by_name(names)
    arms = _fit_contrast_arms(names)
    out = {
        name: scores[:, cols_a].mean(axis=1) - scores[:, cols_b].mean(axis=1)
        for name, (cols_a, cols_b) in arms.items()
    }
    fr, fl = scores[:, idx["fast-right"]], scores[:, idx["fast-left"]]
    sr, sl = scores[:, idx["slow-right"]], scores[:, idx["slow-left"]]
    out["speed_x_side"] = (fr - fl) - (sr - sl)
    return out


def _lock_contrasts(
    lock: str,
    proj: Mapping[str, Any],
    t_mask: np.ndarray,
    t_use: np.ndarray,
    eval_windows_s: Mapping[str, tuple[float, float]] | None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    fit_map = fit_contrasts(
        np.asarray(proj["fit_scores"], dtype=float)[:, :, t_mask], proj["fit_names"]
    )
    contrasts: dict[str, tuple[np.ndarray, np.ndarray]] = {
        name: (arr, t_use) for name, arr in fit_map.items()
    }
    for w_name, win in (eval_windows_s or {}).items():
        w_mask = window_mask(t_use, win, tol=const.WINDOW_TOL_S)
        for name, arr in fit_map.items():
            contrasts[f"{name}__{w_name}"] = (arr[:, w_mask], t_use[w_mask])
    if "class12_scores" in proj and lock in ("decision", "enter"):
        c12 = np.asarray(proj["class12_scores"], dtype=float)[:, :, t_mask]
        cidx = index_by_name(proj["class12_names"])
        sep = {
            cls: 0.5
            * (
                (c12[:, cidx[f"fast-{cls}-right"]] - c12[:, cidx[f"fast-{cls}-left"]])
                + (c12[:, cidx[f"slow-{cls}-right"]] - c12[:, cidx[f"slow-{cls}-left"]])
            )
            for cls in const.TRIAL_CLASSES
        }
        mean = {
            cls: c12[
                :,
                [
                    cidx[f"{sp}-{cls}-{sd}"]
                    for sp in const.TASK_CONDITION_KEYS
                    for sd in const.SIDE_LABELS
                ],
            ].mean(axis=1)
            for cls in ("easy", "misleading")
        }
        contrasts["sep_easy_minus_misleading"] = (sep["easy"] - sep["misleading"], t_use)
        contrasts["sep_easy_minus_ambiguous"] = (sep["easy"] - sep["ambiguous"], t_use)
        contrasts["easy_minus_misleading"] = (mean["easy"] - mean["misleading"], t_use)
    if "quintile_scores" in proj and lock in const.QUINTILE_LOCKS:
        qsc = np.asarray(proj["quintile_scores"], dtype=float)[:, :, t_mask]
        qidx = index_by_name(proj["quintile_names"])
        qf = qsc[:, qidx["fast-q5"]] - qsc[:, qidx["fast-q1"]]
        qs = qsc[:, qidx["slow-q5"]] - qsc[:, qidx["slow-q1"]]
        contrasts["q5_minus_q1_fast"] = (qf, t_use)
        contrasts["q5_minus_q1_slow"] = (qs, t_use)
        contrasts["q5_minus_q1_pooled"] = (0.5 * (qf + qs), t_use)
    return contrasts


def compute_lock_timecourse_clusters(
    lock: str,
    projections_by_band: Mapping[str, Mapping[str, Any]],
    replicated_components: Mapping[str, Sequence[int]],
    *,
    display_signs: Mapping[tuple[str, int], float] | None = None,
    time_shift_s: float = 0.0,
    eval_windows_s: Mapping[str, tuple[float, float]] | None = None,
    seed: int = const.CLUSTER_PERMUTATION_SEED,
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Temporal cluster tests of the fit, 12-class and decision-time-fifth contrasts.

    ``eval_windows_s`` repeats the fit contrasts on parts of the epoch. With ``time_shift_s``,
    times move by the shift and only the commitment-shift range is tested. ``q_fdr``:
    Benjamini-Hochberg across components, per lock and contrast, of each component's smallest
    cluster p-value (1 without a cluster).
    """
    seed_seq = np.random.SeedSequence(seed)
    rows: list[dict[str, Any]] = []
    for band, comps in replicated_components.items():
        proj = projections_by_band[band]
        times = np.asarray(proj["times"], dtype=float) - time_shift_s
        t_mask = (
            window_mask(times, const.COMMITMENT_SHIFT_WINDOW_S, tol=const.WINDOW_TOL_S)
            if time_shift_s
            else np.ones(times.size, dtype=bool)
        )
        contrasts = _lock_contrasts(lock, proj, t_mask, times[t_mask], eval_windows_s)
        for comp in comps:
            sign = 1.0 if display_signs is None else display_signs.get((band, comp), 1.0)
            prefix = {"band": band, "component": comp, "lock": lock}
            for c_name, (arr, t_seg) in contrasts.items():
                table = permutation_cluster_1samp_table(
                    sign * arr[:, :, comp - 1],
                    t_seg,
                    cluster_forming_p=const.CLUSTER_FORMING_ALPHA,
                    n_permutations=n_permutations,
                    tail=0,
                    random_state=int(seed_seq.spawn(1)[0].generate_state(1)[0]),
                    n_jobs=n_jobs,
                )
                rows.extend({**prefix, "contrast": c_name, **r} for r in table.to_dict("records"))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return cluster_p_adjust(df, ["band", "component"], ["lock", "contrast"])


def _speed_bins(trials: pd.DataFrame, query: str) -> np.ndarray:
    """Matched-decision-time bin of each trial of ``query`` with a speed; -1 for the others."""
    sel = (
        trials.eval(query).to_numpy(dtype=bool)
        & trials["condition"].isin(const.TASK_CONDITIONS).to_numpy()
        & trials["dt_ms"].notna().to_numpy()
    )
    bins = np.full(len(trials), -1)
    is_fast = trials.loc[sel, "condition"].eq(const.FAST_CONDITION).to_numpy()
    bins[sel] = _dt_overlap_bins(trials.loc[sel, "dt_ms"].to_numpy(dtype=float), is_fast)
    return bins


def _quintile_rank(series: pd.Series) -> pd.Series:
    q = const.QUINTILE_COUNT
    if len(series) < q:
        return pd.Series(np.nan, index=series.index)
    return pd.qcut(series.rank(method="first"), q, labels=False) + 1


def dt_quintile_bins(trials: pd.DataFrame, *, pooled: bool = False) -> pd.Series:
    """One-based fifths of decision time in eligible trials, pooled or within block."""
    if pooled:
        return _quintile_rank(trials["dt_ms"])
    return trials.groupby("condition")["dt_ms"].transform(_quintile_rank)


def _toward_chosen(values: pd.DataFrame, block: pd.Series, side: pd.Series) -> pd.DataFrame:
    """Center each column on the per-block midpoint of Right and Left means, then flip Left."""
    mid = values.groupby([block, side]).mean().groupby(level=0).sum(min_count=2) / 2
    flip = -1 + 2 * side.eq(const.SIDE_CODE_BY_LABEL["right"])
    return (values - mid.reindex(block).to_numpy()).mul(flip, axis=0)


def _side_balanced_mean(values: pd.DataFrame, block: pd.Series, side: pd.Series) -> np.ndarray:
    """Per block, mean of Right and Left means, averaged across blocks with both sides."""
    speeds = values.groupby([block, side]).mean().groupby(level=0)
    both = speeds.sum(min_count=2).loc[speeds.size().eq(2)] / 2
    return both.mean(skipna=False).to_numpy()


def trial_scores(
    subject_records: Iterable[Mapping[str, Any]],
    named_components: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    *,
    choice_components: Mapping[str, Sequence[int]] | None = None,
    time_shift_s: float = 0.0,
) -> pd.DataFrame:
    """Trial scores across locks for named components, with display signs and side columns."""
    choice_components = choice_components or {}
    components = {
        b: sorted(set(named_components.get(b, ())) | set(choice_components.get(b, ())))
        for b in dict.fromkeys([*named_components, *choice_components])
    }
    windows = {
        "level": ("decision", const.LEVEL_WINDOW_S, time_shift_s),
        "pre_go": ("go", const.DB_RUN_BASELINE_S, 0.0),
        "press": ("enter", const.LEVEL_WINDOW_S, 0.0),
    }
    frames = []
    for rec in subject_records:
        dec = rec["decision_trials"].reset_index(drop=True)
        ent = rec["enter_trials"].reset_index(drop=True)
        go_ids = pd.Index(rec["go_trial_ids"])
        ok = {
            "pre_go": rec["go_trials"].set_index("trial_id").loc[go_ids].eval(SLOPE_TRIAL_QUERY),
            "press": ent.eval(SLOPE_TRIAL_QUERY).set_axis(ent["trial_id"]),
        }
        means = {}
        for name, (lock, w, shift) in windows.items():
            mask = window_mask(
                np.asarray(rec[f"{lock}_times"], float) - shift, w, tol=const.WINDOW_TOL_S
            )
            means[name] = np.asarray(rec[f"{lock}_scores"], float)[:, :, mask].mean(axis=2)
        columns = {
            "subject": rec["subject"],
            "bin": _speed_bins(dec, const.ELIGIBLE_QUERY),
            "bin_correct": _speed_bins(dec, const.CORRECT_QUERY),
            "slope_trial": dec.eval(SLOPE_TRIAL_QUERY).to_numpy(dtype=bool),
            "in_enter": dec["trial_id"].isin(ent["trial_id"]).to_numpy(),
        }
        band_pos = index_by_name(rec["bands"])
        for band, comps in components.items():
            for comp in comps:
                sign = display_signs.get((band, comp), 1.0)
                band_i = band_pos[band]
                is_choice = comp in choice_components.get(band, ())
                scores = {name: sign * m[band_i, :, comp - 1] for name, m in means.items()}
                other_locks = {
                    name: pd.Series(scores[name], index=ok[name].index)
                    .where(ok[name])
                    .reindex(dec["trial_id"])
                    .to_numpy()
                    for name in ok
                }
                frame = dec.assign(
                    **columns,
                    band=band,
                    component=comp,
                    level=scores["level"],
                    **other_locks,
                    urgency=comp in named_components.get(band, ()),
                    choice=is_choice,
                )
                if is_choice:
                    el = frame.loc[frame["slope_trial"]]
                    vals = el[["press"]].rename(columns={"press": "toward_chosen_press"})
                    vals["toward_chosen"] = el["level"].where(el["in_enter"])
                    frame = frame.join(_toward_chosen(vals, el["condition"], el["choice_side"]))
                    frame["fifth"] = dt_quintile_bins(frame.dropna(subset=["toward_chosen"]))
                frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def compute_toward_chosen_errors(
    trials: pd.DataFrame,
    subject_records: Iterable[Mapping[str, Any]],
    display_signs: Mapping[tuple[str, int], float],
    *,
    time_shift_s: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Summarize paired error and correct windows and per-participant curves from ``trials``."""
    against, correct = tuple(const.TOWARD_CHOSEN_SET_QUERIES)[:2]
    by_sub = dict(tuple(trials.groupby("subject", sort=False)))
    n_total = trials.groupby(["band", "component"], sort=False)["subject"].nunique().to_dict()
    included: dict[tuple[str, int], list[dict[str, Any]]] = {k: [] for k in n_total}
    curve_times = np.array([])
    for rec in subject_records:
        sub_df = by_sub.get(rec["subject"])
        if sub_df is None:
            continue
        times = np.asarray(rec["times"], dtype=float) - time_shift_s
        win = window_mask(times, const.TOWARD_CHOSEN_CURVE_WINDOW_S, tol=const.WINDOW_TOL_S)
        curve_times = times[win]
        rec_ids, bpos = pd.Index(rec["trials"]["trial_id"]), index_by_name(rec["bands"])
        scores = np.asarray(rec["scores"], dtype=float)
        for (band, comp), grp in sub_df.groupby(["band", "component"], sort=False):
            el = grp.loc[grp["slope_trial"]]
            sets = {n: el.query(q) for n, q in const.TOWARD_CHOSEN_SET_QUERIES.items()}
            ag = sets[against]
            if len(ag) < const.TOWARD_CHOSEN_MIN_TRIALS or ag["choice_side"].nunique() < 2:
                continue
            pos = rec_ids.get_indexer(el["trial_id"])
            sc = display_signs.get((band, comp), 1.0) * scores[bpos[band]][pos, :, comp - 1][:, win]
            tw = _toward_chosen(
                pd.DataFrame(sc, index=el.index).assign(level=el["level"]),
                el["condition"],
                el["choice_side"],
            )
            entry: dict[str, Any] = {"subject": rec["subject"]}
            for name, s in sets.items():
                bal = _side_balanced_mean(tw.loc[s.index], s["condition"], s["choice_side"])
                entry[f"n_trials_{name}"] = len(s)
                entry[f"median_dt_s_{name}"] = s["dt_ms"].median() / 1e3 if len(s) else np.nan
                entry[f"curve_{name}"], entry[f"window_{name}"] = bal[:-1], float(bal[-1])
            if np.isfinite(entry[f"window_{against}"] + entry[f"window_{correct}"]):
                included[band, int(comp)].append(entry)
    rows, datasets = [], {}
    for (band, comp), entries in included.items():
        vals = {n: np.array([e[f"window_{n}"] for e in entries]) for n in (against, correct)}
        specs = (
            ((vals[against],), against),
            ((vals[correct],), correct),
            ((vals[against], vals[correct]), f"{against}_minus_{correct}"),
        )
        for arms, name in specs:
            one = len(arms) == 1 and bool(entries)
            dt = float(np.median([e[f"median_dt_s_{name}"] for e in entries])) if one else np.nan
            cnt = float(np.median([e[f"n_trials_{name}"] for e in entries])) if one else np.nan
            row = {"band": band, "component": comp, "set_or_contrast": name}
            row.update(n_subjects_excluded=n_total[band, comp] - len(entries))
            row.update(median_dt_s=dt, median_n_trials=cnt)
            rows.append({**row, **subject_summary_row(*arms, mean_key="mean", include_q_fdr=False)})
        if entries:
            pay = {k: np.stack([e[k] for e in entries]) for k in entries[0] if k != "subject"}
            subs = np.array([e["subject"] for e in entries], dtype="S")
            datasets[f"{band}/pc{comp}"] = {"times": curve_times, "subjects": subs, **pay}
    table = grouped_p_adjust(pd.DataFrame(rows), ["set_or_contrast"], method="holm", q_col="p_holm")
    return table, datasets


def toward_chosen_fifths(trials: pd.DataFrame) -> pd.DataFrame:
    """Participant means of toward-chosen level by block and decision-time fifth."""
    df = trials.assign(bin=trials["fifth"], speed=trials["condition"], dt_s=trials["dt_ms"] / 1000)
    g = df.groupby(["band", "component", "subject", "bin", "speed"], as_index=False)
    return g.agg(
        mean_score=("toward_chosen", "mean"), n_trials=("dt_s", "size"), mean_dt_s=("dt_s", "mean")
    )


def _bin_fast_minus_slow(
    trials: pd.DataFrame, value: str, bin_col: str, by: Sequence[str] = ()
) -> pd.DataFrame:
    """Per participant and bin (and ``by``): Fast minus Slow of the mean ``value`` and its weight.

    Trials with a finite ``value`` only; the weight is n_fast * n_slow / (n_fast + n_slow).
    Bins without both speeds are left out.
    """
    keys = ["subject", bin_col, *by]
    used = trials.loc[trials[bin_col].ge(0) & trials[value].notna()]
    grouped = used.groupby([*keys, "condition"])[value]
    mean = grouped.mean().unstack("condition")
    size = grouped.size().unstack("condition")
    n_fast, n_slow = size[const.FAST_CONDITION], size[const.SLOW_CONDITION]
    out = pd.DataFrame(
        {
            "diff": mean[const.FAST_CONDITION] - mean[const.SLOW_CONDITION],
            "weight": n_fast * n_slow / (n_fast + n_slow),
        }
    )
    return out.dropna().reset_index().rename(columns={bin_col: "bin"})


def _all_bins(per_bin: pd.DataFrame) -> pd.DataFrame:
    """The rows of the participants with a value in every matched decision-time bin."""
    return per_bin.groupby("subject").filter(lambda g: len(g) == const.QUINTILE_COUNT)


def _weighted_mean(per_bin: pd.DataFrame, keys: list[str]) -> pd.Series:
    """Mean of ``diff`` weighted by ``weight`` within ``keys``."""
    weighted = per_bin.assign(dw=per_bin["diff"] * per_bin["weight"]).groupby(keys)
    return weighted["dw"].sum() / weighted["weight"].sum()


def compute_shared_quintile_fast_vs_slow(trials: pd.DataFrame) -> pd.DataFrame:
    """Fast minus Slow at matched decision time on the components named "urgency".

    Per participant, the decision-time range Fast and Slow share is cut into five equal-count
    bins; Fast minus Slow of the mean score over the 0.5 s before estimated commitment is
    averaged over the bins. Participants without both speeds in every bin are left out.
    Two-sided one-sample t-test; ``p_holm`` is Holm-adjusted across the components.
    """
    rows = []
    for (band, comp), sub in trials.groupby(["band", "component"], sort=False):
        per_bin = _bin_fast_minus_slow(sub, "level", "bin")
        n_bins = per_bin.groupby("subject").size().reindex(sub["subject"].unique(), fill_value=0)
        values = _all_bins(per_bin).groupby("subject")["diff"].mean()
        rows.append(
            {
                "band": band,
                "component": comp,
                "lock": "decision",
                "window": const.LEVEL_WINDOW,
                **subject_summary_row(values, include_q_fdr=False, include_n_positive=True),
                "mean_n_common_bins": n_bins.mean(),
                "n_subjects_excluded": len(n_bins) - len(values),
            }
        )
    return grouped_p_adjust(pd.DataFrame(rows), method="holm", q_col="p_holm")


def compute_fast_slow_bins(trials: pd.DataFrame) -> pd.DataFrame:
    """Mean per participant, matched decision-time bin and speed of three scores.

    The level before estimated commitment, its rise from before the go cue, and the level
    before the press; bins of the eligible decision-lock trials. Each row also holds the trial
    count and the bin's mean decision time over both speeds (s).
    """
    used = trials.loc[trials["bin"].ge(0)]
    used = used.assign(rise=used["level"].where(used["slope_trial"]) - used["pre_go"])
    keys = ["band", "component", "subject", "bin"]
    mean_dt_s = (used.groupby(keys)["dt_ms"].mean() / 1000.0).rename("mean_dt_s")
    full = pd.MultiIndex.from_tuples(
        [(*k, speed) for k in mean_dt_s.index for speed in const.TASK_CONDITIONS],
        names=[*keys, "condition"],
    )
    frames = []
    for lock, window, value in (
        ("decision", const.LEVEL_WINDOW, "level"),
        ("decision", f"{const.LEVEL_WINDOW}_minus_pre_go", "rise"),
        ("enter", const.LEVEL_WINDOW, "press"),
    ):
        per_bin = used.groupby([*keys, "condition"])[value].agg(mean_score="mean", n_trials="count")
        per_bin = per_bin.reindex(full).fillna({"n_trials": 0}).join(mean_dt_s).reset_index()
        frames.append(per_bin.assign(lock=lock, window=window, bin=per_bin["bin"] + 1))
    out = pd.concat(frames, ignore_index=True).rename(columns={"condition": "speed"})
    out["n_trials"] = out["n_trials"].astype(int)
    columns = ["band", "component", "lock", "window", "subject", "bin", "speed"]
    return out[[*columns, "mean_score", "n_trials", "mean_dt_s"]]


def block_order_adjusted_summary(
    values: Sequence[float] | np.ndarray,
    subjects: Sequence[str],
    first_condition: Mapping[str, str],
) -> dict[str, Any]:
    """Intercept of OLS of Fast - Slow on block order (+1/2 Fast first, -1/2 Slow first)."""
    vals = np.asarray(values, dtype=float)
    ok, fast_key = np.isfinite(vals), const.CONDITION_KEYS[const.FAST_CONDITION]
    v = vals[ok]
    is_ff = np.array([first_condition[s] == fast_key for s, m in zip(subjects, ok) if m], bool)
    out: dict[str, Any] = dict.fromkeys(("mean", "ci95_low", "ci95_high", "t", "p"), np.nan)
    out["n_subjects"] = int(v.size)
    if min(int(is_ff.sum()), int((~is_ff).sum())) >= 2:
        fit = sm.OLS(v, sm.add_constant(np.where(is_ff, 0.5, -0.5))).fit()
        lo, hi = fit.conf_int(0.05)[0]
        out.update(mean=float(fit.params[0]), ci95_low=float(lo), ci95_high=float(hi))
        out.update(t=float(fit.tvalues[0]), p=float(fit.pvalues[0]))
    return out


def compute_fast_slow_checks(
    trials: pd.DataFrame, first_condition: Mapping[str, str]
) -> pd.DataFrame:
    """Checks of the matched-decision-time Fast minus Slow on the components named "urgency".

    One row per check: correct trials only (bins weighted by n_fast * n_slow / (n_fast +
    n_slow)); trial class matched within bins (Fast - Slow within each class, classes combined
    with that weight, bins averaged with equal weight); the Fast - Slow value in participants
    whose first block was Fast, and in those whose first block was Slow (one-sample t-tests);
    their difference (Welch t-test); and the intercept of an ordinary least-squares regression
    of the Fast - Slow value on block order coded +1/2 (Fast first) and -1/2 (Slow first).
    ``first_condition`` maps each participant to "fast" or "slow". ``n_subjects_excluded``
    counts participants without a value for the check's measure.
    """
    stat_keys = ("mean", "ci95_low", "ci95_high", "t", "p")
    fast_key = const.CONDITION_KEYS[const.FAST_CONDITION]
    rows: list[dict[str, Any]] = []
    for (band, comp), sub in trials.groupby(["band", "component"], sort=False):
        n_total = sub["subject"].nunique()
        v_all = _all_bins(_bin_fast_minus_slow(sub, "level", "bin")).groupby("subject")["diff"]
        v_all = v_all.mean()
        correct = _weighted_mean(
            _all_bins(_bin_fast_minus_slow(sub, "level", "bin_correct")), ["subject"]
        )
        per_class = _bin_fast_minus_slow(sub, "level", "bin", by=("trial_class_name",))
        per_class = per_class.loc[per_class["subject"].isin(v_all.index)]
        matched = _weighted_mean(per_class, ["subject", "bin"]).rename("diff").reset_index()
        matched = _all_bins(matched).groupby("subject")["diff"].mean()
        v = v_all.to_numpy()
        is_ff = np.array([first_condition[s] == fast_key for s in v_all.index], dtype=bool)
        v_f, v_s = v[is_ff], v[~is_ff]
        welch = dict.fromkeys(stat_keys, np.nan) | {"n_subjects": v.size}
        if min(v_f.size, v_s.size) >= 2:
            res = stats.ttest_ind(v_f, v_s, equal_var=False)
            ci = res.confidence_interval(0.95)
            welch.update(mean=v_f.mean() - v_s.mean(), ci95_low=ci.low, ci95_high=ci.high)
            welch.update(t=res.statistic, p=res.pvalue)
        adjusted = block_order_adjusted_summary(v, list(v_all.index), first_condition)
        checks = (
            ("correct_trials_only", len(correct), one_sample_statistics(correct)),
            ("trial_class_matched", len(matched), one_sample_statistics(matched)),
            ("fast_block_first", v.size, one_sample_statistics(v_f)),
            ("slow_block_first", v.size, one_sample_statistics(v_s)),
            ("fast_first_minus_slow_first", v.size, welch),
            ("adjusted_for_block_order", v.size, adjusted),
        )
        rows.extend(
            {
                "band": band,
                "component": comp,
                "lock": "decision",
                "window": const.LEVEL_WINDOW,
                "check": check,
                "n_subjects": int(stat["n_subjects"]),
                "n_subjects_excluded": n_total - n_measured,
                "mean_diff": float(stat["mean"]),
                **{k: float(stat.get(k, np.nan)) for k in stat_keys[1:]},
            }
            for check, n_measured, stat in checks
        )
    return pd.DataFrame(rows)


def _commit_dt_prefix(
    cell: str,
    band: str,
    comp: int,
    out_name: str,
    outcome_meta: Mapping[str, tuple[str, float]],
    win_str: Mapping[float, str],
) -> dict[str, Any]:
    lock, w_shift = outcome_meta[out_name]
    return {
        "cell": cell,
        "band": band,
        "component": comp,
        "outcome": out_name,
        "lock": lock,
        "window_s": win_str[w_shift],
        "shift_s": w_shift,
    }


def _commit_dt_subject_slopes(
    cell: str,
    trials: pd.DataFrame,
    levels: Sequence[str],
    scopes: Sequence[str],
    outcome_meta: Mapping[str, tuple[str, float]],
    win_str: Mapping[float, str],
) -> pd.DataFrame:
    slope_rows: list[dict[str, Any]] = []
    for (band, comp, subject), sub in trials.groupby(["band", "component", "subject"], sort=False):
        for out_name in levels:
            for scope in scopes:
                sel = sub[out_name].notna() & (sub["condition"].eq(scope) | (scope == "all"))
                slope = fit_log_dt_slope(
                    sub.loc[sel, out_name].to_numpy(), sub.loc[sel], include_speed=scope == "all"
                )
                if np.isfinite(slope):
                    slope_rows.append(
                        {
                            **_commit_dt_prefix(cell, band, comp, out_name, outcome_meta, win_str),
                            "speed_scope": scope,
                            "subject": subject,
                            "beta_log_dt": slope,
                            "n_trials": int(sel.sum()),
                        }
                    )
    cols = [
        *_commit_dt_prefix(cell, "", 0, "commit_level", outcome_meta, win_str),
        "speed_scope",
        "subject",
        "beta_log_dt",
        "n_trials",
    ]
    return pd.DataFrame(slope_rows, columns=cols)


def _commit_dt_group_rows(
    cell: str,
    trials: pd.DataFrame,
    slopes: pd.DataFrame,
    levels: Sequence[str],
    scopes: Sequence[str],
    outcome_meta: Mapping[str, tuple[str, float]],
    win_str: Mapping[float, str],
) -> list[dict[str, Any]]:
    n_total = trials["subject"].nunique()
    reg_rows: list[dict[str, Any]] = []
    for band, comp in trials[["band", "component"]].drop_duplicates().itertuples(index=False):
        by_comp = slopes.loc[slopes["band"].eq(band) & slopes["component"].eq(comp)]
        for scope in scopes:
            sub = by_comp.loc[by_comp["speed_scope"].eq(scope)]
            wide = sub.pivot(index="subject", columns="outcome", values="beta_log_dt").reindex(
                columns=list(levels)
            )
            mean_n = sub.groupby("outcome")["n_trials"].mean()
            for out_name in levels:
                vals = wide[out_name].dropna().to_numpy()
                summary = subject_summary_row(
                    vals,
                    mean_key="mean_beta_log_dt",
                    include_q_fdr=False,
                    after_n={
                        "mean_n_trials": float(mean_n.get(out_name, np.nan)),
                        "n_subjects_excluded": n_total - len(vals),
                    },
                )
                reg_rows.append(
                    {
                        **_commit_dt_prefix(cell, band, comp, out_name, outcome_meta, win_str),
                        "speed_scope": scope,
                        **summary,
                    }
                )
            pair = wide[["commit_level", "press_level"]].dropna().to_numpy()
            summary = subject_summary_row(
                pair[:, 0],
                pair[:, 1],
                mean_key="mean_beta_log_dt",
                include_q_fdr=False,
                after_n={"mean_n_trials": float("nan"), "n_subjects_excluded": n_total - len(pair)},
            )
            reg_rows.append(
                {
                    **_commit_dt_prefix(
                        cell, band, comp, "commit_minus_press", outcome_meta, win_str
                    ),
                    "speed_scope": scope,
                    **summary,
                }
            )
    return reg_rows


def compute_commitment_dt_regression(
    cell: str, trials: pd.DataFrame, *, time_shift_s: float = 0.0, toward_chosen: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slopes on log decision time of the score before estimated commitment and before the press.

    Per participant, outcome and speed scope, single trials: OLS slope on log(dt_ms / 1000)
    with block (scope "all") and trial class as covariates. Outcomes: the level before
    estimated commitment (trials also on the press lock), its rise from the pre-token window
    on the go lock, and the level before the press. Group: one-sample t-test of each slope,
    and paired t-test of the commitment slope minus the press slope
    (``commit_minus_press``); ``p_holm`` is Holm-adjusted across components within each
    outcome and speed scope. ``shift_s`` is the shift of each row's own window (0 for the
    press level). Returns the group table and each participant's slopes.
    """
    shift = float(time_shift_s)
    win = const.LEVEL_WINDOW_S
    win_str = {sh: f"{win[0] + sh:.2f}_{win[1] + sh:.2f}s" for sh in (shift, 0.0)}
    outcome_meta = {
        "commit_level": ("decision", shift),
        "pretoken_to_commit_rise": ("decision", shift),
        "press_level": ("enter", 0.0),
        "commit_minus_press": ("decision_vs_enter", shift),
    }
    scopes = ("all", const.FAST_CONDITION, const.SLOW_CONDITION)
    levels = ("commit_level", "pretoken_to_commit_rise", "press_level")
    level, press = trials["level"].where(trials["slope_trial"]), trials["press"]
    if toward_chosen:
        levels = ("commit_level", "press_level")
        level, press = trials["toward_chosen"], trials["toward_chosen_press"]
    trials = trials.assign(
        commit_level=level.where(trials["in_enter"]),
        pretoken_to_commit_rise=level - trials["pre_go"],
        press_level=press,
    )
    slopes = _commit_dt_subject_slopes(cell, trials, levels, scopes, outcome_meta, win_str)
    reg_rows = _commit_dt_group_rows(cell, trials, slopes, levels, scopes, outcome_meta, win_str)
    reg = grouped_p_adjust(
        pd.DataFrame(reg_rows), ["outcome", "speed_scope"], method="holm", q_col="p_holm"
    )
    return reg, slopes


def compute_separation_scaling(
    decision: Mapping[str, Mapping[str, Any]], naming: pd.DataFrame, *, time_shift_s: float = 0.0
) -> pd.DataFrame:
    """Slope of Right minus Left on level across the six block-by-class means."""
    levels, gaps = {}, {}
    cells = [f"{sp}-{cls}" for sp in const.TASK_CONDITION_KEYS for cls in const.TRIAL_CLASSES]
    for r in naming.query("candidate_label == 'urgency' and replicated").itertuples():
        p = decision[r.band]
        w = window_mask(p["times"] - time_shift_s, const.LEVEL_WINDOW_S, tol=const.WINDOW_TOL_S)
        idx = index_by_name(p["class12_names"])
        pr = [[idx[f"{c}-{sd}"] for c in cells] for sd in const.SIDE_LABELS]
        sc = r.display_sign * p["class12_scores"][..., r.component - 1][:, pr][..., w]
        sc = np.where(p["class12_counts"][:, pr] > 0, sc.mean(-1), np.nan)
        levels[r.band, r.component], gaps[r.band, r.component] = sc.mean(1), sc[:, 0] - sc[:, 1]
    cols = ["level_band", "level_component", "separation_band", "separation_component"]
    rows = []
    for lk, lv in levels.items():
        for gk, gp in gaps.items():
            k = np.isfinite(lv + gp).all(1) & (np.ptp(lv, 1) > 0)
            sl = [stats.linregress(x, y).slope for x, y in zip(lv[k], gp[k])]
            st = subject_summary_row(sl, mean_key="mean_slope", include_q_fdr=False)
            rows.append({**dict(zip(cols, (*lk, *gk))), **st})
    st_cols = subject_summary_row([], mean_key="mean_slope", include_q_fdr=False)
    return grouped_p_adjust(pd.DataFrame(rows, columns=[*cols, *st_cols]), q_col="q_fdr")


def build_class_paths_3d(
    cell: str,
    decision: Mapping[str, Mapping[str, Any]],
    trials: Sequence[pd.DataFrame],
    naming: pd.DataFrame,
    clusters: pd.DataFrame,
) -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    """Pool the six class paths over blocks for a band with three distinct axes."""
    columns = [
        "cell",
        "band",
        "urgency_component",
        "choice_component",
        "third_component",
        "third_cluster_time_s",
        "window_start_s",
        "window_end_s",
    ]
    piv = naming.query("gate_status == 'primary'").pivot(
        index="band", columns="candidate_label", values="component"
    )
    axes = piv.reindex(columns=["urgency", "choice"]).dropna().query("urgency != choice")
    if axes.empty:
        return {}, pd.DataFrame(columns=columns)
    cls_n = [f"{c}-{s}" for c in const.TRIAL_CLASSES for s in const.SIDE_LABELS]
    keys = ["condition", "trial_class_name", "choice_side"]
    order = pd.MultiIndex.from_product(
        [const.TASK_CONDITIONS, const.TRIAL_CLASSES, const.SIDE_NAMES]
    )
    shape = (len(const.TASK_CONDITIONS), len(cls_n), 2)
    dur = []
    for t in trials:
        m = t.query(const.ELIGIBLE_QUERY).groupby(keys)[["dt_ms", "motor_baseline_ms"]].mean()
        dur.append(m.reindex(order).to_numpy().reshape(shape).mean(0))
    dt, press = finite_mean(np.stack(dur), 0).T / 1000
    first = const.FIRST_TOKEN_S - dt
    start, stop = np.nanmin(first), np.nanmax(press)
    data, rows = {}, []
    for band, urg, ch in axes.astype(int).itertuples():
        rep = naming.query("band == @band and replicated and candidate_label == 'urgency'")
        other = sorted(set(rep["component"]) - {urg, ch})
        if not other:
            continue
        q = (
            "band == @band and q_fdr < @const.FDR_ALPHA and p_cluster < @const.FDR_ALPHA "
            "and contrast in ('fast_minus_slow', 'right_minus_left')"
        )
        sig = clusters.query(q).sort_values("t_start_s")
        durs = {}
        for comp in other:
            sub = sig.loc[sig["component"].eq(comp), ["t_start_s", "t_end_s"]]
            lo, hi = sub.clip(start, stop).to_numpy().T
            cov = np.maximum.accumulate(np.r_[start, hi])[:-1]
            durs[comp] = np.maximum(hi - np.maximum(lo, cov), 0).sum()
        third = max(other, key=durs.__getitem__)
        comps = np.array([urg, ch, third], dtype=int)
        proj = decision[band]
        times, idx = proj["times"], index_by_name(proj["class12_names"])
        ord_i = [[idx[f"{sp}-{c}"] for c in cls_n] for sp in const.TASK_CONDITION_KEYS]
        cnt = (proj["class12_counts"][:, ord_i] > 0).all(1)
        n_sub = cnt.sum(0)
        vals = proj["class12_scores"][:, ord_i][..., comps - 1].mean(1)
        denom = np.where(n_sub > 0, n_sub, np.nan)[:, None, None]
        paths = np.where(cnt[..., None, None], vals, 0).sum(0) / denom
        paths *= rep.set_index("component").loc[comps, "display_sign"].to_numpy()
        c_ax = paths[..., 1].reshape(len(const.TRIAL_CLASSES), 2, times.size)
        paths[..., 1] = (c_ax - c_ax.mean(1, keepdims=True)).reshape(len(cls_n), -1)
        item = {"times": times, "class_names": np.array(cls_n, dtype="S"), "components": comps}
        item.update(n_subjects=n_sub, t_first_token_s=first, t_press_s=press)
        data[band] = {**item, "first_token_clipped": first < times[0], "paths": paths}
        rows.append((cell, band, urg, ch, third, durs[third], start, stop))
    return data, pd.DataFrame(rows, columns=columns)


def summarize_projected_variance(
    variance_by_cell: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    top_k: int = const.TOP_K_COMPONENTS,
) -> pd.DataFrame:
    """Variance captured by the replicated components in the fit window and at commitment.

    One row per cell and band, summed over the band's replicated components among the first
    ``top_k``: ``ga_fit_evr`` is the explained variance ratio in the press-locked fit window,
    ``ga_pvr`` the grand-average projected variance ratio on the commitment lock, and
    ``ratio_to_fit`` their ratio.
    """
    cols = ["cell", "band", "n_components", "ga_pvr", "ga_fit_evr", "ratio_to_fit"]
    rows: list[dict[str, Any]] = []
    for cell, band_map in variance_by_cell.items():
        for band, dat in band_map.items():
            rep = np.flatnonzero(np.asarray(dat["replicated_mask"], dtype=bool)[:top_k])
            ga_fit = float(np.asarray(dat["fit_evr"], dtype=float)[rep].sum())
            dec_pvr = np.asarray(dat["projected_variance_ratio"]["decision"], dtype=float)
            ga_pvr = float(dec_pvr[rep].sum())
            rows.append(
                {
                    "cell": cell,
                    "band": band,
                    "n_components": int(rep.size),
                    "ga_pvr": ga_pvr,
                    "ga_fit_evr": ga_fit,
                    "ratio_to_fit": ga_pvr / ga_fit if ga_fit > 0.0 else float("nan"),
                }
            )
    return pd.DataFrame(rows, columns=cols)


_PAIRED_STAT_KEYS = (
    "mean_a",
    "mean_b",
    "mean_difference",
    "ci95_low",
    "ci95_high",
    "t",
    "p",
    "cohens_dz",
)
_ONE_SAMPLE_STAT_KEYS = ("mean", "ci95_low", "ci95_high", "t", "p", "cohens_dz")
_GEOM_PAIRED_COLUMNS = [
    "n_subjects",
    "mean_a",
    "mean_b",
    "mean_diff",
    "ci95_low",
    "ci95_high",
    "t",
    "p",
    "cohens_dz",
]
_TURN_SUBJECT_COLUMNS = [
    "band",
    "space",
    "n_replicated",
    "window_tag",
    "sigma_ms",
    "subject",
    "turn_time_s",
    "commit_rel_press_s",
    "delta_s",
    "turn_r2",
    "at_boundary",
]
_TURN_VS_COMMIT_COLUMNS = [
    "band",
    "space",
    "n_replicated",
    "window_tag",
    "sigma_ms",
    "n_subjects",
    "mean_turn_s",
    "mean_commit_rel_press_s",
    "mean_delta_s",
    "ci95_low_s",
    "ci95_high_s",
    "t",
    "p",
    "cohens_dz",
    "ols_slope",
    "slope_ci95_low",
    "slope_ci95_high",
    "p_slope_ne0",
    "t_slope_ne1",
    "p_slope_ne1",
    "ols_intercept",
    "intercept_ci95_low",
    "intercept_ci95_high",
    "t_intercept",
    "p_intercept",
    "mean_r2",
    "frac_boundary",
]


def _paired_summary_values(values_a: np.ndarray, values_b: np.ndarray) -> tuple[Any, ...]:
    """Paired summary tuple matching ``_GEOM_PAIRED_COLUMNS``."""
    stat = paired_subject_statistics(values_a, values_b)
    return (int(stat["n_subjects"]), *(float(stat[key]) for key in _PAIRED_STAT_KEYS))


def _at_window_boundary(
    turn_times: np.ndarray, window: tuple[float, float], margin: float
) -> np.ndarray:
    """Boolean mask of participants with any hinge turn time sitting on a fit boundary."""
    lower = window[0] + margin
    upper = window[1] - margin
    flat = turn_times.reshape(turn_times.shape[0], -1)
    tol = const.WINDOW_TOL_S
    at_low = np.abs(flat - lower) <= tol
    at_high = np.abs(flat - upper) <= tol
    return (at_low | at_high).any(axis=1)


def _finite_mean(values: np.ndarray) -> float:
    """Mean of finite entries in ``values``, or NaN if none are finite."""
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else np.nan


def _turn_comparison_row(
    meta: tuple[Any, ...],
    window: tuple[float, float],
    margin: float,
    arm_a: tuple[np.ndarray, np.ndarray],
    arm_b: tuple[np.ndarray, np.ndarray],
) -> tuple[Any, ...]:
    """Paired turn-time comparison row between two sets of hinge fits."""
    tau_a, r2_a = arm_a
    tau_b, r2_b = arm_b
    turn_a = tau_a.mean(axis=1)
    turn_b = tau_b.mean(axis=1)
    ok = np.isfinite(turn_a) & np.isfinite(turn_b)
    at_edge = _at_window_boundary(tau_a, window, margin) | _at_window_boundary(
        tau_b, window, margin
    )
    mean_r2 = 0.5 * (r2_a.mean(axis=1) + r2_b.mean(axis=1))
    return (
        *meta,
        *_paired_summary_values(turn_a, turn_b),
        _finite_mean(mean_r2[ok]),
        _finite_mean(at_edge[ok].astype(float)),
    )


def _ols_turn_vs_commitment(commit: np.ndarray, turn: np.ndarray) -> tuple[float, ...]:
    """Across-participant OLS of hinge turn time on commitment time, testing slope != 1."""
    if commit.size < 3 or np.ptp(commit) <= 0.0:
        return (np.nan,) * 11
    fit = stats.linregress(commit, turn)
    dof = int(commit.size) - 2
    t_crit = float(stats.t.ppf(0.975, dof))
    slope = float(fit.slope)
    slope_se = float(fit.stderr)
    intercept = float(fit.intercept)
    intercept_se = float(fit.intercept_stderr)
    t_slope_ne1 = (slope - 1.0) / slope_se if slope_se > 0 else np.nan
    t_intercept = intercept / intercept_se if intercept_se > 0 else np.nan
    p_slope_ne1 = (
        float(2.0 * stats.t.sf(abs(t_slope_ne1), dof)) if np.isfinite(t_slope_ne1) else np.nan
    )
    p_intercept = (
        float(2.0 * stats.t.sf(abs(t_intercept), dof)) if np.isfinite(t_intercept) else np.nan
    )
    return (
        slope,
        slope - t_crit * slope_se,
        slope + t_crit * slope_se,
        float(fit.pvalue),
        t_slope_ne1,
        p_slope_ne1,
        intercept,
        intercept - t_crit * intercept_se,
        intercept + t_crit * intercept_se,
        t_intercept,
        p_intercept,
    )


def _geometry_turn_rows(
    band: str,
    space: str,
    n_rep: int,
    subjects: list[str],
    commit: np.ndarray,
    cm: Mapping[str, np.ndarray],
    fast_cols: Sequence[int],
    slow_cols: Sequence[int],
    fit_specs: Sequence[tuple[str, str, float, tuple[float, float]]],
    margin: float,
) -> tuple[list[tuple[Any, ...]], list[pd.DataFrame], list[tuple[Any, ...]]]:
    vs_commit: list[tuple[Any, ...]] = []
    subject_frames: list[pd.DataFrame] = []
    tests: list[tuple[Any, ...]] = []
    for suffix, window_tag, sigma_ms, window in fit_specs:
        tau = cm[f"turn_time_hinge_{suffix}"]
        r2 = cm[f"turn_r2_hinge_{suffix}"]
        turn, mean_r2 = tau.mean(axis=1), r2.mean(axis=1)
        ok = np.isfinite(turn) & np.isfinite(commit)
        at_edge = _at_window_boundary(tau, window, margin)
        delta_stat = one_sample_statistics(turn[ok] - commit[ok])
        head = (band, space, n_rep, window_tag, sigma_ms)
        vs_commit.append(
            (
                *head,
                int(delta_stat["n_subjects"]),
                _finite_mean(turn[ok]),
                _finite_mean(commit[ok]),
                *(delta_stat[key] for key in _ONE_SAMPLE_STAT_KEYS),
                *_ols_turn_vs_commitment(commit[ok], turn[ok]),
                _finite_mean(mean_r2[ok]),
                _finite_mean(at_edge[ok].astype(float)),
            )
        )
        subject_values = (*head, subjects, turn, commit, turn - commit, mean_r2, at_edge)
        subject_frames.append(
            pd.DataFrame(dict(zip(_TURN_SUBJECT_COLUMNS, subject_values, strict=True)))
        )
        fast_arm = (tau[:, fast_cols], r2[:, fast_cols])
        slow_arm = (tau[:, slow_cols], r2[:, slow_cols])
        tests.append(
            _turn_comparison_row((*head, "fast_minus_slow", ""), window, margin, fast_arm, slow_arm)
        )
    return vs_commit, subject_frames, tests


def _geometry_speed_stats(
    base: Mapping[str, Any],
    cm: Mapping[str, np.ndarray],
    pm: Mapping[str, Mapping[str, np.ndarray]],
    band_geom: Mapping[str, Any],
    arms_map: Mapping[str, tuple[list[int], list[int]]],
    sigmas: Sequence[float],
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
    n_permutations: int,
) -> tuple[list[dict[str, Any]], list[tuple[Any, ...]]]:
    band, space, n_rep = base["band"], base["space"], base["n_replicated"]
    sigma_main = sigmas[0]
    sigma_main_tag = f"sigma{int(round(sigma_main))}ms"
    speed_contrasts = fit_contrasts(cm[f"speed_timecourse_{sigma_main_tag}"], band_geom["groups"])
    speed_jobs: list[tuple[str, str, np.ndarray]] = [
        ("condition_mean", contrast_name, speed_contrasts[contrast_name])
        for contrast_name in arms_map
    ]
    for pair_name, contrast_name in (
        ("fast_vs_slow", "fast_minus_slow"),
        ("right_vs_left", "right_minus_left"),
    ):
        for metric_source in ("equal_n_speed", "cv_speed_sq"):
            diff = pm[pair_name][f"{metric_source}_a"] - pm[pair_name][f"{metric_source}_b"]
            speed_jobs.append((metric_source, contrast_name, diff))
    clusters: list[dict[str, Any]] = []
    for metric_source, contrast_name, diff in speed_jobs:
        prefix = {
            **base,
            "metric_source": metric_source,
            "contrast": contrast_name,
            "sigma_ms": sigma_main,
        }
        clusters += cluster_rows(
            diff, band_geom["speed_times"], prefix, seed_seq, n_jobs, n_permutations=n_permutations
        )
    scalars: list[tuple[Any, ...]] = []
    for sigma_ms in sigmas:
        tag = f"sigma{int(round(sigma_ms))}ms"
        for metric_name in ("mean", "peak", "peak_time", "auc"):
            arr = cm[f"speed_{metric_name}_{tag}"]
            for contrast_name, (cols_a, cols_b) in arms_map.items():
                paired = _paired_summary_values(
                    arr[:, cols_a].mean(axis=1), arr[:, cols_b].mean(axis=1)
                )
                scalars.append((band, space, n_rep, metric_name, sigma_ms, contrast_name, *paired))
    return clusters, scalars


def _geometry_separation_stats(
    base: Mapping[str, Any],
    band: str,
    space: str,
    n_rep: int,
    pm: Mapping[str, Mapping[str, np.ndarray]],
    times: np.ndarray,
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
    n_permutations: int,
) -> tuple[list[dict[str, Any]], list[tuple[Any, ...]]]:
    clusters: list[dict[str, Any]] = []
    scalars: list[tuple[Any, ...]] = []
    for pair_name, _, _ in const.GEOMETRY_PAIR_SPECS:
        prefix = {**base, "pair": pair_name, "metric": "cv_separation_sq", "tail": 1}
        clusters += cluster_rows(
            pm[pair_name]["cv_separation_sq"],
            times,
            prefix,
            seed_seq,
            n_jobs,
            tail=1,
            n_permutations=n_permutations,
        )
    for contrast_name, pair_a, pair_b in const.GEOMETRY_SEPARATION_CONTRASTS:
        pm_a, pm_b = pm[pair_a], pm[pair_b]
        cv_a, cv_b = pm_a["cv_separation_sq"], pm_b["cv_separation_sq"]
        prefix = {**base, "pair": contrast_name, "metric": "cv_separation_sq_diff", "tail": 0}
        clusters += cluster_rows(
            cv_a - cv_b, times, prefix, seed_seq, n_jobs, n_permutations=n_permutations
        )
        for scalar_key in ("centroid_auc", "centroid_peak", "centroid_peak_time"):
            paired = _paired_summary_values(pm_a[scalar_key], pm_b[scalar_key])
            scalars.append((band, space, n_rep, contrast_name, scalar_key, *paired))
        paired_auc = _paired_summary_values(
            np.trapezoid(cv_a, times, axis=-1), np.trapezoid(cv_b, times, axis=-1)
        )
        scalars.append((band, space, n_rep, contrast_name, "cv_separation_sq_auc", *paired_auc))
    return clusters, scalars


def _geometry_cross_turn_rows(
    geom: Mapping[str, Mapping[str, Any]],
    replicated: Mapping[str, Sequence[int]],
    naming: pd.DataFrame | None,
    fit_specs: Sequence[tuple[str, str, float, tuple[float, float]]],
    margin: float,
) -> list[tuple[Any, ...]]:
    cond_by_band = {band: bg["condition_metrics"] for band, bg in geom.items()}
    cross_pairs: list[
        tuple[tuple[Any, ...], Mapping[str, Any] | None, Mapping[str, Any] | None]
    ] = []
    if all("top4" in cond_by_band.get(b, {}) for b in ("alpha", "beta")):
        meta_ab = ("alpha_vs_beta", "top4", np.nan, "alpha_top4_minus_beta_top4", "")
        cross_pairs.append((meta_ab, cond_by_band["alpha"]["top4"], cond_by_band["beta"]["top4"]))
    primary = naming.query("gate_status == 'primary'") if naming is not None else pd.DataFrame()
    by_label: dict[str, list[tuple[str, int]]] = {"evidence": [], "choice": []}
    for row in primary.itertuples(index=False):
        label, comp = str(row.candidate_label), int(row.component)
        if label in by_label and f"pc{comp}" in cond_by_band.get(row.band, {}):
            by_label[label].append((str(row.band), comp))
    if not (by_label["evidence"] and by_label["choice"]):
        cross_pairs.append((("", "", np.nan, "evidence_minus_choice", "gate_unmet"), None, None))
    for band_e, comp_e in by_label["evidence"]:
        for band_c, comp_c in by_label["choice"]:
            same = (band_e, comp_e) == (band_c, comp_c)
            band_label = band_e if band_e == band_c else f"{band_e}_vs_{band_c}"
            gate_status = "same_component_dual_pass" if same else "primary"
            n_rep_c = len(replicated.get(band_e, ())) if band_e == band_c else np.nan
            cm_a = None if same else cond_by_band[band_e][f"pc{comp_e}"]
            cm_b = None if same else cond_by_band[band_c][f"pc{comp_c}"]
            meta_ec = (
                band_label,
                f"pc{comp_e}_minus_pc{comp_c}",
                n_rep_c,
                "evidence_minus_choice",
                gate_status,
            )
            cross_pairs.append((meta_ec, cm_a, cm_b))
    empty_arm = (np.empty((0, 1)), np.empty((0, 1)))
    rows: list[tuple[Any, ...]] = []
    for suffix, window_tag, sigma_ms, window in fit_specs:
        for (band_lbl, space_lbl, n_rep_c, contrast_name, gate_status), cm_a, cm_b in cross_pairs:
            arm_a = (
                (cm_a[f"turn_time_hinge_{suffix}"], cm_a[f"turn_r2_hinge_{suffix}"])
                if cm_a is not None
                else empty_arm
            )
            arm_b = (
                (cm_b[f"turn_time_hinge_{suffix}"], cm_b[f"turn_r2_hinge_{suffix}"])
                if cm_b is not None
                else empty_arm
            )
            meta = (band_lbl, space_lbl, n_rep_c, window_tag, sigma_ms, contrast_name, gate_status)
            rows.append(_turn_comparison_row(meta, window, margin, arm_a, arm_b))
    return rows


def _finalize_geometry_tables(
    turn_vs_commit_rows: list[tuple[Any, ...]],
    turn_subject_frames: list[pd.DataFrame],
    turn_test_rows: list[tuple[Any, ...]],
    speed_clusters: list[dict[str, Any]],
    speed_scalars: list[tuple[Any, ...]],
    separation_clusters: list[dict[str, Any]],
    separation_scalars: list[tuple[Any, ...]],
    sigma_main: float,
) -> dict[str, pd.DataFrame]:
    base_cols = ["band", "space", "n_replicated"]
    tc_df = grouped_p_adjust(
        pd.DataFrame(turn_vs_commit_rows, columns=_TURN_VS_COMMIT_COLUMNS),
        ["window_tag", "sigma_ms"],
        q_col="q_fdr",
    )
    paired_s_cols = [
        f"{c}_s" if c.startswith(("mean_", "ci95_")) else c for c in _GEOM_PAIRED_COLUMNS
    ]
    tt_cols = [
        *base_cols,
        "window_tag",
        "sigma_ms",
        "contrast",
        "gate_status",
        *paired_s_cols,
        "mean_r2",
        "frac_boundary",
    ]
    tt_df = grouped_p_adjust(
        pd.DataFrame(turn_test_rows, columns=tt_cols),
        ["window_tag", "sigma_ms", "contrast"],
        q_col="q_fdr",
    )
    narrow_sig = set(
        tt_df.query(
            "window_tag == 'narrow' and sigma_ms == @sigma_main and q_fdr < @const.FDR_ALPHA"
        )[["band", "space", "contrast"]].itertuples(index=False, name=None)
    )
    tt_df["wide_only_flag"] = [
        r.window_tag == "wide"
        and bool(r.q_fdr < const.FDR_ALPHA)
        and (r.band, r.space, r.contrast) not in narrow_sig
        for r in tt_df.itertuples(index=False)
    ]
    speed_hdr = [*base_cols, "scalar_metric", "sigma_ms", "contrast"]
    sep_hdr = [*base_cols, "comparison", "scalar_metric"]
    return {
        "turn_time_vs_commitment": tc_df,
        "turn_time_subjects": pd.concat(turn_subject_frames, ignore_index=True),
        "turn_time_tests": tt_df,
        "speed_clusters": cluster_p_adjust(
            pd.DataFrame(speed_clusters),
            ["band", "space"],
            ["metric_source", "contrast", "sigma_ms"],
        ),
        "separation_clusters": cluster_p_adjust(
            pd.DataFrame(separation_clusters), ["band", "space"], ["pair", "metric", "tail"]
        ),
        "speed_scalars": grouped_p_adjust(
            pd.DataFrame(speed_scalars, columns=[*speed_hdr, *_GEOM_PAIRED_COLUMNS]),
            speed_hdr[3:],
            q_col="q_fdr",
        ),
        "separation_scalars": grouped_p_adjust(
            pd.DataFrame(separation_scalars, columns=[*sep_hdr, *_GEOM_PAIRED_COLUMNS]),
            sep_hdr[3:],
            q_col="q_fdr",
        ),
    }


def compute_geometry_stats(
    geom: Mapping[str, Mapping[str, Any]],
    replicated: Mapping[str, Sequence[int]],
    motor_baseline_ms: Mapping[str, float],
    *,
    naming: pd.DataFrame | None = None,
    seed: int = const.GEOMETRY_STATS_SEED,
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS,
    n_jobs: int = 1,
) -> dict[str, pd.DataFrame]:
    """Group statistics on Step 3 trajectory speed, pairwise separation, and hinge turn times."""
    seed_seq = np.random.SeedSequence(seed)
    first_band = next(iter(geom.values()))
    sigmas = tuple(float(s) for s in first_band.get("smooth_sigmas_ms", const.SMOOTH_SIGMAS_MS))
    sigma_main = sigmas[0]
    narrow_window = tuple(first_band.get("turn_window_s", const.TURN_WINDOW_S))
    wide_window = tuple(first_band.get("turn_wide_window_s", const.TURN_WIDE_WINDOW_S))
    margin = float(first_band.get("turn_margin_s", const.TURN_MARGIN_S))
    fit_specs = [(f"sigma{int(round(s))}ms", "narrow", s, narrow_window) for s in sigmas]
    fit_specs.append(("wide", "wide", sigma_main, wide_window))

    speed_clusters: list[dict[str, Any]] = []
    speed_scalars: list[tuple[Any, ...]] = []
    separation_clusters: list[dict[str, Any]] = []
    separation_scalars: list[tuple[Any, ...]] = []
    turn_vs_commit_rows: list[tuple[Any, ...]] = []
    turn_subject_frames: list[pd.DataFrame] = []
    turn_test_rows: list[tuple[Any, ...]] = []

    for band, band_geom in geom.items():
        reps = tuple(replicated.get(band, ()))
        n_rep, subjects = len(reps), list(band_geom["subjects"])
        cond_by_space = band_geom["condition_metrics"]
        commit = -np.array([motor_baseline_ms[sub] for sub in subjects], dtype=float) / 1000.0
        arms_map = _fit_contrast_arms(band_geom["groups"])
        fast_cols, slow_cols = arms_map["fast_minus_slow"]
        spaces = [s for s in cond_by_space if s.startswith("top")]
        spaces += [f"pc{c}" for c in reps if f"pc{c}" in cond_by_space]
        for space in spaces:
            cm, pm = cond_by_space[space], band_geom["pair_metrics"][space]
            base = {"band": band, "space": space, "n_replicated": n_rep}
            vc, sf, tt = _geometry_turn_rows(
                band, space, n_rep, subjects, commit, cm, fast_cols, slow_cols, fit_specs, margin
            )
            turn_vs_commit_rows.extend(vc)
            turn_subject_frames.extend(sf)
            turn_test_rows.extend(tt)
            sc, ss = _geometry_speed_stats(
                base, cm, pm, band_geom, arms_map, sigmas, seed_seq, n_jobs, n_permutations
            )
            speed_clusters.extend(sc)
            speed_scalars.extend(ss)
            pc, ps = _geometry_separation_stats(
                base, band, space, n_rep, pm, band_geom["times"], seed_seq, n_jobs, n_permutations
            )
            separation_clusters.extend(pc)
            separation_scalars.extend(ps)

    turn_test_rows.extend(_geometry_cross_turn_rows(geom, replicated, naming, fit_specs, margin))
    return _finalize_geometry_tables(
        turn_vs_commit_rows,
        turn_subject_frames,
        turn_test_rows,
        speed_clusters,
        speed_scalars,
        separation_clusters,
        separation_scalars,
        sigma_main,
    )


def compute_familywise_separation_auc(
    enter_records: Iterable[Mapping[str, Any]],
    bands: Sequence[str],
    replicated: Mapping[str, Sequence[int]],
    *,
    seed: int = const.FAMILYWISE_AUC_SEED,
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Familywise permutation test of single-trial separation AUC across bands and contrasts.

    Fast vs Slow shuffles whole recorded runs (``condition-run``) within each participant
    (``strata=subject``, ``blocks=condition-run``); Right vs Left shuffles trial labels within
    each participant and recorded run (``strata=subject|condition-run``, ``blocks=None``).
    """
    chunks: list[np.ndarray] = []
    subs: list[np.ndarray] = []
    runs: list[np.ndarray] = []
    conds: list[np.ndarray] = []
    t_use = np.array([], dtype=float)
    for rec in enter_records:
        tr = rec["trials"].reset_index(drop=True)
        t = np.asarray(rec["times"], dtype=float)
        lbl = np.full(len(tr), "", dtype=object)
        for g_name, q in const.FIT_GROUP_QUERIES.items():
            lbl[tr.query(q).index.to_numpy()] = g_name
        t_m = window_mask(t, const.FIT_WINDOW_S, tol=const.WINDOW_TOL_S)
        t_use = t[t_m]
        bpos = index_by_name(rec["bands"])
        sc = np.asarray(rec["scores"])
        sel = np.stack([sc[bpos[b]][:, t_m, : const.TOP_K_COMPONENTS] for b in bands])
        keep = (lbl != "") & np.isfinite(sel).all(axis=(0, 2, 3))
        chunks.append(sel[:, keep])
        subs.append(np.full(int(keep.sum()), str(rec["subject"]), dtype=object))
        cond_run = (tr["condition"].astype(str) + "-" + tr["run"].astype(str)).to_numpy(
            dtype=object
        )
        runs.append(cond_run[keep])
        conds.append(lbl[keep])
    all_x = np.concatenate(chunks, axis=1)
    sub_a = np.concatenate(subs)
    run_a = np.concatenate(runs)
    cond_a = np.concatenate(conds)
    results = {b: TrajectoryResult(all_x[i], t_use, sub_a, cond_a) for i, b in enumerate(bands)}
    specs = [s for s in const.GEOMETRY_PAIR_SPECS if s[0] in ("fast_vs_slow", "right_vs_left")]
    sub_run = np.array([f"{s}|{r}" for s, r in zip(sub_a, run_a, strict=True)], dtype=object)
    strata_rows: list[np.ndarray] = []
    blocks_rows: list[np.ndarray | None] = []
    for name, _, _ in specs:
        if name == "fast_vs_slow":
            strata_rows.append(sub_a)
            blocks_rows.append(run_a)
        elif name == "right_vs_left":
            strata_rows.append(sub_run)
            blocks_rows.append(None)
        else:
            raise ValueError(f"Unsupported familywise contrast: {name!r}")
    pairs = [(list(a), list(b)) for _, a, b in specs]
    rng = np.random.default_rng(seed)
    tbl, _, _ = permutation_familywise_separation_auc(
        results,
        pairs,
        np.array(strata_rows, dtype=object),
        n_perm=n_permutations,
        rng=rng,
        per_subject=True,
        n_jobs=n_jobs,
        blocks=blocks_rows,
    )
    c_map = {f"{'+'.join(a)}_vs_{'+'.join(b)}": n for n, a, b in specs}
    tbl = tbl.rename(columns={"key": "band"})
    tbl["contrast"] = tbl["contrast"].map(c_map)
    tbl.insert(1, "space", f"top{all_x.shape[-1]}")
    tbl.insert(2, "n_replicated", [len(replicated.get(b, ())) for b in tbl["band"]])
    return tbl


__all__ = [
    "SLOPE_TRIAL_QUERY",
    "block_order_adjusted_summary",
    "build_class_paths_3d",
    "build_naming_criteria",
    "compute_anatomical_loadings",
    "compute_commitment_dt_regression",
    "compute_display_signs",
    "compute_familywise_separation_auc",
    "compute_fast_slow_bins",
    "compute_fast_slow_checks",
    "compute_geometry_stats",
    "compute_lock_timecourse_clusters",
    "compute_separation_scaling",
    "compute_shared_quintile_fast_vs_slow",
    "compute_toward_chosen_errors",
    "dt_quintile_bins",
    "evaluate_choice_gate_terms",
    "evaluate_choice_pre_movement_terms",
    "evaluate_urgency_gate",
    "fit_contrasts",
    "summarize_projected_variance",
    "summarize_replication",
    "toward_chosen_fifths",
    "trial_scores",
]
