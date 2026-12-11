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
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from meg_tokens.behavior.math.inference import (
    one_sample_statistics,
    subject_summary_row,
    t_confidence_interval,
    within_participant_ci95,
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
        if k := min(pos_a.size, pos_b.size):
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
                with np.errstate(invalid="ignore"):
                    mean_traj = np.nanmean(traj[pos], axis=0)
                complete = np.isfinite(mean_traj).all(axis=0)
                slopes = np.polyfit(t_win, np.where(complete, mean_traj, 0.0), 1)[0]
                draws.append(np.where(complete, slopes, np.nan))
        slopes_a.append(np.mean(draws_a, axis=0))
        slopes_b.append(np.mean(draws_b, axis=0))
        n_matched += sum(k for *_, k in pairs)
    return np.mean(slopes_a, axis=0), np.mean(slopes_b, axis=0), n_matched


_SAME_RISE_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("rl", "right_minus_left"),
    ("em", "easy_minus_misleading"),
)


# naming_criteria.tsv column suffix and the urgency_gate_slopes.tsv field it copies.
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

    def _urg_row(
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
                _urg_row(band, comp_i, "class_rise", cname, slopes[:, c_pos])
                for c_pos, cname in enumerate(const.TWELVE_CONDITIONS)
            )
    if not rise_rows:
        return pd.DataFrame()
    rise_df = pd.DataFrame(rise_rows)
    mask = rise_df["test_type"] == "class_rise"
    rise_df.loc[mask, "q_fdr"] = grouped_p_adjust(rise_df.loc[mask], q_col="q_fdr")["q_fdr"]
    rise_df["passed"] = np.isfinite(rise_df["q_fdr"]) & (rise_df["q_fdr"] < const.FDR_ALPHA)

    # One set of draws per participant, speed and contrast, shared by all components.
    rngs = {
        label: np.random.default_rng(const.URGENCY_MATCH_SEED) for _, label in _SAME_RISE_CONTRASTS
    }
    side_query = f"{const.CORRECT_QUERY} and choice_side in {list(const.SIDE_NAMES)}"
    right_code = const.SIDE_CODE_BY_LABEL["right"]
    group_slopes: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {lbl: [] for lbl in rngs}
    nan_pair = (np.full(len(comp_keys), np.nan), np.full(len(comp_keys), np.nan))
    for rec in enter_subject_records:
        trials = rec["trials"].reset_index(drop=True).query(side_query)
        trials = trials.dropna(subset=["dt_ms"])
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
        n_min = int(sub["n_subjects"].min())
        kw = {"n_subjects": n_min, "mean_val": mean_slope, "passed": rise_pass}
        for tag, stat_val in (("min_abs_t", min_t), ("mean_abs_t", mean_t)):
            extra_rows.append(_urg_row(band, comp, "rise_summary", tag, t=stat_val, **kw))
        rise = abs(mean_slope)
        for _, label in _SAME_RISE_CONTRASTS:
            diffs = np.array([a[j] - b[j] for a, b in group_slopes[label]], dtype=float)
            st = one_sample_statistics(diffs)
            lo, hi = t_confidence_interval(diffs, coverage=const.URGENCY_SAME_RISE_COVERAGE)
            d_max = max(abs(lo), abs(hi))
            ratio = d_max / rise if rise > 0.0 else float("nan")
            same = bool(np.isfinite(ratio) and ratio < const.URGENCY_SAME_RISE_MAX_RATIO)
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
                    "passed": same,
                }
            )
    return pd.concat([rise_df, pd.DataFrame(extra_rows)], ignore_index=True)


def _balanced_error_contrast(
    scores: np.ndarray, counts: np.ndarray, names: Sequence[str]
) -> np.ndarray:
    """Right minus Left on errors, averaged over blocks with both choices."""
    idx = index_by_name(names)
    right, left = (
        [idx[f"{speed}-err-ch_{side}"] for speed in const.TASK_CONDITION_KEYS]
        for side in const.SIDE_LABELS
    )
    both = (counts[:, right] > 0) & (counts[:, left] > 0)
    enough = np.logical_and.reduce(
        [
            (counts[:, c] * both).sum(axis=1) >= const.MIN_ERROR_TRIALS_PER_SIDE
            for c in (right, left)
        ]
    )
    diffs = np.where(both[..., None, None], scores[:, right] - scores[:, left], 0)
    return diffs.sum(axis=1) / np.where(enough, both.sum(axis=1), np.nan)[:, None, None]


def evaluate_choice_gate_terms(
    enter: Mapping[str, Mapping[str, Any]], replicated: Mapping[str, Sequence[int]]
) -> pd.DataFrame:
    """Test pre-press Right minus Left, overall and on errors in the same direction."""
    rows = []
    for band, comps in replicated.items():
        proj = enter[band]
        win = window_mask(proj["times"], const.LEVEL_WINDOW_S, tol=const.WINDOW_TOL_S)
        rl = _fit_contrasts(proj["fit_scores"], proj["fit_names"])["right_minus_left"]
        err = _balanced_error_contrast(
            proj["err_ch_scores"], proj["err_ch_counts"], proj["err_ch_names"]
        )
        for comp in comps:
            row = {"band": band, "component": comp}
            for term, scores in (("choice_rl", rl), ("choice_err_ch", err)):
                summary = subject_summary_row(
                    scores[:, win, comp - 1].mean(axis=1), mean_key="mean", include_q_fdr=False
                )
                row.update({f"{term}_{key}": value for key, value in summary.items()})
            rows.append(row)
    cols = subject_summary_row([], mean_key="mean", include_q_fdr=False)
    terms = ("choice_rl", "choice_err_ch")
    out = pd.DataFrame(
        rows, columns=["band", "component", *(f"{term}_{c}" for term in terms for c in cols)]
    )
    for term in terms:
        out = grouped_p_adjust(out, p_col=f"{term}_p", q_col=f"{term}_q_fdr")
        out[f"{term}_pass"] = out[f"{term}_q_fdr"].lt(const.FDR_ALPHA)
    out["choice_err_ch_pass"] &= (out["choice_rl_mean"] * out["choice_err_ch_mean"]).gt(0)
    return out


def compute_display_signs(
    urgency: pd.DataFrame, choice: pd.DataFrame
) -> dict[tuple[str, int], float]:
    """Orient to a qualifying rise, a qualifying Right minus Left, or the mean rise."""
    if urgency.empty:
        return {}
    rise = urgency.query("test_type == 'rise_summary' and contrast_or_class == 'min_abs_t'")
    terms = rise.merge(choice, on=["band", "component"], how="left")
    use_choice = ~terms["passed"] & terms["choice_rl_pass"].eq(True)
    val = terms["mean_val"].where(~use_choice, terms["choice_rl_mean"])
    return dict(zip(zip(terms["band"], terms["component"]), np.where(val.lt(0), -1.0, 1.0)))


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
    visual = set(const.GLASSER_VISUAL_SECTIONS)
    urg_keys = ["band", "component", "test_type", "contrast_or_class"]
    labels = ("urgency", "choice", "evidence")
    if display_signs:
        urg = urgency_df.set_index(urg_keys).sort_index()
        choice = choice_df.set_index(["band", "component"])
        aligned = alignment.set_index(["pc_band", "component"])["q_fdr"].lt(const.FDR_ALPHA)
        if evidence is not None:
            fitted = evidence.query("lag_mode == 'nested'").set_index(["band", "component"])
        else:
            matches = reference_naming.query(
                "candidate_label == 'evidence' and gate_status == 'primary'"
            )
            matched = set(
                matches.merge(replication_df, on=["band", "component"])[
                    ["band", "matched_idx"]
                ].itertuples(index=False, name=None)
            )
    rows: list[dict[str, Any]] = []
    for rep in replication_df.itertuples(index=False):
        band, comp, replicated = str(rep.band), int(rep.component), bool(rep.named)
        key = (band, comp)
        row: dict[str, Any] = {
            "cell": cell,
            "band": band,
            "component": comp,
            "replicated": replicated,
            "visual_cortex_flag": False,
            "insula_top5_flag": False,
            "display_sign": display_signs.get(key, 1.0),
            "evr": float(rep.evr),
        }
        flags, ranks = {}, {}
        if replicated:
            shares = anat_df.loc[anat_df["band"].eq(band) & anat_df["component"].eq(comp)]
            shares = shares.sort_values(
                ["weight_sq_share", "region_group"], ascending=[False, True]
            )
            top3 = shares["region_group"].head(const.TOP_ANAT_SECTIONS_K).tolist()
            parcels = parcel_df.loc[parcel_df["band"].eq(band) & parcel_df["component"].eq(comp)]
            order = np.argsort(-np.abs(parcels["weight"].to_numpy()), kind="mergesort")
            stems = parcels["source"].str.split("_").str[1].to_numpy()[order]
            n_top5, n_top10 = (
                max(1, int(round(f * len(stems))))
                for f in (const.INSULA_TOP_FRACTION, const.VISUAL_TOP_FRACTION)
            )
            row.update(
                visual_cortex_flag=any(s in visual for s in top3)
                or any(const.GLASSER_SECTION_BY_STEM[s] in visual for s in stems[:n_top10]),
                insula_top5_flag=any(s in const.ANTERIOR_INSULA_STEMS for s in stems[:n_top5]),
            )
            rise = urg.loc[(*key, "rise_summary", "min_abs_t")]
            flags["urgency"] = {
                "anat_pass": any(s in const.URGENCY_GATE_SECTIONS for s in top3),
                "urgency_rise_pass": bool(rise["passed"]),
                "urgency_same_pass": bool(urg.loc[(*key, "same_rise"), "passed"].all()),
            }
            terms = choice.loc[key]
            flags["choice"] = {
                "anat_pass": any(s in const.CHOICE_GATE_SECTIONS for s in top3),
                "choice_rl_pass": bool(terms["choice_rl_pass"]),
                "choice_err_ch_pass": bool(terms["choice_err_ch_pass"]),
                "choice_lateralization_pass": bool(aligned.get(key, False)),
            }
            ranks.update(urgency=rise["t"], choice=abs(terms["choice_rl_t"]))
            if evidence is None:
                flags["evidence"] = {"matched_evidence_pass": key in matched}
            else:
                passed = fitted.loc[fitted.index.isin([key])].query("passed")
                flags["evidence"] = {
                    f"evidence_{reg}_pass": passed["regressor"].eq(f"{reg}_spatial").any()
                    for reg in const.EVIDENCE_GATE_MODELS
                }
                ranks["evidence"] = passed["t"].max()
        for label in labels:
            tests = flags.get(label, {})
            gate_pass = bool(tests) and (
                any(tests.values()) if label == "evidence" else all(tests.values())
            )
            rows.append(
                {
                    **row,
                    **tests,
                    "candidate_label": label,
                    "gate_pass": gate_pass,
                    "rank_t": ranks.get(label, np.nan),
                }
            )
    df = pd.DataFrame(rows)
    df["rank_among_passers"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df["gate_status"] = "gate_unmet"
    df["assigned_quoted_label"] = ""
    for (_, label), passers in df.loc[df["gate_pass"]].groupby(["band", "candidate_label"]):
        ranked = passers.sort_values(
            ["rank_t", "evr", "component"], ascending=[False, False, True]
        ).index
        df.loc[ranked, "rank_among_passers"] = np.arange(1, len(ranked) + 1)
        df.loc[ranked, "gate_status"] = "secondary_passer"
        df.loc[ranked[0], ["gate_status", "assigned_quoted_label"]] = ["primary", label]
    return df.drop(columns=["evr", "rank_t"])


def _fit_contrasts(scores: np.ndarray, names: Sequence[str]) -> dict[str, np.ndarray]:
    idx = index_by_name(names)
    fr = scores[:, idx["fast-right"]]
    fl = scores[:, idx["fast-left"]]
    sr = scores[:, idx["slow-right"]]
    sl = scores[:, idx["slow-left"]]
    return {
        "fast_minus_slow": 0.5 * (fr + fl) - 0.5 * (sr + sl),
        "right_minus_left": 0.5 * (fr + sr) - 0.5 * (fl + sl),
        "speed_x_side": (fr - fl) - (sr - sl),
    }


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
        t_use = times[t_mask]
        fit_map = _fit_contrasts(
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

            def _cls_sep(cls_name: str) -> np.ndarray:
                fd = c12[:, cidx[f"fast-{cls_name}-right"]] - c12[:, cidx[f"fast-{cls_name}-left"]]
                sd = c12[:, cidx[f"slow-{cls_name}-right"]] - c12[:, cidx[f"slow-{cls_name}-left"]]
                return 0.5 * (fd + sd)

            def _cls_mean(cls_name: str) -> np.ndarray:
                ks = [
                    cidx[f"{sp}-{cls_name}-{sd}"]
                    for sp in const.TASK_CONDITION_KEYS
                    for sd in const.SIDE_LABELS
                ]
                return c12[:, ks].mean(axis=1)

            sep_e = _cls_sep("easy")
            mean_e = _cls_mean("easy")
            contrasts["sep_easy_minus_misleading"] = (sep_e - _cls_sep("misleading"), t_use)
            contrasts["sep_easy_minus_ambiguous"] = (sep_e - _cls_sep("ambiguous"), t_use)
            contrasts["easy_minus_misleading"] = (mean_e - _cls_mean("misleading"), t_use)
        if "quintile_scores" in proj and lock in const.QUINTILE_LOCKS:
            qsc = np.asarray(proj["quintile_scores"], dtype=float)[:, :, t_mask]
            qidx = index_by_name(proj["quintile_names"])
            qf = qsc[:, qidx["fast-q5"]] - qsc[:, qidx["fast-q1"]]
            qs = qsc[:, qidx["slow-q5"]] - qsc[:, qidx["slow-q1"]]
            contrasts["q5_minus_q1_fast"] = (qf, t_use)
            contrasts["q5_minus_q1_slow"] = (qs, t_use)
            contrasts["q5_minus_q1_pooled"] = (0.5 * (qf + qs), t_use)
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


def dt_quintile_bins(trials: pd.DataFrame, *, pooled: bool = False) -> pd.Series:
    """One-based fifths of decision time in eligible trials, pooled or within block."""
    q = const.QUINTILE_COUNT

    def _cut(series: pd.Series) -> pd.Series:
        if len(series) < q:
            return pd.Series(np.nan, index=series.index)
        return pd.qcut(series.rank(method="first"), q, labels=False) + 1

    if pooled:
        return _cut(trials["dt_ms"])
    return trials.groupby("condition")["dt_ms"].transform(_cut)


def _toward_chosen(values: pd.DataFrame, block: pd.Series, side: pd.Series) -> pd.DataFrame:
    """Center each column on the per-block midpoint of Right and Left means, then flip Left."""
    side_means = values.groupby([block, side]).mean()
    mid = side_means.groupby(level=0).sum(min_count=2).reindex(block).to_numpy() / 2
    flip = -1 + 2 * side.eq(const.SIDE_CODE_BY_LABEL["right"])
    return (values - mid).mul(flip, axis=0)


def _side_balanced_mean(values: pd.DataFrame, block: pd.Series, side: pd.Series) -> np.ndarray:
    """Per block, mean of Right and Left means, averaged across blocks with both sides."""
    grouped = values.groupby([block, side]).mean()
    speeds = grouped.groupby(level=0)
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
    """Trial scores for named components across locks.

    The decision-lock trial table plus: ``level``, the mean score over the 0.5 s before
    estimated commitment (``time_shift_s`` later); ``pre_go``, the same trial's mean over the
    pre-token window on the go lock; ``press``, its mean over the 0.5 s before the press;
    ``in_enter``, the trial is on the press lock; ``slope_trial``, the trial is eligible and
    has a positive decision time, a speed, a class and a side. ``pre_go`` and ``press`` are NaN
    where the trial is absent from that lock or lacks those there. ``bin`` and ``bin_correct``:
    matched decision-time bin among the eligible and among the correct trials (-1 outside the
    range Fast and Slow share). Scores carry the display sign. For "choice", center scores on
    the midpoint of the two chosen-side means within each participant and block, then flip Left.
    """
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
        for name, (lock, window, shift) in windows.items():
            times = np.asarray(rec[f"{lock}_times"], dtype=float) - shift
            mask = window_mask(times, window, tol=const.WINDOW_TOL_S)
            means[name] = np.asarray(rec[f"{lock}_scores"], dtype=float)[:, :, mask].mean(axis=2)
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
                key = (band, comp)
                sign = display_signs.get(key, 1.0)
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
                    eligible = frame.loc[frame["slope_trial"]]
                    vals = pd.DataFrame(
                        {
                            "toward_chosen": eligible["level"].where(eligible["in_enter"]),
                            "toward_chosen_press": eligible["press"],
                            "toward_chosen_level": eligible["level"],
                        },
                        index=eligible.index,
                    )
                    frame = frame.join(
                        _toward_chosen(vals, eligible["condition"], eligible["choice_side"])
                    )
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
    sets = tuple(const.TOWARD_CHOSEN_SET_QUERIES)
    against, correct = sets[0], sets[1]
    included: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    el_by_key: dict[tuple[str, int, str], pd.DataFrame] = {}
    n_total: dict[tuple[str, int], int] = {}
    for (band, comp), comp_df in trials.groupby(["band", "component"], sort=False):
        key = (band, int(comp))
        included[key] = {}
        n_total[key] = int(comp_df["subject"].nunique())
        for subject, grp in comp_df.groupby("subject", sort=False):
            el = grp.loc[grp["slope_trial"]]
            entry: dict[str, Any] = {"subject": subject}
            for name, query in const.TOWARD_CHOSEN_SET_QUERIES.items():
                sub = el.query(query)
                if name == against and (
                    len(sub) < const.TOWARD_CHOSEN_MIN_TRIALS or sub["choice_side"].nunique() < 2
                ):
                    break
                entry[f"n_trials_{name}"] = len(sub)
                entry[f"median_dt_s_{name}"] = (
                    sub["dt_ms"].median() / 1000.0 if len(sub) else np.nan
                )
                fin = sub.dropna(subset=["toward_chosen_level"])
                entry[f"window_{name}"] = float(
                    _side_balanced_mean(
                        fin[["toward_chosen_level"]], fin["condition"], fin["choice_side"]
                    )[0]
                )
            else:
                if np.isfinite(entry[f"window_{against}"]) and np.isfinite(
                    entry[f"window_{correct}"]
                ):
                    included[key][subject] = entry
                    el_by_key[*key, subject] = el

    curve_times = np.array([])
    for rec in subject_records:
        subject = rec["subject"]
        needed = [k for k, entries in included.items() if subject in entries]
        if not needed:
            continue
        times = np.asarray(rec["times"], dtype=float) - time_shift_s
        win = window_mask(times, const.TOWARD_CHOSEN_CURVE_WINDOW_S, tol=const.WINDOW_TOL_S)
        curve_times = times[win]
        rec_ids = pd.Index(rec["trials"]["trial_id"])
        band_pos = index_by_name(rec["bands"])
        scores = np.asarray(rec["scores"], dtype=float)
        for band, comp in needed:
            el = el_by_key[band, comp, subject]
            pos = rec_ids.get_indexer(el["trial_id"])
            sign = display_signs.get((band, comp), 1.0)
            traj = sign * scores[band_pos[band]][pos, :, comp - 1][:, win]
            toward = _toward_chosen(
                pd.DataFrame(traj, index=el.index), el["condition"], el["choice_side"]
            )
            entry = included[band, comp][subject]
            for name, query in const.TOWARD_CHOSEN_SET_QUERIES.items():
                sub = el.query(query)
                entry[f"curve_{name}"] = _side_balanced_mean(
                    toward.loc[sub.index], sub["condition"], sub["choice_side"]
                )

    rows, datasets = [], {}
    for (band, comp), entries_map in included.items():
        entries = list(entries_map.values())
        vals = {n: np.array([e[f"window_{n}"] for e in entries]) for n in (against, correct)}
        for arms, name in (
            ((vals[against],), against),
            ((vals[correct],), correct),
            ((vals[against], vals[correct]), f"{against}_minus_{correct}"),
        ):
            dts = (
                np.array([e[f"median_dt_s_{name}"] for e in entries])
                if len(arms) == 1
                else np.array([])
            )
            cnts = (
                np.array([e[f"n_trials_{name}"] for e in entries])
                if len(arms) == 1
                else np.array([])
            )
            rows.append(
                {
                    "band": band,
                    "component": comp,
                    "set_or_contrast": name,
                    "n_subjects_excluded": n_total[band, comp] - len(entries),
                    "median_dt_s": float(np.median(dts)) if dts.size else np.nan,
                    "median_n_trials": float(np.median(cnts)) if cnts.size else np.nan,
                    **subject_summary_row(*arms, mean_key="mean", include_q_fdr=False),
                }
            )
        if entries:
            payload = {k: np.stack([e[k] for e in entries]) for k in entries[0] if k != "subject"}
            datasets[f"{band}/pc{comp}"] = {
                "times": curve_times,
                "subjects": np.array([e["subject"] for e in entries], dtype="S"),
                **payload,
            }
    table = grouped_p_adjust(pd.DataFrame(rows), ["set_or_contrast"], method="holm", q_col="p_holm")
    return table, datasets


def toward_chosen_fifths(trials: pd.DataFrame) -> pd.DataFrame:
    """Participant means of toward-chosen level by block and decision-time fifth."""
    cols = ["band", "component", "subject", "bin", "speed"]
    return (
        trials.assign(bin=trials["fifth"], speed=trials["condition"], dt_s=trials["dt_ms"] / 1000)
        .groupby(cols, as_index=False)
        .agg(
            mean_score=("toward_chosen", "mean"),
            n_trials=("dt_s", "size"),
            mean_dt_s=("dt_s", "mean"),
        )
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
        adjusted = dict(welch)
        if min(v_f.size, v_s.size) >= 2:
            res = stats.ttest_ind(v_f, v_s, equal_var=False)
            ci = res.confidence_interval(0.95)
            welch.update(mean=v_f.mean() - v_s.mean(), ci95_low=ci.low, ci95_high=ci.high)
            welch.update(t=res.statistic, p=res.pvalue)
            fit = sm.OLS(v, sm.add_constant(np.where(is_ff, 0.5, -0.5))).fit()
            lo, hi = fit.conf_int(0.05)[0]
            adjusted.update(mean=fit.params[0], ci95_low=lo, ci95_high=hi)
            adjusted.update(t=fit.tvalues[0], p=fit.pvalues[0])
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


def fit_log_dt_slope(
    y: np.ndarray, meta: pd.DataFrame, *, include_speed: bool, include_side: bool = False
) -> float | np.ndarray:
    """Trial-class-adjusted slope on log decision time, for one or more score columns."""
    cols = {"log_dt": np.log(meta["dt_ms"].to_numpy(dtype=float) / 1000.0)}
    if include_speed:
        cols["is_fast"] = meta["condition"].eq(const.FAST_CONDITION).to_numpy(dtype=float)
    if include_side:
        cols["is_left"] = meta["choice_side"].eq(const.SIDE_CODE_BY_LABEL["left"]).to_numpy(float)
    cls_dummies = pd.get_dummies(
        pd.Categorical(meta["trial_class_name"], categories=const.TRIAL_CLASSES),
        drop_first=True,
        dtype=float,
    )
    predictors = np.column_stack([*cols.values(), cls_dummies.to_numpy()])
    missing = np.full(y.shape[1:], np.nan)
    if len(y) <= predictors.shape[1] + 2:
        return missing if missing.ndim else float(missing)
    design = sm.add_constant(predictors, has_constant="add")
    if np.linalg.matrix_rank(design) == np.linalg.matrix_rank(np.delete(design, 1, axis=1)):
        return missing if missing.ndim else float(missing)
    slope = np.linalg.lstsq(design, y, rcond=None)[0][1]
    return slope if missing.ndim else float(slope)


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
    level = trials["level"].where(trials["slope_trial"])
    press = trials["press"]
    if toward_chosen:
        levels = ("commit_level", "press_level")
        level, press = trials["toward_chosen"], trials["toward_chosen_press"]
    trials = trials.assign(
        commit_level=level.where(trials["in_enter"]),
        pretoken_to_commit_rise=level - trials["pre_go"],
        press_level=press,
    )
    n_total = trials["subject"].nunique()

    def _prefix(band: str, comp: int, out_name: str) -> dict[str, Any]:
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
                            **_prefix(band, comp, out_name),
                            "speed_scope": scope,
                            "subject": subject,
                            "beta_log_dt": slope,
                            "n_trials": int(sel.sum()),
                        }
                    )
    slopes = pd.DataFrame(
        slope_rows,
        columns=[
            *_prefix("", 0, "commit_level"),
            "speed_scope",
            "subject",
            "beta_log_dt",
            "n_trials",
        ],
    )

    def _reg_row(
        band: str,
        comp: int,
        out_name: str,
        scope: str,
        vals_a: np.ndarray,
        vals_b: np.ndarray | None = None,
        mean_n: float = float("nan"),
    ) -> dict[str, Any]:
        return {
            **_prefix(band, comp, out_name),
            "speed_scope": scope,
            **subject_summary_row(
                vals_a,
                vals_b,
                mean_key="mean_beta_log_dt",
                include_q_fdr=False,
                after_n={"mean_n_trials": mean_n, "n_subjects_excluded": n_total - len(vals_a)},
            ),
        }

    reg_rows: list[dict[str, Any]] = []
    for band, comp in trials[["band", "component"]].drop_duplicates().itertuples(index=False):
        by_comp = slopes.loc[slopes["band"].eq(band) & slopes["component"].eq(comp)]
        for scope in scopes:
            sub = by_comp.loc[by_comp["speed_scope"].eq(scope)]
            wide = sub.pivot(index="subject", columns="outcome", values="beta_log_dt")
            wide = wide.reindex(columns=list(levels))
            mean_n = sub.groupby("outcome")["n_trials"].mean()
            for out_name in levels:
                vals = wide[out_name].dropna().to_numpy()
                n_tr = float(mean_n.get(out_name, np.nan))
                reg_rows.append(_reg_row(band, comp, out_name, scope, vals, mean_n=n_tr))
            pair = wide[["commit_level", "press_level"]].dropna().to_numpy()
            reg_rows.append(
                _reg_row(band, comp, "commit_minus_press", scope, pair[:, 0], pair[:, 1])
            )
    reg = grouped_p_adjust(
        pd.DataFrame(reg_rows), ["outcome", "speed_scope"], method="holm", q_col="p_holm"
    )
    return reg, slopes


def dt_quintile_rows(per_subject: np.ndarray) -> list[dict[str, Any]]:
    """Group rows of decision-time quintiles from ``(n_subjects, n_quintiles, 2)`` arrays.

    The last axis holds each participant's mean decision time (s) and mean value per quintile.
    Each row has the mean decision time, the mean value with its Student-t 95% CI, and the
    half-width of its within-participant 95% CI.
    """
    within = within_participant_ci95(per_subject[:, :, 1])
    rows = []
    for q in range(per_subject.shape[1]):
        st = one_sample_statistics(per_subject[:, q, 1])
        rows.append(
            {
                "quintile": q + 1,
                "n_subjects": st["n_subjects"],
                "mean_dt_s": float(np.nanmean(per_subject[:, q, 0])),
                "mean_value": st["mean"],
                "ci95_low": st["ci95_low"],
                "ci95_high": st["ci95_high"],
                "within_ci95_half": float(within[q]),
            }
        )
    return rows


def compute_separation_scaling(
    decision: Mapping[str, Mapping[str, Any]],
    naming: pd.DataFrame,
    *,
    time_shift_s: float = 0.0,
) -> pd.DataFrame:
    """Slope of Right minus Left on level across the six block-by-class means."""
    levels, gaps = {}, {}
    for row in naming.query("candidate_label == 'urgency' and replicated").itertuples():
        proj = decision[row.band]
        win = window_mask(
            proj["times"] - time_shift_s, const.LEVEL_WINDOW_S, tol=const.WINDOW_TOL_S
        )
        idx = index_by_name(proj["class12_names"])
        pairs = [
            [
                idx[f"{speed}-{cls}-{side}"]
                for speed in const.TASK_CONDITION_KEYS
                for cls in const.TRIAL_CLASSES
            ]
            for side in const.SIDE_LABELS
        ]
        score = (
            row.display_sign * proj["class12_scores"][..., row.component - 1][:, pairs][..., win]
        )
        score = np.where(proj["class12_counts"][:, pairs] > 0, score.mean(axis=-1), np.nan)
        levels[row.band, row.component] = score.mean(axis=1)
        gaps[row.band, row.component] = score[:, 0] - score[:, 1]
    rows = []
    for (level_band, level_comp), level in levels.items():
        for (gap_band, gap_comp), gap in gaps.items():
            keep = np.isfinite(level + gap).all(axis=1) & (np.ptp(level, axis=1) > 0)
            slopes = [stats.linregress(x, y).slope for x, y in zip(level[keep], gap[keep])]
            rows.append(
                {
                    "level_band": level_band,
                    "level_component": level_comp,
                    "separation_band": gap_band,
                    "separation_component": gap_comp,
                    **subject_summary_row(slopes, mean_key="mean_slope", include_q_fdr=False),
                }
            )
    cols = "level_band level_component separation_band separation_component".split()
    stats_cols = subject_summary_row([], mean_key="mean_slope", include_q_fdr=False)
    return grouped_p_adjust(pd.DataFrame(rows, columns=[*cols, *stats_cols]), q_col="q_fdr")


def build_class_paths_3d(
    cell: str,
    decision: Mapping[str, Mapping[str, Any]],
    trials: Sequence[pd.DataFrame],
    naming: pd.DataFrame,
    clusters: pd.DataFrame,
) -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    """Pool the six class paths over blocks for a band with three distinct axes."""
    columns = (
        "cell band urgency_component choice_component third_component third_cluster_time_s "
        "window_start_s window_end_s"
    ).split()
    data, rows = {}, []
    axes = naming.query("gate_status == 'primary'").pivot(
        index="band", columns="candidate_label", values="component"
    )
    axes = (
        axes.reindex(columns=["urgency", "choice"]).dropna().query("urgency != choice").astype(int)
    )
    if axes.empty:
        return data, pd.DataFrame(columns=columns)
    classes = [f"{cls}-{side}" for cls in const.TRIAL_CLASSES for side in const.SIDE_LABELS]
    keys = ["condition", "trial_class_name", "choice_side"]
    order = pd.MultiIndex.from_product(
        [const.TASK_CONDITIONS, const.TRIAL_CLASSES, const.SIDE_NAMES]
    )
    durations_by_class = np.array(
        [
            trial.query(const.ELIGIBLE_QUERY)
            .groupby(keys)[["dt_ms", "motor_baseline_ms"]]
            .mean()
            .reindex(order)
            .to_numpy()
            .reshape(len(const.TASK_CONDITIONS), len(classes), 2)
            for trial in trials
        ]
    )
    dt, press = np.nanmean(durations_by_class.mean(axis=1), axis=0).T / 1000
    first = const.FIRST_TOKEN_S - dt
    start, stop = np.nanmin(first), np.nanmax(press)
    for band, urgency, choice in axes.itertuples():
        rep = naming.query("band == @band and replicated and candidate_label == 'urgency'")
        other = sorted(set(rep["component"]) - {urgency, choice})
        if not other:
            continue
        sig = clusters.loc[
            clusters["band"].eq(band)
            & clusters["q_fdr"].lt(const.FDR_ALPHA)
            & clusters["p_cluster"].lt(const.FDR_ALPHA)
            & clusters["contrast"].isin(("fast_minus_slow", "right_minus_left"))
        ].sort_values("t_start_s")
        durations = {}
        for comp in other:
            sub = sig.loc[sig["component"].eq(comp)]
            lo, hi = sub[["t_start_s", "t_end_s"]].clip(start, stop).to_numpy().T
            covered = np.maximum.accumulate(np.r_[start, hi])[:-1]
            durations[comp] = np.maximum(hi - np.maximum(lo, covered), 0).sum()
        third = max(other, key=durations.__getitem__)
        components = np.array([urgency, choice, third], dtype=int)
        proj = decision[band]
        times, idx = proj["times"], index_by_name(proj["class12_names"])
        ordered = [
            [idx[f"{speed}-{cls}"] for cls in classes] for speed in const.TASK_CONDITION_KEYS
        ]
        count = (proj["class12_counts"][:, ordered] > 0).all(axis=1)
        values = proj["class12_scores"][:, ordered][..., components - 1].mean(axis=1)
        n_subjects = count.sum(axis=0)
        paths = np.where(count[..., None, None], values, 0).sum(axis=0)
        paths /= np.where(n_subjects > 0, n_subjects, np.nan)[:, None, None]
        paths *= rep.set_index("component").loc[components, "display_sign"].to_numpy()
        chosen = paths[..., 1].reshape(len(const.TRIAL_CLASSES), 2, times.size)
        paths[..., 1] = (chosen - chosen.mean(axis=1, keepdims=True)).reshape(len(classes), -1)
        data[band] = {
            "times": times,
            "class_names": np.array(classes, dtype="S"),
            "components": components,
            "n_subjects": n_subjects,
            "t_first_token_s": first,
            "t_press_s": press,
            "first_token_clipped": first < times[0],
            "paths": paths,
        }
        rows.append((cell, band, urgency, choice, third, durations[third], start, stop))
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


__all__ = [
    "SLOPE_TRIAL_QUERY",
    "build_class_paths_3d",
    "build_naming_criteria",
    "compute_anatomical_loadings",
    "compute_commitment_dt_regression",
    "compute_display_signs",
    "compute_fast_slow_bins",
    "compute_fast_slow_checks",
    "compute_lock_timecourse_clusters",
    "compute_separation_scaling",
    "compute_shared_quintile_fast_vs_slow",
    "compute_toward_chosen_errors",
    "dt_quintile_bins",
    "dt_quintile_rows",
    "evaluate_choice_gate_terms",
    "evaluate_urgency_gate",
    "fit_log_dt_slope",
    "summarize_projected_variance",
    "summarize_replication",
    "toward_chosen_fifths",
    "trial_scores",
]
