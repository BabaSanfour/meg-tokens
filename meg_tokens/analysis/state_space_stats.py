"""Statistical analyses A1-A3, trajectories, commitment-DT regressions, and loading tables."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import (
    grouped_bh_fdr,
    match_components,
    permutation_cluster_1samp_table,
    window_mask,
)
import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.ndimage import gaussian_filter1d
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from meg_tokens.behavior.analyses.sequential_sampling.models import TOKEN_INTERVAL_S
from meg_tokens.behavior.math.inference import (
    bca_confidence_interval,
    confidence_interval,
    departure_from_linearity,
    morey_within_sem,
    ols_slopes,
    one_sample_statistics,
    paired_subject_statistics,
    subject_summary_row,
)
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name
from meg_tokens.meg.evoked import build_quintile_groups


def _sign(signs: Mapping[tuple[str, int], float] | None, band: str, comp: int) -> float:
    return 1.0 if signs is None else float(signs.get((band, int(comp)), 1.0))


def _comp_keys(replicated_components: Mapping[str, Sequence[int]]) -> list[tuple[str, int]]:
    return list(
        dict.fromkeys((b, int(c)) for b, comps in replicated_components.items() for c in comps)
    )


def _naming_maps(
    naming_df: pd.DataFrame,
) -> tuple[dict[tuple[str, int], float], dict[tuple[str, int], bool]]:
    signs: dict[tuple[str, int], float] = {}
    reps: dict[tuple[str, int], bool] = {}
    if naming_df.empty:
        return signs, reps
    for r in naming_df.drop_duplicates(["band", "component"]).itertuples(index=False):
        key = (str(r.band), int(r.component))
        signs[key] = float(r.display_sign)
        reps[key] = not pd.isna(r.replicated) and bool(r.replicated)
    return signs, reps


def _comp_prefix(
    band: str, comp: int, labels: Mapping[tuple[str, int], str], lock: str, **extra: Any
) -> dict[str, Any]:
    c = int(comp)
    out: dict[str, Any] = {
        "band": band,
        "component": c,
        "assigned_label": labels.get((band, c), ""),
        "lock": lock,
    }
    out.update(extra)
    return out


def _shifted_time_mask(
    times: Sequence[float] | np.ndarray, time_shift_s: float
) -> tuple[np.ndarray, np.ndarray]:
    shifted = np.asarray(times, dtype=float) - float(time_shift_s)
    mask = (
        window_mask(shifted, const.COMMITMENT_SHIFT_WINDOW_S, tol=const.WINDOW_TOL_S)
        if time_shift_s != 0.0
        else np.ones(shifted.size, dtype=bool)
    )
    return shifted[mask], mask


def _append_cluster_rows(
    rows: list[dict[str, Any]],
    data: np.ndarray,
    times: np.ndarray,
    prefix: Mapping[str, Any],
    seed_seq: np.random.SeedSequence,
    n_permutations: int,
    n_jobs: int,
) -> None:
    child = int(seed_seq.spawn(1)[0].generate_state(1)[0])
    table = permutation_cluster_1samp_table(
        data,
        times,
        cluster_forming_p=const.CLUSTER_FORMING_ALPHA,
        n_permutations=n_permutations,
        tail=0,
        random_state=child,
        n_jobs=n_jobs,
    )
    rows.extend({**prefix, **row} for row in table.to_dict("records"))


def _balanced_error_contrast(
    scores: np.ndarray,
    counts: np.ndarray,
    names: Sequence[str],
    *,
    min_trials: int = const.MIN_ERROR_TRIALS_PER_SIDE,
) -> np.ndarray:
    """Speed-balanced right-minus-left error contrast with ``>= min_trials`` per side."""
    idx_map = index_by_name(names)
    sfx = "err-ev" if any("err-ev_" in k for k in idx_map) else "err-ch"
    pairs = [
        (idx_map[f"{sp}-{sfx}_right"], idx_map[f"{sp}-{sfx}_left"])
        for sp in const.TASK_CONDITION_KEYS
        if f"{sp}-{sfx}_right" in idx_map and f"{sp}-{sfx}_left" in idx_map
    ]
    out = np.full((scores.shape[0], *scores.shape[2:]), np.nan, dtype=float)
    for subj in range(scores.shape[0]):
        ok = [(ri, li) for ri, li in pairs if counts[subj, ri] >= 1 and counts[subj, li] >= 1]
        if not ok:
            continue
        if (
            sum(int(counts[subj, ri]) for ri, _ in ok) >= min_trials
            and sum(int(counts[subj, li]) for _, li in ok) >= min_trials
        ):
            out[subj] = np.mean([scores[subj, ri] - scores[subj, li] for ri, li in ok], axis=0)
    return out


def _cluster_component_fdr(table: pd.DataFrame, family: Sequence[str]) -> pd.DataFrame:
    keys = [*family, "band", "component"]
    p_component = table["p_cluster"].mask(
        table["cluster_idx"].eq(0) & table["cluster_forming_t"].notna(), 1.0
    )
    components = table[keys].assign(p_component=p_component)
    components = components.groupby(keys, as_index=False)["p_component"].min()
    adjusted = grouped_bh_fdr(components, family, p_col="p_component", alpha=const.FDR_ALPHA)
    return table.merge(adjusted[[*keys, "q_fdr"]], on=keys, validate="many_to_one")


def summarize_replication(
    cell: str,
    summary_df: pd.DataFrame,
    components_by_band: Mapping[str, np.ndarray],
    sources_by_band: Mapping[str, Sequence[str]],
    replication_by_band: Mapping[str, Mapping[str, np.ndarray]],
    *,
    reference_components_by_band: Mapping[str, np.ndarray] | None = None,
    reference_sources_by_band: Mapping[str, Sequence[str]] | None = None,
    seed: int = const.STATE_SPACE_STATS_SEED_BASE + const.STATS_SEED_OFFSETS["A1"],
    n_resamples: int = const.BOOTSTRAP_N_RESAMPLES,
) -> pd.DataFrame:
    """Summarize local replication and map each main PC rank to a local loading match."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for band in summary_df["band"].drop_duplicates().tolist():
        band_df = summary_df.loc[summary_df["band"] == band].sort_values("component")
        n_top = len(band_df)
        rep = replication_by_band[band]
        sh_cos = np.asarray(rep["split_half_abs_cosines"], dtype=float)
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
            sh_lo, sh_hi = bca_confidence_interval(
                sh_cos[:, pos], statistic=np.median, rng=rng, n_resamples=n_resamples
            )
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
                    "sh_med_ci95_low": sh_lo,
                    "sh_med_ci95_high": sh_hi,
                }
            )
    return pd.DataFrame(rows)


def compute_anatomical_loadings(
    cell: str,
    components_by_band: Mapping[str, np.ndarray],
    sources_by_band: Mapping[str, Sequence[str]],
    replicated_components: Mapping[str, Sequence[int]],
    *,
    display_signs: Mapping[tuple[str, int], float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Glasser 22-section weight shares, flags, and parcel-level loading table."""
    anat_rows: list[dict[str, Any]] = []
    parcel_frames: list[pd.DataFrame] = []
    vis_set = set(const.GLASSER_VISUAL_SECTIONS)
    pfc_set = set(const.GLASSER_PREFRONTAL_SECTIONS)
    ins_set = set(const.ANTERIOR_INSULA_STEMS)
    for band, comps in replicated_components.items():
        if not comps:
            continue
        sources = [str(s) for s in sources_by_band[band]]
        hemis = [s.rsplit("-", 1)[-1] for s in sources]
        stems = [s.split("_")[1] for s in sources]
        sections = [const.GLASSER_SECTION_BY_STEM[stem] for stem in stems]
        comp_mat = np.asarray(components_by_band[band], dtype=float)
        n_reg = len(sources)
        n3, n5, n10 = (max(1, int(round(f * n_reg))) for f in const.TOP_PARCEL_FRACTIONS)
        for comp in comps:
            comp_i = int(comp)
            w = comp_mat[comp_i - 1]
            abs_w = np.abs(w)
            w_sq = w * w
            total_sq = float(w_sq.sum())
            norm_sq = w_sq / total_sq if total_sq > 0.0 else np.zeros_like(w_sq)
            order = np.argsort(-abs_w, kind="mergesort")
            ranks = np.empty(n_reg, dtype=int)
            ranks[order] = np.arange(1, n_reg + 1)
            shares = dict.fromkeys(const.GLASSER_SECTIONS, 0.0)
            for idx, sec in enumerate(sections):
                shares[sec] += float(norm_sq[idx])
            top3_secs = sorted(shares, key=lambda s: (-shares[s], s))[: const.TOP_ANAT_SECTIONS_K]
            t3, t5, t10 = (";".join(sources[i] for i in order[:k]) for k in (n3, n5, n10))
            insula_flag = any(stems[i] in ins_set for i in order[:n5])
            visual_flag = any(s in vis_set for s in top3_secs) or any(
                sections[i] in vis_set for i in order[:n10]
            )
            anat_rows.extend(
                {
                    "band": band,
                    "component": comp_i,
                    "region_group": sec,
                    "weight_sq_share": shares[sec],
                    "top3_parcels": t3,
                    "top5_parcels": t5,
                    "top10_parcels": t10,
                    "prefrontal_flag": sec in pfc_set,
                    "visual_cortex_flag": visual_flag,
                    "insula_top5_flag": insula_flag,
                }
                for sec in const.GLASSER_SECTIONS
            )
            if n_reg:
                sign = _sign(display_signs, band, comp_i)
                p_cols = {
                    "cell": cell,
                    "band": band,
                    "component": comp_i,
                    "source": sources,
                    "hemi": hemis,
                    "stem": stems,
                    "region_group": sections,
                    "weight": w,
                    "display_sign": sign,
                    "oriented_weight": sign * w,
                    "abs_weight": abs_w,
                    "weight_sq": w_sq,
                    "rank": ranks,
                    "in_top3": ranks <= n3,
                    "in_top5": ranks <= n5,
                    "in_top10": ranks <= n10,
                }
                parcel_frames.append(pd.DataFrame(p_cols))
    parcel_df = pd.concat(parcel_frames, ignore_index=True) if parcel_frames else pd.DataFrame()
    return pd.DataFrame(anat_rows), parcel_df


def _dt_overlap_bins(
    dt: np.ndarray, is_a: np.ndarray, n_bins: int
) -> tuple[np.ndarray, int] | None:
    """Equal-count bin of each trial in the decision-time range shared by groups a and b.

    Bins are 0-based; trials outside the shared range get -1. Tied edges merge bins, so the
    number of bins found is returned too. None when the two groups do not overlap.
    """
    if not (is_a.any() and (~is_a).any()):
        return None
    lo = max(float(np.min(dt[is_a])), float(np.min(dt[~is_a])))
    hi = min(float(np.max(dt[is_a])), float(np.max(dt[~is_a])))
    if not hi > lo:
        return None
    in_ov = (dt >= lo) & (dt <= hi)
    edges = np.unique(np.quantile(dt[in_ov], np.linspace(0.0, 1.0, n_bins + 1)))
    bins = np.full(dt.size, -1, dtype=int)
    bins[in_ov] = pd.cut(dt[in_ov], bins=edges, include_lowest=True, labels=False)
    return bins, edges.size - 1


def _matched_pairs(
    group: pd.DataFrame, is_a: np.ndarray, n_bins: int
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Per shared-decision-time bin: trial positions of groups a and b and min(n_a, n_b) >= 1."""
    binned = _dt_overlap_bins(group["dt_ms"].to_numpy(dtype=float), is_a, n_bins)
    if binned is None:
        return []
    bins, n_found = binned
    pos = group.index.to_numpy(dtype=int)
    pairs = []
    for b_id in range(n_found):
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
    min_samples: int,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """Slopes of the mean trajectory of equal draws of groups a and b, per component.

    Each draw takes k trials of each group in every bin of every stratum; slopes are averaged
    over draws, then over speeds. None when a speed has no matched trials.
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
                draws.append(ols_slopes(t_win, mean_traj.T, min_n=min_samples))
        slopes_a.append(np.mean(draws_a, axis=0))
        slopes_b.append(np.mean(draws_b, axis=0))
        n_matched += sum(k for *_, k in pairs)
    return np.mean(slopes_a, axis=0), np.mean(slopes_b, axis=0), n_matched


_SAME_RISE_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("rl", "right_minus_left"),
    ("em", "easy_minus_misleading"),
)
# naming_criteria.tsv column suffix and the urgency_gate_slopes.tsv field it copies.
_SAME_RISE_NAMING_COLUMNS: tuple[tuple[str, str], ...] = (
    ("n", "n_subjects"),
    ("n_left_out", "n_subjects_left_out"),
    ("mean", "mean_val"),
    ("ci90_low", "ci90_low"),
    ("ci90_high", "ci90_high"),
    ("ci90_max_abs", "ci90_max_abs"),
    ("ci90_max_abs_over_rise", "ci90_max_abs_over_rise"),
)


def evaluate_urgency_gate(
    cell: str,
    enter_class12_by_band: Mapping[str, Mapping[str, Any]],
    enter_subject_records: Iterable[Mapping[str, Any]],
    replicated_components: Mapping[str, Sequence[int]],
    *,
    slope_window_s: tuple[float, float] = const.URGENCY_SLOPE_WINDOW_S,
    min_samples: int = const.URGENCY_SLOPE_MIN_SAMPLES,
) -> pd.DataFrame:
    """Evaluate the pre-press 12-class rise and the decision-time-matched "same rise" step.

    Same rise, on correct trials: Easy - Misleading matched on decision time within each speed
    (sides pooled) and Right - Left within each speed x trial type, 5 bins, equal draws per
    bin. D = largest absolute end of the 90% t interval of the contrast across participants,
    R = |mean of the 12 class slopes|; the step passes if D / R is below the limit on both.
    """
    urg_kw: dict[str, Any] = {"mean_key": "mean_val", "sem_key": "sem", "include_wilcoxon": True}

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
        row = {**pre, **subject_summary_row(vals_a, **urg_kw), "passed": False}
        row.update(overrides)
        return row

    rise_rows: list[dict[str, Any]] = []
    comp_keys: list[tuple[str, int]] = []
    for band, comps in replicated_components.items():
        if not comps:
            continue
        payload = enter_class12_by_band[band]
        times = np.asarray(payload["times"], dtype=float)
        cond_map = index_by_name(payload["names"])
        cond_idx = [cond_map[c] for c in const.TWELVE_CONDITIONS]
        win = window_mask(times, slope_window_s, tol=const.WINDOW_TOL_S)
        sub_scores = np.asarray(payload["scores"], dtype=float)[:, cond_idx][:, :, win]
        sub_counts = np.asarray(payload["counts"], dtype=int)[:, cond_idx]
        for comp in comps:
            comp_i = int(comp)
            slopes = ols_slopes(times[win], sub_scores[..., comp_i - 1], min_n=min_samples)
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
    rise_df.loc[mask, "q_fdr"] = grouped_bh_fdr(
        rise_df.loc[mask], p_col="p", q_col="q_fdr", alpha=const.FDR_ALPHA
    )["q_fdr"]
    rise_df["passed"] = np.isfinite(rise_df["q_fdr"]) & (rise_df["q_fdr"] < const.FDR_ALPHA)

    # One set of draws per participant, speed and contrast, shared by all components.
    rngs = {
        label: np.random.default_rng(const.URGENCY_MATCH_SEED) for _, label in _SAME_RISE_CONTRASTS
    }
    side_query = f"{const.CORRECT_QUERY} and choice_side in {list(const.SIDE_NAMES)}"
    right_code, n_bins = const.SIDE_CODE_BY_LABEL["right"], const.QUINTILE_COUNT
    group_slopes: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {lbl: [] for lbl in rngs}
    nan_pair = (np.full(len(comp_keys), np.nan), np.full(len(comp_keys), np.nan))
    for rec in enter_subject_records:
        trials = rec["trials"].reset_index(drop=True).query(side_query)
        trials = trials.dropna(subset=["dt_ms"])
        times = np.asarray(rec["times"], dtype=float)
        win = window_mask(times, slope_window_s, tol=const.WINDOW_TOL_S)
        scores = np.asarray(rec["scores"], dtype=float)
        band_pos = index_by_name(rec["bands"])
        traj = np.stack([scores[band_pos[b]][:, win, c - 1] for b, c in comp_keys], axis=-1)
        strata: dict[str, dict[str, list[Any]]] = {label: {} for label in rngs}
        for speed in const.TASK_CONDITIONS:
            in_speed = trials.loc[trials["condition"] == speed]
            em = in_speed.loc[in_speed["trial_class_name"].isin(("easy", "misleading"))]
            is_easy = em["trial_class_name"].eq("easy").to_numpy()
            strata["easy_minus_misleading"][speed] = [_matched_pairs(em, is_easy, n_bins)]
            strata["right_minus_left"][speed] = [
                _matched_pairs(grp, grp["choice_side"].eq(right_code).to_numpy(), n_bins)
                for grp in (
                    in_speed.loc[in_speed["trial_class_name"] == cls] for cls in const.TRIAL_CLASSES
                )
            ]
        for label, rng in rngs.items():
            res = _matched_group_slopes(rng, strata[label], traj, times[win], min_samples)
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
            lo, hi = confidence_interval(
                st["mean"], st["sem"], st["df"], coverage=const.URGENCY_SAME_RISE_COVERAGE
            )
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


def evaluate_choice_gate_terms(
    enter_fit_by_band: Mapping[str, Mapping[str, Any]],
    enter_err_ch_by_band: Mapping[str, Mapping[str, Any]],
    replicated_components: Mapping[str, Sequence[int]],
    *,
    window_s: tuple[float, float] = const.CHOICE_GATE_WINDOW_S,
    min_error_trials: int = const.MIN_ERROR_TRIALS_PER_SIDE,
) -> pd.DataFrame:
    """Compute pre-press Right-Left and error chosen-side terms for the choice gate."""
    rows: list[dict[str, Any]] = []
    for band, comps in replicated_components.items():
        if not comps:
            continue
        fit = enter_fit_by_band[band]
        ec = enter_err_ch_by_band[band]
        times = np.asarray(fit["times"], dtype=float)
        win = window_mask(times, window_s, tol=const.WINDOW_TOL_S)
        ec_times = np.asarray(ec.get("times", times), dtype=float)
        ec_win_mask = window_mask(ec_times, window_s, tol=const.WINDOW_TOL_S)
        if not win.any() or not ec_win_mask.any():
            continue
        f_sc = np.asarray(fit["scores"], dtype=float)
        f_idx = index_by_name(fit["names"])
        r_fit = 0.5 * (f_sc[:, f_idx["fast-right"]] + f_sc[:, f_idx["slow-right"]])
        l_fit = 0.5 * (f_sc[:, f_idx["fast-left"]] + f_sc[:, f_idx["slow-left"]])
        right_win = r_fit[:, win].mean(axis=1)
        left_win = l_fit[:, win].mean(axis=1)
        ec_diff = _balanced_error_contrast(
            np.asarray(ec["scores"], dtype=float),
            np.asarray(ec["counts"], dtype=int),
            ec["names"],
            min_trials=min_error_trials,
        )
        ec_win = ec_diff[:, ec_win_mask].mean(axis=1)
        for comp in comps:
            k = int(comp) - 1
            rl_st = paired_subject_statistics(right_win[:, k], left_win[:, k])
            ec_st = one_sample_statistics(ec_win[:, k])
            rows.append(
                {
                    "band": band,
                    "component": int(comp),
                    "choice_rl_mean_diff": float(rl_st["mean_difference"]),
                    "choice_rl_t": float(rl_st["t"]),
                    "choice_rl_p": float(rl_st["p"]),
                    "choice_rl_q_fdr": np.nan,
                    "choice_rl_pass": False,
                    "choice_err_ch_n": int(ec_st["n_subjects"]),
                    "choice_err_ch_mean": float(ec_st["mean"]),
                    "choice_err_ch_t": float(ec_st["t"]),
                    "choice_err_ch_p": float(ec_st["p"]),
                    "choice_err_ch_q_fdr": np.nan,
                    "choice_err_ch_pass": False,
                }
            )
    if not rows:
        return pd.DataFrame()
    df = grouped_bh_fdr(
        pd.DataFrame(rows), p_col="choice_rl_p", q_col="choice_rl_q_fdr", alpha=const.FDR_ALPHA
    )
    df = grouped_bh_fdr(
        df, p_col="choice_err_ch_p", q_col="choice_err_ch_q_fdr", alpha=const.FDR_ALPHA
    )
    rl_q = df["choice_rl_q_fdr"]
    ec_q = df["choice_err_ch_q_fdr"]
    rl_diff = df["choice_rl_mean_diff"]
    ec_mean = df["choice_err_ch_mean"]
    df["choice_rl_pass"] = np.isfinite(rl_q) & (rl_q < const.FDR_ALPHA)
    same_sign = (
        np.isfinite(rl_diff)
        & np.isfinite(ec_mean)
        & (rl_diff != 0.0)
        & (np.sign(rl_diff) == np.sign(ec_mean))
    )
    df["choice_err_ch_pass"] = np.isfinite(ec_q) & (ec_q < const.FDR_ALPHA) & same_sign
    return df


def compute_display_signs(
    urgency_df: pd.DataFrame,
    choice_terms_df: pd.DataFrame,
) -> dict[tuple[str, int], float]:
    """Orient components so rising urgency slopes are positive and Right > Left for choice."""
    signs: dict[tuple[str, int], float] = {}
    choice_map = {
        (str(r.band), int(r.component)): (bool(r.choice_rl_pass), float(r.choice_rl_mean_diff))
        for r in choice_terms_df.itertuples(index=False)
    }
    if not urgency_df.empty:
        rise_sub = urgency_df.loc[
            (urgency_df["test_type"] == "rise_summary")
            & (urgency_df["contrast_or_class"] == "min_abs_t")
        ]
        for row in rise_sub.itertuples(index=False):
            key = (str(row.band), int(row.component))
            mean_rise = float(row.mean_val)
            rl_pass, rl_diff = choice_map.get(key, (False, np.nan))
            if bool(row.passed):
                signs[key] = 1.0 if mean_rise >= 0.0 else -1.0
            elif rl_pass and np.isfinite(rl_diff):
                signs[key] = 1.0 if rl_diff >= 0.0 else -1.0
            else:
                signs[key] = -1.0 if (np.isfinite(mean_rise) and mean_rise < 0.0) else 1.0
    for key, (rl_pass, rl_diff) in choice_map.items():
        s_val = -1.0 if (rl_pass and np.isfinite(rl_diff) and rl_diff < 0.0) else 1.0
        signs.setdefault(key, s_val)
    return signs


def build_naming_criteria(
    cell: str,
    replication_df: pd.DataFrame,
    anat_df: pd.DataFrame,
    urgency_df: pd.DataFrame,
    choice_terms_df: pd.DataFrame,
) -> pd.DataFrame:
    """Assemble naming gate table with urgency gate and provisional choice/evidence."""
    display_signs = compute_display_signs(urgency_df, choice_terms_df)
    urg_set = set(const.URGENCY_GATE_SECTIONS)
    ch_set = set(const.CHOICE_GATE_SECTIONS)
    anat_map: dict[tuple[str, int], tuple[list[str], bool, bool]] = {}
    if not anat_df.empty:
        sorted_anat = anat_df.sort_values(
            ["weight_sq_share", "region_group"], ascending=[False, True]
        )
        for (b_k, c_k), grp in sorted_anat.groupby(["band", "component"], sort=False):
            anat_map[(str(b_k), int(c_k))] = (
                grp["region_group"].head(const.TOP_ANAT_SECTIONS_K).tolist(),
                bool(grp["visual_cortex_flag"].iloc[0]),
                bool(grp["insula_top5_flag"].iloc[0]),
            )
    urg_map: dict[tuple[str, int, str, str], Any] = {}
    for r in urgency_df.itertuples(index=False):
        urg_map.setdefault(
            (str(r.band), int(r.component), str(r.test_type), str(r.contrast_or_class)), r
        )
    ch_rows = choice_terms_df.itertuples(index=False)
    choice_map = {(str(r.band), int(r.component)): r for r in ch_rows}
    rows: list[dict[str, Any]] = []
    for rep in replication_df.itertuples(index=False):
        band = str(rep.band)
        comp = int(rep.component)
        replicated = bool(rep.named)
        key = (band, comp)
        sign = _sign(display_signs, band, comp) if replicated else 1.0
        top3_list, vis_flag, ins_flag = (
            anat_map.get(key, ([], False, False)) if replicated else ([], False, False)
        )
        top3_str = ";".join(top3_list)
        r_min = urg_map.get((*key, "rise_summary", "min_abs_t")) if replicated else None
        same_rows = [
            (tag, urg_map.get((*key, "same_rise", label)) if replicated else None)
            for tag, label in _SAME_RISE_CONTRASTS
        ]
        urg_rise: Any = bool(r_min.passed) if r_min is not None else pd.NA
        urg_rank_t = float(r_min.t) if r_min is not None else np.nan
        urg_same: Any = (
            all(r is not None and bool(r.passed) for _, r in same_rows)
            if (replicated and not urgency_df.empty)
            else pd.NA
        )
        same_cols = {"urgency_rise_abs_mean_slope": np.nan}
        for tag, r in same_rows:
            for col, field in _SAME_RISE_NAMING_COLUMNS:
                same_cols[f"urgency_{tag}_{col}"] = np.nan if r is None else getattr(r, field)
            if r is not None:
                same_cols["urgency_rise_abs_mean_slope"] = r.rise_abs_mean_slope
        ch_row = choice_map.get(key)
        ch_rl_pass: Any = bool(ch_row.choice_rl_pass) if ch_row is not None else pd.NA
        ch_ec_pass: Any = bool(ch_row.choice_err_ch_pass) if ch_row is not None else pd.NA
        ch_rank_t = abs(float(ch_row.choice_rl_t)) if ch_row is not None else np.nan
        urg_qual = [s for s in top3_list if s in urg_set]

        for cand in const.COMPONENT_CANDIDATE_LABELS:
            is_urg = cand == "urgency"
            is_ch = cand == "choice"
            if not replicated:
                anat_pass: Any = pd.NA
                g_pass: Any = False
                g_status = "not_replicated"
                g_rank_t = np.nan
                caveat_note = ""
            else:
                caveats = ["visual_event_caveat"] if (vis_flag or band == "alpha") else []
                if ins_flag or (is_urg and urg_qual == ["Insular and Frontal Opercular Cortex"]):
                    caveats.append("insula_hauk2011_3cm_operculum_caveat")
                caveat_note = "; ".join(caveats)
                if is_urg:
                    anat_pass = bool(urg_qual)
                    g_pass = bool(anat_pass and urg_rise is True and urg_same is True)
                    g_status = "gate_unmet"
                    g_rank_t = urg_rank_t
                elif is_ch:
                    anat_pass = any(s in ch_set for s in top3_list)
                    g_pass = pd.NA
                    g_status = "provisional_pending_a5_a7"
                    g_rank_t = ch_rank_t
                else:
                    anat_pass = pd.NA
                    g_pass = pd.NA
                    g_status = "provisional_pending_a5_a7"
                    g_rank_t = np.nan
            rows.append(
                {
                    "cell": cell,
                    "band": band,
                    "component": comp,
                    "evr": float(rep.evr),
                    "replicated": replicated,
                    "candidate_label": cand,
                    "top3_anat_groups": top3_str,
                    "anat_required": cand != "evidence",
                    "anat_pass": anat_pass,
                    "visual_cortex_flag": vis_flag,
                    "insula_top5_flag": ins_flag,
                    "urgency_rise_pass": urg_rise if (replicated and is_urg) else pd.NA,
                    **{k: v if (replicated and is_urg) else np.nan for k, v in same_cols.items()},
                    "urgency_same_pass": urg_same if (replicated and is_urg) else pd.NA,
                    "choice_rl_pass": ch_rl_pass if (replicated and is_ch) else pd.NA,
                    "choice_err_ch_pass": ch_ec_pass if (replicated and is_ch) else pd.NA,
                    "choice_a7_pass": pd.NA,
                    "evidence_spd_pass": pd.NA,
                    "evidence_efilt_pass": pd.NA,
                    "gate_pass": g_pass,
                    "gate_rank_t": g_rank_t,
                    "rank_among_passers": pd.NA,
                    "gate_status": g_status,
                    "assigned_quoted_label": "",
                    "assigning_test": "",
                    "visual_check_status": "pending",
                    "visual_check_note": "",
                    "caveat_note": caveat_note,
                    "display_sign": sign,
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["rank_among_passers"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    urg_mask = (df["candidate_label"] == "urgency") & (df["gate_pass"] == True)  # noqa: E712
    for band in df.loc[urg_mask, "band"].unique().tolist():
        passers = df.loc[urg_mask & (df["band"] == band)].sort_values(
            ["gate_rank_t", "evr", "component"], ascending=[False, False, True]
        )
        for rank, idx in enumerate(passers.index, start=1):
            df.at[idx, "rank_among_passers"] = rank
            df.at[idx, "assigning_test"] = const.ASSIGNING_TESTS["urgency"]
            df.at[idx, "gate_status"] = "primary" if rank == 1 else "secondary_passer"
            if rank == 1:
                df.at[idx, "assigned_quoted_label"] = "urgency"
    return df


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
    assigned_labels: Mapping[tuple[str, int], str],
    *,
    display_signs: Mapping[tuple[str, int], float] | None = None,
    time_shift_s: float = 0.0,
    eval_windows_s: Mapping[str, tuple[float, float]] | None = None,
    seed: int = const.STATE_SPACE_STATS_SEED_BASE + const.STATS_SEED_OFFSETS["A2"],
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Run 1D temporal cluster tests on fit, class12, quintile, and evaluation windows."""
    seed_seq = np.random.SeedSequence(seed)
    rows: list[dict[str, Any]] = []
    for band, comps in replicated_components.items():
        if not comps:
            continue
        proj = projections_by_band[band]
        t_use, t_mask = _shifted_time_mask(proj["times"], time_shift_s)
        fit_map = _fit_contrasts(
            np.asarray(proj["fit_scores"], dtype=float)[:, :, t_mask], proj["fit_names"]
        )
        contrasts: dict[str, tuple[np.ndarray, np.ndarray]] = {
            name: (arr, t_use) for name, arr in fit_map.items()
        }
        if eval_windows_s:
            for w_name, win in eval_windows_s.items():
                w_mask = window_mask(t_use, win, tol=const.WINDOW_TOL_S)
                if w_mask.any():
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
            comp_i = int(comp)
            sign = _sign(display_signs, band, comp_i)
            for c_name, (arr, t_seg) in contrasts.items():
                pre = _comp_prefix(band, comp_i, assigned_labels, lock, contrast=c_name)
                _append_cluster_rows(
                    rows, sign * arr[:, :, comp_i - 1], t_seg, pre, seed_seq, n_permutations, n_jobs
                )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return _cluster_component_fdr(df, ("lock", "contrast"))


def compute_lock_scalar_windows(
    lock: str,
    projections_by_band: Mapping[str, Mapping[str, Any]],
    replicated_components: Mapping[str, Sequence[int]],
    assigned_labels: Mapping[tuple[str, int], str],
    *,
    windows_s: Mapping[str, tuple[float, float]] = const.A2_SCALAR_WINDOWS_S,
    display_signs: Mapping[tuple[str, int], float] | None = None,
    time_shift_s: float = 0.0,
) -> pd.DataFrame:
    """Evaluate scalar window means on fit contrasts across replicated components."""
    rows: list[dict[str, Any]] = []
    for band, comps in replicated_components.items():
        if not comps:
            continue
        proj = projections_by_band[band]
        times = np.asarray(proj["times"], dtype=float) - float(time_shift_s)
        contrasts = _fit_contrasts(np.asarray(proj["fit_scores"], dtype=float), proj["fit_names"])
        for w_name, win in windows_s.items():
            w_mask = window_mask(times, win, tol=const.WINDOW_TOL_S)
            if not w_mask.any():
                continue
            for comp in comps:
                comp_i = int(comp)
                sign = _sign(display_signs, band, comp_i)
                for c_name, arr in contrasts.items():
                    pre = _comp_prefix(
                        band, comp_i, assigned_labels, lock, window=w_name, contrast=c_name
                    )
                    vals = sign * arr[:, w_mask, comp_i - 1].mean(axis=1)
                    rows.append({**pre, **subject_summary_row(vals, sem_key="sem")})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return grouped_bh_fdr(
        df, ("window", "contrast"), p_col="p", q_col="q_fdr", alpha=const.FDR_ALPHA
    )


def compute_quintile_slopes(
    lock: str,
    quintiles_by_band: Mapping[str, Mapping[str, Any]],
    replicated_components: Mapping[str, Sequence[int]],
    assigned_labels: Mapping[tuple[str, int], str],
    *,
    windows_s: Mapping[str, tuple[float, float]] | None = None,
    display_signs: Mapping[tuple[str, int], float] | None = None,
) -> pd.DataFrame:
    """Regress quintile-mean PC scores on quintile_dt_ms (s) and test nonlinearity."""
    win_map = const.A2_SCALAR_WINDOWS_S if windows_s is None else windows_s
    rows: list[dict[str, Any]] = []
    for band, comps in replicated_components.items():
        if not comps:
            continue
        qdat = quintiles_by_band[band]
        times = np.asarray(qdat["times"], dtype=float)
        scores = np.asarray(qdat["scores"], dtype=float)
        dt_s = np.asarray(qdat["dt_ms"], dtype=float) / 1000.0
        qidx = index_by_name(qdat["names"])
        f_idx = [qidx[f"fast-q{q}"] for q in range(1, const.QUINTILE_COUNT + 1)]
        s_idx = [qidx[f"slow-q{q}"] for q in range(1, const.QUINTILE_COUNT + 1)]
        sf = scores[:, f_idx]
        ss = scores[:, s_idx]
        df_dt = dt_s[:, f_idx]
        ds_dt = dt_s[:, s_idx]
        speed_specs = (
            ("fast", sf, df_dt),
            ("slow", ss, ds_dt),
            ("pooled", 0.5 * (sf + ss), 0.5 * (df_dt + ds_dt)),
        )
        for sp_name, sp_scores, sp_dt in speed_specs:
            for w_name, win in win_map.items():
                w_mask = window_mask(times, win, tol=const.WINDOW_TOL_S)
                if not w_mask.any():
                    continue
                win_mean = sp_scores[:, :, w_mask].mean(axis=2)
                for comp in comps:
                    comp_i = int(comp)
                    prof = _sign(display_signs, band, comp_i) * win_mean[:, :, comp_i - 1]
                    slopes = ols_slopes(sp_dt, prof, min_n=const.QUINTILE_COUNT)
                    complete = np.all(np.isfinite(prof) & np.isfinite(sp_dt), axis=1)
                    lin_f = float("nan")
                    lin_p = float("nan")
                    if int(complete.sum()) >= 4:
                        positions = sp_dt[complete].mean(axis=0)
                        if np.ptp(positions) > 0.0:
                            try:
                                om = departure_from_linearity(prof[complete], positions)["omnibus"]
                                lin_f = float(om["F"])
                                lin_p = float(om["p"])
                            except np.linalg.LinAlgError:
                                pass
                    pre = _comp_prefix(
                        band, comp_i, assigned_labels, lock, speed=sp_name, window=w_name
                    )
                    lin_sfx = {"linearity_F": lin_f, "linearity_p": lin_p}
                    rows.append(
                        {
                            **pre,
                            **subject_summary_row(slopes, mean_key="mean_slope_per_s"),
                            **lin_sfx,
                        }
                    )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return grouped_bh_fdr(df, ("speed", "window"), p_col="p", q_col="q_fdr", alpha=const.FDR_ALPHA)


def _fast_slow_bins(
    trials: pd.DataFrame, query: str, n_bins: int
) -> tuple[pd.DataFrame, np.ndarray, int] | None:
    """Trials of ``query`` in the decision-time range shared by Fast and Slow, and their bins.

    The trial index is the trial's position in the single-trial scores. None without overlap.
    """
    sel = trials.reset_index(drop=True).query(query).dropna(subset=["dt_ms"])
    sel = sel.loc[sel["condition"].isin(const.TASK_CONDITIONS)]
    is_fast = sel["condition"].eq(const.FAST_CONDITION).to_numpy(dtype=bool)
    binned = _dt_overlap_bins(sel["dt_ms"].to_numpy(dtype=float), is_fast, n_bins)
    if binned is None:
        return None
    bins, n_found = binned
    return sel.loc[bins >= 0], bins[bins >= 0], n_found


def _bin_differences(
    vals: np.ndarray, ok: np.ndarray, bins: np.ndarray, n_found: int, is_fast: np.ndarray
) -> dict[int, tuple[float, float]]:
    """Per bin holding both speeds: Fast mean minus Slow mean of ``vals`` and its weight.

    The weight is n_fast * n_slow / (n_fast + n_slow), counting trials where ``ok``.
    """
    out = {}
    for b_id in range(n_found):
        f_m = (bins == b_id) & ok & is_fast
        s_m = (bins == b_id) & ok & ~is_fast
        if f_m.any() and s_m.any():
            n_f, n_s = int(f_m.sum()), int(s_m.sum())
            out[b_id] = (float(vals[f_m].mean() - vals[s_m].mean()), n_f * n_s / (n_f + n_s))
    return out


def _holm(p_values: pd.Series) -> np.ndarray:
    """Holm-adjusted p values; non-finite p values stay NaN."""
    p = p_values.to_numpy(dtype=float)
    out = np.full(p.size, np.nan)
    finite = np.isfinite(p)
    if finite.any():
        out[finite] = multipletests(p[finite], method="holm")[1]
    return out


def compute_shared_quintile_fast_vs_slow(
    lock: str,
    subject_records: Iterable[Mapping[str, Any]],
    named_components: Mapping[str, Sequence[int]],
    assigned_labels: Mapping[tuple[str, int], str],
    *,
    windows_s: Mapping[str, tuple[float, float]] | None = None,
    display_signs: Mapping[tuple[str, int], float] | None = None,
    time_shift_s: float = 0.0,
    n_bins: int = const.QUINTILE_COUNT,
) -> pd.DataFrame:
    """Fast minus Slow at matched decision time on the components named "urgency" only.

    Per participant, the shared Fast/Slow decision-time range is cut into ``n_bins``
    equal-count bins; Fast minus Slow of the window-mean score is averaged over the bins.
    Participants without both speeds in every bin are left out. Two-sided one-sample t-test;
    ``p_holm`` is Holm-adjusted across the named components within each window.
    """
    win_map = const.A2_SCALAR_WINDOWS_S if windows_s is None else windows_s
    accum: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    bin_counts: dict[tuple[str, int, str], list[int]] = defaultdict(list)
    n_total = 0

    def _row(band: str, comp: int, w_name: str, diffs: Sequence[float]) -> dict[str, Any]:
        key = (band, comp, w_name)
        return {
            **_comp_prefix(band, comp, assigned_labels, lock, window=w_name),
            **subject_summary_row(diffs, include_q_fdr=False, include_n_positive=True),
            "mean_n_common_bins": sum(bin_counts[key]) / n_total if n_total else np.nan,
            "n_subjects_excluded": n_total - len(diffs),
        }

    columns = [*_row("", 0, "", []), "p_holm"]
    comp_keys = _comp_keys(named_components)
    if not comp_keys:
        return pd.DataFrame(columns=columns)
    for rec in subject_records:
        n_total += 1
        binned = _fast_slow_bins(rec["trials"], const.ELIGIBLE_QUERY, n_bins)
        if binned is None:
            continue
        ov, bins, n_found = binned
        ov_pos = ov.index.to_numpy(dtype=int)
        is_fast = ov["condition"].eq(const.FAST_CONDITION).to_numpy(dtype=bool)
        times = np.asarray(rec["times"], dtype=float) - float(time_shift_s)
        scores = np.asarray(rec["scores"], dtype=float)
        band_pos = index_by_name(rec["bands"])
        for w_name, win in win_map.items():
            w_mask = window_mask(times, win, tol=const.WINDOW_TOL_S)
            if not w_mask.any():
                continue
            for band, comp in comp_keys:
                if band not in band_pos:
                    continue
                c_win = scores[band_pos[band]][ov_pos][:, w_mask, comp - 1]
                ok = np.all(np.isfinite(c_win), axis=1)
                vals = _sign(display_signs, band, comp) * c_win.mean(axis=1)
                bin_diffs = _bin_differences(vals, ok, bins, n_found, is_fast)
                bin_counts[(band, comp, w_name)].append(len(bin_diffs))
                if len(bin_diffs) == n_bins:
                    diffs = [d for d, _ in bin_diffs.values()]
                    accum[(band, comp, w_name)].append(float(np.mean(diffs)))
    rows = [
        _row(band, comp, w_name, accum[(band, comp, w_name)])
        for band, comp in comp_keys
        for w_name in win_map
    ]
    df = pd.DataFrame(rows, columns=columns)
    df["p_holm"] = df.groupby("window")["p"].transform(_holm)
    return df


def compute_fast_slow_bins(
    lock: str,
    subject_records: Iterable[Mapping[str, Any]],
    named_components: Mapping[str, Sequence[int]],
    assigned_labels: Mapping[tuple[str, int], str],
    *,
    windows_s: Mapping[str, tuple[float, float]] | None = None,
    display_signs: Mapping[tuple[str, int], float] | None = None,
    time_shift_s: float = 0.0,
    n_bins: int = const.QUINTILE_COUNT,
) -> pd.DataFrame:
    """Mean window score per participant, matched-decision-time bin and speed ("urgency" only).

    Each row also holds the trial count and the bin's mean decision time over both speeds (s).
    """
    win_map = const.A2_SCALAR_WINDOWS_S if windows_s is None else windows_s
    comp_keys = _comp_keys(named_components)
    rows: list[dict[str, Any]] = []
    for rec in subject_records:
        binned = _fast_slow_bins(rec["trials"], const.ELIGIBLE_QUERY, n_bins)
        if binned is None:
            continue
        ov, bins, n_found = binned
        ov_pos = ov.index.to_numpy(dtype=int)
        is_fast = ov["condition"].eq(const.FAST_CONDITION).to_numpy(dtype=bool)
        dt_s = ov["dt_ms"].to_numpy(dtype=float) / 1000.0
        times = np.asarray(rec["times"], dtype=float) - float(time_shift_s)
        scores = np.asarray(rec["scores"], dtype=float)
        band_pos = index_by_name(rec["bands"])
        for w_name, win in win_map.items():
            w_mask = window_mask(times, win, tol=const.WINDOW_TOL_S)
            if not w_mask.any():
                continue
            for band, comp in comp_keys:
                if band not in band_pos:
                    continue
                c_win = scores[band_pos[band]][ov_pos][:, w_mask, comp - 1]
                ok = np.all(np.isfinite(c_win), axis=1)
                vals = _sign(display_signs, band, comp) * c_win.mean(axis=1)
                pre = _comp_prefix(band, comp, assigned_labels, lock, window=w_name)
                for b_id in range(n_found):
                    in_bin = bins == b_id
                    for speed, in_speed in zip(const.TASK_CONDITIONS, (is_fast, ~is_fast)):
                        sel = in_bin & in_speed & ok
                        rows.append(
                            {
                                **pre,
                                "subject": rec["subject"],
                                "bin": b_id + 1,
                                "speed": speed,
                                "mean_score": float(vals[sel].mean()) if sel.any() else np.nan,
                                "n_trials": int(sel.sum()),
                                "mean_dt_s": float(dt_s[in_bin].mean()),
                            }
                        )
    return pd.DataFrame(rows)


def compute_fast_slow_checks(
    lock: str,
    subject_records: Iterable[Mapping[str, Any]],
    named_components: Mapping[str, Sequence[int]],
    assigned_labels: Mapping[tuple[str, int], str],
    first_condition: Mapping[str, str],
    *,
    windows_s: Mapping[str, tuple[float, float]] | None = None,
    display_signs: Mapping[tuple[str, int], float] | None = None,
    time_shift_s: float = 0.0,
    n_bins: int = const.QUINTILE_COUNT,
) -> pd.DataFrame:
    """Checks of the matched-decision-time Fast minus Slow on the components named "urgency".

    One row per check: correct trials only (bins weighted by n_fast * n_slow / (n_fast +
    n_slow)); trial class matched within bins (Fast - Slow within each class, classes combined
    with that weight, bins averaged with equal weight); the planned value in participants whose
    first block was Fast, and in those whose first block was Slow (one-sample t-tests); their
    difference (Welch t-test); and the intercept of an ordinary least-squares regression of the
    planned value on block order coded +1/2 (Fast first) and -1/2 (Slow first).
    ``first_condition`` maps each participant to "fast" or "slow". ``n_subjects_excluded``
    counts participants without a value for the check's measure.
    """
    win_map = const.A2_SCALAR_WINDOWS_S if windows_s is None else windows_s
    comp_keys = _comp_keys(named_components)
    values: dict[tuple[str, str, int, str], dict[str, float]] = defaultdict(dict)
    selections = (("planned", const.ELIGIBLE_QUERY), ("correct_trials_only", const.CORRECT_QUERY))
    n_total = 0
    for rec in subject_records:
        n_total += 1
        times = np.asarray(rec["times"], dtype=float) - float(time_shift_s)
        scores = np.asarray(rec["scores"], dtype=float)
        band_pos = index_by_name(rec["bands"])
        for selection, query in selections:
            binned = _fast_slow_bins(rec["trials"], query, n_bins)
            if binned is None:
                continue
            ov, bins, n_found = binned
            ov_pos = ov.index.to_numpy(dtype=int)
            is_fast = ov["condition"].eq(const.FAST_CONDITION).to_numpy(dtype=bool)
            classes = ov["trial_class_name"].astype(str).to_numpy()
            for w_name, win in win_map.items():
                w_mask = window_mask(times, win, tol=const.WINDOW_TOL_S)
                if not w_mask.any():
                    continue
                for band, comp in comp_keys:
                    if band not in band_pos:
                        continue
                    c_win = scores[band_pos[band]][ov_pos][:, w_mask, comp - 1]
                    ok = np.all(np.isfinite(c_win), axis=1)
                    vals = _sign(display_signs, band, comp) * c_win.mean(axis=1)
                    by_bin = _bin_differences(vals, ok, bins, n_found, is_fast)
                    if len(by_bin) < n_bins:
                        continue
                    diffs, weights = np.array(list(by_bin.values())).T
                    key = (band, comp, w_name)
                    if selection == "correct_trials_only":
                        values[(selection, *key)][rec["subject"]] = float(
                            np.average(diffs, weights=weights)
                        )
                        continue
                    values[(selection, *key)][rec["subject"]] = float(np.mean(diffs))
                    per_class = [
                        _bin_differences(vals, ok & (classes == c), bins, n_found, is_fast)
                        for c in np.unique(classes)
                    ]
                    matched = []
                    for b_id in range(n_found):
                        dw = np.array([pc[b_id] for pc in per_class if b_id in pc]).reshape(-1, 2)
                        if dw.size:
                            matched.append(np.average(dw[:, 0], weights=dw[:, 1]))
                    if len(matched) == n_bins:
                        values[("trial_class_matched", *key)][rec["subject"]] = float(
                            np.mean(matched)
                        )

    stat_keys = ("mean", "ci95_low", "ci95_high", "t", "p")
    fast_key = const.CONDITION_KEYS[const.FAST_CONDITION]
    rows: list[dict[str, Any]] = []
    for band, comp in comp_keys:
        for w_name in win_map:
            planned = values[("planned", band, comp, w_name)]
            v = np.array(list(planned.values()), dtype=float)
            is_ff = np.array([first_condition[sub] == fast_key for sub in planned], dtype=bool)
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
            correct = list(values[("correct_trials_only", band, comp, w_name)].values())
            matched = list(values[("trial_class_matched", band, comp, w_name)].values())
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
                    **_comp_prefix(band, comp, assigned_labels, lock, window=w_name),
                    "check": check,
                    "n_subjects": int(stat["n_subjects"]),
                    "n_subjects_excluded": n_total - n_measured,
                    "mean_diff": float(stat["mean"]),
                    **{k: float(stat.get(k, np.nan)) for k in stat_keys[1:]},
                }
                for check, n_measured, stat in checks
            )
    return pd.DataFrame(rows)


def compute_error_decoupling(
    lock: str,
    err_ev_by_band: Mapping[str, Mapping[str, Any]],
    err_ch_by_band: Mapping[str, Mapping[str, Any]],
    replicated_components: Mapping[str, Sequence[int]],
    assigned_labels: Mapping[tuple[str, int], str],
    *,
    unchosen_subject_records: Iterable[Mapping[str, Any]] | None = None,
    display_signs: Mapping[tuple[str, int], float] | None = None,
    time_shift_s: float = 0.0,
    min_error_trials: int = const.MIN_ERROR_TRIALS_PER_SIDE,
    seed: int = const.STATE_SPACE_STATS_SEED_BASE + const.STATS_SEED_OFFSETS["A2"] + 50,
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Run temporal cluster tests on err_ev, err_ch, and unchosen-lead error trials."""
    seed_seq = np.random.SeedSequence(seed)
    rows: list[dict[str, Any]] = []
    curves: dict[str, dict[str, np.ndarray]] = {}
    for band, comps in replicated_components.items():
        if not comps:
            continue
        ev = err_ev_by_band[band]
        ec = err_ch_by_band[band]
        t_use, t_mask = _shifted_time_mask(ev["times"], time_shift_s)
        ev_diff, ec_diff = (
            _balanced_error_contrast(
                np.asarray(src["scores"], dtype=float)[:, :, t_mask],
                np.asarray(src["counts"], dtype=int),
                src["names"],
                min_trials=min_error_trials,
            )
            for src in (ev, ec)
        )
        all_specs = (
            ("err_ev_diff", ev_diff),
            ("err_ch_diff", ec_diff),
            ("err_ch_minus_err_ev", ec_diff - ev_diff),
        )
        for comp in comps:
            comp_i = int(comp)
            sign = _sign(display_signs, band, comp_i)
            sample = {"times": t_use}
            curves[f"{lock}/{band}/pc{comp_i}"] = sample
            for c_name, arr in all_specs:
                data = sign * arr[:, :, comp_i - 1]
                data = data[np.isfinite(data).all(axis=1)]
                if c_name in ("err_ev_diff", "err_ch_diff"):
                    sample[c_name] = data
                pre = _comp_prefix(
                    band, comp_i, assigned_labels, lock, subset="all_errors", contrast=c_name
                )
                _append_cluster_rows(rows, data, t_use, pre, seed_seq, n_permutations, n_jobs)

    if unchosen_subject_records is not None:
        unchosen_curves: dict[tuple[str, int], list[np.ndarray]] = {
            k: [] for k in _comp_keys(replicated_components)
        }
        t_use_ref, _ = _shifted_time_mask(
            next(iter(err_ev_by_band.values()))["times"], time_shift_s
        )
        for rec in unchosen_subject_records:
            trials: pd.DataFrame = rec["trials"].reset_index(drop=True)
            sub_tr = trials.query(const.UNCHOSEN_LEAD_ERROR_QUERY)
            if sub_tr.empty:
                continue
            _, t_mask = _shifted_time_mask(rec["times"], time_shift_s)
            r_pos = sub_tr.loc[sub_tr["choice_side"] == 1].index.to_numpy(dtype=int)
            l_pos = sub_tr.loc[sub_tr["choice_side"] == 2].index.to_numpy(dtype=int)
            if r_pos.size < min_error_trials or l_pos.size < min_error_trials:
                continue
            scores = np.asarray(rec["scores"], dtype=float)
            band_pos = index_by_name(rec["bands"])
            for band, comps in replicated_components.items():
                if not comps or band not in band_pos:
                    continue
                b_sc = scores[band_pos[band]][:, t_mask]
                for comp in comps:
                    comp_i = int(comp)
                    r_arr = b_sc[r_pos, :, comp_i - 1]
                    l_arr = b_sc[l_pos, :, comp_i - 1]
                    r_arr = r_arr[np.all(np.isfinite(r_arr), axis=1)]
                    l_arr = l_arr[np.all(np.isfinite(l_arr), axis=1)]
                    if r_arr.shape[0] >= min_error_trials and l_arr.shape[0] >= min_error_trials:
                        sign = _sign(display_signs, band, comp_i)
                        unchosen_curves[(band, comp_i)].append(
                            sign * (r_arr.mean(axis=0) - l_arr.mean(axis=0))
                        )
        for (band, comp), participant_curves in unchosen_curves.items():
            pre = _comp_prefix(
                band,
                comp,
                assigned_labels,
                lock,
                subset="unchosen_lead_errors",
                contrast="err_ch_diff",
            )
            data = np.asarray(participant_curves).reshape(len(participant_curves), t_use_ref.size)
            _append_cluster_rows(rows, data, t_use_ref, pre, seed_seq, n_permutations, n_jobs)
    df = pd.DataFrame(rows)
    if df.empty:
        return df, curves
    return _cluster_component_fdr(df, ("lock", "subset", "contrast")), curves


def build_class_trajectories(
    cell: str,
    class12_by_lock_band: Mapping[str, Mapping[str, Mapping[str, Any]]],
    trials_by_lock: Mapping[str, Sequence[pd.DataFrame]],
    naming_df: pd.DataFrame,
    *,
    locks: Sequence[str] = const.TRAJECTORY_LOCKS,
    smooth_sigma_ms: float = const.SMOOTH_SIGMAS_MS[0],
    decimate_factor: int = const.TRAJECTORY_DECIMATE_FACTOR,
    time_shift_s: float = 0.0,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any], pd.DataFrame]:
    """Build descriptive class12/class6 oriented trajectories, 95% CIs, and landmarks."""
    top_k = const.TOP_K_COMPONENTS
    sign_map, rep_map = _naming_maps(naming_df)
    urgency_bands = set(
        naming_df.loc[
            naming_df["candidate_label"].eq("urgency") & naming_df["gate_status"].eq("primary"),
            "band",
        ]
    )
    bands_present = sorted({b for lk in locks for b in class12_by_lock_band.get(lk, ())})
    h5_attrs: dict[str, Any] = {
        "cell": cell,
        "ci_coverage": 0.95,
        "smooth_sigma_ms": float(smooth_sigma_ms),
        "time_shift_s": float(time_shift_s),
        "locks": list(locks),
        "bands": bands_present,
    }
    h5_datasets: dict[str, dict[str, np.ndarray]] = {}
    landmark_rows: list[dict[str, Any]] = []
    lm_names = ("first_token", "commit", "press")
    stat_keys = ("mean", "sem", "ci95_low", "ci95_high", "n_subjects")
    c12_pos = index_by_name(const.TWELVE_CONDITIONS)
    fast6 = [c12_pos[f"fast-{c6}"] for c6 in const.SIX_CONDITIONS]
    slow6 = [c12_pos[f"slow-{c6}"] for c6 in const.SIX_CONDITIONS]

    def _mean_ci(arr: np.ndarray) -> tuple[np.ndarray, ...]:
        n_ok = np.sum(np.isfinite(arr), axis=0).astype(np.int32)
        with np.errstate(all="ignore"):
            mean = np.nanmean(arr, axis=0)
            sd = np.nanstd(arr, axis=0, ddof=1)
        sem = np.where(n_ok >= 2, sd / np.sqrt(np.maximum(n_ok, 1)), np.nan)
        half = np.where(n_ok >= 2, stats.t.ppf(0.975, np.maximum(n_ok - 1, 1)) * sem, np.nan)
        return mean, sem, mean - half, mean + half, n_ok

    for lock in locks:
        lock_bands = class12_by_lock_band[lock]
        raw_times = np.asarray(next(iter(lock_bands.values()))["times"], dtype=float)
        dt = float(np.median(np.diff(raw_times))) if raw_times.size > 1 else 1.0 / 600.0
        sfreq = 1.0 / dt if dt > 0.0 else 600.0
        use_dec = decimate_factor > 1 and sfreq > 150.0 and raw_times.size >= 60
        times_out = raw_times[::decimate_factor] if use_dec else raw_times.copy()

        trials_list = trials_by_lock[lock]
        c12_lm = np.full((3, len(trials_list), len(const.TWELVE_CONDITIONS)), np.nan, dtype=float)
        for s_i, tr_df in enumerate(trials_list):
            if missing := {"model_time_at_lock_zero_s", "motor_baseline_ms"} - set(tr_df):
                raise KeyError(f"{lock} trial table is missing landmark columns {sorted(missing)}")
            for c_i, cname in enumerate(const.TWELVE_CONDITIONS):
                sub_tr = tr_df.query(const.TWELVE_CONDITION_QUERIES[cname])
                if sub_tr.empty:
                    continue
                c12_lm[0, s_i, c_i] = float(
                    np.nanmean(TOKEN_INTERVAL_S - sub_tr["model_time_at_lock_zero_s"])
                )
                mb_s = float(np.nanmean(sub_tr["motor_baseline_ms"])) / 1000.0
                c12_lm[1, s_i, c_i] = float(time_shift_s) if lock == "decision" else -mb_s
                c12_lm[2, s_i, c_i] = mb_s if lock == "decision" else 0.0
        c6_lm = 0.5 * (c12_lm[:, :, fast6] + c12_lm[:, :, slow6])
        with np.errstate(all="ignore"):
            t12_lm = np.clip(np.nanmean(c12_lm, axis=1), times_out[0], times_out[-1])
            t6_lm = np.clip(np.nanmean(c6_lm, axis=1), times_out[0], times_out[-1])

        lock_grp: dict[str, np.ndarray] = {"times": times_out}
        for tag, conds, t_lm in (
            ("class12", const.TWELVE_CONDITIONS, t12_lm),
            ("class6", const.SIX_CONDITIONS, t6_lm),
        ):
            lock_grp[f"{tag}_names"] = np.array(conds, dtype="S")
            for lm_i, lm_name in enumerate(lm_names):
                lock_grp[f"{tag}_t_{lm_name}_s"] = t_lm[lm_i]
        h5_datasets[lock] = lock_grp

        sigma_samples = (smooth_sigma_ms / 1000.0) * sfreq if smooth_sigma_ms > 0.0 else 0.0
        for band, b_dat in lock_bands.items():
            raw_sc = np.asarray(b_dat["scores"], dtype=float)
            raw_cnt = np.asarray(b_dat["counts"], dtype=int)
            name_map = index_by_name(b_dat["names"])
            order = [name_map[name] for name in const.TWELVE_CONDITIONS]
            k_use = min(top_k, raw_sc.shape[-1])
            sc = raw_sc[:, order, :, :k_use].copy()
            sc[raw_cnt[:, order] < 1] = np.nan
            ks = range(1, k_use + 1)
            signs = np.array([_sign(sign_map, band, k) for k in ks], dtype=float)
            reps = np.array([rep_map.get((band, k), False) for k in ks], dtype=bool)
            omission = ""
            if reps.sum() < 2:
                omission = "insufficient_components"
            elif band not in urgency_bands:
                omission = "gate_unmet"
            if not reps.any():
                landmark_rows.append(
                    {"cell": cell, "band": band, "lock": lock, "plane_2d_omission": omission}
                )
            sc *= signs[None, None, None, :]
            if sigma_samples > 0.0:
                fin = np.isfinite(sc)
                kw: dict[str, Any] = {"sigma": sigma_samples, "axis": 2, "mode": "nearest"}
                num = gaussian_filter1d(np.where(fin, sc, 0.0), **kw)
                den = gaussian_filter1d(fin.astype(float), **kw)
                with np.errstate(all="ignore"):
                    sc = np.where(fin & (den > 1e-6), num / den, np.nan)
            if use_dec:
                sc_t = np.moveaxis(sc, 2, -1)
                fin_slice = np.all(np.isfinite(sc_t), axis=-1)
                sc_dec_t = sc_t[..., ::decimate_factor].copy()
                if fin_slice.any():
                    sc_dec_t[fin_slice] = signal.decimate(
                        sc_t[fin_slice], q=decimate_factor, axis=-1, zero_phase=True
                    )
                sc = np.moveaxis(sc_dec_t, -1, 2)
            sc6 = 0.5 * (sc[:, fast6] + sc[:, slow6])
            band_grp: dict[str, np.ndarray] = {
                "components": np.arange(1, k_use + 1, dtype=np.int32),
                "replicated": reps,
                "display_sign": signs,
            }
            for tag, arr in (("class12", sc), ("class6", sc6)):
                for s_key, val in zip(stat_keys, _mean_ci(arr), strict=True):
                    band_grp[f"{tag}_{s_key}"] = val
            h5_datasets[f"{lock}/{band}"] = band_grp
            m12, lo12, hi12, n12 = (
                band_grp[f"class12_{s}"] for s in ("mean", "ci95_low", "ci95_high", "n_subjects")
            )
            lm_arrs = (("mean", m12), ("ci95_low", lo12), ("ci95_high", hi12))
            for c_i, cname in enumerate(const.TWELVE_CONDITIONS):
                sp, t_cls, side = cname.split("-")
                lm_idx = [
                    int(np.argmin(np.abs(times_out - t))) if np.isfinite(t) else None
                    for t in t12_lm[:, c_i]
                ]
                i_cm = lm_idx[1]
                for k_pos in range(k_use):
                    if not reps[k_pos]:
                        continue
                    n_slice = n12[c_i, :, k_pos]
                    n_cm = int(n_slice[i_cm] if i_cm is not None else n_slice.max())
                    row: dict[str, Any] = {
                        "cell": cell,
                        "band": band,
                        "lock": lock,
                        "speed": sp,
                        "trial_class": t_cls,
                        "choice_side": side,
                        "n_subjects": n_cm,
                        "t_first_token_s": float(t12_lm[0, c_i]),
                        "t_commit_s": float(t12_lm[1, c_i]),
                        "t_press_s": float(t12_lm[2, c_i]),
                        "component": k_pos + 1,
                        "display_sign": float(signs[k_pos]),
                        "plane_2d_omission": omission,
                    }
                    for lm_name, idx in zip(lm_names, lm_idx, strict=True):
                        for s_name, arr3 in lm_arrs:
                            v = float(arr3[c_i, idx, k_pos]) if idx is not None else float("nan")
                            row[f"{lm_name}_{s_name}"] = v
                    landmark_rows.append(row)
    return h5_datasets, h5_attrs, pd.DataFrame(landmark_rows)


def _fit_log_dt_slope(y: np.ndarray, meta: pd.DataFrame, *, include_speed: bool) -> float:
    cols = {"log_dt": np.log(meta["dt_ms"].to_numpy(dtype=float) / 1000.0)}
    if include_speed:
        cols["is_fast"] = meta["condition"].eq(const.FAST_CONDITION).to_numpy(dtype=float)
    cls_dummies = pd.get_dummies(
        pd.Categorical(meta["trial_class_name"], categories=const.TRIAL_CLASSES),
        drop_first=True,
        dtype=float,
    )
    predictors = np.column_stack([*cols.values(), cls_dummies.to_numpy()])
    if len(y) <= predictors.shape[1] + 2:
        return float("nan")
    design = sm.add_constant(predictors, has_constant="add")
    if np.linalg.matrix_rank(design) == np.linalg.matrix_rank(np.delete(design, 1, axis=1)):
        return float("nan")
    return float(sm.OLS(y, design).fit().params[1])


def compute_commitment_dt_regression(
    cell: str,
    subject_records: Iterable[Mapping[str, Any]],
    replicated_components: Mapping[str, Sequence[int]],
    assigned_labels: Mapping[tuple[str, int], str],
    *,
    display_signs: Mapping[tuple[str, int], float] | None = None,
    commit_window_s: tuple[float, float] = const.COMMITMENT_WINDOW_S,
    pretoken_window_s: tuple[float, float] = const.DB_RUN_BASELINE_S,
    time_shift_s: float = 0.0,
    n_quantiles: int = const.QUINTILE_COUNT,
    seed: int = const.STATE_SPACE_STATS_SEED_BASE + const.STATS_SEED_OFFSETS["A2"] + 75,
    n_resamples: int = const.BOOTSTRAP_N_RESAMPLES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Regress single-trial commitment level, pre-token rise, and press level on log(dt)."""
    rng = np.random.default_rng(seed)
    shift = float(time_shift_s)
    outcomes = ["commit_level", "pretoken_to_commit_rise"]
    if time_shift_s == 0.0:
        outcomes.append("press_level")
    scopes = ("all", const.FAST_CONDITION, const.SLOW_CONDITION)
    q_speeds = (*const.TASK_CONDITIONS, "pooled")
    comp_keys = _comp_keys(replicated_components)
    slope_store: dict[tuple[str, int, str, str], list[tuple[float, int]]] = defaultdict(list)
    subj_slope_paired: dict[tuple[str, int, str], list[tuple[float, float]]] = defaultdict(list)
    q_store: dict[tuple[str, int, str, str], list[np.ndarray]] = defaultdict(list)
    n_total = 0

    def _eligible_mask(df: pd.DataFrame) -> np.ndarray:
        idx = df.query(const.ELIGIBLE_QUERY).index
        dt_vals = df["dt_ms"].to_numpy(dtype=float)
        ok = df.index.isin(idx) & np.isfinite(dt_vals) & (dt_vals > 0.0)
        ok &= df["condition"].isin(const.TASK_CONDITIONS).to_numpy(dtype=bool)
        ok &= df["trial_class_name"].isin(const.TRIAL_CLASSES).to_numpy(dtype=bool)
        ok &= df["choice_side"].isin(const.SIDE_NAMES).to_numpy(dtype=bool)
        return ok

    def _dt_bins(trials: pd.DataFrame, eligible: np.ndarray) -> dict[str, list[np.ndarray]]:
        valid = trials.loc[eligible]
        within_speed = valid.groupby("condition").filter(lambda group: len(group) >= n_quantiles)
        groups, _ = build_quintile_groups(within_speed, n_quantiles=n_quantiles)
        bins = {
            speed: [groups[f"{const.CONDITION_KEYS[speed]}-q{i + 1}"] for i in range(n_quantiles)]
            for speed in const.TASK_CONDITIONS
        }
        if len(valid) >= n_quantiles:
            pooled = pd.qcut(valid["dt_ms"].rank(method="first"), n_quantiles, labels=False)
            bins["pooled"] = [pooled.index[pooled.eq(i)].to_numpy() for i in range(n_quantiles)]
        return bins

    def _load_lock(
        rec: Mapping[str, Any], key: str, win: tuple[float, float], shift_s: float = 0.0
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray] | None:
        trials: pd.DataFrame = rec[f"{key}_trials"].reset_index(drop=True)
        times_s = np.asarray(rec[f"{key}_times"], dtype=float) - shift_s
        mask = window_mask(times_s, win, tol=const.WINDOW_TOL_S)
        if not mask.any():
            return None
        return trials, np.asarray(rec[f"{key}_scores"], dtype=float), mask, _eligible_mask(trials)

    def _window_trials(
        scores_b: np.ndarray,
        t_mask: np.ndarray,
        k: int,
        sign: float,
        elig: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        win_arr = scores_b[:, t_mask, k]
        fin = np.all(np.isfinite(win_arr), axis=1)
        if elig is not None:
            fin &= elig
        return sign * win_arr.mean(axis=1), fin

    for rec in subject_records:
        n_total += 1
        band_pos = index_by_name(rec["bands"])
        dec_pack = _load_lock(rec, "decision", commit_window_s, shift)
        if dec_pack is None:
            continue
        dec_trials, dec_scores, dec_mask, dec_elig = dec_pack
        dec_bins = _dt_bins(dec_trials, dec_elig)
        go_times = np.asarray(rec["go_times"], dtype=float)
        go_mask = window_mask(go_times, pretoken_window_s, tol=const.WINDOW_TOL_S)
        has_go = bool(go_mask.any())
        go_scores = np.asarray(rec["go_scores"], dtype=float)
        go_ids = pd.Index(rec["go_trial_ids"])
        go_trials = rec["go_trials"].set_index("trial_id", verify_integrity=True).loc[go_ids]
        go_elig = _eligible_mask(go_trials)
        go_match = go_ids.get_indexer(dec_trials["trial_id"])
        ent_pack = (
            _load_lock(rec, "enter", commit_window_s)
            if (time_shift_s == 0.0 and "enter_scores" in rec and "enter_trials" in rec)
            else None
        )
        ent_bins = _dt_bins(ent_pack[0], ent_pack[3]) if ent_pack is not None else {}

        for band, comps in replicated_components.items():
            if not comps or band not in band_pos:
                continue
            bp = band_pos[band]
            for comp in comps:
                comp_i = int(comp)
                k = comp_i - 1
                sign = _sign(display_signs, band, comp_i)
                dec_val, dec_fin = _window_trials(dec_scores[bp], dec_mask, k, sign, dec_elig)
                rise_val = np.full(dec_val.shape, np.nan, dtype=float)
                if has_go:
                    go_val_all, go_fin_all = _window_trials(
                        go_scores[bp], go_mask, k, sign, go_elig
                    )
                    cand_pos = np.flatnonzero(dec_fin & (go_match >= 0))
                    matched = go_match[cand_pos]
                    ok_go = go_fin_all[matched]
                    rise_pos = cand_pos[ok_go]
                    rise_val[rise_pos] = dec_val[rise_pos] - go_val_all[matched[ok_go]]
                rise_fin = np.isfinite(rise_val)

                out_inputs: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {
                    "commit_level": (dec_trials, dec_val, dec_fin),
                    "pretoken_to_commit_rise": (dec_trials, rise_val, rise_fin),
                }
                if ent_pack is not None:
                    ent_trials, ent_scores, ent_mask, ent_elig = ent_pack
                    ent_val, ent_fin = _window_trials(ent_scores[bp], ent_mask, k, sign, ent_elig)
                    out_inputs["press_level"] = (ent_trials, ent_val, ent_fin)

                by_outcome: dict[tuple[str, str], float] = {}
                for out_name, (tr_df, vals, ok_mask) in out_inputs.items():
                    cond = tr_df["condition"].to_numpy()
                    dt_s = tr_df["dt_ms"].to_numpy(dtype=float) / 1000.0
                    for scope in scopes:
                        sc_mask = ok_mask if scope == "all" else ok_mask & (cond == scope)
                        n_tr = int(sc_mask.sum())
                        slope = _fit_log_dt_slope(
                            vals[sc_mask], tr_df.loc[sc_mask], include_speed=(scope == "all")
                        )
                        if np.isfinite(slope):
                            slope_store[(band, comp_i, out_name, scope)].append((slope, n_tr))
                        by_outcome[(out_name, scope)] = slope

                    bins = ent_bins if out_name == "press_level" else dec_bins
                    for sp, groups in bins.items():
                        q_pairs = np.full((n_quantiles, 2), np.nan)
                        for q, group in enumerate(groups):
                            positions = group[ok_mask[group]]
                            if positions.size:
                                q_pairs[q] = (dt_s[positions].mean(), vals[positions].mean())
                        q_store[(band, comp_i, out_name, sp)].append(q_pairs)
                if ent_pack is not None:
                    for scope in scopes:
                        c_s = by_outcome.get(("commit_level", scope), float("nan"))
                        p_s = by_outcome.get(("press_level", scope), float("nan"))
                        if np.isfinite(c_s) and np.isfinite(p_s):
                            subj_slope_paired[(band, comp_i, scope)].append((c_s, p_s))

    c0, c1 = commit_window_s
    win_commit = f"{c0 + shift:.2f}_{c1 + shift:.2f}s"
    win_press = f"{c0:.2f}_{c1:.2f}s"
    outcome_meta = {
        "commit_level": ("decision", win_commit, shift),
        "pretoken_to_commit_rise": ("decision", win_commit, shift),
        "press_level": ("enter", win_press, shift),
        "commit_minus_press": ("decision_vs_enter", win_commit, 0.0),
    }
    reg_kw: dict[str, Any] = {
        "mean_key": "mean_beta_log_dt",
        "sem_key": "sem_beta_log_dt",
        "bca_rng": rng,
        "bca_n_resamples": n_resamples,
        "include_wilcoxon": True,
        "include_n_positive": True,
    }

    def _out_prefix(band: str, comp: int, out_name: str) -> dict[str, Any]:
        return {
            "cell": cell,
            "band": band,
            "component": comp,
            "assigned_label": assigned_labels.get((band, comp), ""),
            "display_sign": _sign(display_signs, band, comp),
            "outcome": out_name,
            "lock": outcome_meta[out_name][0],
        }

    def _reg_row(
        band: str,
        comp: int,
        out_name: str,
        scope: str,
        vals_a: np.ndarray,
        vals_b: np.ndarray | None = None,
        mean_n: float = float("nan"),
    ) -> dict[str, Any]:
        _, win_str, shift_val = outcome_meta[out_name]
        pre = {
            **_out_prefix(band, comp, out_name),
            "window_s": win_str,
            "shift_s": shift_val,
            "speed_scope": scope,
        }
        return {
            **pre,
            **subject_summary_row(
                vals_a,
                vals_b,
                after_n={"mean_n_trials": mean_n, "n_subjects_excluded": n_total - len(vals_a)},
                **reg_kw,
            ),
        }

    reg_rows: list[dict[str, Any]] = []
    for band, comp in comp_keys:
        for out_name in outcomes:
            for scope in scopes:
                entries = slope_store[(band, comp, out_name, scope)]
                slopes = np.array([s for s, _ in entries], dtype=float)
                mean_n = float(np.mean([n for _, n in entries])) if entries else float("nan")
                reg_rows.append(_reg_row(band, comp, out_name, scope, slopes, mean_n=mean_n))
    if time_shift_s == 0.0:
        for band, comp in comp_keys:
            for scope in scopes:
                pairs = subj_slope_paired[(band, comp, scope)]
                pa = np.asarray(pairs, dtype=float).reshape(-1, 2)
                reg_rows.append(
                    _reg_row(band, comp, "commit_minus_press", scope, pa[:, 0], pa[:, 1])
                )
    reg_df = pd.DataFrame(reg_rows)
    if not reg_df.empty:
        reg_df = grouped_bh_fdr(
            reg_df, ("outcome", "speed_scope"), p_col="p", q_col="q_fdr", alpha=const.FDR_ALPHA
        )

    q_rows: list[dict[str, Any]] = []
    for band, comp in comp_keys:
        for out_name in outcomes:
            for sp in q_speeds:
                pair_list = q_store[(band, comp, out_name, sp)]
                if not pair_list:
                    continue
                mat = np.stack(pair_list, axis=0)
                dt_mat = mat[:, :, 0]
                val_mat = mat[:, :, 1]
                w_sem = morey_within_sem(val_mat)
                q_base = {**_out_prefix(band, comp, out_name), "shift_s": shift, "speed": sp}
                for q_i in range(n_quantiles):
                    dt_st = one_sample_statistics(dt_mat[:, q_i])
                    sc_st = one_sample_statistics(val_mat[:, q_i])
                    q_rows.append(
                        {
                            **q_base,
                            "quintile": q_i + 1,
                            "n_subjects": int(sc_st["n_subjects"]),
                            "mean_dt_s": float(dt_st["mean"]),
                            "sem_dt_s": float(dt_st["sem"]),
                            "mean_score": float(sc_st["mean"]),
                            "sem_score": float(sc_st["sem"]),
                            "within_sem_score": float(w_sem[q_i]),
                            "ci95_low": float(sc_st.get("ci95_low", np.nan)),
                            "ci95_high": float(sc_st.get("ci95_high", np.nan)),
                        }
                    )
    return reg_df, pd.DataFrame(q_rows)


def summarize_projected_variance(
    variance_by_cell: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    locks: Sequence[str] = const.PROJECT_LOCKS,
    top_k: int = const.TOP_K_COMPONENTS,
) -> pd.DataFrame:
    """Aggregate stored grand-average projected variance ratios across locks."""
    rows: list[dict[str, Any]] = []
    for cell, band_map in variance_by_cell.items():
        for band, dat in band_map.items():
            fit_evr = np.asarray(dat["fit_evr"], dtype=float)
            pr = float(dat["participation_ratio"])
            rep_mask = np.asarray(dat["replicated_mask"], dtype=bool)
            n_comp = int(fit_evr.size)
            n_top = min(top_k, n_comp)
            subsets: list[tuple[str, np.ndarray]] = [
                ("replicated", np.flatnonzero(rep_mask[:n_top])),
                ("top4", np.arange(n_top)),
                ("top20", np.arange(n_comp)),
                *[(f"pc{i + 1}", np.array([i])) for i in range(n_comp)],
            ]
            pvr_map = dat["projected_variance_ratio"]
            lock_series = [
                ("enter_fit", fit_evr),
                *((lk, pvr_map[lk]) for lk in locks),
            ]
            for lock_name, vec in lock_series:
                v_arr = np.asarray(vec, dtype=float)
                for sub_name, indices in subsets:
                    ga_fit = float(fit_evr[indices].sum()) if indices.size else 0.0
                    ga_pvr = float(v_arr[indices].sum()) if indices.size else 0.0
                    rows.append(
                        {
                            "cell": cell,
                            "band": band,
                            "lock": lock_name,
                            "subset": sub_name,
                            "n_components": int(indices.size),
                            "ga_pvr": ga_pvr,
                            "ga_fit_evr": ga_fit,
                            "ratio_to_fit": ga_pvr / ga_fit if ga_fit > 0.0 else float("nan"),
                            "participation_ratio": pr,
                        }
                    )
    return pd.DataFrame(rows)


__all__ = [
    "build_class_trajectories",
    "build_naming_criteria",
    "compute_anatomical_loadings",
    "compute_commitment_dt_regression",
    "compute_display_signs",
    "compute_error_decoupling",
    "compute_fast_slow_bins",
    "compute_fast_slow_checks",
    "compute_lock_scalar_windows",
    "compute_lock_timecourse_clusters",
    "compute_quintile_slopes",
    "compute_shared_quintile_fast_vs_slow",
    "evaluate_choice_gate_terms",
    "evaluate_urgency_gate",
    "summarize_projected_variance",
    "summarize_replication",
]
