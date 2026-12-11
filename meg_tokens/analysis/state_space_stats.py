"""Statistical analyses A1 and A2, commitment-DT regressions, loading and variance tables."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import (
    apply_pca_score_baseline,
    grouped_bh_fdr,
    match_components,
    permutation_cluster_1samp_table,
    window_mask,
)
import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import uniform_filter1d
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

from meg_tokens.behavior.math.inference import (
    bca_confidence_interval,
    confidence_interval,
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


def shifted_time_mask(
    times: Sequence[float] | np.ndarray, time_shift_s: float
) -> tuple[np.ndarray, np.ndarray]:
    shifted = np.asarray(times, dtype=float) - float(time_shift_s)
    mask = (
        window_mask(shifted, const.COMMITMENT_SHIFT_WINDOW_S, tol=const.WINDOW_TOL_S)
        if time_shift_s != 0.0
        else np.ones(shifted.size, dtype=bool)
    )
    return shifted[mask], mask


def append_cluster_rows(
    rows: list[dict[str, Any]],
    data: np.ndarray,
    times: np.ndarray | None,
    prefix: Mapping[str, Any],
    seed_seq: np.random.SeedSequence,
    n_permutations: int,
    n_jobs: int,
    **space: Any,
) -> None:
    """Append two-sided cluster rows; ``space`` passes ``adjacency`` and ``space_labels``."""
    child = int(seed_seq.spawn(1)[0].generate_state(1)[0])
    table = permutation_cluster_1samp_table(
        data,
        times,
        cluster_forming_p=const.CLUSTER_FORMING_ALPHA,
        n_permutations=n_permutations,
        tail=0,
        random_state=child,
        n_jobs=n_jobs,
        **space,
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
    pairs = [
        (idx_map[f"{sp}-err-ch_right"], idx_map[f"{sp}-err-ch_left"])
        for sp in const.TASK_CONDITION_KEYS
        if f"{sp}-err-ch_right" in idx_map and f"{sp}-err-ch_left" in idx_map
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


def cluster_unit_fdr(
    table: pd.DataFrame, family: Sequence[str], units: Sequence[str] = ("band", "component")
) -> pd.DataFrame:
    """BH within ``family`` over one p per tested unit (its smallest cluster p, 1 if none)."""
    keys = [*family, *units]
    p_component = table["p_cluster"].mask(
        table["cluster_idx"].eq(0) & table["cluster_forming_t"].notna(), 1.0
    )
    components = table[keys].assign(p_component=p_component)
    components = components.groupby(keys, as_index=False)["p_component"].min()
    adjusted = grouped_bh_fdr(components, family, p_col="p_component", alpha=const.FDR_ALPHA)
    return table.merge(adjusted[[*keys, "q_fdr"]], on=keys, validate="many_to_one")


def significant_clusters(clusters_df: pd.DataFrame) -> pd.DataFrame:
    """Cluster rows with cluster p and Benjamini-Hochberg q below ``FDR_ALPHA``."""
    return clusters_df.loc[
        np.isfinite(clusters_df["q_fdr"])
        & (clusters_df["q_fdr"] < const.FDR_ALPHA)
        & (clusters_df["p_cluster"] < const.FDR_ALPHA)
        & np.isfinite(clusters_df["t_start_s"])
    ]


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
    """Assemble the naming table: the "urgency" test and the "choice" and "evidence" rows."""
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
    urg_pass = (df["candidate_label"] == "urgency") & (df["gate_pass"] == True)  # noqa: E712
    df.loc[urg_pass, "assigning_test"] = const.ASSIGNING_TESTS["urgency"]
    return rank_gate_passers(df, "urgency")


def rank_gate_passers(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """G1: within each band rank ``label`` passers by ``gate_rank_t``; rank 1 is primary."""
    mask = (df["candidate_label"] == label) & (df["gate_pass"] == True)  # noqa: E712
    for band in df.loc[mask, "band"].unique().tolist():
        passers = df.loc[mask & (df["band"] == band)].sort_values(
            ["gate_rank_t", "evr", "component"], ascending=[False, False, True]
        )
        for rank, idx in enumerate(passers.index, start=1):
            df.at[idx, "rank_among_passers"] = rank
            df.at[idx, "gate_status"] = "primary" if rank == 1 else "secondary_passer"
            if rank == 1:
                df.at[idx, "assigned_quoted_label"] = label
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
        t_use, t_mask = shifted_time_mask(proj["times"], time_shift_s)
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
                append_cluster_rows(
                    rows, sign * arr[:, :, comp_i - 1], t_seg, pre, seed_seq, n_permutations, n_jobs
                )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return cluster_unit_fdr(df, ("lock", "contrast"))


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


def compute_k_cells_scaling(
    decision_class12_by_band: Mapping[str, Mapping[str, Any]],
    naming_df: pd.DataFrame,
    *,
    window_s: tuple[float, float] = const.COMMITMENT_WINDOW_S,
    time_shift_s: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return candidate-pair scaling tests and a separate named-pair table."""
    win_tag = f"{window_s[0] + time_shift_s:.2f}_{window_s[1] + time_shift_s:.2f}s"

    def _k_row(
        status: str, u_lbl: str, c_lbl: str, vals: Sequence[float] | np.ndarray = ()
    ) -> dict[str, Any]:
        pre = {
            "gate_status": status,
            "urgency_component": u_lbl,
            "choice_component": c_lbl,
            "lock": "decision",
            "window": win_tag,
        }
        return {**pre, **subject_summary_row(vals, mean_key="mean_slope")}

    scoped = naming_df.loc[naming_df["band"].isin(decision_class12_by_band)]
    sign_map, rep_map = _naming_maps(scoped)
    cells = [(sp, cls) for sp in const.TASK_CONDITION_KEYS for cls in const.TRIAL_CLASSES]
    levels, separations = {}, {}
    for (band, comp), replicated in rep_map.items():
        if not replicated:
            continue
        dat = decision_class12_by_band[band]
        times_s = np.asarray(dat["times"], dtype=float) - float(time_shift_s)
        win = window_mask(times_s, window_s, tol=const.WINDOW_TOL_S)
        sc = np.asarray(dat["scores"], dtype=float)[:, :, win, comp - 1].mean(axis=2)
        cnt = np.asarray(dat["counts"], dtype=int)
        idx = index_by_name(dat["names"])
        sign = _sign(sign_map, band, comp)
        right = [idx[f"{speed}-{cls}-right"] for speed, cls in cells]
        left = [idx[f"{speed}-{cls}-left"] for speed, cls in cells]
        valid = (cnt[:, right] >= 1) & (cnt[:, left] >= 1)
        tag = f"{band}_pc{comp}"
        levels[tag] = np.where(valid, 0.5 * sign * (sc[:, right] + sc[:, left]), np.nan)
        separations[tag] = np.where(valid, sign * (sc[:, right] - sc[:, left]), np.nan)

    rows = [
        _k_row("candidate", u, c, ols_slopes(level, sep, min_n=len(cells)))
        for u, level in levels.items()
        for c, sep in separations.items()
    ]
    candidates = pd.DataFrame(rows, columns=list(_k_row("candidate", "", "")))
    candidates = grouped_bh_fdr(candidates, p_col="p", alpha=const.FDR_ALPHA)
    indexed = candidates.set_index(["urgency_component", "choice_component"], drop=False)
    primary = scoped.loc[scoped["gate_status"] == "primary"]
    named = {
        label: [f"{row.band}_pc{row.component}" for row in grp.itertuples(index=False)]
        for label, grp in primary.groupby("candidate_label")
    }
    named_rows = []
    for u in named.get("urgency", [""]):
        for c in named.get("choice", [""]):
            if (u, c) in indexed.index:
                row = indexed.loc[(u, c), :].to_dict()
                row["gate_status"] = "same_component_dual_pass" if u == c else "primary_pair"
            else:
                row = _k_row("gate_unmet", u, c)
            named_rows.append(row)
    return candidates, pd.DataFrame(named_rows)


def _toward_chosen(values: np.ndarray, speed: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Score minus the per-speed midpoint of the right- and left-choice means, sign by side.

    ``values`` is ``(n_trials,)`` or ``(n_trials, n_times)``; speeds without both sides stay NaN.
    """
    out = np.full(values.shape, np.nan)
    flip = np.where(right, 1.0, -1.0).reshape(-1, *([1] * (values.ndim - 1)))
    for sp in const.TASK_CONDITIONS:
        in_sp = speed == sp
        if (in_sp & right).any() and (in_sp & ~right).any():
            mid = 0.5 * (
                np.nanmean(values[in_sp & right], axis=0)
                + np.nanmean(values[in_sp & ~right], axis=0)
            )
            out[in_sp] = (values[in_sp] - mid) * flip[in_sp]
    return out


def _side_balanced(
    values: np.ndarray, in_set: np.ndarray, speed: np.ndarray, right: np.ndarray
) -> np.ndarray:
    """Per speed, mean of the right- and left-choice means of ``in_set``; then over speeds."""
    per_speed = [
        0.5 * (np.nanmean(values[m & right], axis=0) + np.nanmean(values[m & ~right], axis=0))
        for m in (in_set & (speed == sp) for sp in const.TASK_CONDITIONS)
        if (m & right).any() and (m & ~right).any()
    ]
    if not per_speed:
        return np.full(values.shape[1:], np.nan)
    return np.mean(per_speed, axis=0)


def compute_toward_chosen_errors(
    subject_records: Iterable[Mapping[str, Any]],
    named_components: Mapping[str, Sequence[int]],
    assigned_labels: Mapping[tuple[str, int], str],
    *,
    display_signs: Mapping[tuple[str, int], float] | None = None,
    time_shift_s: float = 0.0,
    min_trials: int = const.TOWARD_CHOSEN_MIN_TRIALS,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Toward-chosen score on decision-lock single trials, by trial set ("choice" components).

    Per participant and speed, the midpoint is the mean of the right-choice and left-choice means
    over all ``commitment_eligible`` trials; the toward-chosen score is the score minus that
    midpoint, times +1 on right-choice and -1 on left-choice trials (display sign applied). The
    sets are ``const.TOWARD_CHOSEN_SET_QUERIES``. A set's value is the mean of its right- and
    left-choice means per speed, averaged over the speeds that have both sides. Participants
    with at least ``min_trials`` "evidence_against_choice" trials, at least one per chosen side,
    and finite window values in that set and in "correct" enter the tests: one-sample t-tests of
    "evidence_against_choice" and "correct" over the 0.5 s before estimated commitment, and the
    paired t-test of their difference; p values are Holm-adjusted across the components.
    ``median_dt_s`` is the median over those participants of each participant's median decision
    time in the set. The curves map ``<band>/pc<k>`` to the times, the participants, and per set
    the curves over ``const.TOWARD_CHOSEN_CURVE_WINDOW_S``, the window values, the median decision
    times (s) and the trial counts of those participants.
    """
    lock, w_name = "decision", "pre_500ms"
    sets = list(const.TOWARD_CHOSEN_SET_QUERIES)
    against, correct = sets[0], sets[1]
    comp_keys = _comp_keys(named_components)
    per_subject: dict[tuple[str, int], list[dict[str, Any]]] = {k: [] for k in comp_keys}
    n_total = 0
    curve_times = np.array([])
    for rec in subject_records:
        n_total += 1
        trials = rec["trials"].reset_index(drop=True)
        el = trials.loc[commitment_eligible(trials)]
        in_set = {
            name: el.index.isin(el.query(q).index)
            for name, q in const.TOWARD_CHOSEN_SET_QUERIES.items()
        }
        right = el["choice_side"].eq(const.SIDE_CODE_BY_LABEL["right"]).to_numpy(dtype=bool)
        sides = right[in_set[against]]
        if sides.size < min_trials or sides.all() or not sides.any():
            continue
        speed = el["condition"].to_numpy()
        dt_s = el["dt_ms"].to_numpy(dtype=float) / 1000.0
        times = np.asarray(rec["times"], dtype=float) - float(time_shift_s)
        w_mask = window_mask(times, const.A2_SCALAR_WINDOWS_S[w_name], tol=const.WINDOW_TOL_S)
        c_mask = window_mask(times, const.TOWARD_CHOSEN_CURVE_WINDOW_S, tol=const.WINDOW_TOL_S)
        curve_times = times[c_mask]
        scores = np.asarray(rec["scores"], dtype=float)
        band_pos = index_by_name(rec["bands"])
        el_pos = el.index.to_numpy(dtype=int)
        for band, comp in comp_keys:
            if band not in band_pos:
                continue
            score = _sign(display_signs, band, comp) * scores[band_pos[band]][el_pos, :, comp - 1]
            win = score[:, w_mask]
            win = np.where(np.all(np.isfinite(win), axis=1), win.mean(axis=1), np.nan)
            c_win = _toward_chosen(win, speed, right)
            c_curve = _toward_chosen(score[:, c_mask], speed, right)
            entry: dict[str, Any] = {"subject": rec["subject"]}
            for name in sets:
                entry[f"window_{name}"] = _side_balanced(
                    c_win, in_set[name] & np.isfinite(c_win), speed, right
                )
                entry[f"curve_{name}"] = _side_balanced(c_curve, in_set[name], speed, right)
                entry[f"median_dt_s_{name}"] = (
                    float(np.median(dt_s[in_set[name]])) if in_set[name].any() else np.nan
                )
                entry[f"n_trials_{name}"] = int(in_set[name].sum())
            if np.isfinite(entry[f"window_{against}"]) and np.isfinite(entry[f"window_{correct}"]):
                per_subject[(band, comp)].append(entry)

    def _row(
        band: str, comp: int, quantity: str, st: Mapping[str, Any], dt: float
    ) -> dict[str, Any]:
        return {
            **_comp_prefix(band, comp, assigned_labels, lock, window=w_name),
            "set_or_contrast": quantity,
            "n_subjects": int(st["n_subjects"]),
            "n_subjects_excluded": n_total - int(st["n_subjects"]),
            **{k: float(st[k]) for k in ("mean", "ci95_low", "ci95_high", "t", "p")},
            "p_holm": np.nan,
            "median_dt_s": dt,
        }

    empty = dict.fromkeys(("mean", "ci95_low", "ci95_high", "t", "p"), np.nan)
    columns = list(_row("", 0, "", {"n_subjects": 0, **empty}, np.nan))
    rows: list[dict[str, Any]] = []
    curves: dict[str, dict[str, np.ndarray]] = {}
    for (band, comp), entries in per_subject.items():
        table = {k: np.array([e[k] for e in entries]) for k in (entries[0] if entries else {})}
        vals = {name: table.get(f"window_{name}", np.array([])) for name in sets}
        for name in (against, correct):
            dts = table.get(f"median_dt_s_{name}", np.array([]))
            st = subject_summary_row(vals[name], mean_key="mean", include_q_fdr=False)
            rows.append(_row(band, comp, name, st, float(np.median(dts)) if dts.size else np.nan))
        st = subject_summary_row(vals[against], vals[correct], mean_key="mean", include_q_fdr=False)
        rows.append(_row(band, comp, f"{against}_minus_{correct}", st, np.nan))
        if entries:
            subjects = table.pop("subject").astype("S")
            curves[f"{band}/pc{comp}"] = {"times": curve_times, "subjects": subjects, **table}
    df = pd.DataFrame(rows, columns=columns)
    if not df.empty:
        df["p_holm"] = df.groupby("set_or_contrast")["p"].transform(_holm)
    return df, curves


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

    The bins come from the trials of ``lock``. Each row also holds the trial count and the
    bin's mean decision time over both speeds (s).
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
                rows.extend(_bin_rows(pre, rec["subject"], vals, ok, bins, n_found, is_fast, dt_s))
    return pd.DataFrame(rows)


def _bin_rows(
    prefix: Mapping[str, Any],
    subject: str,
    vals: np.ndarray,
    ok: np.ndarray,
    bins: np.ndarray,
    n_found: int,
    is_fast: np.ndarray,
    dt_s: np.ndarray,
) -> list[dict[str, Any]]:
    """Mean of ``vals`` where ``ok`` per matched-decision-time bin and speed.

    Each row also holds the trial count and the bin's mean decision time over both speeds (s).
    """
    rows = []
    for b_id in range(n_found):
        in_bin = bins == b_id
        for speed, in_speed in zip(const.TASK_CONDITIONS, (is_fast, ~is_fast)):
            sel = in_bin & in_speed & ok
            rows.append(
                {
                    **prefix,
                    "subject": subject,
                    "bin": b_id + 1,
                    "speed": speed,
                    "mean_score": float(vals[sel].mean()) if sel.any() else np.nan,
                    "n_trials": int(sel.sum()),
                    "mean_dt_s": float(dt_s[in_bin].mean()),
                }
            )
    return rows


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
    with that weight, bins averaged with equal weight); the Fast - Slow value in participants
    whose first block was Fast, and in those whose first block was Slow (one-sample t-tests);
    their difference (Welch t-test); and the intercept of an ordinary least-squares regression
    of the Fast - Slow value on block order coded +1/2 (Fast first) and -1/2 (Slow first).
    ``first_condition`` maps each participant to "fast" or "slow". ``n_subjects_excluded``
    counts participants without a value for the check's measure.
    """
    win_map = const.A2_SCALAR_WINDOWS_S if windows_s is None else windows_s
    comp_keys = _comp_keys(named_components)
    values: dict[tuple[str, str, int, str], dict[str, float]] = defaultdict(dict)
    selections = (
        ("all_trials", const.ELIGIBLE_QUERY),
        ("correct_trials_only", const.CORRECT_QUERY),
    )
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
            all_trials = values[("all_trials", band, comp, w_name)]
            v = np.array(list(all_trials.values()), dtype=float)
            is_ff = np.array([first_condition[sub] == fast_key for sub in all_trials], dtype=bool)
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


def fit_log_dt_slope(
    y: np.ndarray, meta: pd.DataFrame, *, include_speed: bool, include_side: bool = False
) -> float | np.ndarray:
    """OLS slope on log(dt_ms / 1000) with speed, trial-class (and chosen-side) covariates.

    ``y`` is ``(n_trials,)`` or ``(n_trials, n_targets)``; the slope keeps the trailing shape.
    """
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
    nan = np.full(np.shape(y)[1:], np.nan)
    if len(y) <= predictors.shape[1] + 2:
        return nan if nan.ndim else float("nan")
    design = sm.add_constant(predictors, has_constant="add")
    if np.linalg.matrix_rank(design) == np.linalg.matrix_rank(np.delete(design, 1, axis=1)):
        return nan if nan.ndim else float("nan")
    slope = np.linalg.lstsq(design, y, rcond=None)[0][1]
    return slope if nan.ndim else float(slope)


def commitment_eligible(df: pd.DataFrame) -> np.ndarray:
    """Eligible trials with positive finite DT, a task speed, a trial class, and a chosen side."""
    idx = df.query(const.ELIGIBLE_QUERY).index
    dt_vals = df["dt_ms"].to_numpy(dtype=float)
    ok = df.index.isin(idx) & np.isfinite(dt_vals) & (dt_vals > 0.0)
    ok &= df["condition"].isin(const.TASK_CONDITIONS).to_numpy(dtype=bool)
    ok &= df["trial_class_name"].isin(const.TRIAL_CLASSES).to_numpy(dtype=bool)
    ok &= df["choice_side"].isin(const.SIDE_NAMES).to_numpy(dtype=bool)
    return ok


def dt_quintile_bins(
    trials: pd.DataFrame, eligible: np.ndarray, n_quantiles: int = const.QUINTILE_COUNT
) -> dict[str, list[np.ndarray]]:
    """Row positions of within-speed and pooled DT quantile bins among ``eligible`` trials."""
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


def dt_quintile_rows(pair_list: Sequence[np.ndarray]) -> list[dict[str, Any]]:
    """Group rows from per-participant ``(n_quantiles, 2)`` arrays of (mean DT s, mean value)."""
    mat = np.stack(pair_list, axis=0)
    w_sem = morey_within_sem(mat[:, :, 1])
    rows = []
    for q_i in range(mat.shape[1]):
        dt_st = one_sample_statistics(mat[:, q_i, 0])
        sc_st = one_sample_statistics(mat[:, q_i, 1])
        rows.append(
            {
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
    return rows


def compute_commitment_dt_regression(
    cell: str,
    subject_records: Iterable[Mapping[str, Any]],
    named_components: Mapping[str, Sequence[int]],
    assigned_labels: Mapping[tuple[str, int], str],
    *,
    display_signs: Mapping[tuple[str, int], float] | None = None,
    pretoken_window_s: tuple[float, float] = const.DB_RUN_BASELINE_S,
    time_shift_s: float = 0.0,
    seed: int = const.STATE_SPACE_STATS_SEED_BASE + const.STATS_SEED_OFFSETS["A2"] + 75,
    n_resamples: int = const.BOOTSTRAP_N_RESAMPLES,
    toward_chosen: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Slopes on log decision time of the score before estimated commitment and before the press.

    Windows: the 0.5 s before estimated commitment (decision lock, ``time_shift_s`` later)
    and the 0.5 s before the press (enter lock). The commitment and press levels use the
    trials (``trial_id``) present in both locks. The rise is the commitment value minus the
    same trial's mean over ``pretoken_window_s`` on the go lock. Per participant, outcome and
    speed scope, single trials: OLS slope on log(dt_ms / 1000) with block (scope "all") and
    trial class as covariates. Group: one-sample t-test of each slope, and paired t-test of
    the commitment slope minus the press slope (``commit_minus_press``); ``p_holm`` is
    Holm-adjusted across ``named_components`` within each outcome and speed scope.
    ``shift_s`` is the shift of each row's own window (0 for the press level).

    Returns the group table (no rows, same columns, when no component is given), each
    participant's slopes, and each participant's mean per matched-decision-time bin and speed
    (``compute_fast_slow_bins`` columns) of the rise (window ``pre_500ms_minus_pre_go``) and of
    the press level (lock ``enter``, window ``pre_500ms``). Each press-locked trial takes the
    bin of the same trial at estimated commitment.

    With ``toward_chosen`` (components named "choice"), the commitment and press levels are
    toward-chosen scores (``_toward_chosen``: per participant and block, the score minus the
    midpoint of the right-choice and left-choice means, sign flipped on left choices); there is
    no rise; the third table holds each participant's mean commitment level per decision-time
    fifth within each block (lock ``decision``, window ``pre_500ms``; ``mean_dt_s`` is the
    fifth's mean decision time in that block).
    """
    rng = np.random.default_rng(seed)
    shift = float(time_shift_s)
    w_name = "pre_500ms"
    win = const.A2_SCALAR_WINDOWS_S[w_name]
    scopes = ("all", const.FAST_CONDITION, const.SLOW_CONDITION)
    levels: tuple[str, ...] = ("commit_level", "pretoken_to_commit_rise", "press_level")
    if toward_chosen:
        levels = ("commit_level", "press_level")
    win_str = {sh: f"{win[0] + sh:.2f}_{win[1] + sh:.2f}s" for sh in (shift, 0.0)}
    outcome_meta = {
        "commit_level": ("decision", shift),
        "pretoken_to_commit_rise": ("decision", shift),
        "press_level": ("enter", 0.0),
        "commit_minus_press": ("decision_vs_enter", shift),
    }
    reg_kw: dict[str, Any] = {
        "mean_key": "mean_beta_log_dt",
        "include_q_fdr": False,
        "bca_rng": rng,
        "bca_n_resamples": n_resamples,
        "include_wilcoxon": True,
        "include_n_positive": True,
    }
    comp_keys = _comp_keys(named_components)
    n_total = 0

    def _window_means(
        rec: Mapping[str, Any], lock: str, win_s: tuple[float, float], shift_s: float
    ) -> np.ndarray:
        """Mean score over ``win_s`` per band, trial and component."""
        times = np.asarray(rec[f"{lock}_times"], dtype=float) - shift_s
        t_mask = window_mask(times, win_s, tol=const.WINDOW_TOL_S)
        return np.asarray(rec[f"{lock}_scores"], dtype=float)[:, :, t_mask].mean(axis=2)

    def _prefix(band: str, comp: int, out_name: str) -> dict[str, Any]:
        lock, w_shift = outcome_meta[out_name]
        return {
            "cell": cell,
            "band": band,
            "component": comp,
            "assigned_label": assigned_labels.get((band, comp), ""),
            "display_sign": _sign(display_signs, band, comp),
            "outcome": out_name,
            "lock": lock,
            "window_s": win_str[w_shift],
            "shift_s": w_shift,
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
        return {
            **_prefix(band, comp, out_name),
            "speed_scope": scope,
            **subject_summary_row(
                vals_a,
                vals_b,
                after_n={"mean_n_trials": mean_n, "n_subjects_excluded": n_total - len(vals_a)},
                **reg_kw,
            ),
        }

    reg_cols = list(_reg_row("", 0, "commit_level", "all", np.array([])))
    slope_cols = [
        *_prefix("", 0, "commit_level"),
        "speed_scope",
        "subject",
        "beta_log_dt",
        "n_trials",
    ]
    bin_cols = [
        *_comp_prefix("", 0, {}, "decision", window=""),
        *("subject", "bin", "speed", "mean_score", "n_trials", "mean_dt_s"),
    ]
    if not comp_keys:
        return (
            pd.DataFrame(columns=[*reg_cols, "p_holm"]),
            pd.DataFrame(columns=slope_cols),
            pd.DataFrame(columns=bin_cols),
        )
    slope_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    for rec in subject_records:
        n_total += 1
        band_pos = index_by_name(rec["bands"])
        dec_tr = rec["decision_trials"].reset_index(drop=True)
        ent_tr = rec["enter_trials"].reset_index(drop=True)
        go_ids = pd.Index(rec["go_trial_ids"])
        go_tr = rec["go_trials"].set_index("trial_id", verify_integrity=True).loc[go_ids]
        go_pos = go_ids.get_indexer(dec_tr["trial_id"])
        has_go = go_pos >= 0
        ent_pos = pd.Index(ent_tr["trial_id"]).get_indexer(dec_tr["trial_id"])
        in_both = ent_pos >= 0
        dec_ok, ent_ok, go_ok = map(commitment_eligible, (dec_tr, ent_tr, go_tr))
        dec_means = _window_means(rec, "decision", win, shift)
        ent_means = _window_means(rec, "enter", win, 0.0)
        go_means = _window_means(rec, "go", pretoken_window_s, 0.0)
        binned = _fast_slow_bins(dec_tr, const.ELIGIBLE_QUERY, const.QUINTILE_COUNT)
        for band, comp in comp_keys:
            if band not in band_pos:
                continue
            b_i, k, sign = band_pos[band], comp - 1, _sign(display_signs, band, comp)
            commit = np.where(dec_ok, sign * dec_means[b_i, :, k], np.nan)
            pre_go = np.full(commit.shape, np.nan)
            g_pos = go_pos[has_go]
            pre_go[has_go] = np.where(go_ok[g_pos], sign * go_means[b_i, g_pos, k], np.nan)
            rise = commit - pre_go
            # Press level in decision-lock trial order; NaN for trials absent from the enter lock.
            press = np.full(commit.shape, np.nan)
            e_pos = ent_pos[in_both]
            press[in_both] = np.where(ent_ok[e_pos], sign * ent_means[b_i, e_pos, k], np.nan)
            commit = np.where(in_both, commit, np.nan)
            cond = dec_tr["condition"].to_numpy()
            if toward_chosen:
                right = dec_tr["choice_side"].eq(const.SIDE_CODE_BY_LABEL["right"]).to_numpy()
                commit, press = (_toward_chosen(v, cond, right) for v in (commit, press))
            by_name = {
                "commit_level": commit,
                "pretoken_to_commit_rise": rise,
                "press_level": press,
            }
            for out_name in levels:
                vals = by_name[out_name]
                ok = np.isfinite(vals)
                for scope in scopes:
                    sel = ok if scope == "all" else ok & (cond == scope)
                    slope = fit_log_dt_slope(
                        vals[sel], dec_tr.loc[sel], include_speed=scope == "all"
                    )
                    if np.isfinite(slope):
                        slope_rows.append(
                            {
                                **_prefix(band, comp, out_name),
                                "speed_scope": scope,
                                "subject": rec["subject"],
                                "beta_log_dt": slope,
                                "n_trials": int(sel.sum()),
                            }
                        )
            if toward_chosen:
                pre = _comp_prefix(band, comp, assigned_labels, "decision", window=w_name)
                fifths = dt_quintile_bins(dec_tr, np.isfinite(commit))
                dt_s = dec_tr["dt_ms"].to_numpy(dtype=float) / 1000.0
                bin_rows.extend(
                    {
                        **pre,
                        "subject": rec["subject"],
                        "bin": q_i + 1,
                        "speed": speed,
                        "mean_score": float(np.mean(commit[pos])),
                        "n_trials": int(pos.size),
                        "mean_dt_s": float(np.mean(dt_s[pos])),
                    }
                    for speed in const.TASK_CONDITIONS
                    for q_i, pos in enumerate(fifths[speed])
                )
            elif binned is not None:
                ov, bins, n_found = binned
                ov_pos = ov.index.to_numpy(dtype=int)
                is_fast = ov["condition"].eq(const.FAST_CONDITION).to_numpy(dtype=bool)
                dt_s = ov["dt_ms"].to_numpy(dtype=float) / 1000.0
                for lock, window, vals in (
                    ("decision", f"{w_name}_minus_pre_go", rise[ov_pos]),
                    ("enter", w_name, press[ov_pos]),
                ):
                    pre = _comp_prefix(band, comp, assigned_labels, lock, window=window)
                    ok = np.isfinite(vals)
                    bin_rows.extend(
                        _bin_rows(pre, rec["subject"], vals, ok, bins, n_found, is_fast, dt_s)
                    )

    slopes = pd.DataFrame(slope_rows, columns=slope_cols)
    reg_rows: list[dict[str, Any]] = []
    for band, comp in comp_keys:
        for scope in scopes:
            sub = slopes.query("band == @band and component == @comp and speed_scope == @scope")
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
    reg_df = pd.DataFrame(reg_rows, columns=reg_cols)
    reg_df["p_holm"] = reg_df.groupby(["outcome", "speed_scope"])["p"].transform(_holm)
    return reg_df, slopes, pd.DataFrame(bin_rows, columns=bin_cols)


def summarize_projected_variance(
    variance_by_cell: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    top_k: int = const.TOP_K_COMPONENTS,
) -> pd.DataFrame:
    """Variance captured by the replicated components in the fit window and at commitment.

    One row per cell, band and lock: ``enter_fit`` is the explained variance ratio in the
    press-locked fit window and ``decision`` the grand-average projected variance ratio on the
    commitment lock, each summed over the band's replicated components among the first ``top_k``;
    ``ratio_to_fit`` divides each by the fit-window sum.
    """
    cols = ["cell", "band", "lock", "n_components", "ga_pvr", "ga_fit_evr", "ratio_to_fit"]
    rows: list[dict[str, Any]] = []
    for cell, band_map in variance_by_cell.items():
        for band, dat in band_map.items():
            fit_evr = np.asarray(dat["fit_evr"], dtype=float)
            rep = np.flatnonzero(np.asarray(dat["replicated_mask"], dtype=bool)[:top_k])
            ga_fit = float(fit_evr[rep].sum())
            dec_pvr = np.asarray(dat["projected_variance_ratio"]["decision"], dtype=float)
            for lock_name, vec in (("enter_fit", fit_evr), ("decision", dec_pvr)):
                ga_pvr = float(vec[rep].sum())
                rows.append(
                    {
                        "cell": cell,
                        "band": band,
                        "lock": lock_name,
                        "n_components": int(rep.size),
                        "ga_pvr": ga_pvr,
                        "ga_fit_evr": ga_fit,
                        "ratio_to_fit": ga_pvr / ga_fit if ga_fit > 0.0 else float("nan"),
                    }
                )
    return pd.DataFrame(rows, columns=cols)


def _cluster_time_s(sig: pd.DataFrame, start: float, stop: float) -> float:
    """Length of the union of the cluster intervals of ``sig`` inside ``[start, stop]``."""
    lo = sig["t_start_s"].clip(start, stop).to_numpy(dtype=float)
    hi = sig["t_end_s"].clip(start, stop).to_numpy(dtype=float)
    total, reach = 0.0, start
    for a, b in sorted(zip(lo, hi)):
        total += max(0.0, b - max(a, reach))
        reach = max(reach, b)
    return total


def build_class_paths_3d(
    cell: str,
    decision_class12_by_band: Mapping[str, Mapping[str, Any]],
    trials: Sequence[pd.DataFrame],
    naming_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
) -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    """Six class paths in the "urgency" x "choice" x third-component space, commitment lock.

    Classes are trial class x chosen side (``SIX_CONDITIONS``). Per participant, a class value is
    the mean of its Fast-block and Slow-block class means (both needed); paths, decision times
    and press times are the means of these values across participants. Scores take the
    component's ``display_sign``. The "choice" coordinate is centred, per trial class and time,
    on the mean of the right-choice and left-choice paths; all three coordinates are smoothed with
    a moving average of ``TRAJECTORY_SMOOTH_S``. Each path is cut from its first token, at
    -(mean decision time - ``FIRST_TOKEN_S``), to its press, at the mean motor baseline, and
    shifted so that its first sample is the origin; samples outside are NaN.

    A band is drawn when one component is named "urgency", another "choice", and a third
    replicated component exists. The third axis is the remaining replicated component with the
    longest union of significant A2a clusters (``A2A_CLUSTER_CONTRASTS``) between the earliest
    first token and the latest press; ties go to the lower component number.
    """
    cols = (
        "cell band urgency_component choice_component third_component third_cluster_time_s "
        "window_start_s window_end_s"
    ).split()
    classes = list(const.SIX_CONDITIONS)
    per_sub = np.full((len(trials), len(const.TASK_CONDITION_KEYS), len(classes), 2), np.nan)
    for s_i, tr in enumerate(trials):
        for k_i, speed in enumerate(const.TASK_CONDITION_KEYS):
            for c_i, c6 in enumerate(classes):
                sel = tr.query(const.TWELVE_CONDITION_QUERIES[f"{speed}-{c6}"])
                if not sel.empty:
                    vals = sel[["dt_ms", "motor_baseline_ms"]].mean().to_numpy(dtype=float)
                    per_sub[s_i, k_i, c_i] = vals / 1000.0
    dt_s, press_s = np.nanmean(per_sub.mean(axis=1), axis=0).T
    first_s = -(dt_s - const.FIRST_TOKEN_S)
    start, stop = float(np.nanmin(first_s)), float(np.nanmax(press_s))

    signs, reps = _naming_maps(naming_df)
    primary = naming_df.loc[naming_df["gate_status"].eq("primary")]
    sig = significant_clusters(clusters_df)
    sig = sig.loc[sig["contrast"].isin(const.A2A_CLUSTER_CONTRASTS)]
    datasets: dict[str, dict[str, np.ndarray]] = {}
    rows: list[dict[str, Any]] = []
    for band, dat in decision_class12_by_band.items():
        named = primary.loc[primary["band"].eq(band)]
        role = dict(zip(named["candidate_label"], named["component"].astype(int)))
        urg, cho = role.get("urgency"), role.get("choice")
        rest = sorted(
            c for (b, c), rep in reps.items() if b == band and rep and c not in (urg, cho)
        )
        if urg is None or cho is None or urg == cho or not rest:
            continue
        sig_b = sig.loc[sig["band"].eq(band)]
        c_time = {
            c: _cluster_time_s(sig_b.loc[sig_b["component"].eq(c)], start, stop) for c in rest
        }
        third = max(rest, key=lambda c: c_time[c])
        comps = [urg, cho, third]

        times = np.asarray(dat["times"], dtype=float)
        idx = index_by_name(dat["names"])
        sc = np.asarray(dat["scores"], dtype=float)[..., [c - 1 for c in comps]]
        cnt = np.asarray(dat["counts"], dtype=int)
        sign = np.array([_sign(signs, band, c) for c in comps])
        pooled, n_subjects = [], []
        for c6 in classes:
            f_i, w_i = idx[f"fast-{c6}"], idx[f"slow-{c6}"]
            both = (cnt[:, f_i] >= 1) & (cnt[:, w_i] >= 1)
            pooled.append(0.5 * (sc[both, f_i] + sc[both, w_i]).mean(axis=0))
            n_subjects.append(int(both.sum()))
        # (trial class, chosen side, time, axis): centre "choice" on the mean of the two sides.
        paths = (sign * np.stack(pooled)).reshape(len(const.TRIAL_CLASSES), 2, times.size, 3)
        paths[..., 1] -= paths[..., 1].mean(axis=1, keepdims=True)
        paths = paths.reshape(len(classes), times.size, 3)
        n_smooth = int(round(const.TRAJECTORY_SMOOTH_S / float(np.median(np.diff(times)))))
        paths = uniform_filter1d(paths, n_smooth, axis=1, mode="nearest")
        cut = np.full(paths.shape, np.nan)
        for c_i in range(len(classes)):
            j0 = int(np.argmin(np.abs(times - first_s[c_i])))
            j1 = int(np.argmin(np.abs(times - press_s[c_i]))) + 1
            seg = pd.DataFrame(paths[c_i, j0:j1].T)
            cut[c_i, j0:j1] = apply_pca_score_baseline(times[j0:j1], seg, n_points=1).to_numpy().T
        datasets[band] = {
            "times": times,
            "class_names": np.array(classes, dtype="S"),
            "components": np.array(comps, dtype=int),
            "n_subjects": np.array(n_subjects, dtype=int),
            "t_first_token_s": first_s,
            "t_press_s": press_s,
            "paths": cut,
        }
        row = (cell, band, urg, cho, third, c_time[third], start, stop)
        rows.append(dict(zip(cols, row, strict=True)))
    return datasets, pd.DataFrame(rows, columns=cols)


__all__ = [
    "build_class_paths_3d",
    "build_naming_criteria",
    "compute_anatomical_loadings",
    "compute_commitment_dt_regression",
    "compute_display_signs",
    "compute_fast_slow_bins",
    "compute_fast_slow_checks",
    "compute_k_cells_scaling",
    "compute_lock_scalar_windows",
    "compute_lock_timecourse_clusters",
    "compute_shared_quintile_fast_vs_slow",
    "compute_toward_chosen_errors",
    "evaluate_choice_gate_terms",
    "evaluate_urgency_gate",
    "summarize_projected_variance",
    "summarize_replication",
]
