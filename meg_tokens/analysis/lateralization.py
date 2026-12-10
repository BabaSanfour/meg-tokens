"""A7 lateralization frames, Addition 3 power at commitment against DT, and final naming.

Pair arrays hold the 180 HCP-MMP1 stems in source order; ``diff`` is left minus right
hemisphere power. Side codes follow ``SIDE_NAMES`` (1 right, 2 left).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import grouped_bh_fdr
import numpy as np
import pandas as pd
from scipy import stats

from meg_tokens.analysis.state_space_stats import (
    append_cluster_rows,
    cluster_unit_fdr,
    dt_quintile_rows,
    rank_gate_passers,
)
from meg_tokens.behavior.analyses.sequential_sampling.models import TOKEN_INTERVAL_S
from meg_tokens.behavior.math.inference import one_sample_statistics, subject_summary_row
from meg_tokens.behavior.math.probability import TOTAL_TOKENS
from meg_tokens.behavior.schema import parse_token_directions
from meg_tokens.core import constants as const

SPATIAL_RENAME = {"n_regions": "n_pairs", "peak_region": "peak_pair", "regions": "pairs"}


def roi_columns(stems: Sequence[str]) -> dict[str, np.ndarray]:
    """Pair positions of every planned region group."""
    return {
        roi: np.flatnonzero(np.isin(stems, members))
        for roi, members in const.PLANNED_ROI_STEMS.items()
    }


def roi_tags(members: str) -> str:
    """Planned region groups touched by a ``;``-joined list of stems or hemisphere parcels."""
    stems = {m.split("_")[1] if m.startswith(("L_", "R_")) else m for m in members.split(";")}
    return ";".join(r for r, group in const.PLANNED_ROI_STEMS.items() if stems & set(group))


def spatial_cluster_rows(
    rows: list[dict[str, Any]],
    data: np.ndarray,
    times: np.ndarray | None,
    prefix: Mapping[str, Any],
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
    **space: Any,
) -> None:
    """Cluster rows over samples where every participant with data is finite.

    ``space`` passes ``adjacency`` and ``space_labels``; rows over HCP-MMP1 labels get ROI tags.
    """
    data = data[np.isfinite(data).any(axis=tuple(range(1, data.ndim)))]
    if times is not None:
        full = np.isfinite(data).all(axis=tuple(i for i in range(data.ndim) if i != 1))
        data, times = data[:, full], times[full]
    if data.shape[0] == 0 or data.shape[1] == 0:
        return
    start = len(rows)
    append_cluster_rows(
        rows, data, times, prefix, seed_seq, const.CLUSTER_N_PERMUTATIONS, n_jobs, **space
    )
    for row in rows[start:]:
        if "regions" in row:
            row["roi_tags"] = roi_tags(row["regions"])


def pair_difference(power: np.ndarray) -> np.ndarray:
    """Left minus right parcel power: ``(n, 360, T)`` to ``(n, T, 180)``."""
    half = power.shape[1] // 2
    return np.swapaxes(power[:, :half] - power[:, half:], 1, 2)


def hemisphere_lateralization(
    diff: np.ndarray, side: np.ndarray, groups: np.ndarray, n_groups: int
) -> np.ndarray:
    """Balanced contra minus ipsi per group: ``0.5 * (mean_{side 1} diff - mean_{side 2} diff)``.

    ``diff`` is ``(n, T, P)``; ``side`` is ``(n,)`` or ``(n, T)`` (codes other than 1 and 2 are
    left out); ``groups`` ``(n,)`` holds group codes ``0..n_groups - 1``. Returns ``(G, T, P)``.
    """
    side = np.broadcast_to(side[:, None] if side.ndim == 1 else side, diff.shape[:2])
    out = np.full((n_groups, *diff.shape[1:]), np.nan)
    finite = np.isfinite(diff)
    with np.errstate(invalid="ignore", divide="ignore"):
        for g in range(n_groups):
            means = []
            for code in (1, 2):
                m = ((groups == g)[:, None] & (side == code))[..., None] & finite
                means.append(np.where(m, diff, 0.0).sum(0) / m.sum(0))
            out[g] = 0.5 * (means[0] - means[1])
    return out


def _directions(trials: pd.DataFrame) -> np.ndarray:
    """``(n, TOTAL_TOKENS + 1)`` token sides with column ``k`` holding jump ``k`` (column 0 = 0)."""
    dirs = np.zeros((len(trials), TOTAL_TOKENS + 1), dtype=int)
    for i, value in enumerate(trials["token_directions"]):
        seq = parse_token_directions(value)
        dirs[i, 1 : len(seq) + 1] = seq
    return dirs


def token_sides(
    trials: pd.DataFrame, meg_times: np.ndarray, press_model_s: np.ndarray
) -> dict[str, np.ndarray]:
    """Per-sample leading-evidence side and current-token side before the press (0 = none)."""
    zero = trials["model_time_at_lock_zero_s"].to_numpy(dtype=float)
    t_model = zero[:, None] + meg_times[None, :]
    pre = np.isfinite(t_model) & (t_model <= press_model_s[:, None])
    jump = np.floor(np.where(pre, t_model, 0.0) / TOKEN_INTERVAL_S + 1e-9)
    k = np.clip(jump, 0, TOTAL_TOKENS).astype(int)
    dirs = _directions(trials)
    lead = np.cumsum(np.where(dirs == 1, 1, np.where(dirs == 2, -1, 0)), axis=1)
    rows = np.arange(len(trials))[:, None]
    lead_k = lead[rows, k]
    aligned = trials["design_time_alignment_valid"].astype(bool).to_numpy()[:, None]
    return {
        "leading_timevarying": np.where(
            pre, np.where(lead_k > 0, 1, np.where(lead_k < 0, 2, 0)), 0
        ),
        "token_by_token": np.where(pre & aligned, dirs[rows, k], 0),
    }


def peri_token_epochs(
    diff: np.ndarray,
    trials: pd.DataFrame,
    meg_times: np.ndarray,
    press_model_s: np.ndarray,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Jump-locked epochs for jumps at least 150 ms before the press: epochs, side, group, times."""
    step = float(np.median(np.diff(meg_times)))
    lo, hi = const.PERI_TOKEN_WINDOW_S
    offsets = np.arange(round(lo / step), round(hi / step) + 1)
    zero = trials["model_time_at_lock_zero_s"].to_numpy(dtype=float)
    aligned = trials["design_time_alignment_valid"].astype(bool).to_numpy()
    dirs = _directions(trials)
    epochs, sides, grp = [], [], []
    for k in range(1, TOTAL_TOKENS + 1):
        t_jump = k * TOKEN_INTERVAL_S
        center = np.rint((t_jump - zero - meg_times[0]) / step)
        ok = (
            aligned
            & (dirs[:, k] > 0)
            & (t_jump <= press_model_s - const.PERI_TOKEN_MIN_BEFORE_PRESS_S)
        )
        ok &= np.isfinite(center) & (center + offsets[0] >= 0)
        ok &= center + offsets[-1] < meg_times.size
        rows = np.flatnonzero(ok)
        epochs.append(diff[rows[:, None], center[rows, None].astype(int) + offsets])
        sides.append(dirs[rows, k])
        grp.append(groups[rows])
    return np.concatenate(epochs), np.concatenate(sides), np.concatenate(grp), offsets * step


def hemisphere_measures(window_power: np.ndarray, choice_side: np.ndarray) -> dict[str, np.ndarray]:
    """Contralateral, ipsilateral, their difference and bilateral power per pair: ``(n, 180)``."""
    half = window_power.shape[1] // 2
    left, right = window_power[:, :half], window_power[:, half:]
    is_right = (choice_side == 1)[:, None]
    contra = np.where(is_right, left, right)
    ipsi = np.where(is_right, right, left)
    return {
        "contra": contra,
        "ipsi": ipsi,
        "contra_minus_ipsi": contra - ipsi,
        "bilateral": 0.5 * (contra + ipsi),
    }


def half_peak_time(curve: np.ndarray, times: np.ndarray, sign: float) -> float:
    """First time the signed curve reaches half its peak, over samples up to lock zero."""
    pre = times <= const.WINDOW_TOL_S
    vals = sign * curve[pre]
    if not np.isfinite(vals).any() or np.nanmax(vals) <= 0:
        return float("nan")
    return float(times[pre][np.argmax(vals >= 0.5 * np.nanmax(vals))])


def fisher_r(a: np.ndarray, b: np.ndarray) -> float:
    """Fisher z of the Pearson r between two curves over samples finite in both."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    return float(np.arctanh(stats.pearsonr(a[ok], b[ok]).statistic))


def alignment_row(z: np.ndarray) -> dict[str, Any]:
    """Group row of Fisher z values: mean r and its 95% CI back-transformed, t, p, dz."""
    st = one_sample_statistics(z)
    return {
        "n_subjects": int(st["n_subjects"]),
        "mean_r": float(np.tanh(st["mean"])),
        "ci95_low": float(np.tanh(st.get("ci95_low", np.nan))),
        "ci95_high": float(np.tanh(st.get("ci95_high", np.nan))),
        "t": float(st["t"]),
        "p": float(st["p"]),
        "cohens_dz": float(st["cohens_dz"]),
    }


def unit_map_rows(
    slopes: np.ndarray, labels: Sequence[str], prefix: Mapping[str, Any]
) -> pd.DataFrame:
    """Per-unit mean slope and two-sided one-sample t-test, BH over the map's units."""
    with np.errstate(invalid="ignore"):
        res = stats.ttest_1samp(slopes, 0.0, axis=0, nan_policy="omit")
    frame = pd.DataFrame(
        {
            **prefix,
            "unit_name": list(labels),
            "mean_slope": np.nanmean(slopes, axis=0),
            "t": np.asarray(res.statistic, dtype=float),
            "p": np.asarray(res.pvalue, dtype=float),
        }
    )
    return grouped_bh_fdr(frame, p_col="p", alpha=const.FDR_ALPHA)


def map_cluster_p(maps: pd.DataFrame, clusters: pd.DataFrame, keys: Sequence[str]) -> pd.Series:
    """Cluster p of the cluster holding each map unit (NaN outside clusters)."""
    hit = clusters.loc[clusters["cluster_idx"] > 0, [*keys, "units", "p_cluster"]].copy()
    hit["unit_name"] = hit.pop("units").str.split(";")
    hit = hit.explode("unit_name").drop_duplicates([*keys, "unit_name"])
    merged = maps[[*keys, "unit_name"]].merge(hit, on=[*keys, "unit_name"], how="left")
    return merged["p_cluster"].set_axis(maps.index)


def frame_cluster_table(
    lat: Mapping[tuple[str, str, str], np.ndarray],
    times: Mapping[str, np.ndarray],
    frame_col: str,
    adj_180: Any,
    stems: Sequence[str],
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
) -> pd.DataFrame:
    """Clusters of balanced lateralization (vs 0) and Fast - Slow per band, lock and frame.

    ``lat`` maps ``(band, lock, frame)`` to ``(n_subjects, 2, T, 180)`` (Fast, Slow); ``times``
    maps a lock (or ``"peri_token"``) to its samples. BH runs over the five bands.
    """
    rows: list[dict[str, Any]] = []
    for (band, lock, frame), arr in lat.items():
        contrasts = {
            "balanced_vs_zero": 0.5 * (arr[:, 0] + arr[:, 1]),
            "fast_minus_slow": arr[:, 0] - arr[:, 1],
        }
        t = times["peri_token" if frame == "peri_token" else lock]
        for contrast, data in contrasts.items():
            prefix = {"band": band, "lock": lock, frame_col: frame, "contrast": contrast}
            spatial_cluster_rows(
                rows, data, t, prefix, seed_seq, n_jobs, adjacency=adj_180, space_labels=stems
            )
    table = pd.DataFrame(rows).rename(columns={**SPATIAL_RENAME, "mean_diff": "mean_diff_db"})
    table = cluster_unit_fdr(table, ("lock", frame_col, "contrast"), units=("band",))
    return table.assign(onset_s=table["t_start_s"])


def roi_summary_table(
    lat: Mapping[tuple[str, str, str], np.ndarray],
    times: Mapping[str, np.ndarray],
    rois: Mapping[str, np.ndarray],
    dt_s: np.ndarray,
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
) -> pd.DataFrame:
    """Planned-region lateralization clusters over time, with half-peak latency vs mean DT.

    ``dt_s`` holds each participant's mean decision time in ``lat`` participant order. BH runs
    within frame and contrast over bands, regions and locks.
    """
    rows: list[dict[str, Any]] = []
    for (band, lock, frame), arr in lat.items():
        t = times["peri_token" if frame == "peri_token" else lock]
        for roi, cols in rois.items():
            curves = np.nanmean(arr[..., cols], axis=-1)
            balanced = 0.5 * (curves[:, 0] + curves[:, 1])
            sign = np.sign(np.nansum(np.nanmean(balanced, axis=0)[t <= 0]))
            half = np.array([half_peak_time(c, t, sign or 1.0) for c in balanced])
            ok = np.isfinite(half) & np.isfinite(dt_s)
            rho = stats.spearmanr(half[ok], dt_s[ok]) if ok.sum() > 2 else None
            for contrast, data in (
                ("balanced_vs_zero", balanced),
                ("fast_minus_slow", curves[:, 0] - curves[:, 1]),
            ):
                prefix = {
                    "band": band,
                    "frame": frame,
                    "roi_group": roi,
                    "lock": lock,
                    "contrast": contrast,
                    "half_peak_dt_spearman_r": rho.statistic
                    if rho and contrast[0] == "b"
                    else np.nan,
                    "half_peak_dt_p": rho.pvalue
                    if rho and contrast == "balanced_vs_zero"
                    else np.nan,
                }
                spatial_cluster_rows(rows, data, t, prefix, seed_seq, n_jobs)
    table = pd.DataFrame(rows).rename(columns={"mean_diff": "mean_diff_db"})
    return cluster_unit_fdr(table, ("frame", "contrast"), units=("band", "roi_group", "lock"))


def roi_curve_table(
    lat: Mapping[tuple[str, str, str], np.ndarray],
    times: Mapping[str, np.ndarray],
    rois: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """Participant mean and SEM of balanced planned-region lateralization, for the panels."""
    frames = []
    for (band, lock, frame), arr in lat.items():
        t = times["peri_token" if frame == "peri_token" else lock]
        for roi, cols in rois.items():
            roi_c = np.nanmean(arr[..., cols], axis=-1)
            curves = 0.5 * (roi_c[:, 0] + roi_c[:, 1])
            n = np.isfinite(curves).sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                sem = np.nanstd(curves, axis=0, ddof=1) / np.sqrt(n)
            frames.append(
                pd.DataFrame(
                    {
                        "band": band,
                        "frame": frame,
                        "roi_group": roi,
                        "lock": lock,
                        "time_s": t,
                        "n_subjects": n,
                        "mean_diff_db": np.nanmean(curves, axis=0),
                        "sem_diff_db": sem,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def error_cluster_table(
    err: Mapping[tuple[str, str, str, str], np.ndarray],
    times: Mapping[str, np.ndarray],
    adj_180: Any,
    stems: Sequence[str],
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
) -> pd.DataFrame:
    """Error-trial lateralization clusters vs 0; ``err`` maps (band, lock, subset, frame)."""
    rows: list[dict[str, Any]] = []
    for (band, lock, subset, frame), data in err.items():
        prefix = {
            "band": band,
            "lock": lock,
            "subset": subset,
            "frame": frame,
            "contrast": "vs_zero",
        }
        spatial_cluster_rows(
            rows, data, times[lock], prefix, seed_seq, n_jobs, adjacency=adj_180, space_labels=stems
        )
    table = pd.DataFrame(rows).rename(columns={**SPATIAL_RENAME, "mean_diff": "mean_diff_db"})
    return cluster_unit_fdr(table, ("lock", "subset", "frame"), units=("band",))


def pc_alignment_table(
    roi_curves: Mapping[tuple[str, str, str], np.ndarray],
    pc_curves: Mapping[tuple[str, str], np.ndarray],
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
) -> pd.DataFrame:
    """Fisher-z Pearson r between each replicated PC and each planned-region curve.

    ``roi_curves`` maps (frame, band, region) to ``(n_subjects, L)`` and ``pc_curves`` maps
    (frame, band) to ``(n_subjects, L, K)``, both concatenated over speeds and locks. BH runs
    over replicated components within each region curve.
    """
    rows = []
    for (frame, roi_band, roi), roi_c in roi_curves.items():
        for band, comps in replicated.items():
            if (frame, band) not in pc_curves:
                continue
            for comp in comps:
                pc = display_signs.get((band, comp), 1.0) * pc_curves[(frame, band)][..., comp - 1]
                z = np.array([fisher_r(a, b) for a, b in zip(pc, roi_c)])
                rows.append(
                    {
                        "roi_band": roi_band,
                        "roi_group": roi,
                        "frame": frame,
                        "pc_band": band,
                        "component": comp,
                        "lock": "decision+enter",
                        **alignment_row(z),
                    }
                )
    return grouped_bh_fdr(pd.DataFrame(rows), ["roi_band", "roi_group", "frame"], p_col="p")


def commit_dt_tables(
    slopes: Mapping[tuple[str, str, str, str], np.ndarray],
    quintiles: Mapping[tuple[str, str, str, str, str], np.ndarray],
    labels: Mapping[str, Sequence[str]],
    adjacency: Mapping[str, Any],
    prefix: Mapping[str, Any],
    seed: int,
    n_jobs: int,
) -> dict[str, pd.DataFrame]:
    """Addition 3 tables from participants' log-DT slopes and DT-quintile means.

    ``slopes`` maps (band, map_space, hemisphere_measure, lock) to ``(n_subjects, n_units)`` for
    map spaces ``region_360``, ``pair_180`` and ``roi``; ``quintiles`` maps (band, roi, measure,
    lock, speed) to ``(n_subjects, 5, 2)`` (mean DT s, mean power).
    """
    rng, seed_seq = np.random.default_rng(seed), np.random.SeedSequence(seed)
    roi_rows, cl_rows, maps = [], [], []
    for (band, space, measure, lock), arr in slopes.items():
        base = {**prefix, "band": band, "hemisphere_measure": measure, "lock": lock}
        if space == "roi":
            for j, roi in enumerate(labels["roi"]):
                roi_rows.append(
                    {
                        **base,
                        "roi_group": roi,
                        **subject_summary_row(
                            arr[:, j],
                            mean_key="mean_slope",
                            sem_key="sem",
                            include_wilcoxon=True,
                            include_n_positive=True,
                            bca_rng=rng,
                        ),
                    }
                )
            continue
        if measure == "bilateral":
            continue
        unit_base = {**base, "map_space": space}
        maps.append(unit_map_rows(arr, labels[space], unit_base))
        spatial_cluster_rows(
            cl_rows,
            arr,
            None,
            unit_base,
            seed_seq,
            n_jobs,
            adjacency=adjacency[space],
            space_labels=list(labels[space]),
        )
    rois = pd.DataFrame(roi_rows)
    paired = []
    for (band, roi, measure), grp in rois.groupby(["band", "roi_group", "hemisphere_measure"]):
        if {"decision", "enter"} <= set(grp["lock"]):
            a = slopes[(band, "roi", measure, "decision")][:, labels["roi"].index(roi)]
            b = slopes[(band, "roi", measure, "enter")][:, labels["roi"].index(roi)]
            row = subject_summary_row(
                a,
                b,
                mean_key="mean_slope",
                sem_key="sem",
                include_wilcoxon=True,
                include_n_positive=True,
                bca_rng=rng,
            )
            paired.append({**grp.iloc[0].to_dict(), "lock": "decision_minus_enter", **row})
    rois = pd.concat([rois, pd.DataFrame(paired)], ignore_index=True).drop(columns="q_fdr")
    rois = grouped_bh_fdr(rois, ["band", "lock"], p_col="p")
    clusters = pd.DataFrame(cl_rows).rename(
        columns={
            "n_regions": "n_units",
            "peak_region": "peak_unit",
            "regions": "units",
            "mean_diff": "mean_slope",
        }
    )
    clusters = cluster_unit_fdr(
        clusters, ("map_space", "hemisphere_measure", "lock"), units=("band",)
    )
    maps_df = pd.concat(maps, ignore_index=True)
    keys = ["band", "map_space", "hemisphere_measure", "lock"]
    maps_df["cluster_p"] = map_cluster_p(maps_df, clusters, keys)
    q_rows = [
        {
            **prefix,
            "band": band,
            "roi_group": roi,
            "hemisphere_measure": measure,
            "lock": lock,
            "speed": speed,
            **row,
        }
        for (band, roi, measure, lock, speed), arr in quintiles.items()
        for row in dt_quintile_rows(list(arr))
    ]
    quint = pd.DataFrame(q_rows).rename(
        columns={
            "mean_score": "mean_power_db",
            "sem_score": "sem_power_db",
            "within_sem_score": "within_sem_power_db",
        }
    )
    return {"rois": rois, "quintiles": quint, "clusters": clusters, "maps": maps_df}


def finalize_naming(
    naming_df: pd.DataFrame,
    evidence_df: pd.DataFrame | None,
    choice_alignment: pd.DataFrame,
    *,
    main_evidence: Mapping[str, int] | None = None,
    matched_local: Mapping[tuple[str, int], int] | None = None,
) -> pd.DataFrame:
    """Combine A1/A2 rows with A5 and A7 into the final "choice" and "evidence" rows.

    ``evidence_df`` holds nested single-regressor rows (``band, component, regressor, t,
    passed``) on full cells. Group cells pass ``main_evidence`` (band to the main cell's
    "evidence" component) and ``matched_local`` ((band, main component) to the local component
    matched by Hungarian loading cosine, ``replication_summary.tsv`` ``matched_idx``).
    """
    df = naming_df.copy()
    df["assigned_quoted_label"] = df["assigned_quoted_label"].fillna("").astype(object)
    df["assigning_test"] = df["assigning_test"].fillna("").astype(object)
    df["visual_check_note"] = df["visual_check_note"].fillna("").astype(object)
    rep = df["replicated"].astype(bool)
    a7 = choice_alignment.set_index(["pc_band", "component"])["q_fdr"].lt(const.FDR_ALPHA)
    for label in ("choice", "evidence"):
        rows = df.index[(df["candidate_label"] == label) & rep]
        df.loc[rows, ["assigned_quoted_label", "assigning_test"]] = ""
        df.loc[rows, "rank_among_passers"] = pd.NA
        df.loc[rows, "gate_status"] = "gate_unmet"
    for idx in df.index[(df["candidate_label"] == "choice") & rep]:
        key = (df.at[idx, "band"], int(df.at[idx, "component"]))
        df.at[idx, "choice_a7_pass"] = bool(a7.get(key, False))
        terms = df.loc[idx, ["anat_pass", "choice_rl_pass", "choice_err_ch_pass", "choice_a7_pass"]]
        df.at[idx, "gate_pass"] = bool(terms.eq(True).all())
        if df.at[idx, "gate_pass"]:
            df.at[idx, "assigning_test"] = const.ASSIGNING_TESTS["choice"]
    ev_rows = df.index[(df["candidate_label"] == "evidence") & rep]
    if evidence_df is None:
        df.loc[ev_rows, "gate_status"] = "matched_from_main_group_only"
        for idx in ev_rows:
            band, comp = df.at[idx, "band"], int(df.at[idx, "component"])
            if band in main_evidence and matched_local[(band, main_evidence[band])] == comp:
                df.at[idx, "assigned_quoted_label"] = "evidence"
                df.at[idx, "assigning_test"] = f"{const.ASSIGNING_TESTS['evidence']}_matched"
        return rank_gate_passers(df, "choice")
    ev = evidence_df.set_index(["band", "component", "regressor"])
    for idx in ev_rows:
        key = (df.at[idx, "band"], int(df.at[idx, "component"]))
        passed = {
            r: bool(ev["passed"].get((*key, f"{r}_spatial"), False)) for r in ("spd", "e_filt")
        }
        df.at[idx, "evidence_spd_pass"] = passed["spd"]
        df.at[idx, "evidence_efilt_pass"] = passed["e_filt"]
        df.at[idx, "gate_pass"] = any(passed.values())
        winners = [r for r, ok in passed.items() if ok]
        if winners:
            df.at[idx, "gate_rank_t"] = max(float(ev["t"][(*key, f"{r}_spatial")]) for r in winners)
            tag = "+".join(r.replace("e_filt", "efilt") for r in winners)
            df.at[idx, "assigning_test"] = f"{const.ASSIGNING_TESTS['evidence']}_{tag}"
    return rank_gate_passers(rank_gate_passers(df, "choice"), "evidence")


__all__ = [
    "alignment_row",
    "commit_dt_tables",
    "error_cluster_table",
    "frame_cluster_table",
    "pc_alignment_table",
    "roi_curve_table",
    "roi_summary_table",
    "finalize_naming",
    "fisher_r",
    "half_peak_time",
    "hemisphere_lateralization",
    "hemisphere_measures",
    "map_cluster_p",
    "pair_difference",
    "peri_token_epochs",
    "roi_columns",
    "roi_tags",
    "spatial_cluster_rows",
    "token_sides",
    "unit_map_rows",
]
