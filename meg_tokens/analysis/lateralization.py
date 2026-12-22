"""Hemisphere lateralization of parcel power and power at commitment against decision time.

Pair arrays hold the 180 HCP-MMP1 stems in source order; ``diff`` is left minus right
hemisphere power. Side codes follow ``SIDE_NAMES`` (1 right, 2 left).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import warnings

import mne
import numpy as np
import pandas as pd
from scipy import stats

from meg_tokens.behavior.analyses.sequential_sampling.models import TOKEN_INTERVAL_S
from meg_tokens.behavior.math.inference import (
    adjust_p,
    one_sample_statistics,
    subject_summary_row,
    within_participant_ci95,
)
from meg_tokens.behavior.math.probability import TOTAL_TOKENS
from meg_tokens.behavior.schema import parse_token_directions
from meg_tokens.core import constants as const

SPATIAL_RENAME = {"n_regions": "n_pairs", "peak_region": "peak_pair", "regions": "pairs"}


def roi_columns(stems: Sequence[str]) -> dict[str, np.ndarray]:
    """Pair positions of every cortical region."""
    return {
        roi: np.flatnonzero(np.isin(stems, members))
        for roi, members in const.PLANNED_ROI_STEMS.items()
    }


def cluster_rows(
    data: np.ndarray,
    times: np.ndarray | None,
    prefix: Mapping[str, Any],
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
    *,
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS,
    adjacency: Any = None,
    space_labels: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """One row per cluster of a two-sided sign-flip test over participants (axis 0) against zero.

    ``data`` is participants x times, x space (``times`` None) or x times x space; a space axis
    needs ``adjacency`` and ``space_labels``. The test uses the participants with data and the
    samples all of them have. A test without a cluster gives one row with ``cluster_idx`` 0 and
    p 1; p is missing with fewer than two participants. ``roi_tags`` names the cortical regions
    a cluster touches.
    """
    data = data[np.isfinite(data).any(axis=tuple(range(1, data.ndim)))]
    if times is not None:
        full = np.isfinite(data).all(axis=tuple(i for i in range(data.ndim) if i != 1))
        data, times = data[:, full], times[full]
    if data.shape[0] == 0 or data.shape[1] == 0:
        return []
    data = data[np.isfinite(data).all(axis=tuple(range(1, data.ndim)))]
    n = len(data)
    threshold = float(stats.t.isf(const.CLUSTER_FORMING_ALPHA / 2, n - 1))
    seed = int(seed_seq.spawn(1)[0].generate_state(1)[0])
    test = (
        mne.stats.permutation_cluster_1samp_test
        if data.ndim == 2
        else mne.stats.spatio_temporal_cluster_1samp_test
    )
    t_obs, clusters, p_values = np.empty(0), [], []
    if n > 1:
        with warnings.catch_warnings():
            # A test without a cluster is an expected result: it gets the cluster_idx 0 row.
            warnings.filterwarnings("ignore", message="No clusters found")
            t_obs, clusters, p_values, _ = test(
                data,
                threshold=threshold,
                n_permutations=n_permutations,
                adjacency=adjacency,
                n_jobs=n_jobs,
                out_type="indices",
                rng=np.random.default_rng(seed),
                verbose=False,
            )
    head = {**prefix, "n_subjects": n, "cluster_forming_p": const.CLUSTER_FORMING_ALPHA}
    head["cluster_forming_t"] = threshold
    if len(clusters) == 0:
        row = {**head, "cluster_idx": 0}
        if adjacency is not None:
            row |= {"n_regions": 0, "peak_region": "", "regions": ""}
        if times is not None:
            row |= dict.fromkeys(("t_start_s", "t_end_s", "peak_t_s"), np.nan)
        row |= {"mean_diff": np.nan, "cluster_mass": np.nan, "p_cluster": 1.0 if n > 1 else np.nan}
        return [row | ({} if adjacency is None else {"roi_tags": ""})]
    rows = []
    for idx, (cluster, p) in enumerate(zip(clusters, p_values, strict=True), start=1):
        t_values = t_obs[cluster]
        peak = np.argmax(np.abs(t_values))
        row = {**head, "cluster_idx": idx}
        if adjacency is not None:
            members = [space_labels[i] for i in np.unique(cluster[-1])]
            row |= {"n_regions": len(members), "peak_region": space_labels[cluster[-1][peak]]}
            row["regions"] = ";".join(members)
        if times is not None:
            t = times[cluster[0]]
            row |= {"t_start_s": t.min(), "t_end_s": t.max(), "peak_t_s": t[peak]}
        row["mean_diff"] = data[(slice(None), *cluster)].mean()
        row |= {"cluster_mass": t_values.sum(), "p_cluster": p}
        if adjacency is not None:
            stems = {m.split("_")[1] if m.startswith(("L_", "R_")) else m for m in members}
            tags = [roi for roi, group in const.PLANNED_ROI_STEMS.items() if stems & set(group)]
            row["roi_tags"] = ";".join(tags)
        rows.append(row)
    return rows


def attach_cluster_p(
    table: pd.DataFrame, clusters: pd.DataFrame, unit_col: str, family: Sequence[str]
) -> pd.DataFrame:
    """``table`` with the smallest p, and its adjusted p, of the clusters holding each unit."""
    keys = [*family, unit_col]
    hits = clusters.loc[clusters["cluster_idx"].gt(0), [*family, "regions", "p_cluster", "q_fdr"]]
    hits = hits.assign(regions=hits["regions"].str.split(";")).explode("regions")
    hits = hits.sort_values("p_cluster", kind="stable").set_axis(
        [*keys, "cluster_p", "cluster_q_fdr"], axis=1
    )
    return table.merge(hits.drop_duplicates(keys), on=keys, how="left")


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


def token_sides(
    trials: pd.DataFrame, meg_times: np.ndarray, press_model_s: np.ndarray
) -> dict[str, np.ndarray]:
    """Per-sample leading-evidence side and current-token side before the press (0 = none)."""
    zero = trials["model_time_at_lock_zero_s"].to_numpy(dtype=float)
    t_model = zero[:, None] + meg_times[None, :]
    pre = np.isfinite(t_model) & (t_model <= press_model_s[:, None])
    jump = np.floor(np.where(pre, t_model, 0.0) / TOKEN_INTERVAL_S + const.WINDOW_TOL_S)
    k = np.clip(jump, 0, TOTAL_TOKENS).astype(int)
    dirs = np.zeros((len(trials), TOTAL_TOKENS + 1), dtype=int)
    for i, value in enumerate(trials["token_directions"]):
        seq = parse_token_directions(value)
        dirs[i, 1 : len(seq) + 1] = seq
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


def frame_cluster_table(
    lat: Mapping[tuple[str, str, str], np.ndarray],
    times: Mapping[str, np.ndarray],
    adj_180: Any,
    stems: Sequence[str],
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
) -> pd.DataFrame:
    """Clusters of balanced lateralization (vs 0) and Fast - Slow per band, lock and frame."""
    rows: list[dict[str, Any]] = []
    for (band, lock, frame), arr in lat.items():
        contrasts = {
            "balanced_vs_zero": 0.5 * (arr[:, 0] + arr[:, 1]),
            "fast_minus_slow": arr[:, 0] - arr[:, 1],
        }
        for contrast, data in contrasts.items():
            prefix = {"band": band, "lock": lock, "frame": frame, "contrast": contrast}
            rows += cluster_rows(
                data, times[lock], prefix, seed_seq, n_jobs, adjacency=adj_180, space_labels=stems
            )
    table = pd.DataFrame(rows).rename(columns={**SPATIAL_RENAME, "mean_diff": "mean_diff_db"})
    return adjust_p(table, ["lock", "frame", "contrast"], ["band"], p_col="p_cluster")


def roi_summary_table(
    lat: Mapping[tuple[str, str, str], np.ndarray],
    times: Mapping[str, np.ndarray],
    rois: Mapping[str, np.ndarray],
    dt_s: pd.Series,
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cortical-region lateralization clusters over time, with half-peak latency vs mean DT.

    ``dt_s`` holds each participant's mean decision time, indexed by participant. Returns the
    cluster table and one row per participant with the half-peak latency and mean decision time.
    """
    rows: list[dict[str, Any]] = []
    half_rows: list[pd.DataFrame] = []
    dt = dt_s.to_numpy(dtype=float)
    for (band, lock, frame), arr in lat.items():
        t = times[lock]
        pre = t <= const.WINDOW_TOL_S
        for roi, cols in rois.items():
            curves = np.nanmean(arr[..., cols], axis=-1)
            balanced = 0.5 * (curves[:, 0] + curves[:, 1])
            sign = np.sign(np.nansum(np.nanmean(balanced, axis=0)[t <= 0])) or 1.0
            half = np.array(
                [
                    float(t[pre][np.argmax(v >= 0.5 * np.nanmax(v))])
                    if np.isfinite(v).any() and np.nanmax(v) > 0
                    else np.nan
                    for v in sign * balanced[:, pre]
                ]
            )
            ok = np.isfinite(half) & np.isfinite(dt)
            rho = stats.spearmanr(half[ok], dt[ok]) if ok.sum() > 2 else None
            key = {"band": band, "frame": frame, "roi_group": roi, "lock": lock}
            half_rows.append(
                pd.DataFrame(
                    {**key, "subject": dt_s.index[ok], "mean_dt_s": dt[ok], "half_peak_s": half[ok]}
                )
            )
            for contrast, data in (
                ("balanced_vs_zero", balanced),
                ("fast_minus_slow", curves[:, 0] - curves[:, 1]),
            ):
                has_rho = rho is not None and contrast == "balanced_vs_zero"
                prefix = {
                    **key,
                    "contrast": contrast,
                    "half_peak_dt_spearman_r": rho.statistic if has_rho else np.nan,
                    "half_peak_dt_p": rho.pvalue if has_rho else np.nan,
                }
                rows += cluster_rows(data, t, prefix, seed_seq, n_jobs)
    table = pd.DataFrame(rows).rename(columns={"mean_diff": "mean_diff_db"})
    summary = adjust_p(
        table, ["frame", "contrast"], ["band", "roi_group", "lock"], p_col="p_cluster"
    )
    return summary, pd.concat(half_rows, ignore_index=True)


def roi_curve_table(
    lat: Mapping[tuple[str, str, str], np.ndarray],
    times: Mapping[str, np.ndarray],
    rois: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """Participant mean and Student-t 95% CI of balanced cortical-region lateralization."""
    frames = []
    for (band, lock, frame), arr in lat.items():
        t = times[lock]
        for roi, cols in rois.items():
            roi_c = np.nanmean(arr[..., cols], axis=-1)
            curves = 0.5 * (roi_c[:, 0] + roi_c[:, 1])
            ci = pd.DataFrame([one_sample_statistics(c) for c in curves.T])
            frames.append(
                pd.DataFrame(
                    {
                        "band": band,
                        "frame": frame,
                        "roi_group": roi,
                        "lock": lock,
                        "time_s": t,
                        "n_subjects": ci["n_subjects"],
                        "mean_diff_db": ci["mean"],
                        "ci95_low": ci["ci95_low"],
                        "ci95_high": ci["ci95_high"],
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def pc_alignment_table(
    roi_curves: Mapping[tuple[str, str, str], np.ndarray],
    pc_curves: Mapping[tuple[str, str], np.ndarray],
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
) -> pd.DataFrame:
    """Fisher-z Pearson r between each replicated component and each cortical-region curve."""
    rows = []
    for (frame, roi_band, roi), roi_c in roi_curves.items():
        for band, comps in replicated.items():
            for comp in comps:
                pc = display_signs[(band, comp)] * pc_curves[(frame, band)][..., comp - 1]
                z = np.array(
                    [
                        np.arctanh(stats.pearsonr(a[ok], b[ok]).statistic)
                        if (ok := np.isfinite(a) & np.isfinite(b)).sum() >= 3
                        else np.nan
                        for a, b in zip(pc, roi_c)
                    ]
                )
                st = one_sample_statistics(z)
                rows.append(
                    {
                        "roi_band": roi_band,
                        "roi_group": roi,
                        "frame": frame,
                        "pc_band": band,
                        "component": comp,
                        "lock": "decision+enter",
                        "n_subjects": st["n_subjects"],
                        "mean_r": float(np.tanh(st["mean"])),
                        "ci95_low": float(np.tanh(st["ci95_low"])),
                        "ci95_high": float(np.tanh(st["ci95_high"])),
                        "t": st["t"],
                        "p": st["p"],
                        "cohens_dz": st["cohens_dz"],
                    }
                )
    columns = (
        "roi_band roi_group frame pc_band component lock n_subjects mean_r ci95_low ci95_high "
        "t p cohens_dz"
    ).split()
    table = pd.DataFrame(rows, columns=columns)
    return adjust_p(table, ["roi_band", "roi_group", "frame"])


def commit_dt_tables(
    slopes: Mapping[tuple[str, str, str, str], np.ndarray],
    quintiles: Mapping[tuple[str, str, str, str, str], np.ndarray],
    labels: Mapping[str, Sequence[str]],
    adjacency: Mapping[str, Any],
    seed: int,
    n_jobs: int,
) -> dict[str, pd.DataFrame]:
    """Slopes of power at commitment on log decision time, and decision-time-quintile means.

    ``slopes`` maps (band, map_space, hemisphere_measure, lock) to ``(n_subjects, n_units)`` for
    map spaces ``region_360``, ``pair_180`` and ``roi``; ``quintiles`` maps (band, roi, measure,
    lock, speed) to ``(n_subjects, 5, 2)`` (mean decision time s, mean power).
    """
    seed_seq = np.random.SeedSequence(seed)
    roi_rows, cl_rows, maps = [], [], []
    for (band, space, measure, lock), arr in slopes.items():
        base = {"band": band, "hemisphere_measure": measure, "lock": lock}
        if space == "roi":
            for j, roi in enumerate(labels["roi"]):
                row = subject_summary_row(
                    arr[:, j], mean_key="mean_slope", include_q_fdr=False, include_n_positive=True
                )
                roi_rows.append({**base, "roi_group": roi, **row})
            continue
        if measure == "bilateral":
            continue
        unit_base = {**base, "map_space": space}
        with np.errstate(invalid="ignore"):
            res = stats.ttest_1samp(arr, 0.0, axis=0, nan_policy="omit")
        unit_frame = pd.DataFrame(
            {
                **unit_base,
                "unit_name": list(labels[space]),
                "mean_slope": np.nanmean(arr, axis=0),
                "t": np.asarray(res.statistic, dtype=float),
                "p": np.asarray(res.pvalue, dtype=float),
            }
        )
        maps.append(unit_frame)
        cl_rows += cluster_rows(
            arr,
            None,
            unit_base,
            seed_seq,
            n_jobs,
            adjacency=adjacency[space],
            space_labels=labels[space],
        )
    rois = pd.DataFrame(roi_rows)
    paired = []
    for (band, roi, measure), grp in rois.groupby(["band", "roi_group", "hemisphere_measure"]):
        if {"decision", "enter"} <= set(grp["lock"]):
            j = labels["roi"].index(roi)
            row = subject_summary_row(
                slopes[(band, "roi", measure, "decision")][:, j],
                slopes[(band, "roi", measure, "enter")][:, j],
                mean_key="mean_slope",
                include_q_fdr=False,
                include_n_positive=True,
            )
            paired.append({**grp.iloc[0].to_dict(), "lock": "decision_minus_enter", **row})
    rois = pd.concat([rois, pd.DataFrame(paired)], ignore_index=True)
    rois = adjust_p(rois, ["band", "lock"])
    clusters = adjust_p(
        pd.DataFrame(cl_rows),
        ["map_space", "hemisphere_measure", "lock"],
        ["band"],
        p_col="p_cluster",
    )
    keys = ["band", "map_space", "hemisphere_measure", "lock"]
    maps_df = adjust_p(pd.concat(maps, ignore_index=True), keys)
    maps_df = attach_cluster_p(maps_df, clusters, "unit_name", keys)
    quint_rows = []
    for (band, roi, measure, lock, speed), arr in quintiles.items():
        within = within_participant_ci95(arr[:, :, 1])
        for q in range(arr.shape[1]):
            st = one_sample_statistics(arr[:, q, 1])
            quint_rows.append(
                {
                    "band": band,
                    "roi_group": roi,
                    "hemisphere_measure": measure,
                    "lock": lock,
                    "speed": speed,
                    "quintile": q + 1,
                    "n_subjects": st["n_subjects"],
                    "mean_dt_s": float(np.nanmean(arr[:, q, 0])),
                    "mean_value": st["mean"],
                    "ci95_low": st["ci95_low"],
                    "ci95_high": st["ci95_high"],
                    "within_ci95_half": float(within[q]),
                }
            )
    return {"rois": rois, "quintiles": pd.DataFrame(quint_rows), "maps": maps_df}


__all__ = [
    "SPATIAL_RENAME",
    "attach_cluster_p",
    "cluster_rows",
    "commit_dt_tables",
    "frame_cluster_table",
    "hemisphere_lateralization",
    "hemisphere_measures",
    "pair_difference",
    "pc_alignment_table",
    "roi_columns",
    "roi_curve_table",
    "roi_summary_table",
    "token_sides",
]
