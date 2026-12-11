"""Hemisphere lateralization of parcel power and power at commitment against decision time.

Pair arrays hold the 180 HCP-MMP1 stems in source order; ``diff`` is left minus right
hemisphere power. Side codes follow ``SIDE_NAMES`` (1 right, 2 left).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from coco_pipe.dim_reduction import (
    attach_cluster_p,
    cluster_p_adjust,
    grouped_p_adjust,
    permutation_cluster_1samp_table,
)
import numpy as np
import pandas as pd
from scipy import signal, stats

from meg_tokens.behavior.analyses.sequential_sampling.models import TOKEN_INTERVAL_S
from meg_tokens.behavior.math.inference import (
    one_sample_array_statistics,
    one_sample_statistics,
    subject_summary_row,
    within_participant_ci95,
)
from meg_tokens.behavior.math.probability import TOTAL_TOKENS
from meg_tokens.behavior.schema import parse_token_directions
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name

SPATIAL_RENAME = {"n_regions": "n_pairs", "peak_region": "peak_pair", "regions": "pairs"}


def finite_mean(values: np.ndarray, axis: int = 0) -> np.ndarray:
    """Mean along ``axis`` over finite entries, returning ``NaN`` on empty slices without warning."""
    arr = np.asarray(values, dtype=float)
    count = np.isfinite(arr).sum(axis=axis)
    return np.nansum(arr, axis=axis) / np.where(count > 0, count, np.nan)


def decimate_complete(
    data: np.ndarray,
    factor: int = const.LATERALIZATION_DECIMATE_FACTOR,
    *,
    axis: int = -1,
    item_axes: tuple[int, ...] = (0,),
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample along ``axis`` after dropping items with any missing sample.

    Items indexed by ``item_axes`` that contain any non-finite value are dropped before
    ``scipy.signal.decimate`` (whose zero-phase recursive filter would otherwise spread one
    gap across the whole epoch) and returned as ``NaN``. Returns ``(decimated, dropped_mask)``.
    """
    arr = np.asarray(data, dtype=float)
    norm_axis = axis % arr.ndim
    norm_items = tuple(ax % arr.ndim for ax in item_axes)
    check_axes = tuple(ax for ax in range(arr.ndim) if ax not in norm_items)
    complete = np.isfinite(arr).all(axis=check_axes)
    out_shape = list(arr.shape)
    out_shape[norm_axis] = (arr.shape[norm_axis] + factor - 1) // factor
    if complete.all():
        return signal.decimate(arr, factor, axis=norm_axis, zero_phase=True), ~complete
    out = np.full(out_shape, np.nan, dtype=float)
    if not complete.any():
        return out, ~complete
    other_axes = [ax for ax in range(arr.ndim) if ax not in norm_items]
    perm = [*norm_items, *other_axes]
    trans = np.transpose(arr, perm)
    item_shape = trans.shape[: len(norm_items)]
    flat = trans.reshape(-1, *trans.shape[len(norm_items) :])
    valid_idx = np.flatnonzero(complete.ravel())
    dec_valid = signal.decimate(
        flat[valid_idx], factor, axis=1 + other_axes.index(norm_axis), zero_phase=True
    )
    flat_out = np.full((flat.shape[0], *dec_valid.shape[1:]), np.nan, dtype=float)
    flat_out[valid_idx] = dec_valid
    out = np.transpose(flat_out.reshape(*item_shape, *dec_valid.shape[1:]), np.argsort(perm))
    return out, ~complete


def _solve_ols_slope(
    design: np.ndarray,
    predictors: np.ndarray,
    mask: np.ndarray,
    target: np.ndarray,
    *,
    min_grp: int = 0,
) -> np.ndarray:
    """Return the first predictor's OLS slope on ``target`` for rows in ``mask``."""
    n_obs = int(mask.sum())
    design_sub = design[mask]
    if min_grp:
        n_zero = int((predictors[mask, 0] == 0).sum())
        n_one = int((predictors[mask, 0] == 1).sum())
        if min(n_zero, n_one) < min_grp:
            return np.full(target.shape[1:], np.nan)
    if n_obs <= design_sub.shape[1] + 1:
        return np.full(target.shape[1:], np.nan)
    rank_full = np.linalg.matrix_rank(design_sub)
    rank_reduced = np.linalg.matrix_rank(np.delete(design_sub, 1, axis=1))
    if rank_full == rank_reduced:
        return np.full(target.shape[1:], np.nan)
    flat_target = target.reshape(n_obs, -1)
    coef = np.linalg.lstsq(design_sub, flat_target, rcond=None)[0][1]
    return coef.reshape(target.shape[1:])


def ols_beta(y: np.ndarray, x: np.ndarray, *, min_grp: int = 0) -> np.ndarray:
    """Fit OLS with intercept on ``y`` (2D or 3D) and return the first predictor's slope.

    ``x`` may be ``(n,)`` or ``(n, p)`` (shared across time) or ``(n, T, p)`` (per sample).
    """
    is_2d = y.ndim == 2
    y3 = y[:, None, :] if is_2d else y
    ones = np.ones(len(y3))
    if x.ndim == 3:
        rows = []
        for t_idx in range(y3.shape[1]):
            pred_t = x[:, t_idx, :]
            design_t = np.column_stack([ones, pred_t])
            mask = np.isfinite(pred_t).all(axis=1) & np.isfinite(y3[:, t_idx]).all(axis=1)
            rows.append(_solve_ols_slope(design_t, pred_t, mask, y3[mask, t_idx], min_grp=min_grp))
        out = np.stack(rows)
        return out[0] if is_2d else out
    predictors = x[:, None] if x.ndim == 1 else x
    x_ok = np.isfinite(predictors).all(axis=1)
    design = np.column_stack([ones, predictors])
    all_finite = x_ok & np.isfinite(y3).all(axis=(1, 2))
    if all_finite.sum() == x_ok.sum():
        out = _solve_ols_slope(design, predictors, all_finite, y3[all_finite], min_grp=min_grp)
    else:
        rows = []
        for t_idx in range(y3.shape[1]):
            mask = x_ok & np.isfinite(y3[:, t_idx]).all(axis=1)
            rows.append(
                _solve_ols_slope(design, predictors, mask, y3[mask, t_idx], min_grp=min_grp)
            )
        out = np.stack(rows)
    return out[0] if is_2d else out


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
    tail: int = 0,
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS,
    **space: Any,
) -> list[dict[str, Any]]:
    """Cluster rows over participants with data and the samples all of them have.

    ``space`` passes ``adjacency`` and ``space_labels``; rows with member labels get the
    cortical regions they touch (``roi_tags``).
    """
    data = data[np.isfinite(data).any(axis=tuple(range(1, data.ndim)))]
    if times is not None:
        full = np.isfinite(data).all(axis=tuple(i for i in range(data.ndim) if i != 1))
        data, times = data[:, full], times[full]
    if data.shape[0] == 0 or data.shape[1] == 0:
        return []
    table = permutation_cluster_1samp_table(
        data,
        times,
        cluster_forming_p=const.CLUSTER_FORMING_ALPHA,
        n_permutations=n_permutations,
        tail=tail,
        random_state=int(seed_seq.spawn(1)[0].generate_state(1)[0]),
        n_jobs=n_jobs,
        **space,
    )
    if "regions" in table:
        table["roi_tags"] = [
            ";".join(
                r
                for r, group in const.PLANNED_ROI_STEMS.items()
                if {
                    m.split("_")[1] if m.startswith(("L_", "R_")) else m for m in members.split(";")
                }
                & set(group)
            )
            for members in table["regions"]
        ]
    return [{**prefix, **row} for row in table.to_dict("records")]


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
    return cluster_p_adjust(table, ["band"], ["lock", "frame", "contrast"])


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
            # All regions are missing together whenever a token-side frame has no trial.
            curves = arr[..., cols].mean(axis=-1)
            balanced = 0.5 * (curves[:, 0] + curves[:, 1])
            # Token-side frames have no data before the first token or after the press;
            # average only over pre-lock samples where at least one participant has data.
            has_data = np.isfinite(balanced).any(axis=0) & (t <= 0)
            pre_mean = finite_mean(balanced[:, has_data], axis=0) if has_data.any() else np.empty(0)
            sign = np.sign(np.nansum(pre_mean)) or 1.0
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
    summary = cluster_p_adjust(table, ["band", "roi_group", "lock"], ["frame", "contrast"])
    return summary, pd.concat(half_rows, ignore_index=True)


def one_sample_table(
    values: np.ndarray,
    names: Sequence[Any],
    prefix: Mapping[str, Any],
    mean_col: str,
    name_col: str,
    *,
    include_ci: bool = True,
    apply_fdr: bool = False,
) -> pd.DataFrame:
    """Column-wise one-sample Student-t table across columns of ``values``."""
    st = one_sample_array_statistics(values)
    data: dict[str, Any] = {**prefix, name_col: list(names)}
    if include_ci:
        data["n_subjects"] = st["n_subjects"]
        data[mean_col] = st["mean"]
        data["ci95_low"] = st["ci95_low"]
        data["ci95_high"] = st["ci95_high"]
    else:
        data[mean_col] = st["mean"]
    data["t"] = st["t"]
    data["p"] = st["p"]
    if include_ci:
        data["cohens_dz"] = st["cohens_dz"]
    df = pd.DataFrame(data)
    return grouped_p_adjust(df, (), p_col="p", q_col="q_fdr") if apply_fdr else df


def curve_table(
    values: np.ndarray, times: np.ndarray, prefix: Mapping[str, Any], mean_col: str
) -> pd.DataFrame:
    """Group mean and 95% Student-t CI curve over ``times``."""
    st = one_sample_array_statistics(values)
    return pd.DataFrame(
        {
            **prefix,
            "time_s": times,
            "n_subjects": st["n_subjects"],
            mean_col: st["mean"],
            "ci95_low": st["ci95_low"],
            "ci95_high": st["ci95_high"],
        }
    )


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
            # All regions are missing together whenever a token-side frame has no trial.
            roi_c = arr[..., cols].mean(axis=-1)
            prefix = {"band": band, "frame": frame, "roi_group": roi, "lock": lock}
            frames.append(curve_table(0.5 * (roi_c[:, 0] + roi_c[:, 1]), t, prefix, "mean_diff_db"))
    return pd.concat(frames, ignore_index=True)


def pc_alignment_table(
    roi_curves: Mapping[tuple[str, str, str], np.ndarray],
    pc_curves: Mapping[tuple[str, str], np.ndarray],
    replicated: Mapping[str, Sequence[int]],
    display_signs: Mapping[tuple[str, int], float],
    *,
    lock: str = "decision+enter",
) -> pd.DataFrame:
    """Fisher-z Pearson r between each replicated component and each cortical-region curve."""
    rows = []
    for (frame, roi_band, roi), roi_c in roi_curves.items():
        for band, comps in replicated.items():
            for comp in comps:
                sign = display_signs.get((band, comp), 1.0)
                pc = sign * pc_curves[(frame, band)][..., comp - 1]
                z_vals = []
                for a, b in zip(pc, roi_c):
                    ok = np.isfinite(a) & np.isfinite(b)
                    if ok.sum() >= 3:
                        z_vals.append(np.arctanh(stats.pearsonr(a[ok], b[ok]).statistic))
                    else:
                        z_vals.append(np.nan)
                st = one_sample_statistics(np.asarray(z_vals, dtype=float))
                rows.append(
                    {
                        "roi_band": roi_band,
                        "roi_group": roi,
                        "frame": frame,
                        "pc_band": band,
                        "component": comp,
                        "lock": lock,
                        "n_subjects": st["n_subjects"],
                        "mean_r": float(np.tanh(st["mean"])),
                        "ci95_low": float(np.tanh(st["ci95_low"])),
                        "ci95_high": float(np.tanh(st["ci95_high"])),
                        "t": st["t"],
                        "p": st["p"],
                        "cohens_dz": st["cohens_dz"],
                    }
                )
    columns = [
        "roi_band",
        "roi_group",
        "frame",
        "pc_band",
        "component",
        "lock",
        "n_subjects",
        "mean_r",
        "ci95_low",
        "ci95_high",
        "t",
        "p",
        "cohens_dz",
    ]
    table = pd.DataFrame(rows, columns=columns)
    return grouped_p_adjust(table, ["roi_band", "roi_group", "frame"], q_col="q_fdr")


def _commit_dt_paired_rois(
    rois: pd.DataFrame,
    slopes: Mapping[tuple[str, str, str, str], np.ndarray],
    roi_labels: Sequence[str],
) -> list[dict[str, Any]]:
    paired = []
    for (band, roi, measure), grp in rois.groupby(["band", "roi_group", "hemisphere_measure"]):
        if {"decision", "enter"} <= set(grp["lock"]):
            j = list(roi_labels).index(roi)
            row = subject_summary_row(
                slopes[(band, "roi", measure, "decision")][:, j],
                slopes[(band, "roi", measure, "enter")][:, j],
                mean_key="mean_slope",
                include_q_fdr=False,
                include_n_positive=True,
            )
            paired.append({**grp.iloc[0].to_dict(), "lock": "decision_minus_enter", **row})
    return paired


def _commit_dt_quintiles(
    quintiles: Mapping[tuple[str, str, str, str, str], np.ndarray],
) -> pd.DataFrame:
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
                    "mean_dt_s": float(finite_mean(arr[:, q, 0])),
                    "mean_value": st["mean"],
                    "ci95_low": st["ci95_low"],
                    "ci95_high": st["ci95_high"],
                    "within_ci95_half": float(within[q]),
                }
            )
    return pd.DataFrame(quint_rows)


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
        maps.append(
            one_sample_table(
                arr,
                labels[space],
                unit_base,
                "mean_slope",
                "unit_name",
                include_ci=False,
                apply_fdr=True,
            )
        )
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
    rois = pd.concat(
        [rois, pd.DataFrame(_commit_dt_paired_rois(rois, slopes, labels["roi"]))], ignore_index=True
    )
    rois = grouped_p_adjust(rois, ["band", "lock"], q_col="q_fdr")
    clusters = cluster_p_adjust(
        pd.DataFrame(cl_rows), ["band"], ["map_space", "hemisphere_measure", "lock"]
    )
    keys = ["band", "map_space", "hemisphere_measure", "lock"]
    maps_df = attach_cluster_p(pd.concat(maps, ignore_index=True), clusters, "unit_name", keys)
    return {"rois": rois, "quintiles": _commit_dt_quintiles(quintiles), "maps": maps_df}


def fit_log_dt_slope(
    y: np.ndarray, meta: pd.DataFrame, *, include_speed: bool, include_side: bool = False
) -> float | np.ndarray:
    """Trial-class-adjusted slope on log decision time, for one or more score columns.

    Trials with a missing value in any column are left out.
    """
    keep = np.isfinite(y).reshape(len(y), -1).all(axis=1)
    y, meta = y[keep], meta.loc[keep]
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
    design = np.column_stack([np.ones(len(predictors)), predictors])
    if np.linalg.matrix_rank(design) == np.linalg.matrix_rank(np.delete(design, 1, axis=1)):
        return missing if missing.ndim else float(missing)
    slope = np.linalg.lstsq(design, y, rcond=None)[0][1]
    return slope if missing.ndim else float(slope)


def subject_commit_dt_effects(
    power: np.ndarray,
    level_mask: np.ndarray,
    meta: pd.DataFrame,
    motor_rois: Mapping[str, np.ndarray],
    fifth: pd.Series,
    dt_s: pd.Series,
    band: str,
    lock: str,
) -> tuple[
    dict[tuple[str, str, str, str], np.ndarray], dict[tuple[str, str, str, str, str], np.ndarray]
]:
    """Compute one participant's log-DT power slopes (360, 180, ROI) and motor-beta fifths."""
    slopes: dict[tuple[str, str, str, str], np.ndarray] = {}
    quintiles: dict[tuple[str, str, str, str, str], np.ndarray] = {}
    values = power[..., level_mask].mean(-1)[meta.index]
    slopes[band, "region_360", "unflipped", lock] = fit_log_dt_slope(
        values, meta, include_speed=True, include_side=True
    )
    for measure, vals in hemisphere_measures(values, meta["choice_side"].to_numpy()).items():
        slopes[band, "pair_180", measure, lock] = fit_log_dt_slope(vals, meta, include_speed=True)
        roi_vals = pd.DataFrame(
            {name: vals[:, cols].mean(axis=-1) for name, cols in motor_rois.items()},
            index=meta.index,
        )
        slopes[band, "roi", measure, lock] = fit_log_dt_slope(
            roi_vals.to_numpy(), meta, include_speed=True
        )
        if band != "beta" or measure not in ("contra", "ipsi"):
            continue
        bins = (
            roi_vals.assign(dt=dt_s)
            .groupby(fifth)
            .mean()
            .reindex(range(1, const.QUINTILE_COUNT + 1))
        )
        for roi in motor_rois:
            quintiles[band, roi, measure, lock, "pooled"] = bins[["dt", roi]].to_numpy()
    return slopes, quintiles


def _concat_locks(curves: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [c[:, sp] for sp in range(len(const.TASK_CONDITIONS)) for c in curves], axis=1
    )


def alignment_curves(
    projs: Mapping[str, Mapping[str, Mapping[str, Any]]],
    lat: Mapping[tuple[str, str, str], np.ndarray],
    pc_lat: Mapping[tuple[str, str, str], np.ndarray] | None,
    rois: Mapping[str, np.ndarray],
    bands: Sequence[str],
    locks: Sequence[str],
    *,
    full: bool,
) -> tuple[dict[tuple[str, str, str], np.ndarray], dict[tuple[str, str], np.ndarray]]:
    """Build concatenated multi-lock ROI lateralization and PC curves for alignment tests."""
    roi_curves = {
        (frame, band, roi): _concat_locks(
            [lat[band, lock, frame][..., rois[roi]].mean(axis=-1) for lock in locks]
        )
        for frame, band, roi in const.ALIGNMENT_ROIS
        if band in bands and (full or frame == "choice")
    }
    pc_curves: dict[tuple[str, str], np.ndarray] = {}
    for band in bands:
        right_left = []
        for lock in locks:
            entry = projs[lock][band]
            sc, idx = entry["fit_scores"], index_by_name(entry["fit_names"])
            rl = np.stack(
                [
                    sc[:, idx[f"{s}-right"]] - sc[:, idx[f"{s}-left"]]
                    for s in const.TASK_CONDITION_KEYS
                ],
                axis=1,
            )
            right_left.append(decimate_complete(rl, axis=2, item_axes=(0, 1))[0])
        pc_curves["choice", band] = _concat_locks(right_left)
    if full and pc_lat is not None:
        for frame in ("evidence_window", "token_by_token"):
            for band in bands:
                pc_curves[frame, band] = _concat_locks(
                    [pc_lat[band, lock, frame] for lock in locks]
                )
    return roi_curves, pc_curves


__all__ = [
    "SPATIAL_RENAME",
    "alignment_curves",
    "cluster_rows",
    "commit_dt_tables",
    "curve_table",
    "decimate_complete",
    "finite_mean",
    "fit_log_dt_slope",
    "frame_cluster_table",
    "hemisphere_lateralization",
    "hemisphere_measures",
    "ols_beta",
    "one_sample_table",
    "pair_difference",
    "pc_alignment_table",
    "roi_columns",
    "roi_curve_table",
    "roi_summary_table",
    "subject_commit_dt_effects",
    "token_sides",
]
