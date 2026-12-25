"""Hemisphere lateralization of parcel power and power at commitment against decision time.

Pair arrays hold the 180 HCP-MMP1 stems in source order; ``diff`` is left minus right
hemisphere power. Side codes follow ``SIDE_NAMES`` (1 right, 2 left).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
import warnings

from coco_pipe.dim_reduction import window_mask
import mne
import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components

from meg_tokens.behavior.analyses.sequential_sampling.models import TOKEN_INTERVAL_S
from meg_tokens.behavior.math.inference import (
    adjust_p,
    finite_mean,
    ols_beta,
    one_sample_array_statistics,
    one_sample_statistics,
    subject_summary_row,
    within_participant_ci95,
)
from meg_tokens.behavior.math.probability import TOTAL_TOKENS
from meg_tokens.behavior.schema import parse_token_directions
from meg_tokens.core import constants as const
from meg_tokens.io import index_by_name
from meg_tokens.meg.band_power import decimate_complete


def roi_columns(
    stems: Sequence[str], groups: Mapping[str, Sequence[str]] = const.PLANNED_ROI_STEMS
) -> dict[str, np.ndarray]:
    """Positions in ``stems`` of the parcels of every cortical region in ``groups``."""
    return {roi: np.flatnonzero(np.isin(stems, members)) for roi, members in groups.items()}


def roi_means(values: np.ndarray, rois: Mapping[str, np.ndarray], *, axis: int = -1) -> np.ndarray:
    """Mean over the parcels of each cortical region along ``axis``; regions on the last axis.

    A plain mean: the parcels of a participant are missing together.
    """
    return np.stack([np.take(values, cols, axis).mean(axis) for cols in rois.values()], axis=-1)


def roi_tags(members: str) -> str:
    """Cortical regions from ``PLANNED_ROI_STEMS`` touched by a cluster's joined labels."""
    stems = {m.split("_")[1] if m.startswith(("L_", "R_")) else m for m in members.split(";")}
    return ";".join(roi for roi, group in const.PLANNED_ROI_STEMS.items() if stems & set(group))


def cluster_rows(
    data: np.ndarray,
    times: np.ndarray | None,
    prefix: Mapping[str, Any],
    seed_seq: np.random.SeedSequence,
    n_jobs: int,
    *,
    tail: int = 0,
    n_permutations: int = const.CLUSTER_N_PERMUTATIONS,
    adjacency: Any = None,
    space_labels: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """One row per cluster of a sign-flip test over participants (axis 0) against zero.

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
    alpha = const.CLUSTER_FORMING_ALPHA / (1 if tail else 2)
    threshold = float(stats.t.isf(alpha, n - 1)) * (tail or 1)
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
                tail=tail,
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
            row["roi_tags"] = roi_tags(row["regions"])
        rows.append(row)
    return rows


def _slope_t(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS slope and t of each centred ``y`` column on each ``x`` row, over its finite values."""
    finite = np.isfinite(y).astype(float)
    y = np.nan_to_num(y)
    n = finite.sum(axis=0)
    ss_x = (x**2) @ finite - (x @ finite) ** 2 / n
    s_xy = x @ y
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.minimum(s_xy**2 / (ss_x * (y**2).sum(axis=0)), 1.0)
        t = np.sign(s_xy) * np.sqrt((n - 2) * r2 / np.maximum(1.0 - r2, 1e-15))
        return s_xy / ss_x, t


def _cluster_masses(
    t: np.ndarray, t_crit: np.ndarray, adjacency: sparse.csr_array
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster label and summed t at each target, per row of ``t``; mass is 0 below threshold."""
    above = np.where(np.abs(t) > t_crit, t, 0.0)
    first, second = adjacency.nonzero()
    row, edge = np.nonzero(above[:, first] * above[:, second] > 0)
    start = row * t.shape[1]
    ends = (start + first[edge], start + second[edge])
    graph = sparse.coo_array((np.ones(row.size), ends), shape=(t.size, t.size))
    labels = connected_components(graph, directed=False)[1]
    masses = np.bincount(labels, weights=above.ravel())
    return labels.reshape(t.shape), masses[labels].reshape(t.shape)


def covariate_cluster_table(
    y: np.ndarray,
    x: np.ndarray,
    seed_seq: np.random.SeedSequence,
    *,
    adjacency: sparse.csr_array,
    space_labels: Sequence[str],
    n_permutations: int,
    null_slope: float = 0.0,
    valid_mask: np.ndarray | bool = True,
) -> pd.DataFrame:
    """Spatial cluster permutation test of the slope of ``y`` on ``x`` against ``null_slope``.

    ``y`` is ``(n_subjects, n_targets)``; each target uses its finite values and needs three.
    Clusters join adjacent targets with slopes on the same side of ``null_slope``. Permutations
    shuffle ``x`` across participants and keep the largest absolute sum of t. Without a cluster
    the single row has ``cluster_idx`` 0, and ``p_cluster`` 1, or NaN when no target is testable.
    ``roi_tags`` names the cortical regions a cluster touches.
    """
    seed = int(seed_seq.spawn(1)[0].generate_state(1)[0])
    has_x = np.isfinite(x)
    x = x[has_x]
    y = y[has_x] - null_slope * x[:, None]
    n_values = np.isfinite(y).sum(axis=0)
    tested = valid_mask & (n_values >= 3)
    empty = {
        "n_subjects": x.size,
        "cluster_forming_p": const.CLUSTER_FORMING_ALPHA,
        "cluster_forming_t": np.nan,
        "cluster_idx": 0,
        "n_regions": 0,
        "peak_region": "",
        "regions": "",
        "mean_slope": np.nan,
        "cluster_mass": np.nan,
        "p_cluster": np.nan,
        "roi_tags": "",
    }
    if not tested.any():
        return pd.DataFrame([empty])

    x = x - x.mean()
    y = y[:, tested] - np.nanmean(y[:, tested], axis=0)
    adjacency = adjacency[tested][:, tested]
    names = np.asarray(space_labels, dtype=object)[tested]
    t_crit = stats.t.ppf(1.0 - const.CLUSTER_FORMING_ALPHA / 2.0, n_values[tested] - 2)
    slope, t = _slope_t(x[None], y)
    labels, masses = _cluster_masses(t, t_crit, adjacency)
    base = {**empty, "cluster_forming_t": np.median(t_crit), "p_cluster": 1.0}
    if not masses.any():
        return pd.DataFrame([base])

    rng = np.random.default_rng(seed)
    x_perm = rng.permuted(np.broadcast_to(x, (n_permutations, x.size)), axis=1)
    max_null = np.empty(n_permutations)
    for start in range(0, n_permutations, 500):
        batch = slice(start, start + 500)
        _, null_masses = _cluster_masses(_slope_t(x_perm[batch], y)[1], t_crit, adjacency)
        max_null[batch] = np.abs(null_masses).max(axis=1)
    rows = []
    found = pd.unique(np.r_[labels[masses > 0], labels[masses < 0]])
    for idx, label in enumerate(found, start=1):
        members = np.flatnonzero(labels[0] == label)
        mass = masses[0, members[0]]
        regions = ";".join(names[members])
        cluster = {
            "cluster_idx": idx,
            "n_regions": members.size,
            "peak_region": names[members[np.abs(t[0, members]).argmax()]],
            "regions": regions,
            "mean_slope": slope[0, members].mean() + null_slope,
            "cluster_mass": mass,
            "p_cluster": (1 + np.sum(max_null >= abs(mass))) / (n_permutations + 1),
            "roi_tags": roi_tags(regions),
        }
        rows.append({**base, **cluster})
    return pd.DataFrame(rows)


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


def pair_difference(power: np.ndarray, *, axis: int = 1) -> np.ndarray:
    """Left minus right parcel power along ``axis``.

    With the default ``axis=1``, converts ``(n, 360, T)`` to ``(n, T, 180)``.
    """
    ax = axis % power.ndim
    half = power.shape[ax] // 2
    left = [slice(None)] * power.ndim
    right = [slice(None)] * power.ndim
    left[ax] = slice(None, half)
    right[ax] = slice(half, 2 * half)
    diff = power[tuple(left)] - power[tuple(right)]
    return np.swapaxes(diff, 1, 2) if axis == 1 and power.ndim == 3 else diff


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


def trial_sides(
    trials: pd.DataFrame, meg_times: np.ndarray, press_model_s: np.ndarray, *, evidence: bool
) -> dict[str, np.ndarray]:
    """Side code of each trial per frame: the choice and, with ``evidence``, the token sides."""
    sides = {"choice": trials["choice_side"].fillna(0).to_numpy(dtype=int)}
    if evidence:
        at_decision = trials["evidence_side_at_decision"].map(const.SIDE_CODE_BY_LABEL)
        sides["evidence_window"] = at_decision.fillna(0).to_numpy(dtype=int)
        sides.update(token_sides(trials, meg_times, press_model_s))
    return sides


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
    pair_names = {"n_regions": "n_pairs", "peak_region": "peak_pair", "regions": "pairs"}
    table = pd.DataFrame(rows).rename(columns={**pair_names, "mean_diff": "mean_diff_db"})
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
        roi_curves = roi_means(arr, rois)
        for roi_i, roi in enumerate(rois):
            curves = roi_curves[..., roi_i]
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
    summary = adjust_p(
        table, ["frame", "contrast"], ["band", "roi_group", "lock"], p_col="p_cluster"
    )
    return summary, pd.concat(half_rows, ignore_index=True)


def one_sample_table(
    values: np.ndarray,
    names: Sequence[Any],
    prefix: Mapping[str, Any],
    mean_col: str,
    name_col: str,
) -> pd.DataFrame:
    """Column-wise one-sample Student-t table across columns of ``values``."""
    st = one_sample_array_statistics(values)
    return pd.DataFrame(
        {
            **prefix,
            name_col: list(names),
            "n_subjects": st["n_subjects"],
            mean_col: st["mean"],
            **{key: st[key] for key in ("ci95_low", "ci95_high", "t", "p", "cohens_dz")},
        }
    )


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
        roi_curves = roi_means(0.5 * (arr[:, 0] + arr[:, 1]), rois)
        for roi_i, roi in enumerate(rois):
            prefix = {"band": band, "frame": frame, "roi_group": roi, "lock": lock}
            frames.append(curve_table(roi_curves[..., roi_i], t, prefix, "mean_diff_db"))
    return pd.concat(frames, ignore_index=True)


def motor_level_tables(
    lat: Mapping[tuple[str, str, str], np.ndarray],
    times: Mapping[str, np.ndarray],
    rois: Mapping[str, np.ndarray],
    subjects: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Beta lateralization to the chosen hand in the motor regions just before commitment.

    Averages ``LEVEL_WINDOW_S`` in each participant. Returns the one-sample tests of the mean of
    Fast and Slow and of their difference, adjusted across regions, and the participant means.
    """
    window = window_mask(times["decision"], const.LEVEL_WINDOW_S, tol=const.WINDOW_TOL_S)
    motor = {roi: rois[roi] for roi in const.MOTOR_BETA_ROIS}
    power = lat["beta", "decision", "choice"][:, :, window].mean(axis=2, dtype=float)
    fast, slow = np.moveaxis(roi_means(power, motor), 1, 0)
    balanced = 0.5 * (fast + slow)
    tests = pd.concat(
        [
            one_sample_table(values, motor, {"contrast": contrast}, "mean_diff_db", "roi_group")
            for contrast, values in (
                ("balanced_vs_zero", balanced),
                ("fast_minus_slow", fast - slow),
            )
        ],
        ignore_index=True,
    )
    participants = pd.DataFrame(balanced, columns=list(motor)).assign(subject=list(subjects))
    return (
        adjust_p(tests, ["contrast"]),
        participants.melt("subject", var_name="roi_group", value_name="mean_diff_db"),
    )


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
    if not rows:
        return pd.DataFrame()
    return adjust_p(pd.DataFrame(rows), ["roi_band", "roi_group", "frame"])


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
    return {"rois": rois, "quintiles": _commit_dt_quintiles(quintiles), "maps": maps_df}


def fit_log_dt_slope(
    y: np.ndarray, meta: pd.DataFrame, *, include_speed: bool, include_side: bool = False
) -> float | np.ndarray:
    """Trial-class-adjusted slope on log decision time, for one or more score columns.

    Trials with a missing value in any column are left out.
    """
    columns = y.reshape(len(y), -1)
    keep = np.isfinite(columns).all(axis=1)
    meta = meta.loc[keep]
    cols = {"log_dt": np.log(meta["dt_ms"].to_numpy(dtype=float) / 1000.0)}
    if include_speed:
        cols["is_fast"] = meta["condition"].eq(const.FAST_CONDITION).to_numpy(dtype=float)
    if include_side:
        cols["is_left"] = meta["choice_side"].eq(const.SIDE_CODE_BY_LABEL["left"]).to_numpy(float)
    trial_class = pd.Categorical(meta["trial_class_name"], categories=const.TRIAL_CLASSES)
    class_dummies = pd.get_dummies(trial_class, drop_first=True, dtype=float)
    slope = ols_beta(columns[keep], np.column_stack([*cols.values(), class_dummies.to_numpy()]))
    return slope if y.ndim > 1 else float(slope[0])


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
            roi_means(vals, motor_rois), index=meta.index, columns=list(motor_rois)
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
    samples: Mapping[str, np.ndarray | slice],
    *,
    full: bool,
) -> tuple[dict[tuple[str, str, str], np.ndarray], dict[tuple[str, str], np.ndarray]]:
    """ROI lateralization and PC curves of each lock, joined in time, for alignment tests.

    ``samples`` maps each lock to the time samples kept from it.
    """
    roi_curves = {
        (frame, band, roi): _concat_locks(
            [
                roi_means(lat[band, lock, frame], {roi: rois[roi]})[:, :, keep, 0]
                for lock, keep in samples.items()
            ]
        )
        for frame, band, roi in const.ALIGNMENT_ROIS
        if band in bands and (full or frame == "choice")
    }
    pc_curves: dict[tuple[str, str], np.ndarray] = {}
    for band in bands:
        right_left = []
        for lock, keep in samples.items():
            entry = projs[lock][band]
            sc, idx = entry["fit_scores"], index_by_name(entry["fit_names"])
            rl = np.stack(
                [
                    sc[:, idx[f"{s}-right"]] - sc[:, idx[f"{s}-left"]]
                    for s in const.TASK_CONDITION_KEYS
                ],
                axis=1,
            )
            right_left.append(decimate_complete(rl, axis=2, item_axes=(0, 1))[0][:, :, keep])
        pc_curves["choice", band] = _concat_locks(right_left)
    if full and pc_lat is not None:
        for frame in ("evidence_window", "token_by_token"):
            for band in bands:
                pc_curves[frame, band] = _concat_locks(
                    [pc_lat[band, lock, frame][:, :, keep] for lock, keep in samples.items()]
                )
    return roi_curves, pc_curves


__all__ = [
    "alignment_curves",
    "attach_cluster_p",
    "cluster_rows",
    "commit_dt_tables",
    "covariate_cluster_table",
    "curve_table",
    "fit_log_dt_slope",
    "frame_cluster_table",
    "hemisphere_lateralization",
    "hemisphere_measures",
    "motor_level_tables",
    "one_sample_table",
    "pair_difference",
    "pc_alignment_table",
    "roi_columns",
    "roi_curve_table",
    "roi_means",
    "roi_summary_table",
    "roi_tags",
    "subject_commit_dt_effects",
    "token_sides",
    "trial_sides",
]
